# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Layout and gradient checks for regular Ulysses self-attention."""

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional

from hyper_multicore import UlyssesAttention
from hyper_multicore.modules.ulysses_attention import workspace
from hyper_multicore.modules.ulysses_attention.exchange import _LayoutExchange, exchange_attention


@pytest.mark.parametrize("record_backward", [False, True])
def test_inverse_exchange_records_only_for_higher_order_gradients(record_backward):
    def redistribute(ports, gather_sequence):
        # Replicate the native binding's untracked outputs.
        return [tensor.detach().roll(1 if gather_sequence else -1) for tensor in ports]

    workspace_stub = SimpleNamespace(redistribute=redistribute)
    x = torch.arange(5.0, requires_grad=True)
    weight = torch.arange(1.0, 6.0, requires_grad=True)
    out, = _LayoutExchange.apply(workspace_stub, True, x)
    with patch.object(_LayoutExchange, "apply", wraps=_LayoutExchange.apply) as wrapped_inverse:
        grad, = torch.autograd.grad(out, x, weight, create_graph=record_backward)
        assert wrapped_inverse.call_count == int(record_backward)
    torch.testing.assert_close(grad, weight.detach().roll(-1))
    if record_backward:
        probe = torch.arange(5.0).square()
        second, = torch.autograd.grad(grad, weight, probe)
        torch.testing.assert_close(second, probe.roll(1))


@pytest.mark.parametrize("schedule,banks", [("megakernel", 1), ("megakernel_pingpong", 2)])
def test_mailbox_headers_and_capacity(schedule, banks, monkeypatch):
    # Use a non-aligned capacity so the second bank's alignment and independent
    # header initialization are exercised, including for a partially used last tile.
    group, stream = object(), object()
    capacity, header = 1040, 4096
    native = SimpleNamespace(_ulysses_exchange=lambda *args: None, _ulysses_exchange_header_bytes=header)
    monkeypatch.setattr(workspace, "_load_native", lambda: native)
    monkeypatch.setattr(workspace, "exchange", lambda spec, **kwargs: [spec, spec])
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream,
                                                     stream=lambda active: nullcontext()), raising=False)
    monkeypatch.setattr(workspace.shmem, "acquire", lambda group: None)
    monkeypatch.setattr(workspace.shmem, "release", lambda: None)
    monkeypatch.setattr(workspace.shmem, "host_barrier", lambda: None)
    monkeypatch.setattr(workspace.shmem, "free", lambda slots: None)
    monkeypatch.setattr(workspace.shmem, "empty", lambda shape, dtype, alignment: torch.full(shape, 0xA5, dtype=dtype))
    with workspace.symmetric_slots(group, capacity, torch.bfloat16, schedule=schedule) as box:
        slots = box.slots
        assert slots.size(-1) >= header + 3 * capacity
        if banks == 2:
            assert slots.ndim == 2 and slots.size(0) == 2 and slots.stride(0) % 128 == 0
        else:
            assert slots.ndim == 1
        assert not slots[..., :header].any()
        assert (slots[..., header:] == 0xA5).all()


def test_custom_attention_and_global_mask():
    """Allow a non-square value projection and preserve Transformers output layout."""
    query = torch.randn(2, 4, 3, 8)
    key = torch.randn_like(query)
    value = torch.randn(2, 4, 3, 5)
    mask = torch.ones(3, 3, dtype=torch.bool).tril()
    layer = UlyssesAttention(functional.scaled_dot_product_attention)
    output = layer(query, key, value, attention_mask=mask, is_causal=False, scale=0.75)
    ref = functional.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=0.75)
    torch.testing.assert_close(output, ref.transpose(1, 2))


def test_invalid_head_count():
    """Reject an ambiguous GQA head mapping."""
    query = torch.randn(1, 3, 4, 8)
    with pytest.raises(ValueError, match="divisible"):
        UlyssesAttention()(query, query[:, :2], query[:, :2])


def test_megakernel_requires_two_rank_shmem():
    query = torch.randn(1, 4, 3, 16)
    with pytest.raises(ValueError, match="two-rank"):
        UlyssesAttention(schedule="megakernel")(query, query, query)


def _compare_two_forwards(rank):
    # Keep two outstanding forwards and use a partial gradient. This catches
    # accidental reuse of the last wave's saved tensors by an older context.
    layer = UlyssesAttention(schedule="split", waves=2)
    rng = torch.Generator().manual_seed(76)
    shard = slice(rank * 3, rank * 3 + 3)
    outputs, references, leaves = [], [], []
    for _ in range(2):
        q, k, v = [torch.randn(1, 8, 6, 8, generator=rng) for _ in range(3)]
        q.requires_grad_()
        local_q = q.detach()[:, :, shard].requires_grad_()
        outputs.append(layer(local_q, k[:, :, shard], v[:, :, shard], group=dist.group.WORLD))
        references.append(functional.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2))
        leaves.append((local_q, q))
    for output, ref, (local_q, q) in zip(outputs, references, leaves):
        torch.testing.assert_close(output, ref[:, shard])
        output.square().sum().backward()
        ref.square().sum().backward()
        torch.testing.assert_close(local_q.grad, q.grad[:, :, shard])


def _compare_full_sequence(layer, rank, kv_heads):
    generator = torch.Generator().manual_seed(42)
    full = [torch.randn(2, heads, 10, width, generator=generator).requires_grad_()
            for heads, width in ((4, 8), (kv_heads, 8), (kv_heads, 5))]
    shard = slice(rank * 5, (rank + 1) * 5)
    local = [tensor.detach()[:, :, shard].requires_grad_() for tensor in full]
    weight = torch.randn(2, 10, 4, 5, generator=generator)
    actual = layer(*local, group=dist.group.WORLD)
    actual.backward(weight[:, shard])
    query, key, value = full
    expected = functional.scaled_dot_product_attention(query, key.repeat_interleave(4 // kv_heads, dim=1),
                                                       value.repeat_interleave(4 // kv_heads, dim=1), is_causal=True)
    expected = expected.transpose(1, 2)
    expected.backward(weight)
    torch.testing.assert_close(actual, expected[:, shard])
    for tensor, reference in zip(local, full):
        torch.testing.assert_close(tensor.grad, reference.grad[:, :, shard])


def _check_bundled_exchange(rank):
    # Exercise the real autograd wiring with two processes. Gloo transports
    # the packed ports here; the target-shape acceptance runs the AIV kernel.
    class Mailbox:
        capacity = 2 * 8 * 17 * 16
        slots = torch.empty(0)
        calls = []

        def redistribute(self, ports, gather_sequence):
            self.calls.append((gather_sequence, len(ports)))
            scatter, gather = (1, 2) if gather_sequence else (2, 1)
            send = torch.stack([torch.stack(t.chunk(2, dim=scatter)) for t in ports], dim=1)
            rec = torch.empty_like(send)
            dist.all_to_all_single(rec, send)
            result = [torch.cat(rec[:, p].unbind(), dim=gather) for p in range(len(ports))]
            if len(ports) == 1:
                result = [result[0].transpose(1, 2).contiguous().transpose(1, 2)]
            return result

    box = Mailbox()
    rng = torch.Generator().manual_seed(937 + rank)
    inputs = [torch.randn(2, 8, 17, 16, generator=rng).bfloat16().requires_grad_() for _ in range(3)]
    baseline = UlyssesAttention()
    pending = []
    for tensors in (inputs, list(reversed(inputs))):
        got = exchange_attention(*tensors, box, functional.scaled_dot_product_attention, 0.375)
        want = baseline(*tensors, group=dist.group.WORLD, scale=0.375)
        weights = torch.randn(got.shape, generator=rng).bfloat16()
        torch.testing.assert_close(got, want, atol=0, rtol=0)
        assert got.is_contiguous()
        pending.append((got, want, weights))
    for got, want, weights in reversed(pending):
        for actual, expected in zip(torch.autograd.grad(got, inputs, weights), torch.autograd.grad(want, inputs, weights)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert box.calls == [(True, 3), (False, 1)] * 2 + [(True, 1), (False, 3)] * 2


def _gloo_worker(rank, rendezvous, shared_slots):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        for kv_heads in (4, 2, 1):
            _compare_full_sequence(UlyssesAttention(), rank, kv_heads)
        _compare_full_sequence(UlyssesAttention(schedule="split"), rank, 4)
        _compare_two_forwards(rank)
        _check_bundled_exchange(rank)

        # Each process sees the same backing store. Translate the symmetric
        # address into the source PE's storage with the identical slot offset.
        def get(target, address, source):
            offset = address.storage_offset() - shared_slots[rank].storage_offset()
            target.copy_(shared_slots[source].view(-1).narrow(0, offset, target.numel()))

        with patch.object(workspace.shmem, "acquire"), patch.object(workspace.shmem, "release"), \
             patch.object(workspace.shmem, "empty", return_value=shared_slots[rank]), \
             patch.object(workspace.shmem, "free"), patch.object(workspace.shmem, "host_barrier", dist.barrier), \
             patch.object(workspace.shmem, "get", get):
            with UlyssesAttention.with_shmem(dist.group.WORLD, max_local_elements=320, dtype=torch.float) as layer:
                for kv_heads in (4, 2, 1):
                    _compare_full_sequence(layer, rank, kv_heads)
            with UlyssesAttention.with_shmem(dist.group.WORLD, max_local_elements=320, dtype=torch.float,
                                             schedule="split") as layer:
                _compare_full_sequence(layer, rank, 4)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the PyTorch Gloo backend")
def test_two_rank_output_and_remote_gradients(tmp_path):
    """Exercise MHA, compact GQA and pre-exchange KV replication across two real workers."""
    shared_slots = torch.empty(2, 2, 160).share_memory_()
    mp.spawn(_gloo_worker, args=((tmp_path / "store").resolve().as_uri(), shared_slots), nprocs=2)
