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

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional

from hyper_multicore import UlyssesAttention
from hyper_multicore.modules.ulysses_attention import workspace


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


def _gloo_worker(rank, rendezvous, shared_slots):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        for kv_heads in (4, 2, 1):
            _compare_full_sequence(UlyssesAttention(), rank, kv_heads)
        _compare_full_sequence(UlyssesAttention(schedule="split"), rank, 4)
        _compare_two_forwards(rank)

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
