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
"""Sequence-sharded self-attention with Ulysses head/sequence exchanges."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.nn import functional

from .function import exchange_layout
from .waves import HeadWaves
from .workspace import symmetric_slots


class UlyssesAttention(torch.nn.Module):
    """Accept BHSD sequence shards and return BSHD shards in process-group rank order.

    The optional attention callable follows the PyTorch SDPA signature and
    returns BHSD. Input shards must have equal lengths across ranks.
    """

    def __init__(self, attention_fn: Callable | None = None, *, schedule: str = "serial", waves: int = 2) -> None:
        super().__init__()
        if schedule not in ("serial", "split", "overlap", "megakernel", "megakernel_pingpong", "aiv_reference"):
            raise ValueError(f"unknown Ulysses schedule: {schedule}")
        if schedule in ("split", "overlap") and waves < 2:
            raise ValueError("split and overlap require at least two head waves")
        if schedule != "serial" and attention_fn is not None:
            raise ValueError("custom attention callables require the serial schedule")
        self.schedule = schedule
        self.waves = waves
        self._comm_stream = None
        self.attention_fn = functional.scaled_dot_product_attention if attention_fn is None else attention_fn
        self._workspace = None

    @classmethod
    @contextmanager
    def with_shmem(cls, group: dist.ProcessGroup, *, max_local_elements: int, dtype: torch.dtype,
                   attention_fn: Callable | None = None, schedule: str = "serial",
                   waves: int = 2) -> Iterator[UlyssesAttention]:
        """Bind the module to one SHMEM Root until all ranks finish backward.

        Capacity counts elements in the largest local exchanged tensor, including
        expanded GQA KV and the attention output. Every rank enters and exits
        this context in the same order on its selected NPU.
        """
        layer = cls(attention_fn, schedule=schedule, waves=waves)
        with symmetric_slots(group, max_local_elements, dtype, schedule=schedule, waves=waves) as workspace:
            layer._workspace = workspace
            yield layer

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
        group: dist.ProcessGroup | None = None, attention_mask: torch.Tensor | None = None,
        is_causal: bool = True, dropout_p: float = 0.0, scale: float | None = None,
    ) -> torch.Tensor:
        """Run attention. A supplied mask covers the complete sequence and is shared across heads."""
        workspace = self._workspace
        if workspace is not None:
            if workspace.slots is None or (group is not None and group is not workspace.group):
                raise ValueError("use the active Ulysses SHMEM context and its bound process group")
            group = workspace.group
        peers = 1 if group is None else dist.get_world_size(group)
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or peers < 1:
            raise ValueError("Ulysses needs BHSD tensors and a group containing this rank")
        batch, heads, length, width = query.shape
        kv_heads = key.size(1)
        if (min(batch, heads, length, width, kv_heads, value.size(-1)) <= 0
                or key.shape != (batch, kv_heads, length, width) or value.shape[:3] != key.shape[:3]):
            raise ValueError("expected matching Q/K widths, K/V heads and nonempty, equal batch/sequence dimensions")
        if heads % peers or heads % kv_heads:
            raise ValueError("the query head count must be divisible by both group size and KV head count")
        if any(t.device != query.device or t.dtype != query.dtype for t in (key, value)):
            raise ValueError("Ulysses Q/K/V must have the same device and dtype")
        if self.schedule != "serial":
            if heads != kv_heads or attention_mask is not None or dropout_p or not is_causal:
                raise ValueError("scheduled Ulysses currently supports causal MHA with dropout=0 and no explicit mask")
            if self.schedule in ("megakernel", "megakernel_pingpong"):
                from .exchange import exchange_attention
                return exchange_attention(query, key, value, workspace, self.attention_fn, scale)
            if self.schedule == "aiv_reference":
                from .native import fused_attention
                return fused_attention(query, key, value, workspace, scale)
            if peers < 2 or heads % (peers * self.waves):
                raise ValueError("head count must be divisible by group size times head waves, with at least two ranks")
            if self.schedule == "overlap" and query.device.type != "npu":
                raise ValueError("overlap requires NPU communication and compute streams")
            if self.schedule == "overlap" and (self._comm_stream is None or self._comm_stream.device != query.device):
                self._comm_stream = torch.npu.Stream(device=query.device)
            return HeadWaves.apply(query, key, value, group, workspace, self.waves,
                                   self._comm_stream, self.attention_fn, scale)
        if attention_mask is not None:
            if is_causal:
                raise ValueError("use is_causal=False with an explicit global attention_mask")
            full_length = peers * length
            # Restrict the head axis to broadcast, so no rank silently uses another rank's mask.
            if (attention_mask.ndim not in (2, 4) or attention_mask.size(-1) != full_length
                    or attention_mask.size(-2) not in (1, full_length)
                    or (attention_mask.ndim == 4 and (attention_mask.size(1) != 1
                                                      or attention_mask.size(0) not in (1, batch)))):
                raise ValueError("expected a global mask shared across heads, e.g. [S,S] or [B,1,1,S]")

        if kv_heads % peers:
            key = key.repeat_interleave(heads // kv_heads, dim=1)
            value = value.repeat_interleave(heads // kv_heads, dim=1)
        query = exchange_layout(query, group, workspace, 1, 2)
        key = exchange_layout(key, group, workspace, 1, 2)
        value = exchange_layout(value, group, workspace, 1, 2)

        repeats = query.size(1) // key.size(1)
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        output = self.attention_fn(query, key, value, attn_mask=attention_mask, is_causal=is_causal,
                                   dropout_p=dropout_p, scale=scale)
        expected = (*query.shape[:3], value.size(-1))
        if not isinstance(output, torch.Tensor) or output.shape != expected:
            raise ValueError(f"attention_fn must return a BHSD tensor with shape {expected}")
        # FSDPTurbo's Transformers-facing full_attention returns BSHD.
        return exchange_layout(output.transpose(1, 2), group, workspace, 1, 2).contiguous()
