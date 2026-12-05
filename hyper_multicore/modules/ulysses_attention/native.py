# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Two-rank BF16 causal MHA with one device launch per direction on Ascend 950."""

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from hyper_multicore import shmem
from hyper_multicore.shmem._runtime import _load_native


def _planes(workspace, shape):
    if workspace.slots is None:
        raise RuntimeError("Ulysses SHMEM workspace closed before the last megakernel call")
    return workspace.slots.view(-1)[:4 * shape.numel()].view(4, *shape)


def fused_attention(q, k, v, workspace, scale):
    if workspace is None or dist.get_world_size(workspace.group) != 2:
        raise ValueError("megakernel requires a two-rank Ulysses SHMEM context")
    if q.device.type != "npu" or q.dtype != torch.bfloat16 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("megakernel requires equal-shaped BF16 Q/K/V on Ascend 950")
    if q.size(-1) not in (16, 32, 64, 128):
        raise ValueError("megakernel supports head dimensions 16, 32, 64 and 128")
    if (q.numel() > workspace.slots.size(1) or workspace.slots.dtype != q.dtype
            or workspace.slots.device != q.device):
        raise ValueError("megakernel input exceeds the bound SHMEM capacity or has a different dtype/device")
    native = _load_native()
    if not hasattr(native, "_ulysses_attention"):
        raise RuntimeError("Ascend 950 Ulysses kernel missing: rebuild this checkout's native payload "
                           "with --soc-list ascend950")
    return _FusedAttention.apply(q, k, v, workspace, native._ulysses_attention,
                                 q.size(-1) ** -0.5 if scale is None else scale)


class _FusedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, workspace, launch, scale):
        slots = _planes(workspace, q.shape)
        b, h, local, d = q.shape
        owner = (b, h // 2, 2 * local, d)
        gathered = q.new_empty((3, *owner))
        temporary = q.new_empty((1, *owner))
        # FP32 normalized output and row log-sum-exp belong to this forward.
        aux = q.new_empty((*owner[:-1], d + 1), dtype=torch.float32)
        for slot, tensor in zip(slots, (q, k, v)):
            slot.copy_(tensor)
        shmem.host_barrier()
        launch(slots, gathered, temporary, aux, None, scale)
        shmem.host_barrier()
        ctx.save_for_backward(gathered, aux)
        ctx.workspace, ctx.launch, ctx.scale = workspace, launch, scale
        return slots[3].transpose(1, 2).clone(memory_format=torch.contiguous_format)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        gathered, aux = ctx.saved_tensors
        grad = grad_output.transpose(1, 2)
        slots = _planes(ctx.workspace, grad.shape)
        temporary = grad.new_empty((4, *gathered.shape[1:]))
        row_dot = aux.new_empty(aux.shape[:-1])
        slots[0].copy_(grad)
        shmem.host_barrier()
        ctx.launch(slots, gathered, temporary, aux, row_dot, ctx.scale)
        shmem.host_barrier()
        dq, dk, dv = slots[1:].clone().unbind()
        return dq, dk, dv, None, None, None
