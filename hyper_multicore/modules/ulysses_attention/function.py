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
"""Invertible head/sequence redistribution for ordinary Ulysses."""

from __future__ import annotations

import torch
import torch.distributed as dist


class _AllToAll(torch.autograd.Function):
    """Exchange equal blocks. The adjoint of the rank permutation is its inverse."""

    @staticmethod
    def forward(ctx, tensor, group, workspace, scatter_dim, gather_dim):
        ctx.group, ctx.workspace = group, workspace
        ctx.scatter_dim, ctx.gather_dim = scatter_dim, gather_dim
        peers = dist.get_world_size(group)
        # The first axis indexes destination on send and source on receive.
        send = torch.stack(tensor.chunk(peers, dim=scatter_dim))
        receive = torch.empty_like(send)
        if workspace is None:
            dist.all_to_all_single(receive, send, group=group)
        else:
            workspace.exchange(receive, send)
        return torch.cat(receive.unbind(), dim=gather_dim)

    @staticmethod
    def backward(ctx, grad_output):
        grad = _AllToAll.apply(grad_output, ctx.group, ctx.workspace, ctx.gather_dim, ctx.scatter_dim)
        return grad, None, None, None, None


def exchange_layout(tensor, group, workspace, scatter_dim, gather_dim):
    """Return the identity for a single rank, otherwise redistribute the tensor."""
    if group is None or dist.get_world_size(group) == 1:
        return tensor
    return _AllToAll.apply(tensor, group, workspace, scatter_dim, gather_dim)
