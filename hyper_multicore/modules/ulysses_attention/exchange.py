# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Device-scheduled Ulysses exchanges around the ordinary SDPA training kernel."""

import torch


class _LayoutExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, workspace, gather_sequence, *ports):
        ctx.workspace, ctx.gather_sequence = workspace, gather_sequence
        return tuple(workspace.redistribute(ports, gather_sequence))

    @staticmethod
    def backward(ctx, *gradients):
        # The adjoint is the inverse permutation. Bundle all three SDPA
        # gradients into one launch, including materialized zero gradients.
        # Only higher-order differentiation needs an autograd node for the inverse.
        if torch.is_grad_enabled():
            inputs = _LayoutExchange.apply(ctx.workspace, not ctx.gather_sequence, *gradients)
        else:
            inputs = ctx.workspace.redistribute(gradients, not ctx.gather_sequence)
        return None, None, *inputs


def exchange_attention(q, k, v, workspace, attention_fn, scale):
    if workspace is None:
        raise ValueError("megakernel requires a two-rank Ulysses SHMEM context")
    if (q.device != workspace.slots.device or q.dtype != torch.bfloat16 or q.shape != v.shape
            or q.size(-1) not in (16, 32, 64, 128) or q.numel() > workspace.capacity):
        raise ValueError("megakernel needs BF16 MHA within the bound capacity and head width 16/32/64/128")
    q, k, v = _LayoutExchange.apply(workspace, True, q, k, v)
    owner_output = attention_fn(q, k, v, attn_mask=None, is_causal=True, dropout_p=0.0, scale=scale)
    output, = _LayoutExchange.apply(workspace, False, owner_output)
    return output.transpose(1, 2)
