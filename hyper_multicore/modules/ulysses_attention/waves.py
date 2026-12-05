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
"""Schedule equal head waves on the caller stream and an optional exchange stream."""

from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from .function import exchange_layout


def _run_waves(inputs, group, workspace, count, comm, compute_wave):
    # Inputs/outputs are BHSD. Each wave contains the same head range from
    # EVERY destination block so each rank computes its own heads for all tokens.
    peers = dist.get_world_size(group)
    width = inputs[0].size(1) // (peers * count)
    compute = torch.npu.current_stream(inputs[0].device) if comm is not None else None
    def comm_context():
        return nullcontext() if comm is None else torch.npu.stream(comm)

    if comm is not None:
        comm.wait_stream(compute)
        for tensor in inputs:
            tensor.record_stream(comm)

    pending = []
    for wave in range(count):
        with comm_context():
            gathered = []
            for tensor in inputs:
                block = tensor.unflatten(1, (peers, -1)).narrow(2, wave * width, width).flatten(1, 2)
                gathered.append(exchange_layout(block, group, workspace, 1, 2))
        if compute is not None:
            compute.wait_stream(comm)
            for tensor in gathered:
                tensor.record_stream(compute)
        # Submit this attention before the host starts the next SHMEM exchange.
        values = compute_wave(wave, *gathered)
        done = compute.record_event() if compute is not None else None
        pending.append((values, done))

    returned = []
    with comm_context():
        for values, done in pending:
            if comm is not None:
                comm.wait_event(done)
                for value in values:
                    value.record_stream(comm)
            returned.append([exchange_layout(value, group, workspace, 2, 1).unflatten(1, (peers, width))
                             for value in values])
        results = [torch.cat(parts, dim=2).flatten(1, 2) for parts in zip(*returned)]
    if compute is not None:
        compute.wait_stream(comm)
        for tensor in results:
            tensor.record_stream(compute)
    return results


class HeadWaves(torch.autograd.Function):
    """Explicit collective order on all ranks, including in the reverse pass."""

    @staticmethod
    def forward(ctx, q, k, v, group, workspace, count, comm, attention_fn, scale):
        ctx.schedule = (group, workspace, count, comm)
        saved = []
        training = any(ctx.needs_input_grad[:3])

        def attention(_wave, *inputs):
            with torch.set_grad_enabled(training):
                local = [tensor.detach().requires_grad_(training) for tensor in inputs]
                output = attention_fn(*local, attn_mask=None, is_causal=True, dropout_p=0.0, scale=scale)
                if training:
                    saved.extend((*local, output))
            return (output.detach(),)

        (output,) = _run_waves((q, k, v), *ctx.schedule, attention)
        ctx.save_for_backward(*saved)
        return output.transpose(1, 2).contiguous()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors

        def gradients(wave, grad):
            q, k, v, output = saved[4 * wave:4 * wave + 4]
            return torch.autograd.grad(output, (q, k, v), grad, retain_graph=True)

        grads = _run_waves((grad_output.transpose(1, 2),), *ctx.schedule, gradients)
        return (*grads, None, None, None, None, None, None)
