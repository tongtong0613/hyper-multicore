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
"""Compare Ulysses outputs and all three input gradients to full-sequence attention."""

import argparse
from contextlib import nullcontext
import os

import torch
import torch.distributed as dist
from torch.nn import functional

from hyper_multicore import UlyssesAttention


def check_attention(transport, device, *, kv_heads=4, schedule="serial", waves=2, width=16, local_length=5):
    """Compare each local shard, using the loss over every query row as the gradient oracle."""
    peers, rank = dist.get_world_size(), dist.get_rank()
    batch, heads = 2, 4
    length = peers * local_length
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    rng = torch.Generator().manual_seed(1234)
    query, key, value = [
        torch.randn(batch, count, length, width, generator=rng).to(dtype).float().requires_grad_()
        for count in (heads, kv_heads, kv_heads)
    ]
    weights = torch.randn(batch, length, heads, width, generator=rng).to(dtype).float()
    tokens = slice(rank * local_length, (rank + 1) * local_length)
    inputs = [x.detach()[:, :, tokens].to(device=device, dtype=dtype).requires_grad_()
              for x in (query, key, value)]

    options = {"schedule": schedule, "waves": waves}
    context = (UlyssesAttention.with_shmem(dist.group.WORLD, max_local_elements=inputs[0].numel(), dtype=dtype, **options)
               if transport == "shmem" else nullcontext(UlyssesAttention(**options)))
    with context as attention:
        out = attention(*inputs, group=dist.group.WORLD)
        out.backward(weights[:, tokens].to(device=device, dtype=dtype))

    reference = functional.scaled_dot_product_attention(
        query, key.repeat_interleave(heads // kv_heads, dim=1),
        value.repeat_interleave(heads // kv_heads, dim=1), is_causal=True,
    ).transpose(1, 2)
    reference.backward(weights)
    atol, rtol = (1e-5, 1e-5) if device.type == "cpu" else (0.03, 0.03)
    torch.testing.assert_close(out.detach().float().cpu(), reference.detach()[:, tokens], atol=atol, rtol=rtol)
    for local, full in zip(inputs, (query, key, value)):
        torch.testing.assert_close(local.grad.float().cpu(), full.grad[:, :, tokens], atol=atol, rtol=rtol)


def main():
    """Run on two CPU or Ascend workers launched by torchrun."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("gloo", "hccl", "shmem"), default="gloo")
    parser.add_argument("--schedule", choices=("serial", "split", "overlap", "megakernel", "megakernel_pingpong",
                                               "aiv_reference"), default="serial")
    parser.add_argument("--waves", type=int, default=2, help="equal head waves for split and overlap")
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--local-sequence-length", type=int, default=5)
    args = parser.parse_args()
    device = torch.device("cpu")
    if args.transport != "gloo":
        import torch_npu  # pylint: disable=import-outside-toplevel,unused-import
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
    dist.init_process_group("gloo" if args.transport == "gloo" else "hccl")
    try:
        check_attention(args.transport, device, schedule=args.schedule, waves=args.waves, width=args.head_dim,
                        local_length=args.local_sequence_length)
        dist.barrier()
        if dist.get_rank() == 0:
            print(f"Ulysses output and dQ/dK/dV matched on {dist.get_world_size()} ranks "
                  f"({args.transport}, {args.schedule}).")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
