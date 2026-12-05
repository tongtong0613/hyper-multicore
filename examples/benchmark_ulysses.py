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
"""Time complete forward/backward calls to ordinary multi-head Ulysses attention."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from statistics import median
import time

import torch
import torch.distributed as dist

from hyper_multicore import UlyssesAttention


def make_workload(device, sequence_length, heads, head_dim, batch_size):
    peers = dist.get_world_size()
    if sequence_length % peers or heads % peers:
        raise ValueError("global sequence length and head count must be divisible by the process-group size")
    rank = dist.get_rank()
    rng = torch.Generator().manual_seed(1234 + rank)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    local_len = sequence_length // peers
    shape = (batch_size, heads, local_len, head_dim)
    inputs = [torch.randn(shape, generator=rng).to(device, dtype).requires_grad_() for _ in range(3)]
    grad_out = torch.randn(batch_size, local_len, heads, head_dim, generator=rng).to(device, dtype)
    return inputs, grad_out


def measure(attention, inputs, grad_out, warmup, iterations):
    """Measure synchronized wall time and take the slowest rank of each iteration."""
    device = grad_out.device
    samples = []
    for step in range(warmup + iterations):
        for tensor in inputs:
            tensor.grad = None
        dist.barrier()
        if device.type == "npu":
            torch.npu.synchronize()
        start = time.perf_counter()
        output = attention(*inputs, group=dist.group.WORLD)
        output.backward(grad_out)
        if device.type == "npu":
            torch.npu.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        if step >= warmup:
            samples.append(elapsed_ms)
        del output
    times = torch.tensor(samples, device=device, dtype=torch.float32)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    ordered = sorted(times.tolist())
    return median(ordered), ordered[math.ceil(0.9 * len(ordered)) - 1]


def benchmark(args, device):
    inputs, grad_out = make_workload(device, args.sequence_length, args.heads, args.head_dim, args.batch_size)
    options = {"schedule": args.schedule, "waves": args.waves}
    context = (UlyssesAttention.with_shmem(dist.group.WORLD, max_local_elements=inputs[0].numel(),
                                          dtype=grad_out.dtype, **options)
               if args.transport == "shmem" else nullcontext(UlyssesAttention(**options)))
    with context as attention:
        p50, p90 = measure(attention, inputs, grad_out, args.warmup, args.iterations)
    if dist.get_rank() == 0:
        print(json.dumps({
            "transport": args.transport, "ranks": dist.get_world_size(), "dtype": str(grad_out.dtype),
            "schedule": args.schedule, "head_waves": args.waves if args.schedule in ("split", "overlap") else None,
            "local_qkv_bhsd": list(inputs[0].shape), "global_sequence_length": args.sequence_length,
            "warmup": args.warmup, "iterations": args.iterations,
            "rank_max_fwd_bwd_p50_ms": round(p50, 3),
            "rank_max_fwd_bwd_p90_ms": round(p90, 3),
        }), flush=True)


def main():
    """Run identical workloads in separate Gloo, HCCL or SHMEM jobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("gloo", "hccl", "shmem"), required=True)
    parser.add_argument("--schedule", choices=("serial", "split", "overlap", "megakernel", "megakernel_pingpong",
                                               "aiv_reference"), default="serial")
    parser.add_argument("--waves", type=int, default=2, help="equal head waves for split and overlap")
    parser.add_argument("--sequence-length", type=int, default=4096, help="global sequence length")
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if min(args.sequence_length, args.heads, args.head_dim, args.batch_size, args.iterations) <= 0 or args.warmup < 0:
        parser.error("dimensions and iterations must be positive and warmup must be nonnegative")
    device = torch.device("cpu")
    if args.transport != "gloo":
        import torch_npu  # pylint: disable=import-outside-toplevel,unused-import
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
    dist.init_process_group("gloo" if args.transport == "gloo" else "hccl")
    try:
        benchmark(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
