# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Verify two-rank BF16 Ulysses training at S=4096 against the 1.509 ms target."""

import argparse
import os

import torch
import torch.distributed as dist
from torch.nn import functional

from examples.benchmark_ulysses import make_workload, measure
from hyper_multicore import UlyssesAttention
from hyper_multicore.modules.ulysses_attention.function import exchange_layout


def owner_attention(q, k, v, *, group):
    return functional.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)


def verify(reference, candidate, inputs, grad_out, *additional_cases):
    cases = ((inputs, grad_out), *additional_cases)
    def evaluate(layer):
        outputs = [layer(*inputs, group=dist.group.WORLD) for inputs, _ in cases]
        return [(out.detach(), *torch.autograd.grad(out, inputs, grad_out))
                for out, (inputs, grad_out) in zip(reversed(outputs), reversed(cases))]

    expected, actual = evaluate(reference), evaluate(candidate)
    error = ""
    try:
        for actual_case, expected_case in zip(actual, expected):
            for name, got, want in zip(("output", "dQ", "dK", "dV"), actual_case, expected_case):
                torch.testing.assert_close(got, want, atol=0.002, rtol=0.016, msg=lambda msg: f"{name}: {msg}")
    except AssertionError as exc:
        error = str(exc)
    success = torch.tensor([int(not error)], dtype=torch.int32, device=grad_out.device)
    dist.all_reduce(success, op=dist.ReduceOp.MIN)
    if not success.item():
        raise AssertionError(error or "another rank failed the HCCL comparison")


def profile_pair(pair, inputs, grad_out, directory):
    """Collect both warmed training paths after timing has finished."""
    from torch_npu import profiler
    trace_dir = os.path.join(directory, f"rank{dist.get_rank()}")
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
                          on_trace_ready=profiler.tensorboard_trace_handler(trace_dir)):
        for label, layer in pair:
            for tensor in inputs:
                tensor.grad = None
            dist.barrier()
            torch.npu.synchronize()
            with torch.profiler.record_function(f"ulysses/{label}/forward"):
                out = layer(*inputs, group=dist.group.WORLD)
            with torch.profiler.record_function(f"ulysses/{label}/backward"):
                out.backward(grad_out)
            torch.npu.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=("megakernel", "megakernel_pingpong"), default="megakernel")
    parser.add_argument("--profile-dir", help="collect a separate CPU/NPU timeline after all timed samples")
    args = parser.parse_args()
    import torch_npu  # pylint: disable=import-outside-toplevel,unused-import
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 2:
            raise ValueError("acceptance requires exactly two ranks")
        inputs, grad_out = make_workload(device, 4096, 16, 128, 1)
        reference = UlyssesAttention()
        passed = True
        # Construct the exact HCCL owner's Q/K/V and upstream gradient once.
        # The control uses the same SDPA entry, shape, strides, data and seed.
        with torch.no_grad():
            owner_inputs = [exchange_layout(t, dist.group.WORLD, None, 1, 2) for t in inputs]
            owner_grad = exchange_layout(grad_out, dist.group.WORLD, None, 2, 1).transpose(1, 2)
        for tensor in owner_inputs:
            tensor.requires_grad_()
        with UlyssesAttention.with_shmem(dist.group.WORLD, max_local_elements=inputs[0].numel(),
                                         dtype=grad_out.dtype, schedule=args.schedule) as candidate:
            verify(reference, candidate, inputs, grad_out)
            if dist.get_rank() == 0:
                print("Both ranks matched HCCL on output, dQ, dK and dV at S=4096.", flush=True)
                print("round  variant      P50(ms)  P90(ms)", flush=True)
            pair = (("hccl", reference), (args.schedule, candidate))
            for index in range(3):
                results = {}
                for label, layer in (pair if index % 2 == 0 else reversed(pair)):
                    p50, p90 = measure(layer, inputs, grad_out, warmup=5, iterations=20)
                    results[label] = p50, p90
                    if dist.get_rank() == 0:
                        print(f"{index + 1:5}  {label:10}  {p50:7.4f}  {p90:7.4f}", flush=True)
                base, fast = results["hccl"], results[args.schedule]
                passed &= fast[0] < base[0] and fast[1] < base[1] and fast[1] < 1.509
                compute, _ = measure(owner_attention, owner_inputs, owner_grad, warmup=5, iterations=20)
                if dist.get_rank() == 0:
                    print(f"SDPA-only P50 {compute:.4f} ms; excess over SDPA: "
                          f"HCCL {base[0] - compute:+.4f}, MegaKernel {fast[0] - compute:+.4f} ms; "
                          f"end-to-end P50 saved {base[0] - fast[0]:+.4f} ms", flush=True)
            # Reuse the same mailbox with different peer payloads and upstream
            # gradients to expose stale reads that identical timed inputs could hide.
            small_case = make_workload(device, 258, 8, 128, 2)
            verify(reference, candidate, list(reversed(inputs)), grad_out.neg(), small_case)
            if dist.get_rank() == 0:
                print("Mailbox reuse matched HCCL across shapes and reverse-order backward.", flush=True)
            if args.profile_dir:
                profile_pair(pair, inputs, grad_out, args.profile_dir)
        if not passed:
            raise SystemExit("FAIL: three rounds must beat paired HCCL P50/P90 and stay under 1.509 ms at P90")
        if dist.get_rank() == 0:
            print("PASS: all three rounds met the 1.509 ms training target.", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
