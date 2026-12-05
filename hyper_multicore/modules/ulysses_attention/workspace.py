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
"""Root-scoped symmetric send slots for equal-sized Ulysses exchanges."""

from contextlib import contextmanager, nullcontext
from threading import Lock

import torch
import torch.distributed as dist

from hyper_multicore import shmem
from hyper_multicore._collective import exchange
from hyper_multicore.shmem._runtime import _load_native


class _SymmetricSlots:
    def __init__(self, group, slots):
        self.group = group
        self.rank = dist.get_rank(group)
        self.slots = slots

    def exchange(self, receive, send):
        """Publish one block per destination, then pull one block from each source."""
        if self.slots is None:
            raise RuntimeError("Ulysses SHMEM workspace closed before the last forward/backward exchange")
        blocks = send.flatten(1)
        if (blocks.device != self.slots.device or blocks.dtype != self.slots.dtype
                or blocks.size(1) > self.slots.size(1)):
            raise ValueError("Ulysses exchange exceeds the configured SHMEM workspace or has a different dtype/device")
        self.slots[:, :blocks.size(1)].copy_(blocks)
        # All source slots must be visible before GET. The second rendezvous
        # prevents the next Q/K/V/gradient exchange from overwriting a live slot.
        shmem.host_barrier()
        local_address = self.slots[self.rank, :blocks.size(1)]
        for source, output_block in enumerate(receive.flatten(1).unbind()):
            if source == self.rank:
                output_block.copy_(local_address)
            else:
                shmem.get(output_block, local_address, source)
        shmem.host_barrier()


class _ExchangeMailbox:
    def __init__(self, group, slots, capacity, native):
        self.group, self.slots, self.capacity = group, slots, capacity
        self.launch = native._ulysses_exchange
        self.stream = torch.npu.current_stream(slots.device)
        self.epoch = 0
        self.lock = Lock()

    def redistribute(self, tensors, gather_sequence):
        if self.slots is None:
            raise RuntimeError("Ulysses mailbox closed before the last exchange")
        if torch.npu.current_stream(self.slots.device) != self.stream:
            raise RuntimeError("Ulysses mailbox exchanges must run on the stream that opened the context")
        with self.lock:
            self.epoch += 1
            if self.epoch >= 2**31:
                raise RuntimeError("Ulysses epoch exhausted, reopen the SHMEM context")
            return self.launch(self.slots, tensors, gather_sequence, self.epoch)


@contextmanager
def symmetric_slots(group, max_local_elements, dtype, *, schedule="serial", waves=2):
    """Allocate once across the Ulysses group, including backward and recomputation."""
    if group is None or not dist.is_initialized() or dist.get_rank(group) < 0:
        raise ValueError("Ulysses SHMEM needs an initialized group containing this process")
    specs = exchange((max_local_elements, dtype, schedule, waves), group=group,
                     failure_prefix="Ulysses workspace agreement")
    if max_local_elements <= 0 or any(spec != specs[0] for spec in specs):
        raise ValueError("all Ulysses ranks must request the same positive workspace capacity and dtype")
    peers = dist.get_world_size(group)
    use_mailbox = schedule in ("megakernel", "megakernel_pingpong")
    if use_mailbox and (peers != 2 or dtype != torch.bfloat16):
        raise ValueError("megakernel requires a two-rank BF16 SHMEM group")
    per_peer = (max_local_elements + peers - 1) // peers
    alignment_elements = 64 // torch.empty((), dtype=dtype).element_size()
    stride = ((per_peer + alignment_elements - 1) // alignment_elements) * alignment_elements
    shmem.acquire(group)
    try:
        if use_mailbox:
            native = _load_native()
            if not hasattr(native, "_ulysses_exchange"):
                raise RuntimeError("rebuild this checkout's native payload with --soc-list ascend950")
            header = native._ulysses_exchange_header_bytes
            # Three BF16 ports, with half of each local tensor destined for the peer.
            bank_bytes = header + 3 * max_local_elements
            shape = (2, ((bank_bytes + 127) // 128) * 128) if schedule == "megakernel_pingpong" else (bank_bytes,)
            slots = shmem.empty(shape, dtype=torch.uint8, alignment=128)
        else:
            shape = (4, max_local_elements) if schedule == "aiv_reference" else (peers, stride)
            slots = shmem.empty(shape, dtype=dtype, alignment=64)
        workspace = None
        try:
            if use_mailbox:
                workspace = _ExchangeMailbox(group, slots, max_local_elements, native)
                slots[..., :header].zero_()
                shmem.host_barrier()
            else:
                workspace = _SymmetricSlots(group, slots)
            yield workspace
        finally:
            cleanup = torch.npu.stream(workspace.stream) if isinstance(workspace, _ExchangeMailbox) else nullcontext()
            if workspace is not None:
                workspace.slots = None
            with cleanup:
                shmem.host_barrier()
            shmem.free(slots)
    finally:
        shmem.release()
