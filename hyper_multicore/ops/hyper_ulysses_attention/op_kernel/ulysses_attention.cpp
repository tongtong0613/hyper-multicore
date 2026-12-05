// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"
#include "data_plane/mte_rma.h"
#include "attention_vf.h"
#include "ops/include/shmem_kernel.h"
#include "layout_exchange.h"

inline __gm__ struct OpSystemRunCfg g_opSystemRunCfg {0};

namespace UlyssesKernel {
namespace device = hyper_multicore::shmem::cann::device;
namespace mte = hyper_multicore::shmem::data_plane::mte_rma;

// Use caller-owned UB so MTE staging cannot overlap the SIMT cache or stack.
class HeadTransfer {
 public:
  __aicore__ inline void Init() { pipe_.InitBuffer(staging_, kBurst); }

  __aicore__ inline void Copy(GM_ADDR dest, GM_ADDR src, int64_t bytes, int peer, int rank, bool push) {
    auto buffer = staging_.Get<uint8_t>();
    if (rank != peer) {
      uint64_t address, size;
      if (!device::query_mte_resources(peer, address, size)) AscendC::Trap();
      if (push) {
        auto *ub = reinterpret_cast<__ubuf__ uint8_t *>(buffer.GetPhyAddr());
        for (int64_t offset = 0; offset < bytes; offset += kBurst) {
          uint32_t count = bytes - offset < kBurst ? bytes - offset : kBurst;
          mte::put_nbi(dest + offset, src + offset, ub, kBurst, count, peer, EVENT_ID0);
          mte::quiet();
        }
        return;
      }
      src = reinterpret_cast<GM_ADDR>(device::remote_ptr(src, peer));
      if (src == nullptr) AscendC::Trap();
    }
    AscendC::GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(src, bytes);
    output.SetGlobalBuffer(dest, bytes);
    for (int64_t offset = 0; offset < bytes; offset += kBurst) {
      uint32_t count = bytes - offset < kBurst ? bytes - offset : kBurst;
      AscendC::DataCopy(buffer, input[offset], count);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
      AscendC::DataCopy(output[offset], buffer, count);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
  }

 private:
  static constexpr uint32_t kBurst = 4096;
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECOUT> staging_;
};

// Each (batch, owned head) has one writer on one PE. The block pulls both
// sequence shards, computes on the full sequence, then writes each shard back.
// Independent heads need no cross-block signal or grid-wide spin barrier.
__global__ __vector__ void ulysses_attention_kernel(
    GM_ADDR slots, GM_ADDR gathered, GM_ADDR work, GM_ADDR row_aux, GM_ADDR row_dot,
    int heads_per_rank, int owned_heads, int length, int width, int rank, float scale, bool backward) {
  const int64_t head_elements = static_cast<int64_t>(length) * width;
  const int64_t shard = head_elements / 2;
  const int64_t plane = head_elements * owned_heads;
  auto *published = reinterpret_cast<__gm__ bfloat16_t *>(slots);
  HeadTransfer transfer;
  transfer.Init();
  for (int h = AscendC::GetBlockIdx(); h < owned_heads; h += AscendC::GetBlockNum()) {
    const int batch = h / heads_per_rank;
    const int64_t dest_head = (static_cast<int64_t>(2) * batch + rank) * heads_per_rank + h % heads_per_rank;
    auto *q = reinterpret_cast<__gm__ bfloat16_t *>(gathered) + h * head_elements;
    auto *k = q + plane;
    auto *v = k + plane;
    auto *temp = reinterpret_cast<__gm__ bfloat16_t *>(work) + h * head_elements;
    auto *aux = reinterpret_cast<__gm__ float *>(row_aux) + static_cast<int64_t>(h) * length * (width + 1);
    for (int port = 0; port < (backward ? 1 : 3); ++port) {
      auto *dest = backward ? temp : q + port * plane;
      for (int pe = 0; pe < 2; ++pe) {
        transfer.Copy(reinterpret_cast<GM_ADDR>(dest + pe * shard),
                      reinterpret_cast<GM_ADDR>(published + port * plane + dest_head * shard),
                      shard * sizeof(bfloat16_t), pe, rank, false);
      }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if (backward) {
      auto *delta = reinterpret_cast<__gm__ float *>(row_dot) + static_cast<int64_t>(h) * length;
      auto *dq = temp + plane;
      auto *dk = dq + plane;
      auto *dv = dk + plane;
      asc_vf_call<RowDot>(dim3(kThreads), temp, aux, delta, length, width);
      AscendC::PipeBarrier<PIPE_ALL>();
      asc_vf_call<BackwardRows<true>>(dim3(kThreads), q, k, v, temp, dq, dk, dv, aux, delta, length, width, scale);
      asc_vf_call<BackwardRows<false>>(dim3(kThreads), q, k, v, temp, dq, dk, dv, aux, delta, length, width, scale);
    } else {
      asc_vf_call<ForwardRows>(dim3(kThreads), q, k, v, temp, aux, length, width, scale);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int port = 0; port < (backward ? 3 : 1); ++port) {
      auto *source = temp + (backward ? port + 1 : 0) * plane;
      auto *dest = published + (backward ? port + 1 : 3) * plane + dest_head * shard;
      for (int pe = 0; pe < 2; ++pe) {
        transfer.Copy(reinterpret_cast<GM_ADDR>(dest), reinterpret_cast<GM_ADDR>(source + pe * shard),
                      shard * sizeof(bfloat16_t), pe, rank, true);
      }
    }
  }
}
}  // namespace UlyssesKernel

namespace ShmemKernel {
aclError launch_ulysses_exchange(aclrtStream stream, void *bank, UlyssesExchangeArgs args, bool pingpong) {
  static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
  const int layouts = args.input_sequence_major[0] | (args.input_sequence_major[1] << 1) |
                      (args.input_sequence_major[2] << 2) | (args.output_sequence_major << 3);
  UlyssesExchange::exchange_kernel<<<kExchangeWorkers, 0, stream>>>(
      static_cast<uint8_t *>(bank), reinterpret_cast<uint8_t *>(args.input[0]),
      reinterpret_cast<uint8_t *>(args.input[1]), reinterpret_cast<uint8_t *>(args.input[2]),
      reinterpret_cast<uint8_t *>(args.output[0]), reinterpret_cast<uint8_t *>(args.output[1]),
      reinterpret_cast<uint8_t *>(args.output[2]), layouts, args.ports, args.batch, args.half_heads,
      args.local_length, args.width, args.rank, args.epoch, args.gather_sequence, pingpong);
  return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError launch_ulysses(aclrtStream stream, void *slots, void *qkv, void *work, void *aux, void *delta,
                        int heads_per_rank, int owned, int length, int width, int rank, float scale, bool backward) {
  static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
  const uint32_t blocks = owned < 32 ? owned : 32;
  UlyssesKernel::ulysses_attention_kernel<<<blocks, 0, stream>>>(
      static_cast<uint8_t *>(slots), static_cast<uint8_t *>(qkv), static_cast<uint8_t *>(work),
      static_cast<uint8_t *>(aux), static_cast<uint8_t *>(delta), heads_per_rank, owned, length, width, rank, scale, backward);
  return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
}  // namespace ShmemKernel
