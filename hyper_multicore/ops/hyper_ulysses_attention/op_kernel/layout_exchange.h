// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cann/device.h"
#include "ops/include/shmem_kernel.h"
#include "../../runtime/worker_ready_queue.h"

namespace UlyssesExchange {
using namespace AscendC;
using ShmemKernel::UlyssesExchangeArgs;
namespace link = hyper_multicore::shmem::cann::device;
constexpr uint32_t kTileBytes = 32 * 1024;
enum class Pass { Publish, Local, Pull };

// head_begin is relative to each owner's head block. Tensor strides still
// describe the full caller/owner tensors; only the mailbox payload is compact.
struct HeadStripe {
  int head_begin, head_count;
  uint32_t lane, lanes;
};

struct Rows {
  GM_ADDR first;
  uint32_t stride_bytes;
};

// Ulysses has only two dense physical layouts. One descriptor covers an
// entire tile even when the external output or its adjoint is BSHD.
__aicore__ inline Rows TensorRows(GM_ADDR base, int batch, int head, int token,
                                  int heads, int length, uint32_t row, bool sequence_major) {
  const int64_t index = static_cast<int64_t>(batch) * heads * length +
      (sequence_major ? static_cast<int64_t>(token) * heads + head : static_cast<int64_t>(head) * length + token);
  return {base + index * row, sequence_major ? heads * row : row};
}

class TileQueue {
 public:
  __aicore__ inline void Init(const UlyssesExchangeArgs &args, GM_ADDR local, GM_ADDR remote, HeadStripe stripe) {
    args_ = args;
    stripe_ = stripe;
    local_ = reinterpret_cast<uint64_t>(local);
    remote_ = reinterpret_cast<uint64_t>(remote);
    row_ = args.width * 2;
    rows_per_tile_ = kTileBytes / row_;
    tiles_per_head_ = (args.local_length - 1) / rows_per_tile_ + 1;
    pipe_.InitBuffer(buffer_, 2 * kTileBytes);
  }

  __aicore__ inline void Run(Pass pass) {
    pass_ = pass;
    issued_ = 0;
    const uint32_t count = args_.ports * args_.batch * stripe_.head_count * tiles_per_head_;
    MulticoreRuntime::RunWorkerQueue(*this, stripe_.lane, count, stripe_.lanes, 0);
    for (uint32_t slot = 0; slot < 2 && slot < issued_; ++slot) {
      WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
    }
    // Signal publication runs on the scalar pipe and can otherwise overtake
    // the final DMA write even though the UB buffers are safe to reuse.
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }

  __aicore__ inline uint32_t TaskAt(uint32_t pos) const { return pos; }
  // All tiles in a pass become runnable together after the corresponding
  // peer signal. RunWorkerQueue's FIFO mode does not poll individual tiles.
  __aicore__ inline bool IsReady(uint32_t) const { return true; }
  __aicore__ inline void Wait(uint32_t) const {}

  __aicore__ inline void Execute(uint32_t tile) {
    const int token = (tile % tiles_per_head_) * rows_per_tile_;
    const uint32_t packed_head = tile / tiles_per_head_;
    const int head = stripe_.head_begin + packed_head % stripe_.head_count;
    const int batch = (packed_head / stripe_.head_count) % args_.batch;
    const int port = packed_head / (args_.batch * stripe_.head_count);
    const int owner = pass_ == Pass::Local ? args_.rank : 1 - args_.rank;
    const int half = args_.half_heads, length = args_.local_length;
    const int full_head = owner * half + head, full_token = owner * length + token;
    const int64_t packed = (static_cast<int64_t>(packed_head) * length + token) * row_;
    Rows source, dest;
    if (pass_ == Pass::Pull) {
      source = {reinterpret_cast<GM_ADDR>(remote_ + packed), row_};
    } else {
      auto base = reinterpret_cast<GM_ADDR>(args_.input[port]);
      const bool seq_major = args_.input_sequence_major[port];
      source = args_.gather_sequence
          ? TensorRows(base, batch, full_head, token, 2 * half, length, row_, seq_major)
          : TensorRows(base, batch, head, full_token, half, 2 * length, row_, seq_major);
    }
    if (pass_ == Pass::Publish) {
      dest = {reinterpret_cast<GM_ADDR>(local_ + packed), row_};
    } else {
      auto base = reinterpret_cast<GM_ADDR>(args_.output[port]);
      dest = args_.gather_sequence
          ? TensorRows(base, batch, head, full_token, half, 2 * length, row_, args_.output_sequence_major)
          : TensorRows(base, batch, full_head, token, 2 * half, length, row_, args_.output_sequence_major);
    }
    const uint32_t rows = length - token < rows_per_tile_ ? length - token : rows_per_tile_;
    Copy(source, dest, rows);
  }

 private:
  __aicore__ inline void Copy(Rows src, Rows dst, uint32_t rows) {
    const auto event = static_cast<event_t>(issued_ % 2);
    auto ub = buffer_.Get<uint8_t>()[(issued_ % 2) * kTileBytes];
    if (issued_ >= 2) WaitFlag<HardEvent::MTE3_MTE2>(event);
    ++issued_;
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(src.first);
    output.SetGlobalBuffer(dst.first);
    if (src.stride_bytes == row_) {
      DataCopy(ub, input, rows * row_);
    } else {
      DataCopyExtParams copy{static_cast<uint16_t>(rows), row_, 0, 0, 0};
      copy.srcStride = src.stride_bytes - row_;
      DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
      DataCopyPad(ub, input, copy, pad);
    }
    SetFlag<HardEvent::MTE2_MTE3>(event);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    if (dst.stride_bytes == row_) {
      DataCopy(output, ub, rows * row_);
    } else {
      DataCopyExtParams copy{static_cast<uint16_t>(rows), row_, 0, 0, 0};
      copy.dstStride = dst.stride_bytes - row_;
      DataCopyPad(output, ub, copy);
    }
    SetFlag<HardEvent::MTE3_MTE2>(event);
  }

  HeadStripe stripe_;
  TPipe pipe_;
  TBuf<TPosition::VECCALC> buffer_;
  UlyssesExchangeArgs args_;
  uint64_t local_;
  uint64_t remote_;
  Pass pass_;
  uint32_t row_, issued_;
  int rows_per_tile_, tiles_per_head_;
};

// One task per communication lane, with the same lane-to-tile mapping on both
// PEs. A graph must supply a separate symmetric region for each live exchange.
// Reusing a region across invocations needs the entry handshake.
__aicore__ inline void ExchangeHeadStripe(GM_ADDR mailbox, const UlyssesExchangeArgs &args,
                                         HeadStripe stripe, bool skip_entry_handshake = false) {
  using namespace ShmemKernel;
  const int peer = 1 - args.rank;
  uint64_t addr, size;
  if (!link::query_mte_resources(peer, addr, size)) AscendC::Trap();
  auto local = mailbox + 2 * stripe.lanes * kSignalLineBytes;
  auto remote = reinterpret_cast<GM_ADDR>(link::remote_ptr(local, peer));
  if (!remote) AscendC::Trap();
  auto entered = reinterpret_cast<__gm__ int32_t *>(mailbox + stripe.lane * kSignalLineBytes);
  auto published = entered + stripe.lanes * kSignalLineBytes / sizeof(int32_t);
  constexpr auto ge = hyper_multicore::shmem::cann::CompareOp::GreaterEqual;
  TileQueue queue;
  queue.Init(args, local, remote, stripe);
  if (!skip_entry_handshake) {
    link::signal_set(entered, args.epoch, peer);
    link::signal_wait(entered, ge, args.epoch);
  }
  queue.Run(Pass::Publish);
  link::fence();
  link::signal_set(published, args.epoch, peer);
  queue.Run(Pass::Local);
  link::signal_wait(published, ge, args.epoch);
  queue.Run(Pass::Pull);
}

__global__ __vector__ void exchange_kernel(GM_ADDR mailbox, GM_ADDR in0, GM_ADDR in1, GM_ADDR in2,
                                          GM_ADDR out0, GM_ADDR out1, GM_ADDR out2, int sequence_major_mask,
                                          int ports, int batch, int half_heads, int local_length, int width,
                                          int rank, int epoch, int gather_sequence, bool pingpong) {
  UlyssesExchangeArgs args{
      {reinterpret_cast<uint64_t>(in0), reinterpret_cast<uint64_t>(in1), reinterpret_cast<uint64_t>(in2)},
      {reinterpret_cast<uint64_t>(out0), reinterpret_cast<uint64_t>(out1), reinterpret_cast<uint64_t>(out2)},
      {sequence_major_mask & 1, (sequence_major_mask >> 1) & 1, (sequence_major_mask >> 2) & 1},
      ports, batch, half_heads, local_length, width, rank, epoch, gather_sequence, (sequence_major_mask >> 3) & 1};
  // For the existing whole-grid path, stream order and alternating banks
  // guarantee peer completion before reusing e-2.
  const HeadStripe stripe{0, half_heads, static_cast<uint32_t>(GetBlockIdx()), ShmemKernel::kExchangeWorkers};
  ExchangeHeadStripe(mailbox, args, stripe, pingpong);
}
}  // namespace UlyssesExchange
