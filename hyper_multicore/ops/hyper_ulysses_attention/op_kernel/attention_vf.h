// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "simt_api/asc_bf16.h"
#include "simt_api/asc_simt.h"
#include "simt_api/common_functions.h"

namespace UlyssesKernel {
// One warp owns one row (or one K/V column in the transposed gradient).
// Each lane keeps up to four channels of a size-128 head in registers.
constexpr int kWarp = 32;
constexpr int kThreads = 256;

__simt_callee__ inline float WarpSum(float value) {
  for (int distance = 16; distance > 0; distance /= 2) {
    value += asc_shfl_xor(value, distance, kWarp);
  }
  return value;
}

__simt_callee__ inline float Load(__gm__ bfloat16_t *address) {
  // SHMEM MTE and the preceding VFs can write GM outside this VF's data cache.
  return __bfloat162float(asc_ldcg(address));
}

__simt_callee__ inline float Dot(__gm__ bfloat16_t *a, __gm__ bfloat16_t *b, int width, int lane) {
  float partial = 0;
  for (int d = lane; d < width; d += kWarp) partial += Load(a + d) * Load(b + d);
  return WarpSum(partial);
}

__simt_vf__ __launch_bounds__(kThreads) inline void ForwardRows(
    __gm__ bfloat16_t *q, __gm__ bfloat16_t *k, __gm__ bfloat16_t *v, __gm__ bfloat16_t *out,
    __gm__ float *aux, int length, int width, float scale) {
  const int lane = threadIdx.x % kWarp;
  for (int i = threadIdx.x / kWarp; i < length; i += kThreads / kWarp) {
    float accum[4] = {};
    float max_score = -3.402823466e38F;
    float denom = 0;
    for (int j = 0; j <= i; ++j) {
      const float score = scale * Dot(q + i * width, k + j * width, width, lane);
      const float next_max = fmaxf(max_score, score);
      const float old_weight = expf(max_score - next_max);
      const float weight = expf(score - next_max);
      denom = denom * old_weight + weight;
      for (int d = lane; d < width; d += kWarp) {
        accum[d / kWarp] = accum[d / kWarp] * old_weight + weight * Load(v + j * width + d);
      }
      max_score = next_max;
    }
    for (int d = lane; d < width; d += kWarp) {
      const float normalized = accum[d / kWarp] / denom;
      aux[i * (width + 1) + d] = normalized;
      out[i * width + d] = __float2bfloat16_rn(normalized);
    }
    if (lane == 0) aux[i * (width + 1) + width] = max_score + logf(denom);
  }
}

__simt_vf__ __launch_bounds__(kThreads) inline void RowDot(
    __gm__ bfloat16_t *grad, __gm__ float *aux, __gm__ float *delta, int length, int width) {
  const int lane = threadIdx.x % kWarp;
  for (int i = threadIdx.x / kWarp; i < length; i += kThreads / kWarp) {
    float dot = 0;
    for (int d = lane; d < width; d += kWarp) {
      dot += Load(grad + i * width + d) * asc_ldcg(aux + i * (width + 1) + d);
    }
    dot = WarpSum(dot);
    if (lane == 0) delta[i] = dot;
  }
}

// Query-owned rows reduce dQ; key-owned columns reduce dK/dV. Recomputing
// probabilities avoids atomics and the global quadratic probability matrix.
template <bool QueryOwned>
__simt_vf__ __launch_bounds__(kThreads) inline void BackwardRows(
    __gm__ bfloat16_t *q, __gm__ bfloat16_t *k, __gm__ bfloat16_t *v, __gm__ bfloat16_t *grad,
    __gm__ bfloat16_t *dq, __gm__ bfloat16_t *dk, __gm__ bfloat16_t *dv,
    __gm__ float *aux, __gm__ float *delta, int length, int width, float scale) {
  const int lane = threadIdx.x % kWarp;
  for (int row = threadIdx.x / kWarp; row < length; row += kThreads / kWarp) {
    float accum[4] = {};
    float value_grad[4] = {};
    for (int other = QueryOwned ? 0 : row; other < (QueryOwned ? row + 1 : length); ++other) {
      const int i = QueryOwned ? row : other;
      const int j = QueryOwned ? other : row;
      const float p = expf(scale * Dot(q + i * width, k + j * width, width, lane)
                           - asc_ldcg(aux + i * (width + 1) + width));
      const float dp = Dot(grad + i * width, v + j * width, width, lane);
      const float ds = scale * p * (dp - asc_ldcg(delta + i));
      for (int d = lane; d < width; d += kWarp) {
        accum[d / kWarp] += ds * Load(QueryOwned ? k + j * width + d : q + i * width + d);
        if (!QueryOwned) value_grad[d / kWarp] += p * Load(grad + i * width + d);
      }
    }
    for (int d = lane; d < width; d += kWarp) {
      (QueryOwned ? dq : dk)[row * width + d] = __float2bfloat16_rn(accum[d / kWarp]);
      if (!QueryOwned) dv[row * width + d] = __float2bfloat16_rn(value_grad[d / kWarp]);
    }
  }
}
}  // namespace UlyssesKernel
