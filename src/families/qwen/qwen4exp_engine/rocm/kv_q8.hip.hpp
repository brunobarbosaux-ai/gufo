#pragma once

// The q8_0 K/V cache rule, shared by every writer so that all of them store
// byte-identical blocks from the same inputs. A block is 32 consecutive values
// of one K or V row: int8 codes in [-127, 127] and one f16 scale, computed by
// the family's kv_q8::QuantizeBlock (the qwen engine's 8-bit cache rule: the
// scale is rounded to f16 first and the codes are chosen against it).
//
// The qwen4exp cache keeps codes and scales in separate planes (512- and
// 32-byte rows for two 256-wide KV heads) rather than the qwen engine's
// 272-byte head rows: both row sizes divide a 2 MiB page, which a prompt-cache
// restore needs to map a checkpoint's pages instead of copying them.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/kernels/kv_q8.hpp"

namespace gufo::models::qwen4exp::rocm {

inline constexpr int kKvQ8Block = 32;
static_assert(kKvQ8Block == ::gufo::hip::kv_q8::kBlock);

/// Stores one block from one full wave32: lane i holds the value at
/// `index`, and the 32 lanes hold one aligned block (index % 32 == lane).
/// A null plane is not written.
__device__ inline void KvQ8StoreBlock(float x, std::int8_t* __restrict__ codes,
                                      __half* __restrict__ scales,
                                      std::size_t index) {
  const auto quantized = ::gufo::hip::kv_q8::QuantizeBlock(x);
  if (codes != nullptr)
    codes[index] = quantized.code;
  if (scales != nullptr && index % kKvQ8Block == 0)
    scales[index / kKvQ8Block] = quantized.scale;
}

/// KvQ8StoreBlock into the K (key) or V planes of a q8_0 cache (KvQ8Rows).
template<class Rows>
__device__ inline void KvQ8Store(const Rows& q8, bool key, float x,
                                 std::size_t index) {
  KvQ8StoreBlock(x, key ? q8.k : q8.v, key ? q8.k_scale : q8.v_scale, index);
}

/// A stored value as readers see it.
__device__ inline float KvQ8Value(std::int8_t code, __half scale) {
  return static_cast<float>(code) * __half2float(scale);
}

}  // namespace gufo::models::qwen4exp::rocm
