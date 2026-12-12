#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_DECODE_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_DECODE_HIP_HPP_

// The routed expert weight blocks that kernels_gemm.hip.cpp's routed F16
// GEMMs read: block sizes, row bytes and the decoders of one K16 half of a
// block. Private to that unit, like kernels_common.hip.hpp.

#include "src/families/qwen/qwen4exp_engine/rocm/iq_tables.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// block_iq3_s: d, 64 grid-index low bytes, 8 high-bit bytes, 32 sign bytes,
/// then 4 bytes of 4-bit sub-block scales. block_iq4_xs: d, the high scale
/// bits, 4 bytes of low scale nibbles, 128 nibble bytes. block_iq4_nl: d and
/// 16 nibble bytes.
constexpr std::size_t kIQ3SBlockBytes = 110;
constexpr std::size_t kIQ4XSBlockBytes = 136;
constexpr std::size_t kIQ4NLBlockBytes = 18;
/// block_iq2_s: d, 32 grid-index low bytes, 32 sign bytes, 8 high-bit bytes
/// (two bits per index), then 8 bytes of two 4-bit K16 scales.
/// block_iq3_xxs: d, 64 grid-index bytes, then one word per K32 block of
/// four 7-bit sign indices and a 4-bit scale. block_q2_0: d and 16 bytes of
/// 2-bit codes for 64 elements.
/// block_q5_0: d, 32 high bits (bit j of element j), 16 nibble bytes
/// (elements 0-15 low nibbles, 16-31 high), value (q - 16) * d.
constexpr std::size_t kQ5_0BlockBytes = 22;
constexpr std::size_t kIQ2SBlockBytes = 82;
constexpr std::size_t kIQ3XXSBlockBytes = 98;
constexpr std::size_t kQ2_0BlockBytes = 18;

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kQ4_K      ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K    ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ5_1    ? (k / 32) * sizeof(Q5_1Block)
         : kType == WeightType::kIQ3_S   ? (k / 256) * kIQ3SBlockBytes
         : kType == WeightType::kIQ4_XS  ? (k / 256) * kIQ4XSBlockBytes
         : kType == WeightType::kIQ4_NL  ? (k / 32) * kIQ4NLBlockBytes
         : kType == WeightType::kIQ2_S   ? (k / 256) * kIQ2SBlockBytes
         : kType == WeightType::kIQ3_XXS ? (k / 256) * kIQ3XXSBlockBytes
         : kType == WeightType::kQ2_0    ? (k / 64) * kQ2_0BlockBytes
         : kType == WeightType::kQ5_0    ? (k / 32) * kQ5_0BlockBytes
                                         : (k / 32) * sizeof(Q8_0Block);
}

/// Four IQ4_NL/IQ4_XS codes, one per byte, to their signed table values.
__device__ __forceinline__ std::uint32_t Iq4Values(std::uint32_t codes) {
  const std::uint32_t index = codes & 0x07070707U;
  const std::uint32_t low =
      __builtin_amdgcn_perm(kIq4nlValues[1], kIq4nlValues[0], index);
  const std::uint32_t high =
      __builtin_amdgcn_perm(kIq4nlValues[3], kIq4nlValues[2], index);
  const std::uint32_t upper = ((codes >> 3U) & 0x01010101U) * 0xFFU;
  return (low & ~upper) | (high & upper);
}

/// The signed values of K16 half `half` of an IQ4 K32 block from its 16 code
/// bytes: elements 0-15 are the low nibbles, 16-31 the high ones.
__device__ __forceinline__ uint4 Iq4Half(uint4 q, int half) {
  const unsigned shift = 4U * static_cast<unsigned>(half);
  return make_uint4(Iq4Values(q.x >> shift), Iq4Values(q.y >> shift),
                    Iq4Values(q.z >> shift), Iq4Values(q.w >> shift));
}

/// Four IQ3_S grid magnitudes with the signs in bits 0-3 of `signs` applied,
/// as signed bytes. Negation is per byte: m ^ 0xFF plus one cannot carry,
/// since every magnitude is at least one.
__device__ __forceinline__ std::uint32_t Iq3Signed(std::uint32_t magnitudes,
                                                   std::uint32_t signs) {
  const std::uint32_t ones = (signs * 0x00204081U) & 0x01010101U;
  return (magnitudes ^ (ones * 0xFFU)) + ones;
}

/// The signed values of K16 half `half` of an IQ3_S K32 block: `index` holds
/// the half's four grid-index low bytes, `signs` its two sign bytes and `qh`
/// the block's high-bit byte (bit j is the ninth bit of index byte j).
__device__ __forceinline__ uint4 Iq3Half(const std::uint32_t* grid,
                                         std::uint32_t index,
                                         std::uint32_t signs, std::uint32_t qh,
                                         int half) {
  std::uint32_t words[4];
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    // Index bytes 2j and 2j + 1 of the block cover its elements 8j..8j + 7.
    const int j = (2 * half) + l;
    const std::uint32_t pair = index >> (16 * l);
    const std::uint32_t i0 = (pair & 0xFFU) | ((qh << (8 - 2 * j)) & 256U);
    const std::uint32_t i1 =
        ((pair >> 8U) & 0xFFU) | ((qh << (7 - 2 * j)) & 256U);
    const std::uint32_t sign = (signs >> (8 * l)) & 0xFFU;
    words[2 * l] = Iq3Signed(grid[i0], sign & 0xFU);
    words[(2 * l) + 1] = Iq3Signed(grid[i1], sign >> 4U);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

/// The signed values of K16 half `half` of an IQ2_S K32 block: `index` and
/// `signs` hold the half's two grid-index low bytes and two sign bytes, `qh`
/// the block's high-bit byte (bits 2j and 2j + 1 extend index byte j).
__device__ __forceinline__ uint4 Iq2sHalf(const std::uint32_t* grid,
                                          std::uint32_t index,
                                          std::uint32_t signs, std::uint32_t qh,
                                          int half) {
  std::uint32_t words[4];
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    const int j = (2 * half) + l;
    const std::uint32_t i =
        ((index >> (8 * l)) & 0xFFU) | ((qh << (8 - 2 * j)) & 0x300U);
    const std::uint32_t sign = (signs >> (8 * l)) & 0xFFU;
    words[2 * l] = Iq3Signed(grid[2 * i], sign & 0xFU);
    words[(2 * l) + 1] = Iq3Signed(grid[(2 * i) + 1], sign >> 4U);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

/// ksigns_iq2xs: a 7-bit sign index with its even-parity eighth bit.
__device__ __forceinline__ std::uint32_t Iq2xsSigns(std::uint32_t v) {
  v &= 0x7FU;
  return v | ((static_cast<std::uint32_t>(__builtin_popcount(v)) & 1U) << 7U);
}

/// The signed values of K16 half `half` of an IQ3_XXS K32 block: `index`
/// holds the half's four grid-index bytes and `aux` the block's word (7-bit
/// sign index j at bit 7j, for elements 8j..8j + 7).
__device__ __forceinline__ uint4 Iq3xxsHalf(const std::uint32_t* grid,
                                            std::uint32_t index,
                                            std::uint32_t aux, int half) {
  std::uint32_t words[4];
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    const int j = (2 * half) + l;
    const std::uint32_t sign = Iq2xsSigns(aux >> (7 * j));
    words[2 * l] = Iq3Signed(grid[(index >> (16 * l)) & 0xFFU], sign & 0xFU);
    words[(2 * l) + 1] =
        Iq3Signed(grid[(index >> ((16 * l) + 8)) & 0xFFU], sign >> 4U);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

/// The sixteen values of a Q2_0 K16 fragment from its four code bytes (four
/// 2-bit codes per byte, low bits first), as q + 127 = (q - 1) + 128: the
/// signed value with its sign bit flipped, ready for the 1152 magic.
__device__ __forceinline__ uint4 Q2HalfFlipped(std::uint32_t codes) {
  std::uint32_t words[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t b = (codes >> (8 * i)) & 0xFFU;
    words[i] = ((b & 0x03U) | ((b & 0x0CU) << 6U) | ((b & 0x30U) << 12U) |
                ((b & 0xC0U) << 18U)) +
               0x7F7F7F7FU;
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

/// The F16 scale of an IQ2_S (kShift 3) or IQ3_XXS (kShift 2) sub-block:
/// d * (0.5 + ls) / 2^(kShift - 1), exact in F32 and rounded once to F16.
template<int kShift>
__device__ __forceinline__ __half IqOddScale(float d, std::uint32_t ls) {
  return __float2half_rn(d * static_cast<float>(2U * ls + 1U) *
                         (1.0F / static_cast<float>(1 << kShift)));
}

/// Copies a grid of `kWords` words to shared memory, where the block's
/// lookups read it.
template<int kWords>
__device__ __forceinline__ void StageGrid(std::uint32_t* grid,
                                          const std::uint32_t* src) {
  for (int i = static_cast<int>(threadIdx.x); i < kWords;
       i += static_cast<int>(blockDim.x))
    grid[i] = src[i];
  __syncthreads();
}

/// Copies the IQ3_S grid to shared memory, where the block's lookups read it.
__device__ __forceinline__ void StageIq3Grid(std::uint32_t* grid) {
  StageGrid<512>(grid, kIq3sGrid);
}

/// The grid an IQ gate/up format reads from LDS, and its size in words.
template<WeightType kType>
constexpr int kIqGridWords = kType == WeightType::kIQ3_S     ? 512
                             : kType == WeightType::kIQ2_S   ? 2048
                             : kType == WeightType::kIQ3_XXS ? 256
                                                             : 1;
template<WeightType kType>
__device__ __forceinline__ void StageIqGrid(std::uint32_t* grid) {
  if constexpr (kType == WeightType::kIQ3_S)
    StageGrid<512>(grid, kIq3sGrid);
  else if constexpr (kType == WeightType::kIQ2_S)
    StageGrid<2048>(grid, kIq2sGrid);
  else if constexpr (kType == WeightType::kIQ3_XXS)
    StageGrid<256>(grid, kIq3xxsGrid);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

/// The sixteen values of K16 half `half` of a Q5_0 block from its 16 nibble
/// bytes and high-bit word, as q + 112 = (q - 16) + 128: the signed value
/// with its sign bit flipped, ready for the 1152 magic.
__device__ __forceinline__ uint4 Q5_0HalfFlipped(uint4 qs, std::uint32_t qh,
                                                 int half) {
  const std::uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
  std::uint32_t out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = (((words[i] >> (4 * half)) & 0x0F0F0F0FU) |
              SpreadHighBits((qh >> (16 * half + 4 * i)) & 0xFU)) +
             0x70707070U;
  return make_uint4(out[0], out[1], out[2], out[3]);
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_DECODE_HIP_HPP_
