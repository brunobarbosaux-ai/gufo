// The device q8_0 K/V quantize rule (kv_q8::QuantizeBlock, shared with the
// qwen engine) matches a host reference bit for bit: codes and f16 scale bits.
// The scale is amax / 127 rounded to f16; the codes are round-half-even
// x / scale, clamped to [-127, 127].

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {

constexpr std::size_t kBlock = 32;

// f32 to f16 bits, round to nearest even.
std::uint16_t HalfBits(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
  const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
  if (magnitude >= 0x7F800000U)
    return sign | 0x7C00U | (magnitude > 0x7F800000U ? 0x200U : 0U);
  if (magnitude >= 0x477FF000U)  // 65520 and above round to infinity
    return sign | 0x7C00U;
  if (magnitude >= 0x38800000U) {  // normal in f16
    const std::uint32_t rebased = magnitude - 0x38000000U;
    std::uint32_t half = rebased >> 13;
    const std::uint32_t rest = rebased & 0x1FFFU;
    if (rest > 0x1000U || (rest == 0x1000U && (half & 1U)))
      ++half;
    return sign | static_cast<std::uint16_t>(half);
  }
  // Subnormal in f16: units of 2^-24; the scaling is exact.
  const float units = std::bit_cast<float>(magnitude) * 16777216.0F;
  return sign | static_cast<std::uint16_t>(std::nearbyint(units));
}

float HalfValue(std::uint16_t bits) {
  const std::uint32_t sign = (bits & 0x8000U) << 16;
  const std::uint32_t exponent = (bits >> 10) & 0x1FU;
  const std::uint32_t mantissa = bits & 0x3FFU;
  if (exponent == 0)  // zero or subnormal: mantissa * 2^-24, exact in f32
    return std::bit_cast<float>(sign) +
           (sign ? -1.0F : 1.0F) * static_cast<float>(mantissa) / 16777216.0F;
  if (exponent == 0x1F)
    return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13));
  return std::bit_cast<float>(sign | ((exponent + 112) << 23) |
                              (mantissa << 13));
}

void Reference(const std::vector<float>& values,
               std::vector<std::int8_t>* codes,
               std::vector<std::uint16_t>* scales) {
  const std::size_t blocks = values.size() / kBlock;
  codes->assign(values.size(), 0);
  scales->assign(blocks, 0);
  for (std::size_t b = 0; b < blocks; ++b) {
    float amax = 0.0F;
    for (std::size_t i = 0; i < kBlock; ++i)
      amax = std::fmax(amax, std::fabs(values[b * kBlock + i]));
    const std::uint16_t d = HalfBits(amax / 127.0F);
    const float scale = HalfValue(d);
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (std::size_t i = 0; i < kBlock; ++i) {
      const float q = std::nearbyint(values[b * kBlock + i] * inverse);
      (*codes)[b * kBlock + i] =
          static_cast<std::int8_t>(std::clamp(q, -127.0F, 127.0F));
    }
    (*scales)[b] = d;
  }
}

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    std::vector<float> values;
    const auto block = [&](auto&& value) {
      for (std::size_t i = 0; i < kBlock; ++i)
        values.push_back(value(i));
    };
    // All zero: scale 0, codes 0.
    block([](std::size_t) { return 0.0F; });
    // Tiny and large magnitudes (the f16 scale underflows and nears its top).
    block([](std::size_t i) { return (i % 3 == 0 ? -1e-30F : 7e-31F) * i; });
    block([](std::size_t i) { return (i % 2 ? 6.0e4F : -5.5e4F) / (i + 1); });
    // The block maximum on either side codes to +-127.
    block([](std::size_t i) {
      return i == 0 ? -3.25F : i == 31 ? 3.25F : 0.01F * i;
    });
    // Exact halves (d = 1): codes round half to even.
    block([](std::size_t i) {
      return i == 0 ? 127.0F : (i % 2 ? -1.0F : 1.0F) * (i + 0.5F);
    });
    // Activations of every scale.
    std::mt19937 random(20261211);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> exponent(-4.0F, 4.0F);
    for (int b = 0; b < 4096; ++b) {
      const float scale = std::pow(10.0F, exponent(random));
      block([&](std::size_t) { return normal(random) * scale; });
    }
    const std::size_t blocks = values.size() / kBlock;
    std::vector<std::int8_t> codes(values.size()), expected_codes;
    std::vector<std::uint16_t> scales(blocks), expected_scales;
    gufo::models::qwen4exp::rocm::testing::KvQ8Quantize(
        values.data(), blocks, codes.data(), scales.data());
    Reference(values, &expected_codes, &expected_scales);
    std::size_t code_mismatches = 0, scale_mismatches = 0;
    for (std::size_t i = 0; i < codes.size(); ++i)
      code_mismatches += codes[i] != expected_codes[i];
    for (std::size_t b = 0; b < blocks; ++b)
      scale_mismatches += scales[b] != expected_scales[b];
    if (code_mismatches || scale_mismatches)
      std::cerr << code_mismatches << " codes and " << scale_mismatches
                << " scales differ\n";
    Require(!code_mismatches && !scale_mismatches,
            "device q8_0 K/V quantization differs from the host reference");
    Require(expected_scales[0] == 0 && expected_codes[3 * kBlock] == -127 &&
                expected_codes[3 * kBlock + 31] == 127 &&
                expected_codes[4 * kBlock + 1] == -2 &&
                expected_codes[4 * kBlock + 2] == 2,
            "reference edge blocks are not what they test");
    std::cout << "q8_0 K/V quantize rule: PASS (" << blocks << " blocks)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
