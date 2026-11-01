#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/flint_keycount.hpp"
#include "src/models/qwen/hip/detail/flint_kv.hpp"
#include "src/models/qwen/hip/kernels/attention_decode_split_k.hpp"
#include "src/models/qwen/hip/kernels/attention_decode_verify_wave64.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"

namespace gufo::hip {

GUFO_FLINT_KEYCOUNT_TU(decode)

using detail::FlintKvLoad;
using detail::FlintKvOffset;

__global__ void WriteKVCacheKernel(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    __half* __restrict__ k_cache_f16, __half* __restrict__ v_cache_f16,
    std::size_t layer_base, std::uint32_t rows, std::uint32_t pos,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim) {
  const std::uint32_t kv_h = blockIdx.x;
  if (kv_h >= num_kv_heads)
    return;
  const std::size_t tid = threadIdx.x;
  if (tid >= head_dim)
    return;

  const std::size_t kv_offset = FlintKvOffset<float>(
      layer_base, kv_h, pos, rows, max_context, num_kv_heads, head_dim);
  const float key = k[static_cast<std::size_t>(kv_h) * head_dim + tid];
  const float val = v[static_cast<std::size_t>(kv_h) * head_dim + tid];
  if (k_cache != nullptr) {
    k_cache[kv_offset + tid] = key;
  }
  if (v_cache != nullptr) {
    v_cache[kv_offset + tid] = val;
  }

  if (k_cache_f16 != nullptr || v_cache_f16 != nullptr) {
    const std::size_t f16_offset = FlintKvOffset<__half>(
        layer_base, kv_h, pos, rows, max_context, num_kv_heads, head_dim);
    if (k_cache_f16 != nullptr) {
      k_cache_f16[f16_offset + tid] = __float2half_rn(key);
    }
    if (v_cache_f16 != nullptr) {
      v_cache_f16[f16_offset + tid] = __float2half_rn(val);
    }
  }
}

__device__ __forceinline__ float4 LoadHalf4(const __half* source) {
  const auto* pairs = reinterpret_cast<const __half2*>(source);
  const float2 lower = __half22float2(pairs[0]);
  const float2 upper = __half22float2(pairs[1]);
  return make_float4(lower.x, lower.y, upper.x, upper.y);
}

// Long-position decode attention (defined below LaunchAttention): online
// tiled kernel for positions past the LDS score-row budget.
template <typename KVT = float>
__global__ void FlintDecodeOnlineAttentionKernel(
    const float* __restrict__ q, const KVT* __restrict__ k_cache,
    const KVT* __restrict__ v_cache, float* __restrict__ out_context,
    std::uint32_t layer_idx, std::size_t layer_base, std::uint32_t pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    detail::FlintKernelPolicy policy);

__global__ void AttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    float* __restrict__ out_context, std::uint32_t layer_idx,
    std::size_t layer_base, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    detail::FlintKernelPolicy policy) {
  const std::uint32_t h = blockIdx.x;
  if (h >= num_heads)
    return;

  const std::uint32_t group_size =
      (num_kv_heads > 0) ? (num_heads / num_kv_heads) : 1;
  const std::uint32_t kv_h = h / group_size;
  const std::size_t tid = threadIdx.x;

  const float* q_h = q + (static_cast<std::size_t>(h) * head_dim);
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const std::size_t seq_len = static_cast<std::size_t>(pos) + 1;
  // F-D2: the window keeps the last `window` keys; scores use relative
  // indexing so the LDS row spans only the visible range.
  const std::size_t p_begin =
      (policy.window != 0 && seq_len > policy.window) ? seq_len -
                                                            policy.window
                                                      : 0;
  const std::size_t span = seq_len - p_begin;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    detail::FlintKeyCountAdd(layer_idx, static_cast<std::uint32_t>(span));
  }
  // F-D1: the sink joins max and denominator (F-D6 order: scale → sink →
  // softmax → weighted sum) and contributes no value.
  const bool has_sink = policy.sinks != nullptr;
  const float sink = has_sink ? policy.sinks[h] : 0.0F;

  extern __shared__ float s_scores[];
  __shared__ float s_scratch[256];

  // Step 1: Compute scores for each position p = p_begin..seq_len-1
  for (std::size_t p = p_begin; p < seq_len; ++p) {
    const std::size_t p_offset = FlintKvOffset<float>(
        layer_base, kv_h, p, policy.kv_rows, max_context, num_kv_heads,
        head_dim);
    const float* k_p = k_cache + p_offset;

    float dot = 0.0F;
    for (std::size_t d = tid; d < head_dim; d += blockDim.x) {
      dot += q_h[d] * k_p[d];
    }
    s_scratch[tid] = dot;
    __syncthreads();
    for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (tid < stride) {
        s_scratch[tid] += s_scratch[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      s_scores[p - p_begin] = s_scratch[0] * scale;
    }
    __syncthreads();
  }

  // Step 2: Softmax across s_scores[0..span-1]
  float local_max = -1e30F;
  for (std::size_t p = tid; p < span; p += blockDim.x) {
    local_max = fmaxf(local_max, s_scores[p]);
  }
  s_scratch[tid] = local_max;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_scratch[tid] = fmaxf(s_scratch[tid], s_scratch[tid + stride]);
    }
    __syncthreads();
  }
  float max_score = s_scratch[0];
  if (has_sink) {
    max_score = fmaxf(max_score, sink);
  }
  __syncthreads();

  float local_sum = 0.0F;
  for (std::size_t p = tid; p < span; p += blockDim.x) {
    const float e = expf(s_scores[p] - max_score);
    s_scores[p] = e;
    local_sum += e;
  }
  if (has_sink && tid == 0) {
    local_sum += expf(sink - max_score);
  }
  s_scratch[tid] = local_sum;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_scratch[tid] += s_scratch[tid + stride];
    }
    __syncthreads();
  }
  const float inv_sum_exp = 1.0F / (s_scratch[0] + 1e-9F);
  __syncthreads();

  for (std::size_t p = tid; p < span; p += blockDim.x) {
    s_scores[p] *= inv_sum_exp;
  }
  __syncthreads();

  // Step 3: Weighted sum of V
  if (tid < head_dim) {
    float ctx = 0.0F;
    for (std::size_t p = p_begin; p < seq_len; ++p) {
      const std::size_t p_offset = FlintKvOffset<float>(
          layer_base, kv_h, p, policy.kv_rows, max_context, num_kv_heads,
          head_dim);
      const float* v_p = v_cache + p_offset;
      ctx += s_scores[p - p_begin] * v_p[tid];
    }

    if (gate != nullptr) {
      const float g = gate[static_cast<std::size_t>(h) * head_dim + tid];
      const float sig = 1.0F / (1.0F + expf(-g));
      ctx *= sig;
    }
    out_context[static_cast<std::size_t>(h) * head_dim + tid] = ctx;
  }
}

__global__ void AttentionHalfKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out_context, std::uint32_t layer_idx,
    std::size_t layer_base, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    detail::FlintKernelPolicy policy) {
  const std::uint32_t head = blockIdx.x;
  if (head >= num_heads) {
    return;
  }

  const std::uint32_t group_size =
      (num_kv_heads > 0) ? (num_heads / num_kv_heads) : 1;
  const std::uint32_t kv_head = head / group_size;
  const std::size_t tid = threadIdx.x;
  const float* query = q + (static_cast<std::size_t>(head) * head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const std::size_t p_begin =
      (policy.window != 0 && sequence_length > policy.window)
          ? sequence_length - policy.window
          : 0;
  const std::size_t span = sequence_length - p_begin;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    detail::FlintKeyCountAdd(layer_idx, static_cast<std::uint32_t>(span));
  }
  const bool has_sink = policy.sinks != nullptr;
  const float sink = has_sink ? policy.sinks[head] : 0.0F;

  extern __shared__ float scores[];
  __shared__ float scratch[256];

  for (std::size_t position = p_begin; position < sequence_length;
       ++position) {
    const std::size_t cache_offset = FlintKvOffset<__half>(
        layer_base, kv_head, position, policy.kv_rows, max_context, num_kv_heads,
        head_dim);
    const __half* key = k_cache + cache_offset;
    float dot = 0.0F;
    for (std::size_t dim = tid; dim < head_dim; dim += blockDim.x) {
      dot += query[dim] * __half2float(key[dim]);
    }
    scratch[tid] = dot;
    __syncthreads();
    for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (tid < stride) {
        scratch[tid] += scratch[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      scores[position - p_begin] = scratch[0] * scale;
    }
    __syncthreads();
  }

  float local_max = -INFINITY;
  for (std::size_t position = tid; position < span; position += blockDim.x) {
    local_max = fmaxf(local_max, scores[position]);
  }
  scratch[tid] = local_max;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
    }
    __syncthreads();
  }
  float max_score = scratch[0];
  if (has_sink) {
    max_score = fmaxf(max_score, sink);
  }
  __syncthreads();

  float local_sum = 0.0F;
  for (std::size_t position = tid; position < span; position += blockDim.x) {
    const float exponential = expf(scores[position] - max_score);
    scores[position] = exponential;
    local_sum += exponential;
  }
  if (has_sink && tid == 0) {
    local_sum += expf(sink - max_score);
  }
  scratch[tid] = local_sum;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      scratch[tid] += scratch[tid + stride];
    }
    __syncthreads();
  }
  const float inverse_sum = 1.0F / (scratch[0] + 1e-9F);
  // Barrier before the read of scratch[0] lands in every thread's register:
  // the reduce loop's last write must be visible to all threads (the fp32
  // twin carries the same barrier; its absence here made the f16 kernel
  // non-deterministic — every logit jittered, argmax stable).
  __syncthreads();
  for (std::size_t position = tid; position < span; position += blockDim.x) {
    scores[position] *= inverse_sum;
  }
  __syncthreads();

  if (tid < head_dim) {
    float context = 0.0F;
    for (std::size_t position = p_begin; position < sequence_length;
         ++position) {
      const std::size_t cache_offset = FlintKvOffset<__half>(
          layer_base, kv_head, position, policy.kv_rows, max_context,
          num_kv_heads, head_dim);
      context +=
          scores[position - p_begin] * __half2float(v_cache[cache_offset + tid]);
    }
    if (gate != nullptr) {
      const float gate_value =
          gate[(static_cast<std::size_t>(head) * head_dim) + tid];
      context *= 1.0F / (1.0F + expf(-gate_value));
    }
    out_context[(static_cast<std::size_t>(head) * head_dim) + tid] = context;
  }
}

__launch_bounds__(32) __global__ void QwenDecodeOnlineAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    float* __restrict__ out_context, std::uint32_t layer_idx, std::uint32_t pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads) {
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t vector_width = head_dim / 4;
  constexpr std::uint32_t vectors_per_lane = vector_width / 32;

  const std::size_t row_offset =
      static_cast<std::size_t>(blockIdx.y) * num_heads * head_dim;
  q += row_offset;
  if (gate != nullptr) {
    gate += row_offset;
  }
  out_context += row_offset;
  pos += blockIdx.y;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || lane >= 32) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t cache_head_offset =
      ((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_head) *
       max_context * head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float4 query_values[vectors_per_lane];
  float4 output_values[vectors_per_lane] = {};
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    query_values[vector] = query[lane + (vector * 32)];
  }

  float running_max = -INFINITY;
  float running_sum = 0.0F;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  for (std::size_t position = 0; position < sequence_length; ++position) {
    const auto* key = reinterpret_cast<const float4*>(
        k_cache + cache_head_offset + (position * head_dim));
    float score = 0.0F;
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 query_value = query_values[vector];
      const float4 key_value = key[lane + (vector * 32)];
      score += (query_value.x * key_value.x) + (query_value.y * key_value.y) +
               (query_value.z * key_value.z) + (query_value.w * key_value.w);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      score += __shfl_down(score, offset);
    }
    score = __shfl(score, 0) * scale;

    const float new_max = fmaxf(running_max, score);
    const float previous_scale = expf(running_max - new_max);
    const float value_scale = expf(score - new_max);
    running_sum = (running_sum * previous_scale) + value_scale;
    running_max = new_max;

    const auto* value = reinterpret_cast<const float4*>(
        v_cache + cache_head_offset + (position * head_dim));
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 value_data = value[lane + (vector * 32)];
      float4& output = output_values[vector];
      output.x = (output.x * previous_scale) + (value_data.x * value_scale);
      output.y = (output.y * previous_scale) + (value_data.y * value_scale);
      output.z = (output.z * previous_scale) + (value_data.z * value_scale);
      output.w = (output.w * previous_scale) + (value_data.w * value_scale);
    }
  }

  auto* output = reinterpret_cast<float4*>(
      out_context + (static_cast<std::size_t>(head) * head_dim));
  const auto* gate_values =
      gate == nullptr ? nullptr
                      : reinterpret_cast<const float4*>(
                            gate + (static_cast<std::size_t>(head) * head_dim));
  const float inverse_sum = 1.0F / running_sum;
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    float4 result = output_values[vector];
    result.x *= inverse_sum;
    result.y *= inverse_sum;
    result.z *= inverse_sum;
    result.w *= inverse_sum;
    if (gate_values != nullptr) {
      const float4 gate_value = gate_values[lane + (vector * 32)];
      result.x *= 1.0F / (1.0F + expf(-gate_value.x));
      result.y *= 1.0F / (1.0F + expf(-gate_value.y));
      result.z *= 1.0F / (1.0F + expf(-gate_value.z));
      result.w *= 1.0F / (1.0F + expf(-gate_value.w));
    }
    output[lane + (vector * 32)] = result;
  }
}

__launch_bounds__(32) __global__ void QwenDecodeOnlineAttentionHalfKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out_context, std::uint32_t layer_idx, std::uint32_t pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads) {
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t vector_width = head_dim / 4;
  constexpr std::uint32_t vectors_per_lane = vector_width / 32;

  const std::size_t row_offset =
      static_cast<std::size_t>(blockIdx.y) * num_heads * head_dim;
  q += row_offset;
  if (gate != nullptr) {
    gate += row_offset;
  }
  out_context += row_offset;
  pos += blockIdx.y;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || lane >= 32) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t cache_head_offset =
      (static_cast<std::size_t>(layer_idx) * max_context * kv_width) +
      (static_cast<std::size_t>(kv_head) * head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float4 query_values[vectors_per_lane];
  float4 output_values[vectors_per_lane] = {};
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    query_values[vector] = query[lane + (vector * 32)];
  }

  float running_max = -INFINITY;
  float running_sum = 0.0F;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  // Load neighboring keys and values together, then retain the scalar
  // position order for every softmax and output update.
  constexpr std::size_t positions_per_load = 2;
  for (std::size_t position = 0; position < sequence_length;
       position += positions_per_load) {
    float scores[positions_per_load]{};
    float4 values[positions_per_load][vectors_per_lane];
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= sequence_length)
        break;
      const auto offset = cache_head_offset + ((position + step) * kv_width);
      const __half* key = k_cache + offset;
      const __half* value = v_cache + offset;
      float score = 0.0F;
#pragma unroll
      for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
        const float4 query_value = query_values[vector];
        const auto element = (lane + (vector * 32)) * 4;
        const float4 key_value = LoadHalf4(key + element);
        values[step][vector] = LoadHalf4(value + element);
        score += (query_value.x * key_value.x) + (query_value.y * key_value.y) +
                 (query_value.z * key_value.z) + (query_value.w * key_value.w);
      }
      // Lane zero keeps the descending reduction tree. Inside each
      // 16-lane row, DPP avoids the LDS path used by shuffle instructions.
      score += __shfl_down(score, 16);
      score = detail::RowSumDpp(score);
      scores[step] = __shfl(score, 0) * scale;
    }

#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= sequence_length)
        break;
      const float new_max = fmaxf(running_max, scores[step]);
      const float previous_scale = expf(running_max - new_max);
      const float value_scale = expf(scores[step] - new_max);
      running_sum = (running_sum * previous_scale) + value_scale;
      running_max = new_max;

#pragma unroll
      for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
        const float4 value_data = values[step][vector];
        float4& output = output_values[vector];
        // Retain the original half-pair kernel's rounded product and FMA.
        output.x = __fmaf_rn(output.x, previous_scale,
                             __fmul_rn(value_data.x, value_scale));
        output.y = __fmaf_rn(output.y, previous_scale,
                             __fmul_rn(value_data.y, value_scale));
        output.z = __fmaf_rn(value_data.z, value_scale,
                             __fmul_rn(output.z, previous_scale));
        output.w = __fmaf_rn(value_data.w, value_scale,
                             __fmul_rn(output.w, previous_scale));
      }
    }
  }

  auto* output = reinterpret_cast<float4*>(
      out_context + (static_cast<std::size_t>(head) * head_dim));
  const auto* gate_values =
      gate == nullptr ? nullptr
                      : reinterpret_cast<const float4*>(
                            gate + (static_cast<std::size_t>(head) * head_dim));
  const float inverse_sum = 1.0F / running_sum;
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    float4 result = output_values[vector];
    result.x *= inverse_sum;
    result.y *= inverse_sum;
    result.z *= inverse_sum;
    result.w *= inverse_sum;
    if (gate_values != nullptr) {
      const float4 gate_value = gate_values[lane + (vector * 32)];
      result.x *= 1.0F / (1.0F + expf(-gate_value.x));
      result.y *= 1.0F / (1.0F + expf(-gate_value.y));
      result.z *= 1.0F / (1.0F + expf(-gate_value.z));
      result.w *= 1.0F / (1.0F + expf(-gate_value.w));
    }
    output[lane + (vector * 32)] = result;
  }
}

__launch_bounds__(32) __global__ void QwenDecodeSplitKAttentionPartialsKernel(
    const float* __restrict__ q, const float* __restrict__ k_cache,
    const float* __restrict__ v_cache, float* __restrict__ scratch,
    std::uint32_t layer_idx, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads,
    std::uint32_t split_count) {
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t vector_width = head_dim / 4;
  constexpr std::uint32_t vectors_per_lane = vector_width / 32;

  const std::size_t row = blockIdx.y;
  q += row * num_heads * head_dim;
  scratch += row * num_heads * detail::kSplitKDecodeAttentionMaxSplits *
             (head_dim + 2);
  pos += blockIdx.y;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || split >= split_count || lane >= 32) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t cache_head_offset =
      ((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_head) *
       max_context * head_dim);
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const std::size_t partition_length =
      (sequence_length + split_count - 1) / split_count;
  const std::size_t partition_begin =
      static_cast<std::size_t>(split) * partition_length;
  const std::size_t partition_end =
      min(partition_begin + partition_length, sequence_length);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float4 query_values[vectors_per_lane];
  float4 output_values[vectors_per_lane] = {};
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    query_values[vector] = query[lane + (vector * 32)];
  }

  float running_max = -INFINITY;
  float running_sum = 0.0F;
  for (std::size_t position = partition_begin; position < partition_end;
       ++position) {
    const auto* key = reinterpret_cast<const float4*>(
        k_cache + cache_head_offset + (position * head_dim));
    float score = 0.0F;
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 query_value = query_values[vector];
      const float4 key_value = key[lane + (vector * 32)];
      score += (query_value.x * key_value.x) + (query_value.y * key_value.y) +
               (query_value.z * key_value.z) + (query_value.w * key_value.w);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      score += __shfl_down(score, offset);
    }
    score = __shfl(score, 0) * scale;

    const float new_max = fmaxf(running_max, score);
    const float previous_scale = expf(running_max - new_max);
    const float value_scale = expf(score - new_max);
    running_sum = (running_sum * previous_scale) + value_scale;
    running_max = new_max;

    const auto* value = reinterpret_cast<const float4*>(
        v_cache + cache_head_offset + (position * head_dim));
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 value_data = value[lane + (vector * 32)];
      float4& output = output_values[vector];
      output.x = (output.x * previous_scale) + (value_data.x * value_scale);
      output.y = (output.y * previous_scale) + (value_data.y * value_scale);
      output.z = (output.z * previous_scale) + (value_data.z * value_scale);
      output.w = (output.w * previous_scale) + (value_data.w * value_scale);
    }
  }

  constexpr std::size_t max_splits = detail::kSplitKDecodeAttentionMaxSplits;
  const std::size_t partition_index =
      (static_cast<std::size_t>(head) * max_splits) + split;
  if (lane == 0) {
    scratch[(partition_index * 2) + 0] = running_max;
    scratch[(partition_index * 2) + 1] = running_sum;
  }
  const std::size_t stats_elements =
      static_cast<std::size_t>(num_heads) * max_splits * 2;
  auto* partial_outputs = reinterpret_cast<float4*>(scratch + stats_elements);
  auto* partial_output = partial_outputs + (partition_index * vector_width);
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    partial_output[lane + (vector * 32)] = output_values[vector];
  }
}

// Heads is the number of query heads of one KV head a block covers; above one
// they share each staged KV tile.
template<unsigned Heads = 1, unsigned Lanes = 32>
__launch_bounds__(Heads* Lanes) __global__
    void QwenDecodeSplitKAttentionHalfPartialsKernel(
        const float* __restrict__ q, const __half* __restrict__ k_cache,
        const __half* __restrict__ v_cache, float* __restrict__ scratch,
        std::uint32_t layer_idx, std::uint32_t pos, std::uint32_t max_context,
        std::uint32_t num_heads, std::uint32_t num_kv_heads,
        std::uint32_t split_count) {
  constexpr bool ShareKv = Heads > 1;
  static_assert(Lanes == 32 || (ShareKv && Lanes == 16));
  // Per-head arithmetic is shared with the wave64 verification kernel.
  using Head = detail::SplitKAttentionHead<Lanes, false>;
  constexpr std::uint32_t head_dim = Head::kHeadDim;

  const std::size_t row = blockIdx.y;
  q += row * num_heads * head_dim;
  scratch += row * num_heads * detail::kSplitKDecodeAttentionMaxSplits *
             (head_dim + 2);
  pos += blockIdx.y;

  constexpr std::uint32_t heads_per_block = Heads;
  const std::uint32_t head = blockIdx.x * heads_per_block + threadIdx.x / Lanes;
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t lane = threadIdx.x % Lanes;
  if (head >= num_heads || split >= split_count) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t cache_head_offset =
      (static_cast<std::size_t>(layer_idx) * max_context * kv_width) +
      (static_cast<std::size_t>(kv_head) * head_dim);
  const auto [partition_begin, partition_end] =
      detail::SplitKDecodePartition(pos, split, split_count);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  Head state;
  state.LoadQuery(query, lane);
  const auto accumulate = [&](const __half* key, const __half* value) {
    // Shuffle tree over this head's lanes. With two 16-lane heads per wave,
    // Partial already summed the original offset-16 pair, so the tree
    // continues from that stage down.
    float score = state.Partial(key, lane);
#pragma unroll
    for (int offset = Lanes / 2; offset > 0; offset /= 2) {
      score += __shfl_down(score, offset, Lanes);
    }
    state.Accumulate(__shfl(score, 0, Lanes) * scale, value, lane);
  };
  if constexpr (ShareKv) {
    // The block's query heads share one KV head. Stage the encoded KV once
    // without changing any head's score, softmax or value accumulation order.
    constexpr unsigned tile = 4;
    __shared__ __align__(16) __half keys[tile][head_dim];
    __shared__ __align__(16) __half values[tile][head_dim];
    for (std::size_t begin = partition_begin; begin < partition_end;
         begin += tile) {
      const unsigned count =
          static_cast<unsigned>(min(std::size_t{tile}, partition_end - begin));
      for (unsigned vector = threadIdx.x; vector < count * 32;
           vector += heads_per_block * Lanes) {
        const unsigned token = vector / 32;
        const unsigned dim = (vector % 32) * 8;
        const std::size_t offset =
            cache_head_offset + (begin + token) * kv_width + dim;
        *reinterpret_cast<uint4*>(keys[token] + dim) =
            *reinterpret_cast<const uint4*>(k_cache + offset);
        *reinterpret_cast<uint4*>(values[token] + dim) =
            *reinterpret_cast<const uint4*>(v_cache + offset);
      }
      __syncthreads();
#pragma unroll 1
      for (unsigned token = 0; token < count; ++token) {
        accumulate(keys[token], values[token]);
      }
      __syncthreads();
    }
  } else {
    for (std::size_t position = partition_begin; position < partition_end;
         ++position) {
      const std::size_t offset = cache_head_offset + position * kv_width;
      accumulate(k_cache + offset, v_cache + offset);
    }
  }
  state.Store(scratch, num_heads, head, split, lane);
}

__launch_bounds__(32) __global__ void QwenDecodeSplitKAttentionReduceKernel(
    const float* __restrict__ gate, const float* __restrict__ scratch,
    float* __restrict__ out_context, std::uint32_t num_heads,
    std::uint32_t split_count) {
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t vector_width = head_dim / 4;
  constexpr std::uint32_t vectors_per_lane = vector_width / 32;
  constexpr std::size_t max_splits = detail::kSplitKDecodeAttentionMaxSplits;

  const std::size_t row = blockIdx.y;
  if (gate != nullptr)
    gate += row * num_heads * head_dim;
  out_context += row * num_heads * head_dim;
  scratch += row * num_heads * max_splits * (head_dim + 2);

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || lane >= 32) {
    return;
  }

  const std::size_t head_partition_offset =
      static_cast<std::size_t>(head) * max_splits;
  float global_max = -INFINITY;
  for (std::uint32_t split = 0; split < split_count; ++split) {
    global_max =
        fmaxf(global_max, scratch[((head_partition_offset + split) * 2) + 0]);
  }

  const std::size_t stats_elements =
      static_cast<std::size_t>(num_heads) * max_splits * 2;
  const auto* partial_outputs =
      reinterpret_cast<const float4*>(scratch + stats_elements);
  auto* output = reinterpret_cast<float4*>(
      out_context + (static_cast<std::size_t>(head) * head_dim));
  const auto* gate_values =
      gate == nullptr ? nullptr
                      : reinterpret_cast<const float4*>(
                            gate + (static_cast<std::size_t>(head) * head_dim));
  // Each output vector and the denominator visit partitions in the same
  // order. Share their scale instead of recomputing its exponential.
  float global_sum = 0.0F;
  float4 results[vectors_per_lane]{};
  for (std::uint32_t split = 0; split < split_count; ++split) {
    const std::size_t partition_index = head_partition_offset + split;
    const float partition_scale =
        expf(scratch[partition_index * 2] - global_max);
    global_sum += scratch[partition_index * 2 + 1] * partition_scale;
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 partial = partial_outputs[(partition_index * vector_width) +
                                             lane + (vector * 32)];
      auto& result = results[vector];
      result.x += partial.x * partition_scale;
      result.y += partial.y * partition_scale;
      result.z += partial.z * partition_scale;
      result.w += partial.w * partition_scale;
    }
  }
  const float inverse_sum = 1.0F / global_sum;

#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    auto result = results[vector];
    result.x *= inverse_sum;
    result.y *= inverse_sum;
    result.z *= inverse_sum;
    result.w *= inverse_sum;
    if (gate_values != nullptr) {
      const float4 gate_value = gate_values[lane + (vector * 32)];
      result.x *= 1.0F / (1.0F + expf(-gate_value.x));
      result.y *= 1.0F / (1.0F + expf(-gate_value.y));
      result.z *= 1.0F / (1.0F + expf(-gate_value.z));
      result.w *= 1.0F / (1.0F + expf(-gate_value.w));
    }
    output[lane + (vector * 32)] = result;
  }
}

static void LaunchSplitKAttentionHalfPartials(
    const float* q, const __half* k_cache, const __half* v_cache,
    float* scratch, std::uint32_t layer_idx, std::uint32_t start_pos,
    unsigned rows, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t splits, hipStream_t stream) {
  // Share each KV tile across the query heads of its KV head (six on the
  // 27B, eight on the 35B-A3B, sixteen on Ornith-1.5-122B) in both scalar
  // decoding and verification.
  // Rows retain independent causal endpoints and scratch.
  const bool deep = static_cast<std::size_t>(start_pos) + 1 >= 512;
  const dim3 shared_grid(num_kv_heads, rows, splits);
  if (num_heads == 6 * num_kv_heads && deep) {
    if (rows > 1 && num_kv_heads % 2 == 0) {
      // Three wave64 per pair of KV heads; same arithmetic and scratch.
      detail::LaunchVerifySplitKAttentionHalfPartialsWave64(
          q, k_cache, v_cache, scratch, layer_idx, start_pos, rows, max_context,
          num_heads, num_kv_heads, splits, stream);
    } else if (rows > 1) {
      QwenDecodeSplitKAttentionHalfPartialsKernel<6, 16>
          <<<shared_grid, 96, 0, stream>>>(q, k_cache, v_cache, scratch,
                                           layer_idx, start_pos, max_context,
                                           num_heads, num_kv_heads, splits);
    } else {
      QwenDecodeSplitKAttentionHalfPartialsKernel<6>
          <<<shared_grid, 192, 0, stream>>>(q, k_cache, v_cache, scratch,
                                            layer_idx, start_pos, max_context,
                                            num_heads, num_kv_heads, splits);
    }
  } else if (num_heads == 8 * num_kv_heads && deep) {
    if (rows > 1) {
      QwenDecodeSplitKAttentionHalfPartialsKernel<8, 16>
          <<<shared_grid, 128, 0, stream>>>(q, k_cache, v_cache, scratch,
                                            layer_idx, start_pos, max_context,
                                            num_heads, num_kv_heads, splits);
    } else {
      QwenDecodeSplitKAttentionHalfPartialsKernel<8>
          <<<shared_grid, 256, 0, stream>>>(q, k_cache, v_cache, scratch,
                                            layer_idx, start_pos, max_context,
                                            num_heads, num_kv_heads, splits);
    }
  } else if (num_heads == 16 * num_kv_heads && deep) {
    // Ornith-1.5-122B: 32 query heads over two KV heads.
    if (rows > 1) {
      QwenDecodeSplitKAttentionHalfPartialsKernel<16, 16>
          <<<shared_grid, 256, 0, stream>>>(q, k_cache, v_cache, scratch,
                                            layer_idx, start_pos, max_context,
                                            num_heads, num_kv_heads, splits);
    } else {
      QwenDecodeSplitKAttentionHalfPartialsKernel<16>
          <<<shared_grid, 512, 0, stream>>>(q, k_cache, v_cache, scratch,
                                            layer_idx, start_pos, max_context,
                                            num_heads, num_kv_heads, splits);
    }
  } else {
    QwenDecodeSplitKAttentionHalfPartialsKernel<>
        <<<dim3(num_heads, rows, splits), 32, 0, stream>>>(
            q, k_cache, v_cache, scratch, layer_idx, start_pos, max_context,
            num_heads, num_kv_heads, splits);
  }
}

void LaunchSplitKAttentionReduce(const float* gate, const float* scratch,
                                 float* out_context, std::uint32_t num_heads,
                                 std::uint32_t rows, std::uint32_t splits,
                                 hipStream_t stream) {
  QwenDecodeSplitKAttentionReduceKernel<<<dim3(num_heads, rows), 32, 0,
                                          stream>>>(gate, scratch, out_context,
                                                    num_heads, splits);
}

void LaunchAttention(const float* q, const float* k, const float* v,
                     const float* gate, float* k_cache, float* v_cache,
                     void* k_cache_f16, void* v_cache_f16, float* out_context,
                     std::uint32_t layer_idx, std::uint32_t pos,
                     std::uint32_t max_context, std::uint32_t num_heads,
                     std::uint32_t num_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream, float* split_k_scratch,
                     bool skip_kv_write,
                     const detail::FlintKernelPolicy* policy,
                     std::size_t layer_base) {
  const std::size_t base =
      layer_base == kUniformKvBase
          ? static_cast<std::size_t>(layer_idx) * num_kv_heads * max_context *
                head_dim
          : layer_base;
  const std::uint32_t rows = policy != nullptr ? policy->kv_rows : 0U;
  // 1. Write K and V into every non-null selected KV representation across all
  // num_kv_heads. May be skipped when a fused kernel already wrote the cache
  // (opt-c010-qk-rope-kv).
  if (!skip_kv_write) {
    WriteKVCacheKernel<<<num_kv_heads, 256, 0, stream>>>(
        k, v, k_cache, v_cache, static_cast<__half*>(k_cache_f16),
        static_cast<__half*>(v_cache_f16), base, rows, pos, max_context,
        num_kv_heads, head_dim);
  }

  // F-D1 policy gate: the split-K and online kernels carry no sink/window
  // support, so a flint policy always routes to the baseline kernels.
  const detail::FlintKernelPolicy kNoPolicy{nullptr, 0};
  const bool flint_policy = policy != nullptr;
  const detail::FlintKernelPolicy flint =
      flint_policy ? *policy : kNoPolicy;

  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const bool split_k_supported =
      !flint_policy && detail::IsSplitKDecodeAttentionSupported(
                           sequence_length, num_heads, num_kv_heads, head_dim);
  // Eight query heads per KV head take the matrix-core route; the FP32
  // reference cache keeps the scalar one.
  if (split_k_supported && split_k_scratch != nullptr &&
      (k_cache == nullptr || v_cache == nullptr) &&
      LaunchQwenWmmaDecodeAttention(
          q, gate, k_cache_f16, v_cache_f16, out_context, layer_idx, pos, 1,
          max_context, num_heads, num_kv_heads, head_dim, stream,
          {split_k_scratch,
           detail::DecodeAttentionScratchElements(num_heads, head_dim)})) {
    return;
  }
  if (split_k_supported && split_k_scratch != nullptr) {
    const std::uint32_t split_count =
        detail::SelectDecodeAttentionSplitCount(sequence_length);
    const dim3 partial_grid(num_heads, 1, split_count);
    if (k_cache != nullptr && v_cache != nullptr) {
      detail::EmitAttentionDispatch("decode_split_k_fp32", "");
      QwenDecodeSplitKAttentionPartialsKernel<<<partial_grid, 32, 0, stream>>>(
          q, k_cache, v_cache, split_k_scratch, layer_idx, pos, max_context,
          num_heads, num_kv_heads, split_count);
    } else {
      detail::EmitAttentionDispatch("decode_split_k_fp16", "");
      LaunchSplitKAttentionHalfPartials(
          q, static_cast<const __half*>(k_cache_f16),
          static_cast<const __half*>(v_cache_f16), split_k_scratch, layer_idx,
          pos, 1, max_context, num_heads, num_kv_heads, split_count, stream);
    }
    QwenDecodeSplitKAttentionReduceKernel<<<num_heads, 32, 0, stream>>>(
        gate, split_k_scratch, out_context, num_heads, split_count);
  } else if (!flint_policy && head_dim == 256 && num_kv_heads > 0 &&
             (num_heads % num_kv_heads) == 0) {
    if (k_cache != nullptr && v_cache != nullptr) {
      detail::EmitAttentionDispatch(
          "decode_online_fp32", split_k_supported
                                    ? "decode_split_k_fp32: missing_scratch"
                                    : "decode_split_k_fp32: below_threshold");
      QwenDecodeOnlineAttentionKernel<<<num_heads, 32, 0, stream>>>(
          q, gate, k_cache, v_cache, out_context, layer_idx, pos, max_context,
          num_heads, num_kv_heads);
    } else {
      detail::EmitAttentionDispatch(
          "decode_online_fp16", split_k_supported
                                    ? "decode_split_k_fp16: missing_scratch"
                                    : "decode_split_k_fp16: below_threshold");
      QwenDecodeOnlineAttentionHalfKernel<<<num_heads, 32, 0, stream>>>(
          q, gate, static_cast<const __half*>(k_cache_f16),
          static_cast<const __half*>(v_cache_f16), out_context, layer_idx, pos,
          max_context, num_heads, num_kv_heads);
    }
  } else {
    const std::size_t seq_len = static_cast<std::size_t>(pos) + 1;
    // The window bounds the visible score row, so the LDS span shrinks with
    // it; without a window the row covers the full context as before.
    const std::size_t score_span =
        (flint.window != 0 && seq_len < flint.window) ? seq_len : flint.window;
    const std::size_t shared_scores_bytes =
        (score_span != 0 ? score_span : seq_len) * sizeof(float);
    if (!detail::BatchedAttentionScoresFitLds(score_span != 0 ? score_span
                                                              : seq_len)) {
      // Past the LDS budget the baseline cannot even launch (dynamic
      // shared > 64 KiB — the device-lost at position 16129). The online
      // tile kernel needs no score row and carries the same sink/window
      // semantics; both cache planes supported.
      if (k_cache_f16 != nullptr && v_cache_f16 != nullptr) {
        detail::EmitAttentionDispatch("decode_online_flint_f16", "");
        FlintDecodeOnlineAttentionKernel<__half><<<num_heads, 256, 0, stream>>>(
            q, static_cast<const __half*>(k_cache_f16),
            static_cast<const __half*>(v_cache_f16), out_context, layer_idx,
            base, pos, max_context, num_heads, num_kv_heads, head_dim, flint);
        return;
      }
      if (k_cache != nullptr && v_cache != nullptr) {
        detail::EmitAttentionDispatch("decode_online_flint", "");
        FlintDecodeOnlineAttentionKernel<<<num_heads, 256, 0, stream>>>(
            q, k_cache, v_cache, out_context, layer_idx, base, pos, max_context,
            num_heads, num_kv_heads, head_dim, flint);
        return;
      }
      throw std::invalid_argument(
          "flint decode attention past the LDS budget requires a KV cache");
    }
    if (k_cache != nullptr && v_cache != nullptr) {
      detail::EmitAttentionDispatch(
          "decode_baseline_fp32",
          "decode_split_k_fp32: unsupported_shape; decode_online_fp32: "
          "unsupported_shape");
      AttentionKernel<<<num_heads, 256, shared_scores_bytes, stream>>>(
          q, gate, k_cache, v_cache, out_context, layer_idx, base, pos,
          max_context, num_heads, num_kv_heads, head_dim, flint);
    } else {
      detail::EmitAttentionDispatch(
          "decode_baseline_fp16",
          "decode_split_k_fp16: unsupported_shape; decode_online_fp16: "
          "unsupported_shape");
      AttentionHalfKernel<<<num_heads, 256, shared_scores_bytes, stream>>>(
          q, gate, static_cast<const __half*>(k_cache_f16),
          static_cast<const __half*>(v_cache_f16), out_context, layer_idx,
          base, pos, max_context, num_heads, num_kv_heads, head_dim, flint);
    }
  }
}

/// Online-tiled decode attention for the flint policy at positions past the
/// LDS score-row budget (global layers, seq_len x 4 B would exceed 64 KiB):
/// one block per head, keys walked in fixed-order 256-key tiles, per-tile
/// block max/sum with the running (m, l) rescale. Same sink semantics as the
/// baseline (F-D1): the sink seeds the max and the denominator, contributes
/// no value. The per-thread O accumulator keeps one output dim, so the
/// final normalization divides one register. Fixed tile order keeps the
/// summation order independent of anything but position (deterministic).
template <typename KVT>
__global__ void FlintDecodeOnlineAttentionKernel(
    const float* __restrict__ q, const KVT* __restrict__ k_cache,
    const KVT* __restrict__ v_cache, float* __restrict__ out_context,
    std::uint32_t layer_idx, std::size_t layer_base, std::uint32_t pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    detail::FlintKernelPolicy policy) {
  constexpr std::size_t kTile = 256;
  const std::uint32_t h = blockIdx.x;
  if (h >= num_heads) {
    return;
  }
  const std::uint32_t group_size =
      (num_kv_heads > 0) ? (num_heads / num_kv_heads) : 1;
  const std::uint32_t kv_h = h / group_size;
  const std::size_t tid = threadIdx.x;

  const float* q_h = q + static_cast<std::size_t>(h) * head_dim;
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const std::size_t seq_len = static_cast<std::size_t>(pos) + 1;
  const std::size_t p_begin =
      (policy.window != 0 && seq_len > policy.window)
          ? seq_len - policy.window
          : 0;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    detail::FlintKeyCountAdd(layer_idx,
                             static_cast<std::uint32_t>(seq_len - p_begin));
  }
  const bool has_sink = policy.sinks != nullptr;
  const float sink = has_sink ? policy.sinks[h] : 0.0F;

  __shared__ float s_scores[kTile];
  __shared__ float s_reduce[kTile];
  __shared__ float s_m;     // running max
  __shared__ float s_l;     // running denominator
  __shared__ float s_alpha; // this tile's O rescale

  float o = 0.0F; // thread-private output dim (tid < head_dim)

  if (tid == 0) {
    s_m = has_sink ? sink : -INFINITY;
    s_l = has_sink ? 1.0F : 0.0F;
  }
  __syncthreads();

  for (std::size_t tile = p_begin; tile < seq_len; tile += kTile) {
    const std::size_t tile_end = std::min(tile + kTile, seq_len);
    const std::size_t n = tile_end - tile;
    // 1. Scores for this tile (thread-strided over keys, full dot per key).
    for (std::size_t i = tid; i < n; i += kTile) {
      const std::size_t p = tile + i;
      const std::size_t p_offset = FlintKvOffset<KVT>(
          layer_base, kv_h, p, policy.kv_rows, max_context, num_kv_heads,
          head_dim);
      const KVT* k_p = k_cache + p_offset;
      float dot = 0.0F;
      for (std::size_t d = 0; d < head_dim; ++d) {
        dot += q_h[d] * FlintKvLoad(k_p + d);
      }
      s_scores[i] = dot * scale;
    }
    __syncthreads();
    // 2. Tile max -> running max + rescale.
    float local_max = -INFINITY;
    for (std::size_t i = tid; i < n; i += kTile) {
      local_max = fmaxf(local_max, s_scores[i]);
    }
    s_reduce[tid] = local_max;
    __syncthreads();
    for (std::size_t stride = kTile / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + stride]);
      }
      __syncthreads();
    }
    if (tid == 0) {
      const float m_new = fmaxf(s_m, s_reduce[0]);
      s_alpha = expf(s_m - m_new);
      s_m = m_new;
    }
    __syncthreads();
    const float alpha = s_alpha;
    // 3. Exponentiates + tile sum -> running denominator.
    float local_sum = 0.0F;
    for (std::size_t i = tid; i < n; i += kTile) {
      const float e = expf(s_scores[i] - s_m);
      s_scores[i] = e;
      local_sum += e;
    }
    s_reduce[tid] = local_sum;
    __syncthreads();
    for (std::size_t stride = kTile / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        s_reduce[tid] += s_reduce[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      s_l = s_l * alpha + s_reduce[0];
    }
    // 4. O accumulation: rescale then add this tile's weighted V row.
    if (tid < head_dim) {
      o *= alpha;
      for (std::size_t i = 0; i < n; ++i) {
        const std::size_t v_offset = FlintKvOffset<KVT>(
            layer_base, kv_h, tile + i, policy.kv_rows, max_context, num_kv_heads,
            head_dim);
        o += s_scores[i] * FlintKvLoad(v_cache + v_offset + tid);
      }
    }
    __syncthreads();
  }
  if (tid < head_dim) {
    out_context[static_cast<std::size_t>(h) * head_dim + tid] = o / s_l;
  }
}

void LaunchCausalDecodeAttention(
    const float* q, const float* gate, float* k_cache, float* v_cache,
    void* k_cache_f16, void* v_cache_f16, float* out_context,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, hipStream_t stream,
    std::span<float> scratch, const detail::FlintKernelPolicy* policy,
    std::size_t layer_base) {
  const std::size_t row_scratch =
      detail::DecodeAttentionScratchElements(num_heads, head_dim);
  float* const split_k_scratch =
      scratch.size() >= row_scratch ? scratch.data() : nullptr;
  // F-D1 policy gate: split-K and online carry no sinks/window; a flint
  // policy takes the per-row baseline route below.
  if (policy == nullptr && batch_size > 1 &&
      scratch.size() / batch_size >= row_scratch &&
      split_k_scratch != nullptr &&
      detail::IsSplitKDecodeAttentionSupported(
          static_cast<std::size_t>(start_pos) + 1, num_heads, num_kv_heads,
          head_dim)) {
    if ((k_cache == nullptr || v_cache == nullptr) &&
        LaunchQwenWmmaDecodeAttention(q, gate, k_cache_f16, v_cache_f16,
                                      out_context, layer_idx, start_pos,
                                      batch_size, max_context, num_heads,
                                      num_kv_heads, head_dim, stream, scratch))
      return;
    const auto splits = detail::SelectDecodeAttentionSplitCount(
        static_cast<std::size_t>(start_pos) + 1);
    // Keep a partition's KV resident while visiting every query row. With the
    // row as the slow grid dimension, each row rereads the entire long cache.
    const dim3 grid(num_heads, static_cast<unsigned>(batch_size), splits);
    if (k_cache != nullptr && v_cache != nullptr) {
      QwenDecodeSplitKAttentionPartialsKernel<<<grid, 32, 0, stream>>>(
          q, k_cache, v_cache, split_k_scratch, layer_idx, start_pos,
          max_context, num_heads, num_kv_heads, splits);
    } else {
      LaunchSplitKAttentionHalfPartials(
          q, static_cast<const __half*>(k_cache_f16),
          static_cast<const __half*>(v_cache_f16), split_k_scratch, layer_idx,
          start_pos, static_cast<unsigned>(batch_size), max_context, num_heads,
          num_kv_heads, splits, stream);
    }
    QwenDecodeSplitKAttentionReduceKernel<<<
        dim3(num_heads, static_cast<unsigned>(batch_size)), 32, 0, stream>>>(
        gate, split_k_scratch, out_context, num_heads, splits);
    return;
  }
  // Each query keeps the scalar decode reduction and its own causal endpoint.
  // Without split-K scratch, online attention batches any causal depth.
  // Crossing the split-K threshold retains the per-row route when scratch
  // is available but insufficient to hold all query rows.
  if (policy == nullptr && batch_size > 1 && head_dim == 256 &&
      num_kv_heads > 0 && num_heads % num_kv_heads == 0 &&
      (split_k_scratch == nullptr ||
       static_cast<std::size_t>(start_pos) + batch_size <
           detail::kSplitKDecodeAttentionMinContext)) {
    const dim3 grid(num_heads, static_cast<unsigned>(batch_size));
    if (k_cache != nullptr && v_cache != nullptr) {
      QwenDecodeOnlineAttentionKernel<<<grid, 32, 0, stream>>>(
          q, gate, k_cache, v_cache, out_context, layer_idx, start_pos,
          max_context, num_heads, num_kv_heads);
    } else {
      QwenDecodeOnlineAttentionHalfKernel<<<grid, 32, 0, stream>>>(
          q, gate, static_cast<const __half*>(k_cache_f16),
          static_cast<const __half*>(v_cache_f16), out_context, layer_idx,
          start_pos, max_context, num_heads, num_kv_heads);
    }
    return;
  }
  const std::size_t width = static_cast<std::size_t>(num_heads) * head_dim;
  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchAttention(
        q + row * width, nullptr, nullptr,
        gate == nullptr ? nullptr : gate + row * width, k_cache, v_cache,
        k_cache_f16, v_cache_f16, out_context + row * width, layer_idx,
        start_pos + static_cast<std::uint32_t>(row), max_context, num_heads,
        num_kv_heads, head_dim, stream, split_k_scratch, true, policy,
        layer_base);
  }
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
