#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/flint_gpu_model.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <numeric>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/detail/weight_regions.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "src/models/qwen/hip/ops/moe.hpp"

namespace gufo::hip {

FlintGpuModel::FlintGpuModel(std::shared_ptr<const core::GgufReader> reader,
                             models::FlintModelWeights weights,
                             std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
                             std::vector<QwenGpuWeightRegion> weight_regions)
    : reader_(std::move(reader)),
      weights_(std::move(weights)),
      tokenizer_(std::move(tokenizer)),
      weight_regions_(std::move(weight_regions)) {}

FlintGpuModel::~FlintGpuModel() {
  detail::ReleaseWeightRegions(weight_regions_);
}

std::size_t FlintGpuModel::GetResidentBytes() const noexcept {
  std::size_t total = 0;
  for (const auto& region : weight_regions_) {
    if (region.size > std::numeric_limits<std::size_t>::max() - total) {
      return std::numeric_limits<std::size_t>::max();
    }
    total += region.size;
  }
  return total;
}

std::shared_ptr<const FlintGpuModel> FlintGpuModel::CreateFromGguf(
    std::shared_ptr<const core::GgufReader> reader, std::string* error_msg) {
  if (reader == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "GGUF reader must not be null";
    }
    return nullptr;
  }

  auto weights_opt = models::FlintModelWeights::LoadFromGguf(*reader, error_msg);
  if (!weights_opt.has_value()) {
    return nullptr;
  }

  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(*reader, error_msg);
  if (!tokenizer)
    return nullptr;

  std::vector<QwenGpuWeightRegion> weight_regions;
  if (!detail::CreateWeightRegions(*reader, weight_regions, error_msg)) {
    return nullptr;
  }

  const auto remap = [&](models::QwenTensorRef& tensor) {
    return detail::RemapTensor(tensor, weight_regions);
  };
  bool remapped = remap(weights_opt->token_embd) &&
                  remap(weights_opt->output_norm) && remap(weights_opt->output);
  for (auto& layer : weights_opt->layers) {
    remapped = remapped && remap(layer.attn_norm) && remap(layer.attn_q) &&
               remap(layer.attn_k) && remap(layer.attn_v) &&
               remap(layer.attn_output) && remap(layer.attn_q_norm) &&
               remap(layer.attn_k_norm) && remap(layer.attn_sinks) &&
               remap(layer.ffn_norm) && remap(layer.ffn_gate) &&
               remap(layer.ffn_up) && remap(layer.ffn_down) &&
               remap(layer.ffn_gate_inp) && remap(layer.ffn_gate_exps) &&
               remap(layer.ffn_up_exps) && remap(layer.ffn_down_exps) &&
               remap(layer.ffn_gate_shexp) && remap(layer.ffn_up_shexp) &&
               remap(layer.ffn_down_shexp);
  }
  if (!remapped) {
    detail::ReleaseWeightRegions(weight_regions);
    if (error_msg != nullptr) {
      *error_msg = "A flint tensor does not belong to any mapped GGUF shard";
    }
    return nullptr;
  }

  std::shared_ptr<const tokenization::QwenTokenizer> shared_tokenizer(
      std::move(tokenizer));
  return std::make_shared<const FlintGpuModel>(
      std::move(reader), std::move(*weights_opt), std::move(shared_tokenizer),
      std::move(weight_regions));
}

namespace {

[[nodiscard]] std::uint32_t FlintKvLayerRows(
    const core::ModelConfig& config, std::uint32_t max_context,
    std::uint32_t layer) noexcept {
  if (config.IsWindowedLayer(layer) && config.sliding_window != 0) {
    // F-I2 ring: the row modulus must hold a full prefill chunk plus the
    // previous window, so the bulk chunk write cannot collide with the keys
    // the chunk's first query still needs (the write kernel is unordered).
    const std::size_t ring =
        static_cast<std::size_t>(config.sliding_window) +
        kFlintPrefillBatchCapacity;
    const std::size_t capped = std::min<std::size_t>(max_context, ring);
    if (capped >= max_context) {
      // The ring covers the whole context: no wrap, index directly.
      return max_context;
    }
    // Round the ring up to a power of two so the kernels wrap with a mask
    // instead of a runtime divide (the F-J4 decode regression: a modulo per
    // key access in the windowed-layer attention loops).
    std::size_t pow2 = 1;
    while (pow2 < capped) {
      pow2 <<= 1;
    }
    if (pow2 >= max_context) {
      return max_context;
    }
    return static_cast<std::uint32_t>(pow2);
  }
  return max_context;
}

/// F-I2 ring cache: fills `base` with the per-layer element offset of each
/// layer's KV plane (K and V share it) and `rows` with the per-layer row
/// count, and returns the total plane element count. Windowed layers hold
/// `min(max_context, sliding_window + prefill chunk)` rows, global layers
/// `max_context`.
[[nodiscard]] std::size_t FlintArenaPlaneElements(
    const core::ModelConfig& config, std::uint32_t max_context,
    std::vector<std::size_t>* base, std::vector<std::uint32_t>* rows) {
  const std::size_t kv_heads = config.num_key_value_heads;
  const std::size_t head_dim = config.head_dim;
  std::size_t offset = 0;
  base->resize(config.num_layers);
  rows->resize(config.num_layers);
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const std::uint32_t r = FlintKvLayerRows(config, max_context, l);
    (*rows)[l] = r;
    (*base)[l] = offset;
    offset += kv_heads * r * head_dim;
  }
  return offset;
}

/// FNV-1a over each layer's (windowed flag, row modulus). Captures the ring
/// pattern and the row math in one value.
[[nodiscard]] std::uint64_t FlintKvRowsChecksum(
    const core::ModelConfig& config,
    const std::vector<std::uint32_t>& rows) noexcept {
  constexpr std::uint64_t kOffset = 14695981039346656037ULL;
  constexpr std::uint64_t kPrime = 1099511628211ULL;
  std::uint64_t h = kOffset;
  auto mix = [&h](std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= (v >> (8 * i)) & 0xffU;
      h *= kPrime;
    }
  };
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    mix(config.IsWindowedLayer(l) ? 1U : 0U);
    mix(rows[l]);
  }
  return h;
}

/// Tiled Q8_1 activation bytes (prefill_quant_gemm's layout: 16-token tiles of
/// 576-byte K blocks with the fp32 scales inline) PLUS the fp32 activation-sum
/// sidecar the quantizer writes behind the tiled payload. Mirrored here
/// because that header carries device code and cannot be included from a host
/// unit. (The sidecar is easy to miss: only the Q4_K/Q5_K GEMMs read it, but
/// the quantizer always writes it.)
[[nodiscard]] std::size_t FlintQ8ActBytes(std::size_t batch,
                                          std::size_t k) noexcept {
  constexpr std::size_t kTileTokens = 16;
  constexpr std::size_t kTileBytes = 576;
  constexpr std::size_t kSumTileBytes = kTileTokens * sizeof(float);
  const std::size_t tiles = (batch + kTileTokens - 1) / kTileTokens;
  return tiles * (k / 32) * (kTileBytes + kSumTileBytes);
}

}  // namespace

FlintKvWindowClass FlintGpuArena::WindowClass() const noexcept {
  return FlintKvWindowClass{
      .sliding_window = config_.sliding_window,
      .num_layers = config_.num_layers,
      .max_context = max_context_,
      .rows_checksum = FlintKvRowsChecksum(config_, kv_layer_rows_),
  };
}

FlintGpuArena::FlintGpuArena(const core::ModelConfig& config,
                             std::uint32_t max_context,
                             std::span<const std::uint32_t> target_layer_ids)
    : config_(config), max_context_(max_context) {
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t attention_size =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t max_ff = std::max<std::size_t>(
      config.intermediate_size,
      std::max<std::size_t>(config.expert_feed_forward_length,
                            config.expert_shared_feed_forward_length));
  // f16 KV planes (8.12, default ON): one token-major f16 pair is the only
  // KV storage (the fork's kFp16 model) — half the global-layer read bytes
  // and ~4 GB less arena at -c 65536 on Flint-40B. GUFO_FLINT_KV_F32=1 opts
  // back to fp32-only planes as a debug/A-B mode (head-major, snapshots
  // carry fp32). The old fp32+f16 twin mode is gone: single-plane keeps
  // writers, readers, snapshots and restore in one consistent layout.
  static const bool kv_f32_debug = [] {
    const char* v = std::getenv("GUFO_FLINT_KV_F32");
    return v != nullptr && v[0] == '1';
  }();
  const std::size_t plane =
      FlintArenaPlaneElements(config, max_context, &kv_layer_base_,
                              &kv_layer_rows_);
  kv_plane_elements_ = plane;

  // DFlash-2 target-layer taps (7.7): the decode step captures one residual
  // row per tap, the prefill captures one per (row, tap). Both buffers are
  // null when no taps are requested, so the non-DFlash paths are unchanged.
  target_layer_ids_.assign(target_layer_ids.begin(), target_layer_ids.end());
  const std::size_t target_layer_count = target_layer_ids_.size();

  // Split-KV decode scratch (GUFO_FLINT_ATTN_SPLITKV, default ON): sized
  // from max_context so the graph-captured launch never reallocates. Set
  // GUFO_FLINT_ATTN_SPLITKV=0 to skip the allocation and the route.
  static const bool attn_splitkv_enabled = [] {
    const char* v = std::getenv("GUFO_FLINT_ATTN_SPLITKV");
    return v == nullptr || v[0] != '0';
  }();
  const std::size_t splitkv_floats =
      attn_splitkv_enabled
          ? FlintDecodeSplitKvScratchElements(max_context,
                                              config.num_attention_heads,
                                              config.head_dim)
          : 0;

  const std::size_t scratch_floats =
      hidden_size * 5 +  // hidden, normed, attn_proj, expert_out, mlp_out
      attention_size * 2 +  // q, attn_out
      kv_size * 2 +  // k, v
      max_ff * 2 +  // act, act_gate
      config.expert_count +  // router logits
      8 +  // expert weights (legacy readback)
      config.expert_count + 1 +  // expert weights full (F-J1 fused)
      (static_cast<std::size_t>(config.expert_count) *
           config.expert_feed_forward_length +
       config.expert_shared_feed_forward_length) +  // act_moe (F-J1 fused)
      config.vocab_size +  // logits
      plane * 2 +  // block reserved (fp32 planes unused in f16 mode; kept for layout parity)
      target_layer_count * hidden_size +  // DFlash-2 decode capture
      splitkv_floats;  // split-KV attention scratch (flag-gated)
  scratch_bytes_ = scratch_floats * sizeof(float) +
                   8 * sizeof(std::uint32_t);  // selected experts

  // One device block for the float scratch; the two small integer buffers
  // and the stream are allocated separately.
  float* block = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&block),
                      scratch_floats * sizeof(float)));
  std::size_t offset = 0;
  auto alloc = [&](std::size_t floats) -> float* {
    float* out = block + offset;
    offset += floats;
    return out;
  };
  buffers_.hidden = alloc(hidden_size);
  buffers_.normed = alloc(hidden_size);
  buffers_.q = alloc(attention_size);
  buffers_.k = alloc(kv_size);
  buffers_.v = alloc(kv_size);
  buffers_.attn_out = alloc(attention_size);
  buffers_.attn_proj = alloc(hidden_size);
  buffers_.act = alloc(max_ff);
  buffers_.act_gate = alloc(max_ff);
  buffers_.expert_out = alloc(hidden_size);
  buffers_.mlp_out = alloc(hidden_size);
  buffers_.router_logits = alloc(config.expert_count);
  buffers_.expert_weights_full = alloc(config.expert_count + 1);
  buffers_.act_moe = alloc(
      static_cast<std::size_t>(config.expert_count) *
          config.expert_feed_forward_length +
      config.expert_shared_feed_forward_length);
  buffers_.logits = alloc(config.vocab_size);
  // f16 default: the fp32 planes are not storage at all — the block still
  // reserves their room (layout parity with the pre-8.12 scratch map), but
  // the pointers stay null so no reader can fall back to a plane nobody
  // writes. GUFO_FLINT_KV_F32=1 keeps the fp32 pair as the only plane.
  if (kv_f32_debug) {
    buffers_.k_cache = alloc(plane);
    buffers_.v_cache = alloc(plane);
  } else {
    buffers_.k_cache = nullptr;
    buffers_.v_cache = nullptr;
    (void)alloc(plane * 2);  // reserved, unused
  }
  if (target_layer_count != 0) {
    buffers_.target_layer_features = alloc(target_layer_count * hidden_size);
    buffers_.target_layer_ids = target_layer_ids_.data();
    buffers_.target_layer_count = target_layer_count;
  }
  if (kv_f32_debug) {
    // fp32 debug mode: fp32 planes only, no f16 pair.
  } else {
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&buffers_.k_cache_f16),
                        plane * sizeof(__half)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&buffers_.v_cache_f16),
                        plane * sizeof(__half)));
    if (std::getenv("GUFO_FLINT_KV_ZERO") != nullptr) {
      HIP_CHECK(hipMemset(buffers_.k_cache_f16, 0, plane * sizeof(__half)));
      HIP_CHECK(hipMemset(buffers_.v_cache_f16, 0, plane * sizeof(__half)));
    }
  }
  if (splitkv_floats != 0) {
    buffers_.attn_splitkv_scratch = alloc(splitkv_floats);
  }
  buffers_.expert_weights = alloc(8);
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&buffers_.selected),
                      8 * sizeof(std::uint32_t)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&buffers_.d_out_token),
                      sizeof(std::uint32_t)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&buffers_.expert_job_list),
                      gufo::hip::kFlintMoeMaxJobs * sizeof(int)));
  buffers_.moe_partials = alloc(gufo::hip::kFlintMoeMaxJobs * hidden_size);
  buffers_.max_context = max_context;
  buffers_.kv_layer_base = kv_layer_base_.data();
  buffers_.kv_layer_rows = kv_layer_rows_.data();
  HIP_CHECK(hipStreamCreate(&buffers_.stream));

  // --- chunked-prefill scratch (F-L4) -------------------------------------
  // One block for every f32 row buffer, one block for the integer slot
  // tables, and a tiled Q8_1 staging buffer sized for the widest projection
  // input (the 6144-wide dense FFN rows). The chunk path owns these; the
  // batch-1 decode buffers above stay untouched so a decode step can follow a
  // chunk immediately.
  const std::size_t cap = kFlintPrefillBatchCapacity;
  const std::size_t used = config.expert_used_count;
  const std::size_t slots =
      kFlintPrefillSlotCapacity(cap, used, config.expert_count);
  const std::size_t tiles = slots / 16;  // host bound on the tile table
  const std::size_t ffn_act = std::max<std::size_t>(
      config.intermediate_size, config.expert_shared_feed_forward_length);
  const std::size_t prefill_floats =
      cap * (hidden_size * 5 + attention_size * 2 + kv_size * 2 +
             ffn_act * 2 + config.expert_count + used) +
      slots * (1 + config.expert_feed_forward_length * 2 + hidden_size) +
      kFlintVerifyMaxTokens * config.vocab_size +
      cap * target_layer_count * hidden_size;  // DFlash-2 prefill capture
  const std::size_t prefill_ints =
      cap +  // d_tokens staging
      cap * used +  // selected
      config.expert_count * 3 + 1 +  // counts, cursors, offsets
      slots * 2 +                    // slot_tokens, token_slots
      tiles * 2 + 1 +                // tile_expert, tile_slot0, tile_count
      kFlintVerifyMaxTokens;         // verify_tokens

  float* prefill_block = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&prefill_block),
                      prefill_floats * sizeof(float)));
  std::size_t prefill_offset = 0;
  auto prefill_alloc = [&](std::size_t floats) -> float* {
    float* out = prefill_block + prefill_offset;
    prefill_offset += floats;
    return out;
  };
  prefill_.batch_capacity = cap;
  prefill_.slot_capacity = slots;
  prefill_.hidden = prefill_alloc(cap * hidden_size);
  prefill_.normed = prefill_alloc(cap * hidden_size);
  prefill_.attn_proj = prefill_alloc(cap * hidden_size);
  prefill_.mlp_out = prefill_alloc(cap * hidden_size);
  prefill_.shared_out = prefill_alloc(cap * hidden_size);
  prefill_.q = prefill_alloc(cap * attention_size);
  prefill_.attn_out = prefill_alloc(cap * attention_size);
  prefill_.k = prefill_alloc(cap * kv_size);
  prefill_.v = prefill_alloc(cap * kv_size);
  prefill_.ffn_gate = prefill_alloc(cap * ffn_act);
  prefill_.ffn_up = prefill_alloc(cap * ffn_act);
  prefill_.router_logits = prefill_alloc(cap * config.expert_count);
  prefill_.sel_weights = prefill_alloc(cap * used);
  prefill_.slot_weights = prefill_alloc(slots);
  prefill_.act_slots = prefill_alloc(slots * config.expert_feed_forward_length);
  prefill_.up_slots = prefill_alloc(slots * config.expert_feed_forward_length);
  prefill_.down_slots = prefill_alloc(slots * hidden_size);
  prefill_.verify_logits = prefill_alloc(kFlintVerifyMaxTokens * config.vocab_size);
  if (target_layer_count != 0) {
    prefill_.target_layer_features =
        prefill_alloc(cap * target_layer_count * hidden_size);
    prefill_.target_layer_ids = target_layer_ids_.data();
    prefill_.target_layer_count = target_layer_count;
  }

  int* prefill_int_block = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&prefill_int_block),
                      prefill_ints * sizeof(int)));
  int* int_cursor = prefill_int_block;
  prefill_.d_tokens = reinterpret_cast<std::uint32_t*>(int_cursor);
  int_cursor += cap;
  prefill_.selected = reinterpret_cast<std::uint32_t*>(int_cursor);
  int_cursor += cap * used;
  prefill_.expert_counts = int_cursor;
  int_cursor += config.expert_count;
  prefill_.expert_cursors = int_cursor;
  int_cursor += config.expert_count;
  prefill_.expert_offsets = int_cursor;
  int_cursor += config.expert_count + 1;
  prefill_.slot_tokens = int_cursor;
  int_cursor += slots;
  prefill_.token_slots = int_cursor;
  int_cursor += slots;
  prefill_.tile_expert = int_cursor;
  int_cursor += tiles;
  prefill_.tile_slot0 = int_cursor;
  int_cursor += tiles;
  prefill_.tile_count = int_cursor;
  int_cursor += 1;
  prefill_.verify_tokens = reinterpret_cast<std::uint32_t*>(int_cursor);
  int_cursor += kFlintVerifyMaxTokens;

  const std::size_t q8_k = std::max<std::size_t>(
      std::max<std::size_t>(hidden_size, attention_size), ffn_act);
  const std::size_t expert_ff = config.expert_feed_forward_length;
  HIP_CHECK(hipMalloc(&prefill_.q8_act, FlintQ8ActBytes(cap, q8_k)));
  HIP_CHECK(hipMalloc(&prefill_.q8_normed, FlintQ8ActBytes(cap, hidden_size)));
  HIP_CHECK(hipMalloc(&prefill_.slot_q8, FlintQ8ActBytes(slots, hidden_size)));
  HIP_CHECK(hipMalloc(&prefill_.act_q8, FlintQ8ActBytes(slots, expert_ff)));
  // F16 grouped route (P1): fp16 slot rows of the normed input and the
  // pre-scaled SwiGLU output.
  HIP_CHECK(hipMalloc(&prefill_.slot_h,
                      slots * hidden_size * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&prefill_.act_h,
                      slots * expert_ff * sizeof(std::uint16_t)));

  scratch_bytes_ += prefill_floats * sizeof(float) +
                    prefill_ints * sizeof(int) +
                    FlintQ8ActBytes(cap, q8_k) +
                    FlintQ8ActBytes(cap, hidden_size) +
                    FlintQ8ActBytes(slots, hidden_size) +
                    FlintQ8ActBytes(slots, expert_ff) +
                    slots * hidden_size * sizeof(std::uint16_t) +
                    slots * expert_ff * sizeof(std::uint16_t);
}

FlintGpuArena::~FlintGpuArena() { FreeAll(); }

FlintGpuArena::FlintGpuArena(FlintGpuArena&& other) noexcept
    : config_(other.config_),
      max_context_(other.max_context_),
      scratch_bytes_(other.scratch_bytes_),
      kv_layer_base_(std::move(other.kv_layer_base_)),
      kv_layer_rows_(std::move(other.kv_layer_rows_)),
      kv_plane_elements_(other.kv_plane_elements_),
      target_layer_ids_(std::move(other.target_layer_ids_)),
      buffers_(other.buffers_),
      prefill_(other.prefill_) {
  buffers_.kv_layer_base = kv_layer_base_.data();
  buffers_.kv_layer_rows = kv_layer_rows_.data();
  buffers_.target_layer_ids = target_layer_ids_.data();
  prefill_.target_layer_ids = target_layer_ids_.data();
  other.scratch_bytes_ = 0;
  other.kv_plane_elements_ = 0;
  other.buffers_ = {};
  other.prefill_ = {};
  // Graph execs are captured on (and reference) this arena's stream and
  // buffers; they never survive a move — the destination re-captures.
  other.graph_state_.Release();
}

FlintGpuArena& FlintGpuArena::operator=(FlintGpuArena&& other) noexcept {
  if (this != &other) {
    FreeAll();
    config_ = other.config_;
    max_context_ = other.max_context_;
    scratch_bytes_ = other.scratch_bytes_;
    kv_layer_base_ = std::move(other.kv_layer_base_);
    kv_layer_rows_ = std::move(other.kv_layer_rows_);
    kv_plane_elements_ = other.kv_plane_elements_;
    target_layer_ids_ = std::move(other.target_layer_ids_);
    buffers_ = other.buffers_;
    buffers_.kv_layer_base = kv_layer_base_.data();
    buffers_.kv_layer_rows = kv_layer_rows_.data();
    buffers_.target_layer_ids = target_layer_ids_.data();
    prefill_ = other.prefill_;
    prefill_.target_layer_ids = target_layer_ids_.data();
    other.scratch_bytes_ = 0;
    other.kv_plane_elements_ = 0;
    other.buffers_ = {};
    other.prefill_ = {};
    other.graph_state_.Release();
  }
  return *this;
}

void FlintGpuArena::FreeAll() noexcept {
  graph_state_.Release();
  if (buffers_.hidden != nullptr) {
    (void)hipFree(buffers_.hidden);
  }
  if (buffers_.selected != nullptr) {
    (void)hipFree(buffers_.selected);
  }
  if (buffers_.d_out_token != nullptr) {
    (void)hipFree(buffers_.d_out_token);
  }
  if (buffers_.expert_job_list != nullptr) {
    (void)hipFree(buffers_.expert_job_list);
  }
  if (buffers_.k_cache_f16 != nullptr) {
    (void)hipFree(buffers_.k_cache_f16);
  }
  if (buffers_.v_cache_f16 != nullptr) {
    (void)hipFree(buffers_.v_cache_f16);
  }
  if (prefill_.hidden != nullptr) {
    (void)hipFree(prefill_.hidden);
  }
  if (prefill_.expert_counts != nullptr) {
    (void)hipFree(prefill_.expert_counts);
  }
  if (prefill_.q8_act != nullptr) {
    (void)hipFree(prefill_.q8_act);
  }
  if (prefill_.q8_normed != nullptr) {
    (void)hipFree(prefill_.q8_normed);
  }
  if (prefill_.slot_q8 != nullptr) {
    (void)hipFree(prefill_.slot_q8);
  }
  if (prefill_.act_q8 != nullptr) {
    (void)hipFree(prefill_.act_q8);
  }
  if (prefill_.slot_h != nullptr) {
    (void)hipFree(prefill_.slot_h);
  }
  if (prefill_.act_h != nullptr) {
    (void)hipFree(prefill_.act_h);
  }
  if (buffers_.stream != nullptr) {
    (void)hipStreamDestroy(buffers_.stream);
  }
  buffers_ = {};
  prefill_ = {};
  scratch_bytes_ = 0;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
