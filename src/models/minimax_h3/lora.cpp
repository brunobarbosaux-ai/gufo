#include "src/models/minimax_h3/lora.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>

namespace gufo::minimax_h3 {
namespace {

constexpr std::string_view kPrefixes[] = {
    "diffusion_model.",
    "base_model.model.",
    "transformer.",
};

constexpr std::string_view kDitBlockModules[] = {
    "attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2", "adaln_proj.linear",
};

constexpr std::string_view kRefinerBlockModules[] = {
    "attn.qkv_proj",
    "attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
};

constexpr std::string_view kGlobalModules[] = {
    "final_layer.adaln_proj.linear",
};

lora::Schema BuildMinimaxH3Schema(const ModelInventory& inventory) {
  const auto base = [&inventory](std::string_view name) -> std::vector<int> {
    const TensorDescriptor* desc = inventory.FindTensor(name);
    if (desc == nullptr) {
      return {};
    }
    std::vector<int> shape;
    shape.reserve(desc->shape.size());
    for (const std::int64_t dim : desc->shape) {
      shape.push_back(static_cast<int>(dim));
    }
    return shape;
  };
  return BuildLoraSchema(base);
}

}  // namespace

lora::Schema BuildLoraSchema(const BaseShape& base) {
  lora::Schema schema;
  schema.base = base;
  schema.prefixes.assign(std::begin(kPrefixes), std::end(kPrefixes));

  const auto whole = [](const std::string& module) {
    return std::vector<lora::Slice>{{module + ".weight"}};
  };

  // Diffusers-format names for the same targets. The fused qkv is
  // [query; key; value] and the fused fc1 is [gate; up] (dit_ops.hip.hpp),
  // while a diffusers SwiGLU module stores [value; gate], so both split one
  // base tensor into row slices and the fc1 halves land swapped.
  const auto diffusers = [&schema, &whole](const std::string& native,
                                           const std::string& name) {
    const std::string qkv = native + "attn.qkv_proj.weight";
    const std::vector<int> shape = schema.base(qkv);
    const int rows = shape.empty() ? 0 : shape[0] / 3;
    const auto part = [&qkv, rows](int base_row) {
      return std::vector<lora::Slice>{
          lora::Slice{.target = qkv, .base_row = base_row, .rows = rows}};
    };
    schema.modules.emplace(name + "attn.to_q", part(0));
    schema.modules.emplace(name + "attn.to_k", part(rows));
    schema.modules.emplace(name + "attn.to_v", part(2 * rows));
    schema.modules.emplace(name + "attn.to_out.0",
                           whole(native + "attn.out_proj"));

    // Slices are listed in file-row order, so the file's first half (the
    // value/up delta) is the first slice and lands past the base gate half.
    const std::string fc1 = native + "mlp.fc1.weight";
    const std::vector<int> fc1_shape = schema.base(fc1);
    const int fc1_rows = fc1_shape.empty() ? 0 : fc1_shape[0] / 2;
    schema.modules.emplace(
        name + "ff.net.0.proj",
        std::vector<lora::Slice>{
            lora::Slice{.target = fc1, .base_row = fc1_rows, .rows = fc1_rows},
            lora::Slice{.target = fc1, .base_row = 0, .rows = fc1_rows}});
    schema.modules.emplace(name + "ff.net.2", whole(native + "mlp.fc2"));
  };

  for (int block = 0; block < 50; ++block) {
    const std::string prefix = "blocks." + std::to_string(block) + ".";
    for (const std::string_view mod : kDitBlockModules) {
      const std::string full = prefix + std::string(mod);
      schema.modules.emplace(full, whole(full));
    }
    diffusers(prefix, "transformer_blocks." + std::to_string(block) + ".");
  }
  for (int block = 0; block < 2; ++block) {
    const std::string prefix =
        "token_refiner.blocks." + std::to_string(block) + ".";
    for (const std::string_view mod : kRefinerBlockModules) {
      const std::string full = prefix + std::string(mod);
      schema.modules.emplace(full, whole(full));
    }
    diffusers(prefix,
              "token_refiner.refiner_blocks." + std::to_string(block) + ".");
  }
  for (const std::string_view mod : kGlobalModules) {
    const std::string full(mod);
    schema.modules.emplace(full, whole(full));
  }

  schema.unknown = [](std::string_view module) -> std::string {
    return "not a supported MiniMax H3 transformer module: " +
           std::string(module);
  };
  return schema;
}

std::optional<LoraSpec> ParseLoraSpec(std::string_view spec,
                                      std::string* error) {
  if (spec.empty()) {
    if (error != nullptr) {
      *error = "empty --lora specification";
    }
    return std::nullopt;
  }
  std::string_view path_part = spec;
  float strength = 1.0F;
  const std::size_t colon = spec.rfind(':');
  if (colon != std::string_view::npos && colon > 0 && colon + 1 < spec.size()) {
    const std::string tail(spec.substr(colon + 1));
    char* end = nullptr;
    const float parsed = std::strtof(tail.c_str(), &end);
    if (end != tail.c_str() && *end == '\0' && std::isfinite(parsed)) {
      const std::filesystem::path whole_path{std::string(spec)};
      if (!std::filesystem::exists(whole_path)) {
        path_part = spec.substr(0, colon);
        strength = parsed;
      }
    }
  }
  if (path_part.empty()) {
    if (error != nullptr) {
      *error = "missing LoRA file path in --lora specification";
    }
    return std::nullopt;
  }
  return LoraSpec{
      .path = std::filesystem::path(std::string(path_part)),
      .strength = strength,
  };
}

std::optional<LoraSet> LoraSet::Load(const ModelInventory& inventory,
                                     const std::vector<LoraSpec>& specs,
                                     std::string* error) {
  LoraSet set;
  if (specs.empty()) {
    return set;
  }
  const lora::Schema schema = BuildMinimaxH3Schema(inventory);
  try {
    set.adapters_.reserve(specs.size());
    for (const LoraSpec& spec : specs) {
      auto adapter = std::make_unique<lora::Adapter>(spec.path, schema);
      for (const lora::Patch& patch : adapter->patches()) {
        set.by_tensor_[patch.target].push_back(
            lora::Term{.patch = &patch, .strength = spec.strength});
      }
      set.adapters_.push_back(std::move(adapter));
    }
  } catch (const std::exception& exc) {
    if (error != nullptr) {
      *error = std::string("failed to load MiniMax H3 LoRA: ") + exc.what();
    }
    return std::nullopt;
  }
  return set;
}

const std::vector<lora::Term>* LoraSet::TermsFor(
    std::string_view tensor_name) const noexcept {
  const auto it = by_tensor_.find(std::string(tensor_name));
  if (it == by_tensor_.end()) {
    return nullptr;
  }
  return &it->second;
}

}  // namespace gufo::minimax_h3
