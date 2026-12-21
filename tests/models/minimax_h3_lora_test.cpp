// Row order of the MiniMax H3 LoRA schema. Gufo's fused mlp.fc1 is
// [gate; up] (SwiGluKernel in dit_ops.hip.hpp) while a diffusers SwiGLU
// module stores [value; gate], so ff.net.0.proj needs two row slices that
// land swapped and are listed in file-row order.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/lora.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

using gufo::lora::Adapter;
using gufo::lora::Schema;
using gufo::lora::Slice;
using gufo::minimax_h3::BaseShape;
using gufo::minimax_h3::BuildLoraSchema;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

// A small base: every fused qkv is [24, 8] (three [8, 8] thirds) and every
// fused fc1 is [16, 8] (two [8, 8] halves), so each expected row number is a
// multiple of 8 and no half can hide behind a rounding.
const BaseShape Base = [](std::string_view name) -> std::vector<int> {
  if (name.ends_with(".attn.qkv_proj.weight"))
    return {24, 8};
  if (name.ends_with(".mlp.fc1.weight"))
    return {16, 8};
  if (name.ends_with(".mlp.fc2.weight"))
    return {8, 16};
  if (name.ends_with(".attn.out_proj.weight"))
    return {8, 24};
  return {};
};

struct Tensor {
  std::string name;
  std::vector<int> shape;
  std::vector<float> values;
};

std::vector<float> Values(std::size_t count, int salt) {
  std::vector<float> values(count);
  for (std::size_t index = 0; index < count; ++index)
    values[index] =
        static_cast<float>((index * 7 + salt) % 13) - 6.0F + 0.125F * salt;
  return values;
}

// Tiny F32 safetensors writer.
std::filesystem::path Write(const std::filesystem::path& directory,
                            const std::string& file,
                            const std::vector<Tensor>& tensors) {
  std::string header = "{", payload;
  for (const Tensor& tensor : tensors) {
    const std::size_t begin = payload.size();
    for (const float value : tensor.values)
      payload.append(reinterpret_cast<const char*>(&value), sizeof(value));
    if (header.size() > 1)
      header += ",";
    header += "\"" + tensor.name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (std::size_t dimension = 0; dimension < tensor.shape.size();
         ++dimension)
      header +=
          (dimension ? "," : "") + std::to_string(tensor.shape[dimension]);
    header += "],\"data_offsets\":[" + std::to_string(begin) + "," +
              std::to_string(payload.size()) + "]}";
  }
  header += "}";
  const std::filesystem::path path = directory / file;
  std::ofstream output(path, std::ios::binary);
  const std::uint64_t length = header.size();
  output.write(reinterpret_cast<const char*>(&length), sizeof(length));
  output << header << payload;
  return path;
}

void TestFusedRowOrder() {
  const Schema schema = BuildLoraSchema(Base);

  // The file's first half is the value/up delta and lands past the base gate
  // half; its second half is the gate delta and lands on the base gate rows.
  const auto halves = [&schema](std::string_view module,
                                std::string_view target) {
    const auto found = schema.modules.find(module);
    Expect(found != schema.modules.end(),
           std::string(module) + " is mapped onto a base tensor");
    const std::vector<Slice>& slices = found->second;
    Expect(slices.size() == 2,
           std::string(module) + " splits one fused tensor into two slices");
    Expect(slices[0].target == target && slices[0].base_row == 8 &&
               slices[0].rows == 8,
           std::string(module) + " first slice is the file's value half");
    Expect(slices[1].target == target && slices[1].base_row == 0 &&
               slices[1].rows == 8,
           std::string(module) + " second slice is the file's gate half");
  };
  halves("transformer_blocks.0.ff.net.0.proj", "blocks.0.mlp.fc1.weight");
  halves("transformer_blocks.49.ff.net.0.proj", "blocks.49.mlp.fc1.weight");
  // The token refiner maps through the same diffusers lambda.
  halves("token_refiner.refiner_blocks.0.ff.net.0.proj",
         "token_refiner.blocks.0.mlp.fc1.weight");
  halves("token_refiner.refiner_blocks.1.ff.net.0.proj",
         "token_refiner.blocks.1.mlp.fc1.weight");

  // The q/k/v trio still splits the fused qkv into thirds, and the unfused
  // projections stay whole.
  const auto rows = [&schema](std::string_view module, int base_row) {
    const auto found = schema.modules.find(module);
    Expect(
        found != schema.modules.end() && found->second.size() == 1 &&
            found->second[0].base_row == base_row && found->second[0].rows == 8,
        std::string(module) + " patches qkv rows " + std::to_string(base_row));
  };
  rows("transformer_blocks.0.attn.to_q", 0);
  rows("transformer_blocks.0.attn.to_k", 8);
  rows("transformer_blocks.0.attn.to_v", 16);
  const auto whole = [&schema](std::string_view module,
                               std::string_view target) {
    const auto found = schema.modules.find(module);
    Expect(found != schema.modules.end() && found->second.size() == 1 &&
               found->second[0].target == target &&
               found->second[0].base_row == 0 && found->second[0].rows == 0,
           std::string(module) + " patches all of " + std::string(target));
  };
  whole("transformer_blocks.0.ff.net.2", "blocks.0.mlp.fc2.weight");
  whole("token_refiner.refiner_blocks.0.ff.net.2",
        "token_refiner.blocks.0.mlp.fc2.weight");
}

void TestAdapterRowOrder(const std::filesystem::path& directory) {
  const Schema schema = BuildLoraSchema(Base);
  // A diffusers ff.net.0.proj pair: lora_A is [rank, in] and lora_B is
  // [2 * 8, rank], the two halves of the fused fc1 in file order.
  const std::filesystem::path path =
      Write(directory, "ff.safetensors",
            {{"transformer_blocks.0.ff.net.0.proj.lora_A.weight",
              {2, 8},
              Values(16, 1)},
             {"transformer_blocks.0.ff.net.0.proj.lora_B.weight",
              {16, 2},
              Values(32, 2)}});
  const Adapter adapter(path, schema);
  Expect(adapter.format() == "peft+proj",
         "ff.net.0.proj is read as one fused projection");
  const auto& patches = adapter.patches();
  Expect(patches.size() == 2, "one patch per fc1 half");
  // Patches are sorted by target then base row, so the gate half comes first.
  Expect(patches[0].target == "blocks.0.mlp.fc1.weight" &&
             patches[0].base_row == 0 && patches[0].rows == 8 &&
             patches[0].first_row == 8 && patches[0].cols == 8 &&
             patches[0].rank == 2,
         "the file's gate half patches the base gate rows");
  Expect(patches[1].base_row == 8 && patches[1].rows == 8 &&
             patches[1].first_row == 0 && patches[1].cols == 8,
         "the file's value half patches the base value rows");
}

}  // namespace

int main() {
  TemporaryDirectory temporary("gufo-h3-lora");
  TestFusedRowOrder();
  TestAdapterRowOrder(temporary.path());
  std::cout << "MiniMax H3 LoRA row-order tests passed.\n";
  return 0;
}
