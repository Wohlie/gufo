#include "src/models/qwen_image_21/weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <gufo/ext/mapped_prefetch.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>

namespace gufo::models::qwen_image_21 {
namespace {

std::size_t Integer(const json::Value& value) {
  const double number = value.as_double(-1);
  if (!value.is_number() || !std::isfinite(number) || number < 0 ||
      number > (1ULL << 40) ||
      number != static_cast<double>(static_cast<std::uint64_t>(number)))
    throw std::runtime_error("invalid Qwen-Image integer metadata");
  return static_cast<std::size_t>(number);
}

void Boolean(const json::Value& object, std::string_view key, bool expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_bool() || value->as_bool() != expected)
    throw std::runtime_error("unsupported Qwen-Image configuration: " +
                             std::string(key));
}

void Equal(const json::Value& object, std::string_view key, double expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_number() || value->as_double() != expected)
    throw std::runtime_error("unsupported Qwen-Image configuration: " +
                             std::string(key));
}

void ArrayEqual(const json::Value& object, std::string_view key,
                std::initializer_list<int> expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_array() || value->size() != expected.size())
    throw std::runtime_error("invalid Qwen-Image array: " + std::string(key));
  std::size_t index = 0;
  for (int item : expected) {
    if (Integer(value->items()[index++]) != static_cast<std::size_t>(item))
      throw std::runtime_error("unsupported Qwen-Image array: " +
                               std::string(key));
  }
}

// Consume the exact Comfy component schema. Nothing is exposed under a
// runtime name until its storage type, dimensions and sidecars are checked.
class ComfyViews {
  using Dtype = safetensors::Dtype;
  using Shape = std::initializer_list<std::uint64_t>;
  using Map = std::map<std::string, Weight, std::less<>>;

public:
  ComfyViews(const safetensors::Header& header, const void* data,
             std::uint32_t file, const std::string& prefix, Map& weights)
      : data_(static_cast<const char*>(data)),
        payload_(header.payload_offset),
        file_(file),
        prefix_(prefix),
        weights_(weights) {
    for (const auto& entry : header.tensors)
      if (!entries_.emplace(entry.name, &entry).second)
        throw std::runtime_error("duplicate tensor " + entry.name);
    if (prefix == "text_encoder.")
      Text();
    else if (prefix == "transformer.")
      Transformer();
    else
      Vae();
    if (!entries_.empty())
      throw std::runtime_error("unexpected Comfy tensor " +
                               entries_.begin()->second->name);
    auto metadata = [&](std::string_view key, std::string_view value) {
      return std::any_of(header.metadata.begin(), header.metadata.end(),
                         [&](const auto& pair) {
                           return pair.first == key && pair.second == value;
                         });
    };
    if (!metadata("format", "pt") ||
        (prefix == "vae." &&
         !metadata("modelspec.architecture", "qwen_image_2.1_vae")))
      throw std::runtime_error("invalid Comfy safetensors metadata: " + prefix);
  }

private:
  Weight Take(const std::string& name, Dtype type, Shape shape) {
    const auto it = entries_.find(name);
    if (it == entries_.end())
      throw std::runtime_error("missing Comfy tensor " + name);
    const auto& t = *it->second;
    entries_.erase(it);
    if (t.dtype != type ||
        !std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()))
      throw std::runtime_error("invalid Comfy dtype or shape: " + name);
    Weight w;
    w.shape.assign(t.shape.begin(), t.shape.end());
    w.bf16 = type == Dtype::kBF16;
    w.offset = payload_ + t.begin;
    w.data = data_ + w.offset;
    w.bytes = t.end - t.begin;
    w.file = file_;
    return w;
  }

  void Put(const std::string& name, Weight w) {
    if (!weights_.emplace(prefix_ + name, std::move(w)).second)
      throw std::runtime_error("duplicate tensor " + name);
  }

  void Bf16(const std::string& name, Shape shape,
            const std::string& target = {}) {
    Put(target.empty() ? name : target, Take(name, Dtype::kBF16, shape));
  }

  void Linear(const std::string& name, std::uint64_t rows, std::uint64_t cols,
              const std::string& target = {}) {
    auto w = Take(name + ".weight", Dtype::kI8, {rows, cols});
    const auto scales = Take(name + ".weight_scale", Dtype::kF32, {rows, 1});
    const auto key = name + ".comfy_quant";
    const auto it = entries_.find(key);
    if (it == entries_.end())
      throw std::runtime_error("missing Comfy tensor " + key);
    const auto length = it->second->end - it->second->begin;
    if (length == 0 || length > 1024)
      throw std::runtime_error("invalid Comfy metadata length: " + key);
    auto meta = Take(key, Dtype::kU8, {length});
    try {
      const auto quant = json::parse(
          std::string_view(static_cast<const char*>(meta.data), length));
      if (!quant.is_object() || quant.size() != 3 ||
          quant.member_str("format") != "int8_tensorwise")
        throw std::runtime_error("unsupported Comfy quantization");
      Boolean(quant, "convrot", true);
      Equal(quant, "convrot_groupsize", 256);
    } catch (const std::exception& e) {
      throw std::runtime_error(key + ": " + e.what());
    }
    const auto* bytes = static_cast<const char*>(scales.data);
    for (std::size_t row = 0; row < rows; ++row) {
      float scale;
      std::memcpy(&scale, bytes + row * sizeof(float), sizeof(float));
      if (!std::isfinite(scale) || scale <= 0)
        throw std::runtime_error("invalid " + name + ".weight_scale");
    }
    w.convrot_scales = bytes;
    if (name.ends_with(".gate_up")) {
      const auto base = name.substr(0, name.size() - 7);
      w.shape[0] /= 2;
      w.bytes /= 2;
      Put(base + "gate_layer.weight", w);
      w.offset += w.bytes;
      w.data = data_ + w.offset;
      w.convrot_scales = bytes + w.shape[0] * sizeof(float);
      Put(base + "proj.weight", std::move(w));
    } else {
      Put((target.empty() ? name : target) + ".weight", std::move(w));
    }
  }

  void Transformer() {
    Bf16("img_in.weight", {4096, 64});
    Bf16("proj_out.weight", {64, 4096});
    Bf16("modulation.1.weight", {16384, 4096});
    Bf16("norm_out.linear.weight", {4096, 4096});
    Bf16("time_text_embed.timestep_embedder.linear_1.weight", {4096, 256});
    Bf16("time_text_embed.timestep_embedder.linear_2.weight", {4096, 4096});
    Bf16("txt_in.text_norm.weight", {4096});
    Bf16("txt_in.in_layer.weight", {4096, 4096});
    Bf16("txt_in.out_layer.weight", {4096, 4096});
    for (int i = 0; i < 32; ++i) {
      const auto p = "transformer_blocks." + std::to_string(i) + ".";
      Bf16(p + "attn.norm_q.weight", {128});
      Bf16(p + "attn.norm_k.weight", {128});
      for (auto proj : {"to_q", "to_k", "to_v", "to_out.0"})
        Linear(p + "attn." + proj, 4096, 4096);
      Linear(p + "img_mlp.gate_up", 24576, 4096);
      Linear(p + "img_mlp.out", 4096, 12288);
    }
  }

  void Text() {
    Linear("model.embed_tokens", 151936, 4096,
           "model.language_model.embed_tokens");
    Linear("lm_head", 151936, 4096);
    Bf16("model.norm.weight", {4096}, "model.language_model.norm.weight");
    for (int i = 0; i < 36; ++i) {
      const auto suffix = "layers." + std::to_string(i) + ".";
      const auto p = "model." + suffix;
      const auto dst = "model.language_model." + suffix;
      for (auto norm :
           {"input_layernorm.weight", "post_attention_layernorm.weight"})
        Bf16(p + norm, {4096}, dst + norm);
      for (auto norm : {"self_attn.q_norm.weight", "self_attn.k_norm.weight"})
        Bf16(p + norm, {128}, dst + norm);
      for (auto proj : {"self_attn.q_proj", "self_attn.o_proj"})
        Linear(p + proj, 4096, 4096, dst + proj);
      for (auto proj : {"self_attn.k_proj", "self_attn.v_proj"})
        Linear(p + proj, 1024, 4096, dst + proj);
      for (auto proj : {"mlp.up_proj", "mlp.gate_proj"})
        Linear(p + proj, 12288, 4096, dst + proj);
      Linear(p + "mlp.down_proj", 4096, 12288, dst + "mlp.down_proj");
    }
    auto vision = [&](const std::string& name, Shape shape) {
      Bf16("model.visual." + name + ".weight", shape);
      Bf16("model.visual." + name + ".bias", {*shape.begin()});
    };
    Bf16("model.visual.pos_embed.weight", {2304, 1152});
    vision("patch_embed.proj", {1152, 3, 2, 16, 16});
    for (int i = 0; i < 27; ++i) {
      const auto p = "blocks." + std::to_string(i) + ".";
      vision(p + "norm1", {1152});
      vision(p + "norm2", {1152});
      vision(p + "attn.proj", {1152, 1152});
      vision(p + "attn.qkv", {3456, 1152});
      vision(p + "mlp.linear_fc1", {4304, 1152});
      vision(p + "mlp.linear_fc2", {1152, 4304});
    }
    for (int i = 0; i < 4; ++i) {
      const auto p = i == 3
                         ? "merger."
                         : "deepstack_merger_list." + std::to_string(i) + ".";
      vision(p + "norm", {i == 3 ? 1152U : 4608U});
      vision(p + "linear_fc1", {4608, 4608});
      vision(p + "linear_fc2", {4096, 4608});
    }
  }

  void Conv(const std::string& src, const std::string& dst, Shape shape) {
    auto w = Take(src + ".weight", Dtype::kBF16, shape);
    // Comfy stores spatial convolutions as Conv3d with a singleton time axis.
    if (w.shape.size() == 5)
      w.shape.erase(w.shape.begin() + 2);
    Put(dst + ".weight", std::move(w));
    Bf16(src + ".bias", {*shape.begin()}, dst + ".bias");
  }

  void Residual(const std::string& src, const std::string& dst,
                std::uint64_t in, std::uint64_t out) {
    Bf16(src + "residual.0.gamma", {in, 1, 1, 1}, dst + "norm1.gamma");
    Conv(src + "residual.2", dst + "conv1", {out, in, 1, 3, 3});
    Bf16(src + "residual.3.gamma", {out, 1, 1, 1}, dst + "norm2.gamma");
    Conv(src + "residual.6", dst + "conv2", {out, out, 1, 3, 3});
    if (in != out)
      Conv(src + "shortcut", dst + "conv_shortcut", {out, in, 1, 1, 1});
  }

  void Vae() {
    Conv("conv1", "quant_conv", {128, 128, 1, 1, 1});
    Conv("conv2", "post_quant_conv", {64, 64, 1, 1, 1});
    for (bool enc : {true, false}) {
      const std::string p = enc ? "encoder." : "decoder.";
      const std::string dir = enc ? "down" : "up";
      const auto channels = enc ? std::array{96U, 192U, 384U, 768U, 768U}
                                : std::array{1152U, 1152U, 576U, 288U, 144U};
      Conv(p + "conv1", p + "conv_in",
           {channels.front(), enc ? 4U : 64U, 1, 3, 3});
      Bf16(p + "head.0.gamma", {channels.back(), 1, 1, 1},
           p + "norm_out.gamma");
      Conv(p + "head.2", p + "conv_out",
           {enc ? 128U : 4U, channels.back(), 1, 3, 3});
      const auto mid = enc ? channels.back() : channels.front();
      const auto attn = p + "mid_block.attentions.0.";
      Bf16(p + "middle.1.norm.gamma", {mid, 1, 1}, attn + "norm.gamma");
      Conv(p + "middle.1.to_qkv", attn + "to_qkv", {3 * mid, mid, 1, 1});
      Conv(p + "middle.1.proj", attn + "proj", {mid, mid, 1, 1});
      Residual(p + "middle.0.", p + "mid_block.resnets.0.", mid, mid);
      Residual(p + "middle.2.", p + "mid_block.resnets.1.", mid, mid);
      auto in = channels.front();
      for (std::size_t i = 0; i < channels.size(); ++i) {
        const auto out = channels[i];
        const auto src =
            p + dir + "samples." + std::to_string(i) + "." + dir + "samples.";
        const auto dst = p + dir + "_blocks." + std::to_string(i) + ".";
        const int layers = enc ? 2 : 3;
        for (int j = 0; j < layers; ++j) {
          const auto layer = std::to_string(j) + ".";
          Residual(src + layer, dst + "resnets." + layer, in, out);
          in = out;
        }
        if (i == 4)
          break;
        const auto sample = src + std::to_string(layers) + ".";
        const auto sampler = dst + dir + "sampler.";
        Conv(sample + "resample.1", sampler + "resample.1", {out, out, 3, 3});
        if (enc ? i > 0 : i < 3)
          Conv(sample + "time_conv", sampler + "time_conv",
               {enc ? out : 2 * out, out, 1, 1, 1});
      }
    }
  }

  const char* data_;
  std::uint64_t payload_;
  std::uint32_t file_;
  const std::string& prefix_;
  Map& weights_;
  std::map<std::string_view, const safetensors::Tensor*> entries_;
};

}  // namespace

SamplingConfig ReadSamplingConfig(const json::Value& index,
                                  const json::Value& scheduler) {
  SamplingConfig result;
  if (const auto* values = index.find("sample_sigmas");
      values && !values->is_null()) {
    if (!values->is_array() || values->size() != 8)
      throw std::runtime_error("Qwen-Image Turbo requires eight sample_sigmas");
    for (const auto& value : values->items()) {
      if (!value.is_number() || !std::isfinite(value.as_double()) ||
          value.as_double() <= 0 || value.as_double() > 1)
        throw std::runtime_error("invalid Qwen-Image Turbo sample_sigmas");
      const float sigma = static_cast<float>(value.as_double());
      if (sigma <= 0 ||
          (!result.sample_sigmas.empty() &&
           sigma >= result.sample_sigmas.back()) ||
          (result.sample_sigmas.empty() && sigma != 1))
        throw std::runtime_error(
            "Qwen-Image Turbo sample_sigmas must decrease from one");
      result.sample_sigmas.push_back(sigma);
    }
  }
  if (scheduler.member_str("_class_name") != "FlowMatchEulerDiscreteScheduler")
    throw std::runtime_error("unsupported Qwen-Image scheduler");
  for (auto [key, value] : {std::pair{"base_image_seq_len", 256.0},
                            {"max_image_seq_len", 8192.0},
                            {"base_shift", 0.5},
                            {"max_shift", 0.9},
                            {"num_train_timesteps", 1000.0}})
    Equal(scheduler, key, value);
  if (scheduler.member_str("time_shift_type") != "exponential")
    throw std::runtime_error("unsupported Qwen-Image flow schedule");
  Boolean(scheduler, "use_dynamic_shifting", !result.IsTurbo());
  if (result.IsTurbo()) {
    const auto* terminal = scheduler.find("shift_terminal");
    if (!terminal || !terminal->is_null())
      throw std::runtime_error("Qwen-Image Turbo requires null shift_terminal");
    Equal(scheduler, "shift", 1);
  } else {
    Equal(scheduler, "shift_terminal", 0.02);
  }
  for (const char* key :
       {"invert_sigmas", "stochastic_sampling", "use_beta_sigmas",
        "use_exponential_sigmas", "use_karras_sigmas"})
    Boolean(scheduler, key, false);
  return result;
}

static std::string ReadMetadata(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  if (!in || size <= 0 || size > (32 << 20))
    throw std::runtime_error("cannot read Qwen-Image metadata: " +
                             path.string());
  std::string data(static_cast<std::size_t>(size), '\0');
  in.seekg(0);
  if (!in.read(data.data(), size))
    throw std::runtime_error("truncated Qwen-Image metadata: " + path.string());
  return data;
}

json::Value ReadJson(const std::filesystem::path& path) {
  return json::parse(ReadMetadata(path));
}

Weights::Weights(const std::filesystem::path& root) {
  const auto index = ReadJson(root / "model_index.json");
  if (index.member_str("_class_name") != "QwenImage21Pipeline")
    throw std::runtime_error("expected a Qwen-Image-2.1 Diffusers directory");
  const auto dit = ReadJson(root / "transformer/config.json");
  for (auto [key, value] : {std::pair{"num_layers", 32},
                            {"num_attention_heads", 32},
                            {"attention_head_dim", 128},
                            {"context_in_dim", 4096},
                            {"in_channels", 64},
                            {"out_channels", 64},
                            {"patch_size", 1},
                            {"mlp_ratio", 3}})
    Equal(dit, key, value);
  Equal(dit, "eps", 1e-6);
  ArrayEqual(dit, "axes_dims_rope", {16, 56, 56});
  if (!dit.find("causal_condition") ||
      !dit.find("causal_condition")->is_bool() ||
      !dit.find("causal_condition")->as_bool())
    throw std::runtime_error("Qwen-Image requires causal conditioning");
  const auto text = ReadJson(root / "text_encoder/config.json");
  if (text.member_str("model_type") != "qwen3_vl")
    throw std::runtime_error("expected Qwen3-VL image text encoder");
  const auto* tc = text.find("text_config");
  const auto* vc = text.find("vision_config");
  if (!tc || !vc)
    throw std::runtime_error("missing Qwen3-VL configuration");
  for (auto [key, value] : {std::pair{"hidden_size", 4096},
                            {"intermediate_size", 12288},
                            {"num_hidden_layers", 36},
                            {"num_attention_heads", 32},
                            {"num_key_value_heads", 8},
                            {"head_dim", 128},
                            {"vocab_size", 151936}})
    Equal(*tc, key, value);
  Equal(*tc, "rms_norm_eps", 1e-6);
  Equal(*tc, "rope_theta", 5000000);
  const auto* rope = tc->find("rope_scaling");
  if (!rope || rope->member_str("rope_type") != "default" ||
      !rope->find("mrope_interleaved") ||
      !rope->find("mrope_interleaved")->as_bool())
    throw std::runtime_error("unsupported Qwen3-VL rotary configuration");
  ArrayEqual(*rope, "mrope_section", {24, 20, 20});
  for (auto [key, value] : {std::pair{"hidden_size", 1152},
                            {"intermediate_size", 4304},
                            {"depth", 27},
                            {"num_heads", 16},
                            {"patch_size", 16},
                            {"spatial_merge_size", 2},
                            {"temporal_patch_size", 2},
                            {"num_position_embeddings", 2304},
                            {"out_hidden_size", 4096}})
    Equal(*vc, key, value);
  ArrayEqual(*vc, "deepstack_visual_indexes", {8, 16, 24});
  if (tc->member_str("hidden_act") != "silu" ||
      vc->member_str("hidden_act") != "gelu_pytorch_tanh")
    throw std::runtime_error("unsupported Qwen3-VL activation");
  Boolean(*tc, "attention_bias", false);
  const auto vae_data = ReadMetadata(root / "vae/config.json");
  vae_config_ = json::parse(vae_data);
  for (auto [key, value] : {std::pair{"z_dim", 64},
                            {"base_dim", 96},
                            {"decoder_base_dim", 144},
                            {"in_channels", 4},
                            {"out_channels", 4},
                            {"num_res_blocks", 2},
                            {"scale_factor_spatial", 16}})
    Equal(vae_config_, key, value);
  ArrayEqual(vae_config_, "dim_mult", {1, 2, 4, 8, 8});
  Boolean(vae_config_, "is_residual", true);
  const auto* temporal = vae_config_.find("temperal_downsample");
  const auto* attention = vae_config_.find("attn_scales");
  if (!temporal || !temporal->is_array() || temporal->size() != 4 ||
      !attention || !attention->is_array() || attention->size())
    throw std::runtime_error("unsupported VAE block layout");
  for (int i = 0; i < 4; ++i)
    if (!temporal->items()[i].is_bool() ||
        temporal->items()[i].as_bool() != (i != 0))
      throw std::runtime_error("unsupported VAE temporal layout");
  for (const char* key : {"latents_mean", "latents_std"}) {
    const auto* values = vae_config_.find(key);
    if (!values || !values->is_array() || values->size() != 64)
      throw std::runtime_error("invalid VAE latent normalization");
    for (const auto& value : values->items())
      if (!value.is_number() || !std::isfinite(value.as_double()) ||
          (std::string_view(key) == "latents_std" && value.as_double() <= 0))
        throw std::runtime_error("invalid VAE latent normalization");
  }
  const auto scheduler = ReadJson(root / "scheduler/scheduler_config.json");
  sampling_ = ReadSamplingConfig(index, scheduler);
  json::Value processor;
  const auto legacy_processor = root / "processor/preprocessor_config.json";
  if (std::filesystem::exists(legacy_processor)) {
    processor = ReadJson(legacy_processor);
  } else {
    const auto combined = ReadJson(root / "processor/processor_config.json");
    const auto* image_processor = combined.find("image_processor");
    if (!image_processor || !image_processor->is_object())
      throw std::runtime_error(
          "missing Qwen-Image image processor configuration");
    processor = *image_processor;
  }
  for (auto [key, value] : {std::pair{"patch_size", 16},
                            {"temporal_patch_size", 2},
                            {"merge_size", 2}})
    Equal(processor, key, value);
  Equal(processor, "rescale_factor", 1.0 / 255.0);
  for (const char* key :
       {"do_convert_rgb", "do_normalize", "do_rescale", "do_resize"})
    Boolean(processor, key, true);
  for (const char* key : {"image_mean", "image_std"}) {
    const auto* values = processor.find(key);
    if (!values || !values->is_array() || values->size() != 3)
      throw std::runtime_error("invalid vision normalization");
    for (const auto& value : values->items())
      if (!value.is_number() || value.as_double() != 0.5)
        throw std::runtime_error("unsupported vision normalization");
  }
  if (index.find("gufo_weights")) {
    if (index.member_str("gufo_weights") != "comfy_convrot" ||
        sampling_.IsTurbo())
      throw std::runtime_error("expected Comfy ConvRot Qwen-Image-2.1 Base");
    Load(root / "text_encoder/model.safetensors", "text_encoder.", true);
    Load(root / "transformer/diffusion_pytorch_model.safetensors",
         "transformer.", true);
    Load(root / "vae/diffusion_pytorch_model.safetensors", "vae.", true);
    if (crypto::Sha256Hex(
            {reinterpret_cast<const std::uint8_t*>(vae_data.data()),
             vae_data.size()}) !=
        "9785d527b278cb8b210e9f48a8028d92a4190968ce7e24c8fc85d9d1b82f6ba2")
      throw std::runtime_error("invalid Comfy vae/config.json");
    comfy_ = true;
    return;
  }
  for (const auto& [component, filename] :
       {std::pair{"text_encoder", "model.safetensors"},
        {"transformer", "diffusion_pytorch_model.safetensors"}}) {
    const auto single = root / component / filename;
    if (std::filesystem::exists(single)) {
      Load(single, std::string(component) + ".");
      continue;
    }
    const auto manifest =
        ReadJson(root / component / (std::string(filename) + ".index.json"));
    const auto* weight_map = manifest.find("weight_map");
    if (!weight_map || !weight_map->is_object())
      throw std::runtime_error("missing safetensors weight map");
    std::set<std::string> shards;
    for (const auto& [name, file] : weight_map->members()) {
      (void)name;
      if (!file.is_string() ||
          std::filesystem::path(file.str()).filename().string() != file.str())
        throw std::runtime_error("invalid safetensors shard path");
      shards.insert(file.str());
    }
    for (const auto& shard : shards)
      Load(root / component / shard, std::string(component) + ".");
    for (const auto& [name, file] : weight_map->members()) {
      (void)file;
      if (!Contains(std::string(component) + "." + name))
        throw std::runtime_error("missing safetensors tensor " + name);
    }
  }
  Load(root / "vae/diffusion_pytorch_model.safetensors", "vae.");
}

void Weights::Load(const std::filesystem::path& path, const std::string& prefix,
                   bool comfy) {
  std::string open_error;
  auto mapped = std::make_shared<platform::ReadOnlyMappedFile>(
      platform::ReadOnlyMappedFile::Open(path, &open_error));
  if (!mapped->valid())
    throw std::runtime_error("cannot open " + path.string() +
                             (open_error.empty() ? "" : ": " + open_error));
  const auto size = mapped->size();
  const void* data = mapped->data();
  // Retain the handle backing the mapping: reopening the pathname could read
  // a replacement file with different tensor contents or offsets.
  const auto file = mapped->PlatformHandle();
  safetensors::Header header;
  try {
    header = safetensors::Parse(
        std::span(static_cast<const std::byte*>(data), size));
  } catch (const safetensors::Error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
  const auto file_index = static_cast<std::uint32_t>(files_.size());
  mappings_.push_back(std::move(mapped));
  regions_.emplace_back(static_cast<const std::byte*>(data), size);
  files_.push_back({.data = data,
                    .size = size,
                    .file_descriptor = file,
                    .source_path = path});
  if (comfy) {
    try {
      ComfyViews(header, data, file_index, prefix, weights_);
    } catch (const std::exception& e) {
      throw std::runtime_error(prefix + " " + e.what());
    }
    return;
  }
  for (const auto& entry : header.tensors) {
    const auto& name = entry.name;
    if (entry.dtype != safetensors::Dtype::kBF16 &&
        entry.dtype != safetensors::Dtype::kF32)
      throw std::runtime_error("unsupported Qwen-Image weight dtype " +
                               std::string(safetensors::Name(entry.dtype)));
    if (entry.begin == entry.end)
      throw std::runtime_error(path.string() + ": " + name +
                               ": tensor has no elements");
    Weight weight;
    weight.bf16 = entry.dtype == safetensors::Dtype::kBF16;
    // The reader bounds each dimension by the int range.
    for (const auto dim : entry.shape)
      weight.shape.push_back(static_cast<int>(dim));
    weight.offset = header.payload_offset + entry.begin;
    weight.data = static_cast<const char*>(data) + weight.offset;
    weight.bytes = entry.end - entry.begin;
    weight.file = file_index;
    if (!weights_.emplace(prefix + name, std::move(weight)).second)
      throw std::runtime_error("duplicate tensor " + name);
  }
}

void Weights::Prefetch(std::string_view prefix) const {
  for (const auto region : regions_) {
    const auto base = reinterpret_cast<std::uintptr_t>(region.data());
    std::size_t begin = region.size(), end = 0;
    for (auto it = weights_.lower_bound(prefix);
         it != weights_.end() && it->first.starts_with(prefix); ++it) {
      const auto address = reinterpret_cast<std::uintptr_t>(it->second.data);
      if (address < base || address - base >= region.size())
        continue;
      const auto offset = address - base;
      begin = std::min(begin, offset);
      end = std::max(end, offset + it->second.bytes);
    }
    if (end > begin)
      core::PrefaultMappedRange(region.data() + begin, end - begin);
  }
}

std::vector<std::pair<std::string_view, const Weight*>> Weights::Group(
    std::string_view prefix) const {
  std::vector<std::pair<std::string_view, const Weight*>> group;
  for (auto it = weights_.lower_bound(prefix);
       it != weights_.end() && it->first.starts_with(prefix); ++it)
    group.emplace_back(it->first, &it->second);
  return group;
}

const Weight& Weights::Get(std::string_view name) const {
  const auto it = weights_.find(name);
  if (it == weights_.end())
    throw std::runtime_error("missing Qwen-Image tensor " + std::string(name));
  return it->second;
}

bool Weights::Contains(std::string_view name) const {
  return weights_.contains(name);
}

}  // namespace gufo::models::qwen_image_21
