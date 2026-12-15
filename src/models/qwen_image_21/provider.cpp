#include <gufo/ext/generated/qwen_image_21_constants.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>

#include "model.hpp"
#include "probe.hpp"

namespace gufo::models::qwen_image_21 {

#if defined(ENGINE_ENABLE_HIP)
class QwenImage21RunnerImpl : public ext::ImageRunner {
public:
  explicit QwenImage21RunnerImpl(std::unique_ptr<Model> model)
      : model_(std::move(model)) {}

  ext::ImageResult Generate(
      const ext::ImageRequest& request,
      const ext::CancellationCheck& is_cancelled) override {
    // Each seed in an edit series sees the same immutable uploads. Only the
    // transparency framing needs a different request.
    if (request.background != ext::ImageBackground::kTransparent)
      return model_->Generate(request, is_cancelled);
    auto framed = request;
    framed.prompt = ConditionPrompt(request.prompt, request.background);
    return model_->Generate(framed, is_cancelled);
  }

  std::optional<ext::ImageCapabilities> Capabilities() const override {
    return kCapabilities;
  }

  ext::ImageLoraInfo AddLora(const std::string& name,
                             const std::string& path) override {
    return model_->AddLora(name, path);
  }

  std::vector<ext::ImageLora> ActiveLoras() const override {
    return model_->ActiveLoras();
  }

  bool DeviceLost() const override { return model_->DeviceLost(); }

private:
  std::unique_ptr<Model> model_;
};

std::unique_ptr<ext::ImageRunner> CreateQwenImage21Runner(
    const std::string& model_root, std::string* error) {
  (void)error;
  auto model = std::make_unique<Model>(model_root);
  return std::make_unique<QwenImage21RunnerImpl>(std::move(model));
}
#endif

}  // namespace gufo::models::qwen_image_21

void qwen_image_21_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen_image_21::kProvider_qwen_image_21);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::qwen_image_21;
  registry.AddImageProvider({
      .id = "qwen-image-21",
      .probe = &ProbeQwenImage21,
      .resolve = &ResolveQwenImage21Artifacts,
      .create = &CreateQwenImage21Runner,
  });
#endif
}
