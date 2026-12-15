#ifndef GUFO_MODELS_QWEN_IMAGE_21_HIP_CONVROT_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_HIP_CONVROT_HPP_

#include <hip/hip_runtime_api.h>

namespace gufo::models::qwen_image_21::hip {
// Validated Comfy Base dimensions: K = 4096 or 12288, N a multiple of 128.
// Weights and dynamic activations share [K/16, rows, 16] signed-byte layout.
void PackConvRot(const void* weights, void* packed, int n, int k,
                 hipStream_t stream);
void QuantizeConvRot(const void* input, void* codes, float* scales, int m,
                     int k, hipStream_t stream);
void ProjectConvRot(const void* weights, const float* ws, const void* codes,
                    const float* xs, void* output, int m, int n, int k,
                    hipStream_t stream);
// Unlike projections, embeddings keep row-major byte codes.
void EmbedConvRot(const void* weights, const float* scales, const unsigned* ids,
                  void* output, int m, int k, hipStream_t stream);
void AddConvRotLora(void* out, const float* hidden, const float* up, int m,
                    int n, int rank, float scale, hipStream_t stream);
}  // namespace gufo::models::qwen_image_21::hip
#endif
