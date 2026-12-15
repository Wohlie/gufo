// Test-only ABI for check_convrot.py; all pointers are on the current GPU.
#include "src/models/qwen_image_21/hip/convrot.hpp"
namespace qi = gufo::models::qwen_image_21::hip;
extern "C" int pack(const void* w, void* dst, int n, int k,
                    hipStream_t stream) {
  qi::PackConvRot(w, dst, n, k, stream);
  return hipGetLastError();
}
extern "C" int rotate(const void* x, void* q, float* s, int m, int k,
                      hipStream_t stream) {
  qi::QuantizeConvRot(x, q, s, m, k, stream);
  return hipGetLastError();
}
extern "C" int embed(const void* w, const float* s, const unsigned* ids,
                     void* y, int m, int k, hipStream_t stream) {
  qi::EmbedConvRot(w, s, ids, y, m, k, stream);
  return hipGetLastError();
}
extern "C" int gemm(const void* w, const float* ws, const void* x,
                    const float* xs, void* y, int m, int n, int k,
                    hipStream_t stream) {
  qi::ProjectConvRot(w, ws, x, xs, y, m, n, k, stream);
  return hipGetLastError();
}
