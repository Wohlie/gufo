#include <hip/hip_runtime.h>

#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/convrot.hpp"
namespace gufo::models::qwen_image_21::hip {
namespace {
using B = hip_bfloat16;
using I4 = int __attribute__((ext_vector_type(4)));
constexpr int WAVE = 32;
using Acc = int __attribute__((ext_vector_type(8)));
// Regular, symmetric H4 = J - 2*reverse(I); H256 = H4 tensor power 4 / 16.
__device__ void butterfly(float& a, float& b, float& c, float& d) {
  const float ab = a + b, cd = c + d, ba = a - b, dc = c - d;
  a = ab + dc;
  b = ab - dc;
  c = ba + cd;
  d = cd - ba;
}
__device__ void hadamard(float (&a)[16]) {
#pragma unroll
  for (int j = 0; j < 4; j++)
    butterfly(a[j * 4], a[j * 4 + 1], a[j * 4 + 2], a[j * 4 + 3]);
#pragma unroll
  for (int j = 0; j < 4; j++)
    butterfly(a[j], a[j + 4], a[j + 8], a[j + 12]);
#pragma unroll
  for (int step = 1; step <= 4; step *= 4) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
      float b = __shfl_xor(a[j], step, 16);
      float c = __shfl_xor(a[j], step * 2, 16);
      float d = __shfl_xor(a[j], step * 3, 16);
      a[j] = (a[j] + b) + (c - d);
    }
  }
}
__global__ void Rotate(const B* x, I4* dst, float* scales, int m, int k) {
  int t = threadIdx.x, row = blockIdx.x;
  float v[16];
#pragma unroll
  for (int j = 0; j < 16; j++)
    v[j] = float(x[size_t(row) * k + t * 16 + j]);
  hadamard(v);
  float mx = 1.e-10f;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    v[j] = float(Bf16(v[j] * 0.0625f));
    mx = fmaxf(mx, fabsf(v[j]));
  }
  __shared__ float maxima[32];
#pragma unroll
  for (int i = 16; i; i /= 2)
    mx = fmaxf(mx, __shfl_xor(mx, i, 32));
  if (!(t % 32))
    maxima[t / 32] = mx;
  __syncthreads();
  mx = t % 32 < k / 512 ? maxima[t % 32] : 0;
#pragma unroll
  for (int i = 16; i; i /= 2)
    mx = fmaxf(mx, __shfl_xor(mx, i, 32));
  if (!t)
    scales[row] = mx / 127.f;
  float inv = 127.f / mx;
  I4 codes{};
#pragma unroll
  for (int j = 0; j < 16; j++)
    codes[j / 4] |= (unsigned(__float2int_rn(v[j] * inv)) & 255U)
                    << (8 * (j % 4));
  dst[size_t(t) * m + row] = codes;
}
__global__ void Embed(const signed char* w, const float* s, const unsigned* ids,
                      B* y, int k) {
  int t = threadIdx.x, row = ids[blockIdx.x];
  float v[16];
#pragma unroll
  for (int j = 0; j < 16; j++)
    v[j] = w[size_t(row) * k + t * 16 + j] * s[row];
  hadamard(v);
#pragma unroll
  for (int j = 0; j < 16; j++)
    y[size_t(blockIdx.x) * k + t * 16 + j] = Bf16(v[j] * 0.0625f);
}
__global__ void Pack(const I4* w, I4* dst, int n, int k) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n * k / 16)
    dst[size_t(t % (k / 16)) * n + t / (k / 16)] = w[t];
}
template<int R, int C, int WR, int WC, bool WideMlp = false>
__global__ void Project(const I4* w, const float* ws, const I4* x,
                        const float* xs, B* y, int m, int n, int k) {
  const int wave = threadIdx.x / WAVE, lane = threadIdx.x % WAVE;
  const int row = (blockIdx.x * WR + wave / WC) * R * 16,
            col = (blockIdx.y * WC + wave % WC) * C * 16;
  const int sl = lane % 16;
  Acc sum[R][C]{};
  // Wide MLP: process two K fragments at a time and transpose the WMMA
  // product so adjacent lanes store adjacent columns. No packed data moves.
  constexpr int depth = WideMlp ? 2 : 1;
  for (int chunk = 0; chunk < k / (16 * depth); ++chunk) {
#pragma unroll
    for (int d = 0; d < depth; ++d) {
      const int p = chunk * depth + d;
      I4 a[R];
#pragma unroll
      for (int i = 0; i < R; i++)
        a[i] = x[size_t(p) * m + min(row + 16 * i + sl, m - 1)];
#pragma unroll
      for (int j = 0; j < C; j++) {
        const I4 b = w[size_t(p) * n + col + j * 16 + sl];
#pragma unroll
        for (int i = 0; i < R; i++) {
          sum[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, WideMlp ? a[i] : b, true, WideMlp ? b : a[i], sum[i][j],
              false);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++) {
#pragma unroll
    for (int z = 0; z < 256 / WAVE; z++) {
      const int pair = z * (WAVE / 16) + lane / 16;
      const int r = row + i * 16 + (WideMlp ? pair : sl);
      if (r < m) {
#pragma unroll
        for (int j = 0; j < C; j++) {
          const int c = col + j * 16 + (WideMlp ? sl : pair);
          y[size_t(r) * n + c] = Bf16(float(sum[i][j][z]) * (xs[r] * ws[c]));
        }
      }
    }
  }
}
__global__ void Dot(const I4* w, const float* ws, const I4* x, const float* xs,
                    B* y, int m, int n, int k) {
  int c = blockIdx.x * 32 + threadIdx.x % 32, r = blockIdx.y,
      part = threadIdx.x / 32;
  __shared__ int sums[8][32];
  int total = 0;
  for (int p = part; p < k / 16; p += 8) {
    const I4 a = w[size_t(p) * n + c], b = x[size_t(p) * m + r];
#pragma unroll
    for (int i = 0; i < 4; i++)
      total = __builtin_amdgcn_sudot4(true, a[i], true, b[i], total, false);
  }
  sums[part][threadIdx.x % 32] = total;
  __syncthreads();
  if (!part) {
#pragma unroll
    for (int i = 1; i < 8; i++)
      total += sums[i][threadIdx.x];
    y[size_t(r) * n + c] = Bf16(float(total) * (xs[r] * ws[c]));
  }
}

// Reuse a column of the up projection over several independent pixels.
// Keep the original accumulation order and both rounding boundaries.
template<int Rows>
__global__ void AddRank16(B* out, const float* hidden, const float* up, int m,
                          int n, float scale) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * Rows;
  float delta[Rows]{};
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float weight = up[size_t(i) * n + c];
#pragma unroll
    for (int j = 0; j < Rows; ++j)
      if (row + j < m)
        delta[j] = fmaf(hidden[size_t(row + j) * 16 + i], weight, delta[j]);
  }
#pragma unroll
  for (int j = 0; j < Rows; ++j)
    if (row + j < m) {
      auto& value = out[size_t(row + j) * n + c];
      value = Bf16(fmaf(scale, delta[j], float(value)));
    }
}

// One workgroup reads a row of the low-rank activation once. Consecutive
// lanes write consecutive output columns and read adjacent transposed B rows.
__global__ void AddLowRank(B* out, const float* hidden, const float* up, int n,
                           int rank, float scale) {
  int row = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  if (c < n) {
    float delta = 0;
    for (int i = 0; i < rank; i++)
      delta =
          fmaf(hidden[size_t(row) * rank + i], up[size_t(i) * n + c], delta);
    auto& value = out[size_t(row) * n + c];
    value = Bf16(fmaf(scale, delta, float(value)));
  }
}
}  // namespace

void PackConvRot(const void* w, void* dst, int n, int k, hipStream_t stream) {
  Pack<<<(n * k / 16 + 255) / 256, 256, 0, stream>>>(
      static_cast<const I4*>(w), static_cast<I4*>(dst), n, k);
}
void QuantizeConvRot(const void* x, void* q, float* s, int m, int k,
                     hipStream_t stream) {
  Rotate<<<m, k / 16, 0, stream>>>(static_cast<const B*>(x),
                                   static_cast<I4*>(q), s, m, k);
}
void EmbedConvRot(const void* w, const float* s, const unsigned* ids, void* y,
                  int m, int k, hipStream_t stream) {
  Embed<<<m, k / 16, 0, stream>>>(static_cast<const signed char*>(w), s, ids,
                                  static_cast<B*>(y), k);
}
void ProjectConvRot(const void* weights, const float* ws, const void* codes,
                    const float* xs, void* output, int m, int n, int k,
                    hipStream_t stream) {
  const auto* w = static_cast<const I4*>(weights);
  const auto* x = static_cast<const I4*>(codes);
  auto* y = static_cast<B*>(output);
  if (m == 1)
    Dot<<<dim3(n / 32, m), 256, 0, stream>>>(w, ws, x, xs, y, m, n, k);
  else if (m >= 1536 && k == 12288 && n % 512 == 0)
    Project<2, 8, 1, 4, true>
        <<<dim3((m + 31) / 32, n / 512), 4 * WAVE, 0, stream>>>(w, ws, x, xs,
                                                                 y, m, n, k);
  else if (m >= 1536 && k == 4096 && n == 12288)
    Project<3, 4, 1, 4, true>
        <<<dim3((m + 47) / 48, n / 256), 4 * WAVE, 0, stream>>>(w, ws, x, xs,
                                                                 y, m, n, k);
  else if (m >= 1536 && n % 256 == 0)
    Project<3, 4, 1, 4>
        <<<dim3((m + 47) / 48, n / 256), 4 * WAVE, 0, stream>>>(w, ws, x, xs,
                                                                 y, m, n, k);
  else if (m <= 256 || n == 1024)
    Project<1, 4, 2, 2><<<dim3((m + 31) / 32, n / 128), 4 * WAVE, 0, stream>>>(
        w, ws, x, xs, y, m, n, k);
  else
    Project<4, 4, 2, 2>
        <<<dim3((m + 127) / 128, n / 128), 4 * WAVE, 0, stream>>>(w, ws, x, xs,
                                                                  y, m, n, k);
}
void AddConvRotLora(void* out, const float* hidden, const float* up, int m,
                    int n, int rank, float scale, hipStream_t stream) {
  if (rank == 16 && n % 128 == 0) {
    AddRank16<1><<<dim3(n / 128, m), 128, 0, stream>>>(
        static_cast<B*>(out), hidden, up, m, n, scale);
    return;
  }
  AddLowRank<<<dim3((n + 255) / 256, m), 256, 0, stream>>>(
      static_cast<B*>(out), hidden, up, n, rank, scale);
}
}  // namespace gufo::models::qwen_image_21::hip
