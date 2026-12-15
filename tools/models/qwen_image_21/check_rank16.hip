// Qualify rank-16 Lightning before enabling prefix reuse on a new ROCm build.
// A different BLAS reduction order can change low bits when M changes.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int kInner = 4096, kRank = 16, kRows = 8192 + 6144;

void Check(int status) {
  if (status) {
    std::fprintf(stderr, "HIP or BLAS status %d\n", status);
    std::exit(2);
  }
}

__global__ void Fill(float* x, int n, bool bf16) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  unsigned u = (i + 1U) * 0x9e3779b9U;
  u = (u ^ (u >> 16)) * 0x85ebca6bU;
  // Mix signs, cancellation and exponent magnitudes. Only x is BF16.
  const unsigned bits = (u & 0x807fffffU) | ((114 + ((u >> 24) % 16)) << 23);
  x[i] = __uint_as_float(bf16 ? bits & 0xffff0000U : bits);
}
}  // namespace

int main() {
  hipblasHandle_t blas;
  Check(hipblasCreate(&blas));
  float *down, *x, *hidden;
  Check(hipMalloc(&down, kInner * kRank * sizeof(float)));
  Check(hipMalloc(&x, kInner * kRows * sizeof(float)));
  Check(hipMalloc(&hidden, kRows * kRank * sizeof(float)));
  Fill<<<kInner * kRank / 256, 256>>>(down, kInner * kRank, false);
  Fill<<<kInner * kRows / 256, 256>>>(x, kInner * kRows, true);
  Check(hipGetLastError());
  const auto project = [&](int start, int count) {
    const float one = 1, zero = 0;
    Check(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, kRank, count, kInner,
                       &one, down, kInner, x + start * kInner, kInner,
                       &zero, hidden, kRank));
    std::vector<float> result(count * kRank);
    Check(hipMemcpy(result.data(), hidden, result.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    return result;
  };
  const auto joint = project(0, kRows);
  int comparisons = 0;
  for (int rows : {128, 129, 131, 147, 168, 255, 256, 257, 288, 384, 511, 512,
                   513, 768, 1024, 1536, 2048, 2320, 3072, 4095, 4096, 4097,
                   4223, 4250, 6144, 6574, 8192}) {
    for (int offset : {0, 4096, 4243}) {
      const auto part = project(offset, rows);
      if (std::memcmp(part.data(), joint.data() + offset * kRank,
                      part.size() * sizeof(float))) {
        std::fprintf(stderr, "inconsistent rank-16 product: M=%d offset=%d\n",
                     rows, offset);
        return 1;
      }
      ++comparisons;
    }
  }
  Check(hipFree(hidden));
  Check(hipFree(x));
  Check(hipFree(down));
  Check(hipblasDestroy(blas));
  std::printf("%d rank-16 slices, identical FP32 bits\n", comparisons);
}
