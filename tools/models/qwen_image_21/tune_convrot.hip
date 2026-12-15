// Standalone HIP microbenchmark. Include the implementation so each candidate
// instantiates the production kernel, without exporting a runtime tuning API.
#include "src/models/qwen_image_21/hip/convrot.hip"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace gufo::models::qwen_image_21::hip {
namespace {
void Check(hipError_t error) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s\n", hipGetErrorString(error));
    std::exit(2);
  }
}

template<class T> struct Buffer {
  T* ptr{};
  explicit Buffer(size_t count) {
    if (count) Check(hipMalloc(&ptr, count * sizeof(T)));
  }
  ~Buffer() { if (ptr) Check(hipFree(ptr)); }
};

// Signed, non-periodic codes and non-power-of-two scales; no disk inputs.
__global__ void Fill(int* data, int count, unsigned seed) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count) return;
  unsigned v = (t + seed) * 0x9e3779b9u;
  v = (v ^ (v >> 16)) * 0x85ebca6bu;
  data[t] = v ^ (v >> 13);
}
__global__ void Factors(float* a, int count, float bias) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < count) a[t] = ((t * 113 + 37) % 521 - bias) * 0.000039f;
}
__global__ void Compare(const B* ref, const B* actual, int size, int* errors) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size && (ref[i].data != actual[i].data || !isfinite(float(actual[i]))))
    atomicAdd(errors, 1);
}
struct Case {
  int m, n, k;
  Buffer<I4> w, x;
  Buffer<float> up, hidden;
  Buffer<B> ref, out;
  Buffer<int> errors{1};
  Case(int rows, int cols, int depth)
      : m(rows), n(cols), k(depth), w(n*k/16), x(m*k/16), up(n*16),
        hidden(m*16), ref(m*n), out(m*n) {
    if (k) {
      Fill<<<(n*k/4+255)/256,256>>>(reinterpret_cast<int*>(w.ptr), n*k/4, 11);
      Fill<<<(m*k/4+255)/256,256>>>(reinterpret_cast<int*>(x.ptr), m*k/4, 271);
    }
    Factors<<<(n*16+255)/256,256>>>(up.ptr, n*16, k ? -7 : 251);
    Factors<<<(m*16+255)/256,256>>>(hidden.ptr, m*16, k ? -3 : 260);
  }
};
struct Trial {
  int id, r, c, wr, wc;
  void (*run)(Case&, B*);
  std::vector<float> ms;
};

template<int R, int C, int WR, int WC>
Trial Tile(int id) {
  return {id, R, C, WR, WC, [](Case& s, B* y) {
    constexpr int rows = R * WR * 16;
    Project<R,C,WR,WC><<<dim3((s.m+rows-1)/rows,s.n/(C*WC*16)),WR*WC*32>>>(
        s.w.ptr, s.up.ptr, s.x.ptr, s.hidden.ptr, y, s.m, s.n, s.k);
  }, {}};
}
template<int R, int C>
void Layouts(std::vector<Trial>& v) {
  int i = int(v.size());
  v.push_back(Tile<R,C,1,2>(i++));
  v.push_back(Tile<R,C,2,1>(i++));
  v.push_back(Tile<R,C,1,4>(i++));
  v.push_back(Tile<R,C,4,1>(i++));
  if constexpr (R == 4 && C == 4)
    v.push_back(Tile<R,C,4,2>(i++)); // 2x2 already measured as baseline
  else
    v.push_back(Tile<R,C,2,2>(i++));
  v.push_back(Tile<R,C,2,4>(i++));
}

template<int R, int Threads>
Trial Rank(int id) {
  return {id, R, Threads, 0, 0, [](Case& s, B* y) {
    AddRank16<R><<<dim3(s.n/Threads,(s.m+R-1)/R),Threads>>>(
        y, s.hidden.ptr, s.up.ptr, s.m, s.n, -0.875f);
  }, {}};
}
template<int R>
void Widths(std::vector<Trial>& v) {
  int i = 30 + int(v.size());
  v.push_back(Rank<R,64>(i++));
  v.push_back(Rank<R,128>(i++));
  v.push_back(Rank<R,256>(i++));
  v.push_back(Rank<R,512>(i++));
}

void Measure(int m, int n, int k, int rounds) {
  Case s(m,n,k);
  std::vector<Trial> v;
  if (k) {
    v.push_back(n == 1024 ? Tile<1,4,2,2>(0) : Tile<4,4,2,2>(0));
    Layouts<2,4>(v);
    Layouts<3,4>(v);
    Layouts<4,4>(v);
    Layouts<4,2>(v);
    Layouts<2,8>(v);
  } else {
    v.push_back({0,1,256,0,0,[](Case& s, B* y) {
      AddLowRank<<<dim3(s.n/256,s.m),256>>>(y,s.hidden.ptr,s.up.ptr,s.n,16,-0.875f);
    },{}});
    Widths<1>(v);
    Widths<2>(v);
    Widths<3>(v);
    Widths<4>(v);
    Widths<8>(v);
  }
  const int size = m*n;
  // WMMA overwrites every element: NaN poison catches even a missing
  // store shared by both kernels. LoRA reads the previous finite value.
  const int initial = k ? 0xff : 0x39;
  Check(hipMemset(s.ref.ptr, initial, size*2));
  v.front().run(s,s.ref.ptr);
  for (auto& trial : v) {
    Check(hipMemset(s.out.ptr, initial, size*2));
    Check(hipMemset(s.errors.ptr, 0, sizeof(int)));
    trial.run(s,s.out.ptr);
    Compare<<<(size+255)/256,256>>>(s.ref.ptr,s.out.ptr,size,s.errors.ptr);
    int errors;
    Check(hipMemcpy(&errors,s.errors.ptr,sizeof(int),hipMemcpyDeviceToHost));
    if (errors) {
      std::fprintf(stderr,"id=%d mismatches=%d\n",trial.id,errors);
      std::exit(1);
    }
  }
  hipEvent_t a,b;
  Check(hipEventCreate(&a));
  Check(hipEventCreate(&b));
  std::mt19937 rng(21021);
  std::vector<int> order(v.size());
  std::iota(order.begin(),order.end(),0);
  int repeats = k && n >= 4096 ? 1 : 4;
  for (int r = 0; r < rounds; ++r) {
    std::shuffle(order.begin(),order.end(),rng);
    for (int i : order) {
      auto& trial = v[i];
      if (!k) Check(hipMemset(s.out.ptr,0x39,size*2));
      Check(hipEventRecord(a));
      for (int j = 0; j < repeats; ++j) trial.run(s,s.out.ptr);
      Check(hipEventRecord(b));
      Check(hipEventSynchronize(b));
      float ms;
      Check(hipEventElapsedTime(&ms,a,b));
      trial.ms.push_back(ms/repeats);
    }
  }
  for (auto& t : v) {
    std::sort(t.ms.begin(),t.ms.end());
    std::printf("%d,%s,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,0\n",t.id,
        k ? "wmma" : "lora",m,n,k,t.r,t.c,t.wr,t.wc,t.ms.front(),
        t.ms[rounds/2],t.ms.back());
  }
  std::fflush(stdout);
  Check(hipEventDestroy(a));
  Check(hipEventDestroy(b));
}
} // namespace
} // namespace gufo::models::qwen_image_21::hip

int main() {
  using namespace gufo::models::qwen_image_21::hip;
  std::puts("id,kernel,m,n,k,rows,cols,wr,wc,min_ms,median_ms,max_ms,mismatches");
  for (int m : {2320,4671,4096,625,1797}) {
    Measure(m,4096,4096,5);
    Measure(m,12288,4096,5);
    Measure(m,4096,12288,5);
    if (m < 2000) Measure(m,1024,4096,5);
    else Measure(m,4096,0,9);
  }
}
