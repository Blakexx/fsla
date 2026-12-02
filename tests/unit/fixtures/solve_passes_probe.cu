// tests/unit/fixtures/solve_passes_probe.cu -- the producer's solve body (produce/solve.cuh's `entmax`) on given logits, each
// row's settled pass (`first`, 0 where the cap ended it) written out. Driven by tests/unit/test_produce_solve_device.py; not part
// of the extension.
//
//   solve_passes_probe IN OUT ROWS WIDTH ALPHA    IN: ROWS x WIDTH fp32 logits; OUT: ROWS int32 passes; ALPHA 15 or 2
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "produce/solve.cuh"

namespace {

namespace solve = fsla::produce::detail;

//: a warp's rows, as the producer holds them: 16 consecutive rows, a thread's two `16 w + g` and `16 w + g + 8`
constexpr int kWarpRows = 16;
constexpr int kThreads = 128;

template <int V, int A>
__global__ void __launch_bounds__(kThreads) probe(const float* logits, int* first, int rows, int width) {
  const int lane = static_cast<int>(threadIdx.x) & 31, t = lane & 3, g = lane >> 2;
  const int base = (static_cast<int>(blockIdx.x) * (kThreads / 32) + static_cast<int>(threadIdx.x) / 32) * kWarpRows;
  float d[2 * V];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int row = base + g + 8 * j;
#pragma unroll
    for (int v = 0; v < V; ++v) {
      const int c = solve::column(v, t);
      d[solve::acc(j, v)] = row < rows && c < width ? logits[static_cast<long long>(row) * width + c] : 0.0f;
    }
  }
  solve::pad<V>(d, width, t);
  float tau[2], scale[2];
  int passes[2];
  solve::entmax<V, A>(d, t, tau, scale, passes);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int row = base + g + 8 * j;
    if (t == 0 && row < rows) first[row] = passes[j];
  }
}

template <int A, int C = 0>
cudaError_t launch(int klass, const float* logits, int* first, int rows, int width) {
  if constexpr (C + 1 < solve::kClasses)
    if (klass != C) return launch<A, C + 1>(klass, logits, first, rows, width);
  const int blocks = (rows + kWarpRows * (kThreads / 32) - 1) / (kWarpRows * (kThreads / 32));
  probe<solve::class_width(C) / 4, A><<<blocks, kThreads>>>(logits, first, rows, width);
  return cudaDeviceSynchronize();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(stderr, "usage: %s IN OUT ROWS WIDTH ALPHA(15|2)\n", argv[0]);
    return 1;
  }
  const int rows = std::atoi(argv[3]), width = std::atoi(argv[4]), alpha = std::atoi(argv[5]);
  if (rows < 1 || width < 1 || width > solve::class_width(solve::kClasses - 1) || (alpha != 15 && alpha != 2)) {
    std::fprintf(stderr, "rows %d, width %d (1 to 256), alpha %d (15 or 2)\n", rows, width, alpha);
    return 1;
  }
  int klass = 0;
  while (solve::class_width(klass) < width) ++klass;
  std::vector<float> host(static_cast<size_t>(rows) * width);
  std::FILE* in = std::fopen(argv[1], "rb");
  if (in == nullptr || std::fread(host.data(), sizeof(float), host.size(), in) != host.size()) {
    std::fprintf(stderr, "%s: not %d x %d fp32\n", argv[1], rows, width);
    return 1;
  }
  std::fclose(in);
  float* logits = nullptr;
  int* first = nullptr;
  cudaMalloc(&logits, host.size() * sizeof(float));
  cudaMalloc(&first, static_cast<size_t>(rows) * sizeof(int));
  cudaMemcpy(logits, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
  const cudaError_t err = alpha == 15 ? launch<solve::kEntmax15>(klass, logits, first, rows, width)
                                      : launch<solve::kEntmax2>(klass, logits, first, rows, width);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "LAUNCH_ERROR %s\n", cudaGetErrorName(err));
    return 2;
  }
  std::vector<int> out(rows);
  cudaMemcpy(out.data(), first, out.size() * sizeof(int), cudaMemcpyDeviceToHost);
  std::FILE* to = std::fopen(argv[2], "wb");
  if (to == nullptr || std::fwrite(out.data(), sizeof(int), out.size(), to) != out.size()) {
    std::fprintf(stderr, "%s: not written\n", argv[2]);
    return 1;
  }
  std::fclose(to);
  return 0;
}
