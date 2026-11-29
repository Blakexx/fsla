// measure/lab/experiments/reader_factor.cu -- QUESTION: does the prefill readout's reader factor read the producer's
// scales head-major no slower than token-major? The owner ruled the scales' layout a free axis (2026-11-28: the fastest,
// where no consumer is slower); the producer writes them head-major `[B, H, T]` at ~36 us less than token-major
// `[B, T, H]` at its cell (`write_pattern`), and the readout (`fsla/ops/prefill.py`'s `reader_factor`) is the one
// built reader of a whole call's scales: each token's read levels' scales multiplied, into `[B H, T]`. METHOD: the
// factor at the cell (`layer-alt-entmax1.5-256x256-T65536-h4`: B 1, T 65,536, the read side's H = H_w G = 4 heads,
// two levels), a thread a (head, token), `t` fastest, its levels' two scales read and their product stored: from the
// scales TOKEN-MAJOR (a head's tokens 16 bytes apart) and HEAD-MAJOR (a head's tokens contiguous). THE CHECK: every
// product against the host's, exactly. ROWS: the two layouts, each its launch timed.
// TIMELINE: a thread's two loads, one multiply, one store. Live: two scales.
// see docs/internals/tools/lab.md#reader-factor
#include <cstdint>
#include <string>
#include <vector>

#include "lab.cuh"

namespace reader_factor {

//: FIXED by the cell: T, the read side's heads, the levels
constexpr int kTokens = 65536, kHeads = 4, kLevels = 2;
constexpr int kThreads = 256, kItems = kTokens * kHeads;

//: THE KERNEL: thread `i`'s (head `i / T`, token `i % T`) factor, the product of its levels' scales, from scales laid out
//: head-major (`HEAD_MAJOR`) or token-major
template <int HEAD_MAJOR>
__global__ void __launch_bounds__(kThreads) factor(const float* s0, const float* s1, float* r) {
  const int i = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int h = i / kTokens, t = i % kTokens;
  const int at = HEAD_MAJOR != 0 ? i : t * kHeads + h;
  r[i] = s0[at] * s1[at];
}

//: the scale of level `l` at (head `h`, token `t`): a value the product keeps exact
inline float scale_at(int l, int h, int t) {
  return 1.0f + static_cast<float>((t * 7 + h * 3 + l * 5) % 61) / 64.0f;
}

}  // namespace reader_factor

//: A ROW: its layout's scales filled, its factor checked against the host's exactly, its launch timed
template <int HEAD_MAJOR>
void run(lab::Bench& b, float* const* scales, float* r, const std::string& name) {
  using namespace reader_factor;
  std::vector<float> host(kItems);
  for (int l = 0; l < kLevels; ++l) {
    for (int h = 0; h < kHeads; ++h)
      for (int t = 0; t < kTokens; ++t) host[HEAD_MAJOR != 0 ? h * kTokens + t : t * kHeads + h] = scale_at(l, h, t);
    LAB_CHECK(cudaMemcpy(scales[l], host.data(), host.size() * 4, cudaMemcpyHostToDevice));
  }
  const auto go = [&] { factor<HEAD_MAJOR><<<kItems / kThreads, kThreads>>>(scales[0], scales[1], r); };
  LAB_CHECK(cudaMemset(r, 0, kItems * 4));
  go();
  LAB_CHECK(cudaDeviceSynchronize());
  LAB_CHECK(cudaMemcpy(host.data(), r, host.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (int h = 0; h < kHeads; ++h)
    for (int t = 0; t < kTokens; ++t) wrong += host[h * kTokens + t] != scale_at(0, h, t) * scale_at(1, h, t);
  b.check(name, wrong == 0, std::to_string(wrong) + " of " + std::to_string(kItems) + " factors differ");
  cudaEvent_t e0, e1;
  LAB_CHECK(cudaEventCreate(&e0));
  LAB_CHECK(cudaEventCreate(&e1));
  b.record(name, "microseconds a launch", b.variant(go, [&] {
             LAB_CHECK(cudaEventRecord(e0));
             go();
             LAB_CHECK(cudaEventRecord(e1));
             LAB_CHECK(cudaEventSynchronize(e1));
             float ms = 0;
             LAB_CHECK(cudaEventElapsedTime(&ms, e0, e1));
             return 1000.0 * ms;
           }));
  LAB_CHECK(cudaEventDestroy(e0));
  LAB_CHECK(cudaEventDestroy(e1));
}

int main(int argc, char** argv) {
  using namespace reader_factor;
  lab::Bench b(argc, argv);
  for (int m = 0; m < 2; ++m) b.expect(lab::kernel("factor", {m}), "LDG", ">=", kLevels);
  if (b.expect_only) return 0;
  float* scales[kLevels] = {};
  float* r = nullptr;
  for (float*& s : scales) LAB_CHECK(cudaMalloc(&s, kItems * 4));
  LAB_CHECK(cudaMalloc(&r, kItems * 4));
  const std::string cell = "the reader factor at the cell";
  run<0>(b, scales, r, cell + ", the scales token-major");
  run<1>(b, scales, r, cell + ", the scales head-major");
  for (float* s : scales) LAB_CHECK(cudaFree(s));
  LAB_CHECK(cudaFree(r));
  return 0;
}
