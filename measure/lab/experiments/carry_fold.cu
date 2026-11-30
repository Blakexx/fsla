// measure/lab/experiments/carry_fold.cu -- QUESTION: does the LIBRARY's fold (carry/carry_fold.cuh) -- each slot's coefficients expanded from the staged
// bytes into register A and stepped on its value lines (B), the den its A fragments' sum, the state published a window into the image in the readout's
// order -- leave the image of every window equal to the oracle's state as of the window's start, at each of the folds' shares of the tiles and with a
// narrow level, and what does a window cost a CTA with the readout built?
// METHOD: the composed kernel (`carry_cta`, the supply and the readout built) on a plan written by the host, the operands the bundle's contract (a
// masked level's byte zero where its mask bit is, random elsewhere; random scales and bf16 values). The readout's tracer copies each window's image and
// den plane, as it reads them, into a log for the first CTAs; the host computes the state as of each window's start from every token's bf16 coefficient
// (the kernel's own rounding: the bytes' product times the scales' product, one rounding, then bf16) in double, and compares the image's bf16 within
// bf16's rounding and the sum's order. ROWS: three plans checked (4 windows), the design plan timed with the log off (256 windows), and its stamped
// twin (the lab's warpline stamps: every warp's launch entry and exit), read by `lab trace`.
// TIMELINE: the supply lists and copies; a fold warp waits a slot, expands its first issue's A, then a step and the next issue's A under it, a slot's
// issues its count's steps by its share's blocks; a window's image published (four matrix stores a block, its den by lanes 0 to 15) behind the readout's
// release; live a fold thread's 136 state registers, 8 of A, its packed offsets.
// see docs/lab/carry_fold.md
#include <cmath>
#include <cstring>
#include <random>

#include "carry_harness.cuh"

namespace carry_fold {

namespace carry = fsla::carry::detail;
namespace ce = fsla::carry::entry;
namespace plan = fsla::plan;
using Bt = ::denseref::arch::BuildTag<::denseref::arch::Build{900}>;

constexpr int kLogged = 4, kLoggedWindows = 4;
constexpr int kImageBytes = carry::kImageRows + carry::kDenPlane;

__device__ uint8_t* g_log;

//: THE TRACER: the readout's threads copy each window's image and den plane, 16 bytes a thread a turn, for the first CTAs and windows
template <bool LOG>
struct Log {
  __device__ __forceinline__ void slot(int, int, const carry::SlotWord&, uint32_t) {}
  __device__ __forceinline__ void image(int window, uint32_t at) {
    if (!LOG || blockIdx.x >= kLogged || window >= kLoggedWindows) return;
    uint8_t* const out = g_log + (static_cast<size_t>(blockIdx.x) * kLoggedWindows + window) * kImageBytes;
#pragma unroll 1
    for (int i = 16 * static_cast<int>(threadIdx.x & 127); i < kImageBytes; i += 16 * 128) {
      *reinterpret_cast<uint4*>(out + i) = ::denseref::ops::load_shared_u128(at + i);
    }
  }
};

//: THE CTA through the carry's stamped harness (`carry_harness.cuh`): `LOG` copies the images, `TRACE` marks every warp's launch entry and exit
template <bool LOG, bool TRACE>
__global__ void __launch_bounds__(ce::kThreads, 1) timed(const __grid_constant__ ce::CarryArgs a, long long* times) {
  Log<LOG> tr;
  carry_harness::cta<Bt, TRACE>(a, tr, times);
}

float bf16_round(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  float r;
  std::memcpy(&r, &u, 4);
  return r;
}

float bf16_of(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float r;
  std::memcpy(&r, &u, 4);
  return r;
}

//: A CELL: the box, the tiles, the masked level of each side
struct Cell {
  int box[2], fold_tile[2], read_tile[2];
  int write_masked, read_masked;
};

}  // namespace carry_fold

int main(int argc, char** argv) {
  using namespace carry_fold;
  lab::Bench b(argc, argv);
  for (const char* k : {"carry_fold::timed<\\(bool\\)0, \\(bool\\)0>\\(", "carry_fold::timed<\\(bool\\)1, \\(bool\\)0>\\(",
                        "carry_fold::timed<\\(bool\\)0, \\(bool\\)1>\\("}) {
    b.expect(k, "HGMMA", ">=", 1);
    b.expect(k, "LOCAL_MEMORY_USED", "<=", 0);
    //: a slot's issues under its count's exits and the block's switch (carry_fold.md#steps)
    b.expect(k, "BSSY", "<=", 104);
    //: THE BUDGET is its page's (carry_fold.md#budget: an issue 85, its classes there): a wgmma kernel's `Bench::budget` divides by counters the
    //: hopper model does not name yet, and the check refuses it, so the line is held by the page and the SASS price until that model lands
    b.exempt(k, "a wgmma kernel's budget divisor is owed with the hopper counters model; the fold's line is carry_fold.md#budget");
  }
  //: the supply's loops and the slots' waits (carry_supply's), the folds' slot loops
  b.expect("carry_fold::timed<\\(bool\\)", "LOOP_CONVERGENCE", "<=", 190);
  //: its traced row runs under `warpline run --stamps`
  b.traces();
  if (b.expect_only) return 0;
  constexpr int kWidth = 256, kG = 2, kLevels = 2, kBits = 8, kCh = 64;
  unsigned long long* const trace_rows = carry_harness::rows(b);
  auto run_call = [&](const Cell& c, int windows, bool logged, bool traced, const std::string& name) {
    const int ctas = (kWidth / c.box[0]) * (kWidth / c.box[1]);
    const int tokens = windows * 1024, words = tokens / 32;
    std::mt19937 rng(20261129);
    const int heads[2] = {kG, 1};
    //: the masks, a bit a (token, digit) on a side's masked level, live with probability 1 / 64
    std::vector<uint8_t> live[2];
    for (int s = 0; s < 2; ++s) {
      live[s].assign(static_cast<size_t>(tokens) * heads[s] * kWidth, 0);
      for (auto& v : live[s]) v = rng() % 64 == 0;
    }
    const int masked[2] = {c.read_masked, c.write_masked};
    //: the operands: a masked level's byte zero where its bit is, random elsewhere; random scales; bf16 values in [-1, 1]
    std::vector<uint8_t> rows[2][2];
    std::vector<float> scales[2][2];
    for (int s = 0; s < 2; ++s)
      for (int l = 0; l < kLevels; ++l) {
        rows[s][l].resize(static_cast<size_t>(tokens) * heads[s] * kWidth);
        for (size_t i = 0; i < rows[s][l].size(); ++i) {
          const uint8_t v = static_cast<uint8_t>(1 + rng() % 255);
          rows[s][l][i] = l == masked[s] && !live[s][i] ? 0 : v;
        }
        scales[s][l].resize(static_cast<size_t>(tokens) * heads[s]);
        for (auto& v : scales[s][l]) v = (0.5f + static_cast<float>(rng() % 1000) / 1000.0f) / 255.0f;
      }
    std::vector<uint16_t> values(static_cast<size_t>(tokens) * kCh);
    for (auto& v : values) {
      const float x = bf16_round(static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000.0f);
      uint32_t u;
      std::memcpy(&u, &x, 4);
      v = static_cast<uint16_t>(u >> 16);
    }
    int width_bits[4] = {kBits, kBits, 0, 0};
    const int mask_bits[2] = {1 << c.read_masked, 1 << c.write_masked};
    const std::int64_t hs[2] = {kG, 1};
    const plan::CarryPlanLayout layout = plan::carry_plan_layout(kLevels, width_bits, mask_bits, hs, tokens, 1024);
    std::vector<uint8_t> ws(static_cast<size_t>(layout.bytes), 0);
    plan::CarryPlan rec{};
    rec.levels = kLevels;
    rec.read_heads = kG;
    for (int l = 0; l < 4; ++l) rec.box[l] = rec.fold_box[l] = rec.fold_tile[l] = rec.read_tile[l] = 1;
    for (int l = 0; l < 2; ++l) rec.box[l] = c.box[l], rec.fold_tile[l] = c.fold_tile[l], rec.read_tile[l] = c.read_tile[l];
    std::memcpy(ws.data(), &rec, sizeof(rec));
    //: the range words at the plan's tiles: a side's masked level's mask ORed over a tile's extent
    for (int side = 0; side < 2; ++side) {
      const int level = masked[side], extent = side == 1 ? c.fold_tile[level] : c.read_tile[level];
      auto* const out = reinterpret_cast<uint32_t*>(ws.data() + layout.region[side * 4 + level]);
      for (int h = 0; h < heads[side]; ++h)
        for (int r = 0; r < kWidth / extent; ++r)
          for (int w = 0; w < layout.words; ++w) {
            uint32_t word = 0;
            for (int t = 0; w < words && t < 32; ++t)
              for (int d = r * extent; d < (r + 1) * extent; ++d)
                word |= static_cast<uint32_t>(live[side][(static_cast<size_t>(w * 32 + t) * heads[side] + h) * kWidth + d]) << t;
            out[plan::carry_range_word(layout.words, kWidth / extent, h, r, w)] = word;
          }
    }
    void *dws, *dvalues, *dlog = nullptr;
    void* drows[2][2];
    void* dscales[2][2];
    LAB_CHECK(cudaMalloc(&dws, ws.size()));
    LAB_CHECK(cudaMemcpy(dws, ws.data(), ws.size(), cudaMemcpyHostToDevice));
    LAB_CHECK(cudaMalloc(&dvalues, values.size() * 2));
    LAB_CHECK(cudaMemcpy(dvalues, values.data(), values.size() * 2, cudaMemcpyHostToDevice));
    ce::CarryArgs a{};
    for (int s = 0; s < 2; ++s)
      for (int l = 0; l < kLevels; ++l) {
        //: the bundle's rows tile-major, as the supply reads them
        const std::vector<uint8_t> tiled = carry_harness::tile_major(rows[s][l], tokens, heads[s], kWidth);
        LAB_CHECK(cudaMalloc(&drows[s][l], tiled.size()));
        LAB_CHECK(cudaMemcpy(drows[s][l], tiled.data(), tiled.size(), cudaMemcpyHostToDevice));
        LAB_CHECK(cudaMalloc(&dscales[s][l], scales[s][l].size() * 4));
        //: the bundle's scales head-major, as the supply reads them
        const std::vector<float> held = carry_harness::head_major(scales[s][l], tokens, heads[s]);
        LAB_CHECK(cudaMemcpy(dscales[s][l], held.data(), held.size() * 4, cudaMemcpyHostToDevice));
        a.rows[s][l] = static_cast<const uint8_t*>(drows[s][l]);
        a.scales[s][l] = static_cast<const float*>(dscales[s][l]);
      }
    a.workspace = static_cast<const uint8_t*>(dws);
    a.layout = layout;
    a.values = static_cast<const __nv_bfloat16*>(dvalues);
    a.tokens = tokens;
    a.windows = windows;
    a.write_heads = 1, a.read_heads = kG, a.group = kG;
    a.d_v = a.dv = kCh, a.slices = 1;
    a.levels = kLevels;
    a.width_bits[0] = a.width_bits[1] = kBits;
    //: the readout's output lines (its adds land there; this row reads none of them)
    void *dnum, *dden;
    LAB_CHECK(cudaMalloc(&dnum, static_cast<size_t>(tokens) * kG * 64 * 4));
    LAB_CHECK(cudaMalloc(&dden, static_cast<size_t>(tokens) * kG * 4));
    a.num = static_cast<float*>(dnum);
    a.den = static_cast<float*>(dden);
    const size_t log_bytes = static_cast<size_t>(kLogged) * kLoggedWindows * kImageBytes;
    LAB_CHECK(cudaMalloc(&dlog, logged ? log_bytes : 16));
    const int bytes = static_cast<int>(carry::Smem<Bt>::bytes);
    auto k = logged ? timed<true, false> : traced ? timed<false, true> : timed<false, false>;
    LAB_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const dim3 grid(static_cast<unsigned>(std::min(ctas, b.sms)));
    LAB_CHECK(cudaMemcpyToSymbol(g_log, &dlog, sizeof(dlog)));
    k<<<grid, ce::kThreads, bytes>>>(a, b.times);
    LAB_CHECK(cudaDeviceSynchronize());
    if (logged) {
      std::vector<uint8_t> log(log_bytes);
      LAB_CHECK(cudaMemcpy(log.data(), dlog, log_bytes, cudaMemcpyDeviceToHost));
      long long wrong = 0, checked = 0;
      double worst = 0;
      const int rbits[2] = {31 - __builtin_clz(c.read_tile[0]), 31 - __builtin_clz(c.read_tile[1])};
      const int rgrid1 = 31 - __builtin_clz(c.box[1] / c.read_tile[1]);
      for (int cta = 0; cta < kLogged && cta < ctas; ++cta) {
        const int first[2] = {(cta / (kWidth / c.box[1])) * c.box[0], (cta % (kWidth / c.box[1])) * c.box[1]};
        //: THE HOST'S STATE: each window's start, every token's bf16 coefficient times its values, in double
        std::vector<double> num(static_cast<size_t>(c.box[0]) * c.box[1] * kCh, 0.0), sum(num.size(), 0.0);
        std::vector<double> den(static_cast<size_t>(c.box[0]) * c.box[1], 0.0);
        for (int w = 0; w < kLoggedWindows && w < windows; ++w) {
          const uint8_t* image = log.data() + (static_cast<size_t>(cta) * kLoggedWindows + w) * kImageBytes;
          for (int x0 = 0; x0 < c.box[0]; ++x0)
            for (int x1 = 0; x1 < c.box[1]; ++x1) {
              const size_t n = static_cast<size_t>(x0) * c.box[1] + x1;
              const int pos = (((x1 >> rbits[1]) | ((x0 >> rbits[0]) << rgrid1)) << (rbits[0] + rbits[1]))
                              | ((x0 & (c.read_tile[0] - 1)) << rbits[1]) | (x1 & (c.read_tile[1] - 1));
              for (int ch = 0; ch < kCh; ++ch) {
                uint16_t h;
                std::memcpy(&h, image + static_cast<size_t>(pos) * 128 + 16 * ((ch / 8) ^ (pos & 7)) + 2 * (ch % 8), 2);
                const double want = num[n * kCh + ch], got = bf16_of(h);
                const double off = std::fabs(got - want), room = 0.008 * std::fabs(want) + 1e-5 * sum[n * kCh + ch] + 1e-30;
                worst = std::max(worst, off / room);
                wrong += off > room;
                ++checked;
              }
              uint16_t h;
              std::memcpy(&h, image + carry::kImageRows + (pos >> 4) * carry::kDenStep + ((pos >> 3) & 1) * carry::kDenCore + 2 * (pos & 7), 2);
              const double got = bf16_of(h), off = std::fabs(got - den[n]);
              wrong += off > 0.008 * den[n] + 1e-6;
              ++checked;
            }
          //: fold the window's writes
          for (int t = w * 1024; t < (w + 1) * 1024 && t < tokens; ++t) {
            const float s = scales[1][0][t] * scales[1][1][t];
            for (int x0 = 0; x0 < c.box[0]; ++x0)
              for (int x1 = 0; x1 < c.box[1]; ++x1) {
                const uint32_t p = static_cast<uint32_t>(rows[1][0][static_cast<size_t>(t) * kWidth + first[0] + x0])
                                   * rows[1][1][static_cast<size_t>(t) * kWidth + first[1] + x1];
                if (p == 0) continue;
                const double coef = bf16_round(static_cast<float>(p) * s);
                const size_t n = static_cast<size_t>(x0) * c.box[1] + x1;
                den[n] += coef;
                for (int ch = 0; ch < kCh; ++ch) {
                  const double term = coef * bf16_of(values[static_cast<size_t>(t) * kCh + ch]);
                  num[n * kCh + ch] += term;
                  sum[n * kCh + ch] += std::fabs(term);
                }
              }
          }
        }
      }
      b.check(name, wrong == 0, std::to_string(wrong) + " of " + std::to_string(checked) + " image entries off the oracle's state (worst " +
                                    std::to_string(worst) + " of its room) over the first " + std::to_string(kLogged) + " CTAs' " +
                                    std::to_string(kLoggedWindows) + " windows");
    } else {
      b.unchecked(name, "the design plan's call at 256 windows with the log off: its fold is the checked one's");
    }
    const lab::Samples cycles = b.variant([&] { k<<<grid, ce::kThreads, bytes>>>(a, b.times); },
                                          [&] { return b.span(ce::kThreads / 32, static_cast<int>(grid.x)) / windows; });
    b.record(name, "cycles a window a CTA", cycles);
    if (traced) carry_harness::trace(b, name, trace_rows, static_cast<int>(grid.x));
  };
  //: the design cell's plan: the folds alternate tiles of one block
  const Cell design{{32, 16}, {4, 16}, {32, 4}, 0, 1};
  run_call(design, 4, true, false, "the design plan (fold tile 4 x 16, one block), the images checked");
  //: a tile of four blocks, two a fold from one ring (its second block's rows on level 0)
  run_call(Cell{{32, 16}, {16, 16}, {32, 4}, 0, 1}, 4, true, false, "fold tile 16 x 16 (two blocks a fold), the images checked");
  //: a narrow level: the box 2 x 256, the fold tile 2 x 32 (level 0's two digits staged from the word that holds them)
  run_call(Cell{{2, 256}, {2, 32}, {2, 64}, 0, 1}, 4, true, false, "box 2 x 256, fold tile 2 x 32 (a narrow level), the images checked");
  run_call(design, 256, false, false, "the design plan, the log off");
  run_call(design, 256, false, true, "the design plan, the log off, the launch's two edges stamped");
  return 0;
}
