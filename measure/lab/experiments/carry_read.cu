// measure/lab/experiments/carry_read.cu -- QUESTION: does the LIBRARY's readout (carry/carry_read.cuh) -- a read slot's 64 readers' coefficients
// expanded from the staged bytes into register A, stepped on the image's rows (B) over the read tile's leaves and on its den plane, the sums added from
// registers at the readers' output lines -- leave `num` and `den` equal to the oracle's readout of the state the folds publish, at both of its compiled
// forms (a read tile's inner level wide or narrow) and with a narrow level, and what does a window cost a CTA with every component built?
// METHOD: the composed kernel (`carry_cta`: the supply, the folds and the readout built) on a plan written by the host, over the first CTAs' boxes alone
// (the grid is those CTAs, so the output is their boxes' readout), the operands the bundle's contract (a masked level's byte zero where its mask bit is,
// random elsewhere; random scales and bf16 values). The host forms the state as of each window's start from every token's bf16 coefficient in double,
// rounds it to the image's bf16, and reads it out by each reader's bf16 coefficient (the kernel's rounding: the bytes' product times the scales' product,
// one rounding, then bf16), comparing `num` and `den` within bf16's rounding and the sums' order. ROWS: four plans checked (4 windows), the design
// plan timed over the whole grid (256 windows), and its stamped twin (the lab's warpline stamps: every warp's launch entry and exit), read by
// `lab trace`.
// TIMELINE: the supply lists and copies; a readout warp waits a read slot, forms its readers' scales, expands its first k-step's A, then a k-step's two
// steps (the image's 64 channels, the den's 8 columns) and the next k-step's A under them, the slot's adds after its last; live a readout thread's 36
// sums, 8 of A, its readers' scales and the tile's facts.
// see docs/lab/carry_read.md
#include <cmath>
#include <cstring>
#include <random>

#include "lab.cuh"
#include "carry/carry_kernel.cuh"

namespace carry_read {

namespace carry = fsla::carry::detail;
namespace ce = fsla::carry::entry;
namespace plan = fsla::plan;
using Bt = ::denseref::arch::BuildTag<::denseref::arch::Build{900}>;

//: FIXED by the check: the first CTAs' boxes are read out and compared
constexpr int kChecked = 4;

//: THE STAMPS' SITES (warpline's phase sites): a warp's launch entry and exit
constexpr uint32_t kSites = 0xc000u, kEntry = 0, kExit = 1;
//: the traced row's rows, a device symbol so no role holds its address across its loops
__device__ unsigned long long* g_rows;

//: THE CTA, its stamped variant (`TRACE`) marking every warp's launch entry and exit -- each mark's row bound where it is made, so no register
//: crosses a role's body (a readout's mark a window, bound in its loop, spills the readout's 80: the build's)
//: A WARP'S ROW BOUND from an opaque thread index (`Trace::bind`'s, made here): the roles' own lane and warp facts are formed apart from it, so none
//: is held across the roles from the entry's mark (held, they spill the supply's 64)
template <bool TRACE>
__device__ __forceinline__ void bound(lab::Trace<TRACE>& tr, uint32_t after) {
  if constexpr (TRACE) {
    const int thread = ::denseref::ops::opaque(static_cast<int>(threadIdx.x));
    tr.row.to = reinterpret_cast<warpline::Entry*>(
        g_rows + static_cast<long long>(blockIdx.x * (ce::kThreads / 32) + thread / 32) * lab::Trace<true>::kRow + 32);
    tr.row.n = after;
    tr.row.mine = (thread & 31) == 0;
  }
}

//: THE STAMPED VARIANT'S CLOCK, `WarpSpan`'s words stored as read (`end` 0 the start, 1 the end) by an opaque thread index: a start held across the
//: roles spills the supply's 64 beside the stamps
__device__ __forceinline__ void clocked(long long* times, int end) {
  const long long t = clock64();
  const int thread = ::denseref::ops::opaque(static_cast<int>(threadIdx.x));
  if ((thread & 31) == 0) times[2 * (blockIdx.x * (ce::kThreads / 32) + thread / 32) + end] = t;
}

template <bool TRACE>
__global__ void __launch_bounds__(ce::kThreads, 1) timed(const __grid_constant__ ce::CarryArgs a, long long* times) {
  {
    lab::Trace<TRACE> tr;
    bound(tr, 0);
    tr.mark(warpline::kPhaseBegin, kSites + kEntry);
  }
  carry::NoTrace none;
  if constexpr (TRACE) {
    clocked(times, 0);
    carry::carry_cta<Bt, 2>(a, none);
    clocked(times, 1);
  } else {
    lab::WarpSpan clock;
    clock.start();
    carry::carry_cta<Bt, 2>(a, none);
    clock.stop(times);
  }
  lab::Trace<TRACE> tr;
  bound(tr, lab::kMarkEntries);
  tr.mark(warpline::kPhaseBegin, kSites + kExit);
  tr.close(0);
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

}  // namespace carry_read

int main(int argc, char** argv) {
  using namespace carry_read;
  lab::Bench b(argc, argv);
  for (const char* k : {"carry_read::timed<\\(bool\\)0>\\(", "carry_read::timed<\\(bool\\)1>\\("}) {
    b.expect(k, "HGMMA", ">=", 1);
    b.expect(k, "LOCAL_MEMORY_USED", "<=", 0);
    //: the folds' slot issues under their count's exits and the block's switch (carry_fold.md#steps); the readout's forms and lines' switches
    b.expect(k, "BSSY", "<=", 104);
    //: THE BUDGET is its page's (carry_read.md#budget: a k-step 48 wide, 40 narrow, a slot 95; its classes there): a wgmma kernel's `Bench::budget` divides by counters the
    //: hopper model does not name yet, and the check refuses it, so the line is held by the page and the SASS price until that model lands
    b.exempt(k, "a wgmma kernel's budget divisor is owed with the hopper counters model; the readout's line is carry_read.md#budget");
  }
  //: the supply's loops and the slots' waits (carry_supply's), the folds' and the readout's slot loops
  b.expect("carry_read::timed<\\(bool\\)", "LOOP_CONVERGENCE", "<=", 190);
  //: its traced row runs under `warpline run --stamps`
  b.traces();
  if (b.expect_only) return 0;
  constexpr int kWidth = 256, kG = 2, kLevels = 2, kBits = 8, kCh = 64;
  //: the traced row's rows: a row a warp of every CTA an SM
  unsigned long long* trace_rows;
  const size_t trace_words = static_cast<size_t>(b.sms) * (ce::kThreads / 32) * lab::Trace<true>::kRow;
  LAB_CHECK(cudaMalloc(&trace_rows, trace_words * 8));
  LAB_CHECK(cudaMemset(trace_rows, 0, trace_words * 8));
  LAB_CHECK(cudaMemcpyToSymbol(g_rows, &trace_rows, sizeof(trace_rows)));
  auto run_call = [&](const Cell& c, int windows, bool checked, bool traced, const std::string& name) {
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
    void *dws, *dvalues;
    void* drows[2][2];
    void* dscales[2][2];
    LAB_CHECK(cudaMalloc(&dws, ws.size()));
    LAB_CHECK(cudaMemcpy(dws, ws.data(), ws.size(), cudaMemcpyHostToDevice));
    LAB_CHECK(cudaMalloc(&dvalues, values.size() * 2));
    LAB_CHECK(cudaMemcpy(dvalues, values.data(), values.size() * 2, cudaMemcpyHostToDevice));
    ce::CarryArgs a{};
    for (int s = 0; s < 2; ++s)
      for (int l = 0; l < kLevels; ++l) {
        LAB_CHECK(cudaMalloc(&drows[s][l], rows[s][l].size()));
        LAB_CHECK(cudaMemcpy(drows[s][l], rows[s][l].data(), rows[s][l].size(), cudaMemcpyHostToDevice));
        LAB_CHECK(cudaMalloc(&dscales[s][l], scales[s][l].size() * 4));
        LAB_CHECK(cudaMemcpy(dscales[s][l], scales[s][l].data(), scales[s][l].size() * 4, cudaMemcpyHostToDevice));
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
    //: the readout's output lines, zeroed before each launch: a launch's adds are its readout
    const size_t lines = static_cast<size_t>(tokens) * kG;
    void *dnum, *dden;
    LAB_CHECK(cudaMalloc(&dnum, lines * kCh * 4));
    LAB_CHECK(cudaMalloc(&dden, lines * 4));
    a.num = static_cast<float*>(dnum);
    a.den = static_cast<float*>(dden);
    const int bytes = static_cast<int>(carry::Smem<Bt>::bytes);
    auto kernel = traced ? timed<true> : timed<false>;
    LAB_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const dim3 grid(static_cast<unsigned>(checked ? std::min(ctas, kChecked) : std::min(ctas, b.sms)));
    auto launch = [&] {
      LAB_CHECK(cudaMemsetAsync(dnum, 0, lines * kCh * 4));
      LAB_CHECK(cudaMemsetAsync(dden, 0, lines * 4));
      kernel<<<grid, ce::kThreads, bytes>>>(a, b.times);
    };
    launch();
    LAB_CHECK(cudaDeviceSynchronize());
    if (checked) {
      std::vector<float> num(lines * kCh), den(lines);
      LAB_CHECK(cudaMemcpy(num.data(), dnum, num.size() * 4, cudaMemcpyDeviceToHost));
      LAB_CHECK(cudaMemcpy(den.data(), dden, den.size() * 4, cudaMemcpyDeviceToHost));
      //: THE HOST'S READOUT: each checked box's state as of a window's start (bf16, as the image holds it), read by every reader of the window
      std::vector<double> want(num.size(), 0.0), room(num.size(), 0.0), want_den(den.size(), 0.0), room_den(den.size(), 0.0);
      for (int cta = 0; cta < static_cast<int>(grid.x); ++cta) {
        const int first[2] = {(cta / (kWidth / c.box[1])) * c.box[0], (cta % (kWidth / c.box[1])) * c.box[1]};
        const int leaves = c.box[0] * c.box[1];
        std::vector<double> state(static_cast<size_t>(leaves) * kCh, 0.0), mass(leaves, 0.0);
        std::vector<float> image(state.size()), image_den(leaves);
        for (int w = 0; w < windows; ++w) {
          for (size_t i = 0; i < state.size(); ++i) image[i] = bf16_round(static_cast<float>(state[i]));
          for (int n = 0; n < leaves; ++n) image_den[n] = bf16_round(static_cast<float>(mass[n]));
          //: the window's readers
          for (int t = w * 1024; t < (w + 1) * 1024 && t < tokens; ++t)
            for (int h = 0; h < kG; ++h) {
              const size_t r = static_cast<size_t>(t) * kG + h;
              const float s = scales[0][0][r] * scales[0][1][r];
              for (int x0 = 0; x0 < c.box[0]; ++x0) {
                const uint32_t b0 = rows[0][0][r * kWidth + first[0] + x0];
                if (b0 == 0) continue;
                for (int x1 = 0; x1 < c.box[1]; ++x1) {
                  const uint32_t p = b0 * rows[0][1][r * kWidth + first[1] + x1];
                  if (p == 0) continue;
                  const double coef = bf16_round(static_cast<float>(p) * s);
                  const size_t n = static_cast<size_t>(x0) * c.box[1] + x1;
                  for (int ch = 0; ch < kCh; ++ch) {
                    const double term = coef * image[n * kCh + ch];
                    want[r * kCh + ch] += term;
                    room[r * kCh + ch] += std::fabs(term);
                  }
                  want_den[r] += coef * image_den[n];
                  room_den[r] += std::fabs(coef * image_den[n]);
                }
              }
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
                mass[n] += coef;
                for (int ch = 0; ch < kCh; ++ch) state[n * kCh + ch] += coef * bf16_of(values[static_cast<size_t>(t) * kCh + ch]);
              }
          }
        }
      }
      //: within bf16's rounding of the image's entries against the host's (the folds' fp32 order) and the steps' fp32 order: 1% of the terms' sum
      long long wrong = 0;
      double worst = 0;
      for (size_t i = 0; i < num.size(); ++i) {
        const double off = std::fabs(num[i] - want[i]), allowed = 0.01 * room[i] + 1e-30;
        worst = std::max(worst, off / allowed);
        wrong += off > allowed;
      }
      for (size_t i = 0; i < den.size(); ++i) wrong += std::fabs(den[i] - want_den[i]) > 0.01 * room_den[i] + 1e-30;
      b.check(name, wrong == 0, std::to_string(wrong) + " of " + std::to_string(num.size() + den.size()) + " output entries off the oracle's readout (worst " +
                                    std::to_string(worst) + " of its room) over the first " + std::to_string(grid.x) + " CTAs' boxes");
    } else {
      b.unchecked(name, "the design plan's call at 256 windows over the whole grid: its readout is the checked one's");
    }
    const lab::Samples cycles = b.variant(launch,
                                          [&] { return b.span(ce::kThreads / 32, static_cast<int>(grid.x)) / windows; });
    b.record(name, "cycles a window a CTA", cycles);
    if (traced) {
      //: the roles a warp, the folds' 8, the readout's 4, the supply's 4; CTA 0 and the middle one stamped
      std::vector<std::string> roles;
      for (int w = 0; w < ce::kThreads / 32; ++w) roles.push_back(w < 8 ? "fold" : w < 12 ? "readout" : "supply");
      const std::vector<std::pair<uint32_t, std::string>> legend = {
          {kSites + kEntry, "entry"}, {kSites + kExit, "exit"}};
      std::vector<int> stamped = {0};
      if (grid.x > 1) stamped.push_back(static_cast<int>(grid.x) / 2);
      b.trace(name, trace_rows, ce::kThreads / 32, stamped, roles, legend);
    }
  };
  //: the design cell's plan: the read tile 32 x 4, its inner level 4 digits (the narrow form)
  const Cell design{{32, 16}, {4, 16}, {32, 4}, 0, 1};
  run_call(design, 4, true, false, "the design plan (read tile 32 x 4, the narrow form), the outputs checked");
  //: the wide form: the read tile 4 x 16, a k-step's leaves along level 1; the fold tile 16 x 16 (two blocks a fold)
  run_call(Cell{{32, 16}, {16, 16}, {4, 16}, 0, 1}, 4, true, false, "read tile 4 x 16 (the wide form), the outputs checked");
  //: a narrow outer level: the box 2 x 256, the read tile 2 x 64 (level 0's two digits staged from the word that holds them)
  run_call(Cell{{2, 256}, {2, 32}, {2, 64}, 0, 1}, 4, true, false, "box 2 x 256, read tile 2 x 64 (a narrow outer level), the outputs checked");
  //: an inner level of one digit: the read tile 32 x 1, its leaves along level 0
  run_call(Cell{{32, 16}, {4, 16}, {32, 1}, 0, 1}, 4, true, false, "read tile 32 x 1 (level 1 one digit), the outputs checked");
  run_call(design, 256, false, false, "the design plan, the whole grid");
  run_call(design, 256, false, true, "the design plan, the whole grid, the launch's two edges stamped");
  return 0;
}
