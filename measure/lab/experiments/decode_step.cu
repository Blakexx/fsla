// measure/lab/experiments/decode_step.cu -- QUESTION: what does the LIBRARY's decode step -- its prologue, its walk at
// G 1, 2 and 4 and its finish, composed as the library composes them -- cost a step on the H100, against the step's
// floor (its touched pages' bytes at the HBM rates) and the prediction its components' measured prices make? ROWS, each
// at d_v 64 and 32 unless named, untraced and with every warp's phases stamped: ALTERNATING (write sparse on the outer
// level, 16 live digits of 256, read sparse on the inner: 16 digits, one a run) at (256, 256) over 64 write heads, the
// floor page's cell, at G 1, 2 and 4 (every query head reading the same digits: the union exact); DENSE (every digit
// live on both sides) and SCATTERED READS (the write side dead, the read side's 16 inner digits one a run) at
// (256, 256) over 64 heads; ONE HEAD of the alternating cell (its visits spread over the SMs); the SETUP (16, 16), one
// head, sparse both sides; and the LAUNCH alone, the step's launch shape with an empty body, at one CTA and at the
// 64-head cells' grid. DECIDING ROWS at d_v 64: HEADS DISAGREEING at G 4 (the odd query heads read 16 outer digits
// whole, the even ones the alternating cell's: the union's whole atoms, most with one live leaf); SCATTERED READS with
// one visit a head (64 CTAs: no join, half the SMs); at the L2 fetch grain of 32 bytes; and its traced twin with every
// CTA stamped (which CTA ends the step).
// METHOD: this file compiles the library's device code (`decode/decode_kernel.cuh`) and puts a clock around the kernel
// body the library's `decode_step_kernel` is, a CTA an SM of 512 threads; the grid and the visits are the launch
// function's (`plan::decode_grid`). The plane holds small integers (an s16 hi at exponent -8, a zero lo, a mass of 1
// to 8), every live digit is 255 under a scale of 1 (an amplitude of exactly 1), the value integers: every sum is exact
// and order-free, so the check compares every query head's output with the host's bit for bit, and every leaf the
// first head wrote byte for byte. A row is the launch's time by events; its bytes are the work function's
// (measure/floors/decode_step_work.py), the device's 64-byte grain.
// TIMELINE: a CTA's visit (its first its own index) is its prologue (three CTA barriers, each warp's first take under
// them), then each warp's walk -- take a block of positions a block ahead, issue an item's copies into its ring K - 1
// items ahead of its compute, compute it from shared memory, its own sync the slot's release -- then the finish (two
// barriers, a fold in the rings' bytes; a head of several visits its adds' fence, the join and its last visit's reads, a
// round trip each; a lone visit its outputs from the fold). Stamped: the stage, the lists, the terms, the walk, the fold,
// the join, the outputs. Live: 8 G + ceil(G / kLanes) sums a lane, a leaf's hi and lo words, the cursor's live leaves,
// the take; the cursor's weights in the lane group's shared row.
// see docs/internals/tools/lab.md#decode-step
#include "lab.cuh"
#include "decode/decode_kernel.cuh"

#include <cmath>
#include <cstring>
#include <vector>

namespace decode_step {

namespace dd = fsla::decode::detail;
using Bt = ::denseref::arch::BuildTag<::denseref::arch::Build{900}>;
constexpr int kThreads = fsla::decode::DecodePlan<Bt::build>::kThreads, kWarps = kThreads / 32;
//: a phase's site in a warp's timeline: the launch's entry and exit, then the library's parts of a visit (`dd::Phase`)
constexpr uint32_t kPhases = 0xc000u, kEntry = 0, kExit = 1, kParts = 2;

//: THE STEP'S PHASES AS WARPLINE'S STAMPS: a visit's part a phase site
template <bool ON>
struct Phases {
  lab::Trace<ON>& row;

  __device__ __forceinline__ void phase(int part) const {
    row.mark(warpline::kPhaseBegin, kPhases + kParts + part);
  }
};

//: THE LIBRARY'S STEP (`Step::run`, the body `decode_step_kernel` is), the clock and the stamps the lab's
template <int DV, int LEVELS, int TRACE, int GROUP>
__global__ void __launch_bounds__(kThreads, 1) timed(fsla::decode::DecodeParams p, long long* times,
                                                     unsigned long long* trace) {
  using S = dd::Step<Bt, DV, LEVELS, GROUP>;
  lab::Trace<TRACE != 0> tr;
  tr.bind(trace);
  tr.mark(warpline::kPhaseBegin, kPhases + kEntry);
  lab::WarpSpan clock;
  clock.start();
  const S step(p);
  const Phases<TRACE != 0> phases{tr};
  step.run(phases);
  clock.stop(times);
  tr.mark(warpline::kPhaseBegin, kPhases + kExit);
  tr.close(0);
}

//: THE LAUNCH ALONE: the step's launch shape -- its parameter block, its threads, its shared memory -- and a body that
//: returns at once
template <int DV>
__global__ void __launch_bounds__(kThreads, 1) launch_only(fsla::decode::DecodeParams, long long*,
                                                           unsigned long long*) {}

//: the plane's contents: leaf `r` of atom `a` of head `h`, channel `ch`, an s16 at exponent -8 (the value itself), its mass
__host__ __device__ constexpr int hi_of(uint32_t a, int r, int ch) {
  return static_cast<int>((a * 7u + r * 3u + ch) % 61u) - 30;
}

__host__ __device__ constexpr float mass_of(uint32_t a, int r) {
  return static_cast<float>(1 + ((a + r) & 7));
}

//: the token's value at channel `ch`
constexpr float value_of(int ch) { return static_cast<float>(ch % 7 - 3); }

template <int DV>
__global__ void fill(uint8_t* plane, long long atoms) {
  using Page = fsla::state_page::Blocks<DV>;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < atoms * 16;
       i += stride) {
    const uint32_t a = static_cast<uint32_t>(i >> 4);
    const int r = static_cast<int>(i & 15);
    uint8_t* const page = plane + static_cast<long long>(a) * Page::kBytes;
    for (int ch = 0; ch < DV; ++ch)
      reinterpret_cast<int16_t*>(page + Page::kHi)[r * DV + ch] =
          static_cast<int16_t>(hi_of(a, r, ch));
    for (int ch = 0; ch < DV; ++ch) page[Page::kLo + r * DV + ch] = 0;
    for (int g = 0; g < DV / 32; ++g)
      page[Page::kExp + r * (DV / 32) + g] = static_cast<uint8_t>(-8);
    if (r == 0)
      for (uint32_t x = Page::kExp + 16 * (DV / 32); x < Page::kMass; ++x) page[x] = 0;
    reinterpret_cast<float*>(page + Page::kMass)[r] = mass_of(a, r);
  }
}

//: A CELL: two levels' widths, the write heads, each side's live digits a level (the same for every write head), the
//: query heads a write head, and the odd query heads' read digits where they differ from the even heads' (none: the same)
struct Cell {
  const char* name;
  int widths[2];
  int heads;
  std::vector<int> write[2], read[2];
  int group = 1;
  std::vector<int> odd[2] = {};
  //: a forced CTA count (-1: the launch function's wave), whether every CTA's phases are stamped, whether the row runs
  //: at d_v 32 too, and the L2's fetch grain it runs at (0: the device's)
  int ctas = -1;
  bool every_cta = false;
  bool narrow = true;
  int grain = 0;
};

std::vector<int> every(int width) {
  std::vector<int> d(width);
  for (int i = 0; i < width; ++i) d[i] = i;
  return d;
}

//: 16 of 256 digits spread one a 16-digit run, and 16 outer digits strided
std::vector<int> one_a_run(int width) {
  std::vector<int> d;
  for (int r = 0; r < width / 16; ++r) d.push_back(16 * r + (r * 7) % 16);
  return d;
}

std::vector<int> strided(int width, int n) {
  std::vector<int> d;
  for (int i = 0; i < n; ++i) d.push_back(i * (width / n));
  return d;
}

//: THE HOST'S REFERENCE: every query head's output as the step computes it (the read-only leaves' hi plane, the
//: written leaves' stored deposit; exact integers in fp32), and a written leaf's stored bytes
struct Host {
  static int exponent_of(double amax) {
    if (amax == 0.0) return 0;
    int e = 0;
    std::frexp(amax, &e);
    return std::max(e - 1 - 22, -126);
  }
};

template <int DV, int G>
void run(lab::Bench& b, const Cell& cell, int trace, unsigned long long* rows) {
  using Page = fsla::state_page::Blocks<DV>;
  using S = dd::Step<Bt, DV, 2, G>;
  const int B0 = cell.widths[0], B1 = cell.widths[1], H = cell.heads, Q = H * G, R = B0 + B1;
  const long long atoms = static_cast<long long>(B0) * B1 / 16;
  const std::string name = std::string(cell.name) + ", d_v " + std::to_string(DV)
                           + (G > 1 ? ", G " + std::to_string(G) : std::string())
                           + (trace ? ", every warp's phases stamped" : "");
  //: the operands: one sequence of `H` write heads, each read by `G` query heads; rows contiguous `[1, 1, heads, B_l]`
  std::vector<uint8_t> wrow[2], rrow[2];
  for (int l = 0; l < 2; ++l) {
    wrow[l].assign(static_cast<size_t>(H) * cell.widths[l], 0);
    rrow[l].assign(static_cast<size_t>(Q) * cell.widths[l], 0);
    for (int h = 0; h < H; ++h)
      for (int d : cell.write[l]) wrow[l][static_cast<size_t>(h) * cell.widths[l] + d] = 255;
    for (int q = 0; q < Q; ++q) {
      const bool odd = !cell.odd[0].empty() && (q % G) % 2 == 1;
      for (int d : odd ? cell.odd[l] : cell.read[l])
        rrow[l][static_cast<size_t>(q) * cell.widths[l] + d] = 255;
    }
  }
  std::vector<float> scales(Q, 1.0f);
  std::vector<__nv_bfloat16> v(static_cast<size_t>(H) * DV);
  for (int h = 0; h < H; ++h)
    for (int ch = 0; ch < DV; ++ch)
      v[static_cast<size_t>(h) * DV + ch] = __float2bfloat16(value_of(ch));
  uint8_t *dw[2], *dr[2], *plane;
  float *dscale, *yacc;
  __nv_bfloat16 *dv, *y;
  int32_t* queue;
  for (int l = 0; l < 2; ++l) {
    LAB_CHECK(cudaMalloc(&dw[l], wrow[l].size()));
    LAB_CHECK(cudaMalloc(&dr[l], rrow[l].size()));
    LAB_CHECK(cudaMemcpy(dw[l], wrow[l].data(), wrow[l].size(), cudaMemcpyHostToDevice));
    LAB_CHECK(cudaMemcpy(dr[l], rrow[l].data(), rrow[l].size(), cudaMemcpyHostToDevice));
  }
  LAB_CHECK(cudaMalloc(&dscale, Q * 4));
  LAB_CHECK(cudaMemcpy(dscale, scales.data(), Q * 4, cudaMemcpyHostToDevice));
  LAB_CHECK(cudaMalloc(&dv, v.size() * 2));
  LAB_CHECK(cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
  LAB_CHECK(cudaMalloc(&plane, static_cast<size_t>(H) * atoms * Page::kBytes));
  LAB_CHECK(cudaMalloc(&yacc, static_cast<size_t>(Q) * (DV + 1) * 4));
  LAB_CHECK(cudaMemset(yacc, 0, static_cast<size_t>(Q) * (DV + 1) * 4));
  LAB_CHECK(cudaMalloc(&y, static_cast<size_t>(Q) * DV * 2));
  LAB_CHECK(cudaMalloc(&queue, (3 * H + 2) * 4));
  std::vector<int32_t> q0(3 * H + 2, 0);
  for (int h = 0; h < H; ++h) q0[2 * H + h] = -1;
  LAB_CHECK(cudaMemcpy(queue, q0.data(), q0.size() * 4, cudaMemcpyHostToDevice));
  fsla::decode::DecodeParams p{};
  for (int l = 0; l < 2; ++l) {
    p.write[l] = {dw[l], H * cell.widths[l], cell.widths[l], 1};
    p.read[l] = {dr[l], Q * cell.widths[l], cell.widths[l], 1};
    p.write_scale[l] = {dscale, H, 1, 0};
    p.read_scale[l] = {dscale, Q, 1, 0};
    p.widths[l] = cell.widths[l];
    p.stored[l] = l;
  }
  p.row_offsets[0] = 0;
  p.row_offsets[1] = B0;
  p.v = {dv, H * DV, DV, 1};
  p.state = plane;
  p.y = y;
  p.yacc = yacc;
  p.queue = queue;
  p.atoms = static_cast<int>(atoms);
  p.bh_w = H;
  p.heads = Q;
  p.write_heads = H;
  p.by_bh_w = fsla::decode::divisor_of(H);
  p.by_write_heads = fsla::decode::divisor_of(H);
  p.d_v = DV;
  p.levels = 2;
  p.total_rows = R;
  p.eps = 1e-6f;
  fsla::plan::DecodeArgs args{};
  args.sms = b.sms;
  args.threads = kThreads;
  const fsla::plan::DecodeGrid grid =
      fsla::plan::decode_grid({DV, 2, G}, args, H, atoms, cell.ctas);
  p.ctas = grid.ctas;
  p.visits = grid.visits;
  const auto kernel = trace ? timed<DV, 2, 1, G> : timed<DV, 2, 0, G>;
  constexpr auto kSmem = S::Smem::bytes;
  LAB_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kSmem)));
  size_t device_grain = 0;
  LAB_CHECK(cudaDeviceGetLimit(&device_grain, cudaLimitMaxL2FetchGranularity));
  if (cell.grain) LAB_CHECK(cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, cell.grain));
  fill<DV><<<4096, 256>>>(plane, static_cast<long long>(H) * atoms);
  LAB_CHECK(cudaDeviceSynchronize());
  kernel<<<p.ctas, kThreads, kSmem>>>(p, b.times, rows);
  LAB_CHECK(cudaDeviceSynchronize());

  //: THE CHECK: every query head's output, and every leaf write head 0 wrote, against the host's
  std::vector<__nv_bfloat16> got(static_cast<size_t>(Q) * DV);
  LAB_CHECK(cudaMemcpy(got.data(), y, got.size() * 2, cudaMemcpyDeviceToHost));
  long long wrong = 0, bytes_wrong = 0;
  std::vector<uint8_t> page(Page::kBytes);
  for (int q = 0; q < Q; ++q) {
    const int h = q / G;
    std::vector<double> num(DV, 0.0);
    double den = 0.0;
    for (int d0 = 0; d0 < B0; ++d0)
      for (int d1 = 0; d1 < B1; ++d1) {
        const bool w =
            wrow[0][static_cast<size_t>(h) * B0 + d0] && wrow[1][static_cast<size_t>(h) * B1 + d1];
        const bool r =
            rrow[0][static_cast<size_t>(q) * B0 + d0] && rrow[1][static_cast<size_t>(q) * B1 + d1];
        const uint32_t a =
            static_cast<uint32_t>(h * atoms + (static_cast<long long>(d0) * B1 + d1) / 16);
        const int row = d1 % 16;
        if (r) {
          for (int ch = 0; ch < DV; ++ch) num[ch] += hi_of(a, row, ch) + (w ? value_of(ch) : 0.0f);
          den += mass_of(a, row) + (w ? 1.0 : 0.0);
        }
        if (w && q == 0) {
          LAB_CHECK(cudaMemcpy(page.data(), plane + static_cast<long long>(a) * Page::kBytes,
                               Page::kBytes, cudaMemcpyDeviceToHost));
          for (int g = 0; g < DV / 32; ++g) {
            double amax = 0;
            for (int ch = 32 * g; ch < 32 * g + 32; ++ch)
              amax =
                  std::max(amax, std::fabs(static_cast<double>(hi_of(a, row, ch) + value_of(ch))));
            const int e = Host::exponent_of(amax);
            bytes_wrong += static_cast<int8_t>(page[Page::kExp + row * (DV / 32) + g]) != e;
            for (int ch = 32 * g; ch < 32 * g + 32; ++ch) {
              const uint32_t m = static_cast<uint32_t>(static_cast<long long>(
                  std::ldexp(static_cast<double>(hi_of(a, row, ch) + value_of(ch)), -e)));
              bytes_wrong +=
                  page[Page::kHi + row * 2 * DV + 2 * ch] != static_cast<uint8_t>(m >> 8);
              bytes_wrong +=
                  page[Page::kHi + row * 2 * DV + 2 * ch + 1] != static_cast<uint8_t>(m >> 16);
              bytes_wrong += page[Page::kLo + row * DV + ch] != static_cast<uint8_t>(m);
            }
          }
          float stored = 0;
          std::memcpy(&stored, page.data() + Page::kMass + 4 * row, 4);
          bytes_wrong += stored != mass_of(a, row) + 1.0f;
        }
      }
    for (int ch = 0; ch < DV; ++ch) {
      const float want = static_cast<float>(num[ch]) / (static_cast<float>(den) + 1e-6f);
      const __nv_bfloat16 at = got[static_cast<size_t>(q) * DV + ch],
                          expect = __float2bfloat16(want);
      wrong += std::memcmp(&at, &expect, 2) != 0;
    }
  }
  b.check(name, wrong == 0 && bytes_wrong == 0,
          std::to_string(wrong) + " outputs and " + std::to_string(bytes_wrong)
              + " written bytes differ");
  //: THE TIME: events around each launch (the plane advances every launch; its bytes are the step's whatever it holds)
  cudaEvent_t e0, e1;
  LAB_CHECK(cudaEventCreate(&e0));
  LAB_CHECK(cudaEventCreate(&e1));
  const lab::Samples us = b.variant(
      [&] {
        LAB_CHECK(cudaEventRecord(e0));
        kernel<<<p.ctas, kThreads, kSmem>>>(p, b.times, rows);
        LAB_CHECK(cudaEventRecord(e1));
      },
      [&] {
        float ms = 0;
        LAB_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return static_cast<double>(ms) * 1e3;
      });
  b.record(name, "us a step", us);
  if (trace) {
    std::vector<std::string> roles(kWarps, "walker");
    const std::vector<std::pair<uint32_t, std::string>> names = {
        {kPhases + kEntry, "entry"},
        {kPhases + kExit, "exit"},
        {kPhases + kParts + dd::kPhasePrologue, "stage"},
        {kPhases + kParts + dd::kPhaseLists, "lists"},
        {kPhases + kParts + dd::kPhaseTerms, "terms"},
        {kPhases + kParts + dd::kPhaseWalk, "walk"},
        {kPhases + kParts + dd::kPhaseFinish, "fold"},
        {kPhases + kParts + dd::kPhaseJoin, "join"},
        {kPhases + kParts + dd::kPhaseOutputs, "outputs"}};
    //: the stamped CTAs: CTA 0 and the middle one, or every CTA (the step's tail: which CTA ends last)
    std::vector<int> stamped = {0};
    if (cell.every_cta)
      for (int c = 1; c < p.ctas; ++c) stamped.push_back(c);
    else if (p.ctas > 1)
      stamped.push_back(p.ctas / 2);
    b.trace(name, rows, kWarps, stamped, roles, names);
  }
  LAB_CHECK(cudaEventDestroy(e0));
  LAB_CHECK(cudaEventDestroy(e1));
  LAB_CHECK(cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, device_grain));
  for (int l = 0; l < 2; ++l) {
    LAB_CHECK(cudaFree(dw[l]));
    LAB_CHECK(cudaFree(dr[l]));
  }
  LAB_CHECK(cudaFree(dscale));
  LAB_CHECK(cudaFree(dv));
  LAB_CHECK(cudaFree(plane));
  LAB_CHECK(cudaFree(yacc));
  LAB_CHECK(cudaFree(y));
  LAB_CHECK(cudaFree(queue));
}

//: a cell's row at its group's arm
template <int DV>
void run_cell(lab::Bench& b, const Cell& cell, int trace, unsigned long long* rows) {
  if (cell.group == 4)
    run<DV, 4>(b, cell, trace, rows);
  else if (cell.group == 2)
    run<DV, 2>(b, cell, trace, rows);
  else
    run<DV, 1>(b, cell, trace, rows);
}

//: A LAUNCH ROW: the empty body on `ctas` CTAs, timed by events as a step's row is
template <int DV>
void launch_row(lab::Bench& b, int ctas, unsigned long long* rows) {
  using S = dd::Step<Bt, DV, 2, 1>;
  constexpr auto kSmem = S::Smem::bytes;
  LAB_CHECK(cudaFuncSetAttribute(launch_only<DV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kSmem)));
  const fsla::decode::DecodeParams p{};
  const std::string name = "LAUNCH, the step's shape and an empty body, " + std::to_string(ctas)
                           + (ctas == 1 ? " CTA" : " CTAs") + ", d_v " + std::to_string(DV);
  b.unchecked(name, "the launch alone: its body returns at once, so there is nothing to check");
  cudaEvent_t e0, e1;
  LAB_CHECK(cudaEventCreate(&e0));
  LAB_CHECK(cudaEventCreate(&e1));
  const lab::Samples us = b.variant(
      [&] {
        LAB_CHECK(cudaEventRecord(e0));
        launch_only<DV><<<ctas, kThreads, kSmem>>>(p, b.times, rows);
        LAB_CHECK(cudaEventRecord(e1));
      },
      [&] {
        float ms = 0;
        LAB_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return static_cast<double>(ms) * 1e3;
      });
  b.record(name, "us a step", us);
  LAB_CHECK(cudaEventDestroy(e0));
  LAB_CHECK(cudaEventDestroy(e1));
}

}  // namespace decode_step

int main(int argc, char** argv) {
  using namespace decode_step;
  lab::Bench b(argc, argv);
  //: its rows are traced: the lab runs it under `warpline run --stamps`
  b.traces();
  //: the walk's copies are the PIECES ring's (`cp.async`), its stores the deposit's
  b.expect(lab::kernel_family("decode_step::timed", {64}), "LDGSTS", ">=", 1);
  b.expect(lab::kernel_family("decode_step::timed", {32}), "LDGSTS", ">=", 1);
  //: THE LIBRARY'S DECLARATIONS, as csrc/fsla/src/decode/arms.bzl states them for the arms the rows compose
  for (int dv : {64, 32}) {
    b.expect(lab::kernel_family("decode_step::timed", {dv}), "LOOP_CONVERGENCE", "<=", 14);
    b.expect(lab::kernel_family("decode_step::timed", {dv}), "LOAD_IN_TRIP", "<=", 2);
  }
  if (b.expect_only) return 0;
  unsigned long long* rows = nullptr;
  const size_t trace_words = static_cast<size_t>(b.sms) * kWarps * lab::Trace<true>::kRow;
  LAB_CHECK(cudaMalloc(&rows, trace_words * 8));
  LAB_CHECK(cudaMemset(rows, 0, trace_words * 8));
  const Cell alternating = {"ALTERNATING 1/16, (256, 256), 64 heads",
                            {256, 256},
                            64,
                            {strided(256, 16), every(256)},
                            {every(256), one_a_run(256)}};
  const Cell scattered = {"SCATTERED READS, (256, 256), 64 heads",
                          {256, 256},
                          64,
                          {{}, {}},
                          {every(256), one_a_run(256)}};
  Cell grouped2 = alternating, grouped4 = alternating, disagreeing = alternating;
  grouped2.group = 2;
  grouped4.group = 4;
  disagreeing.name =
      "HEADS DISAGREEING, (256, 256), 64 heads: the odd query heads read 16 outer digits whole";
  disagreeing.group = 4;
  disagreeing.odd[0] = strided(256, 16);
  for (int& d : disagreeing.odd[0]) d += 8;
  disagreeing.odd[1] = every(256);
  disagreeing.narrow = false;
  Cell lone = scattered, every_end = scattered, grain32 = scattered;
  lone.name = "SCATTERED READS, (256, 256), 64 heads, one visit a head (64 CTAs)";
  lone.ctas = 64;
  lone.narrow = false;
  every_end.name = "SCATTERED READS, (256, 256), 64 heads, every CTA stamped";
  every_end.every_cta = true;
  every_end.narrow = false;
  grain32.name = "SCATTERED READS, (256, 256), 64 heads, the L2 fetch grain 32 bytes";
  grain32.grain = 32;
  grain32.narrow = false;
  const Cell cells[] = {
      alternating,
      {"DENSE, (256, 256), 64 heads",
       {256, 256},
       64,
       {every(256), every(256)},
       {every(256), every(256)}},
      scattered,
      {"ALTERNATING 1/16, (256, 256), one head",
       {256, 256},
       1,
       {strided(256, 16), every(256)},
       {every(256), one_a_run(256)}},
      {"SETUP, (16, 16), one head",
       {16, 16},
       1,
       {strided(16, 2), strided(16, 4)},
       {strided(16, 4), strided(16, 2)}},
      grouped2,
      grouped4,
      disagreeing,
      lone,
      grain32,
  };
  //: the launch alone, at the setup's one CTA and the 64-head cells' grid (`plan::decode_grid`)
  fsla::plan::DecodeArgs args{};
  args.sms = b.sms;
  args.threads = kThreads;
  launch_row<64>(b, 1, rows);
  launch_row<64>(b, fsla::plan::decode_grid({64, 2, 1}, args, 64, 4096, -1).ctas, rows);
  for (int trace : {0, 1})
    for (const Cell& cell : cells) {
      run_cell<64>(b, cell, trace, rows);
      if (cell.narrow) run_cell<32>(b, cell, trace, rows);
    }
  //: the tail's row: every CTA's phases stamped, traced alone
  run_cell<64>(b, every_end, 1, rows);
  LAB_CHECK(cudaFree(rows));
  return 0;
}
