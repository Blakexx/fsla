// csrc/fsla/src/produce/produce.cuh -- THE PRODUCER'S FUSED FORWARD, one launch from the hidden states to the op's
// operands: its projection, solve, format, masks, gain and values. see
// docs/specs/kernels/producer.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "common/smem_layout.cuh"
#include "common/structure_switch.cuh"
#include "plan/levels.h"
#include "produce/solve.cuh"

namespace fsla {
namespace produce {
namespace detail {

//: FIXED by the roles: a CTA's token tile, two warpgroups' m64 steps
constexpr int kTileTokens = 128;
//: FIXED by the step: a warpgroup's tokens, `wgmma`'s m64, and a row tile of the format (plan/levels.h)
constexpr int kGroupTokens = 64;
static_assert(kGroupTokens == plan::kRowTileTokens, "a warpgroup's share is one row tile");
//: FIXED by the ring's form: the hidden a stage carries, a 128-byte swizzled line of bf16
constexpr int kKStep = 64;
//: FIXED by the format: a mask word is 32 tokens
constexpr int kWordTokens = 32;
//: FIXED by the format: a row block is a token's 16 bytes, the integer step's K (plan/levels.h)
constexpr int kBlockDigits = plan::kRowBlockDigits;
//: FIXED by the roles: a warpgroup's threads -- see docs/specs/kernels/producer.md
constexpr int kGroupThreads = 128;
constexpr int kMathThreads = 2 * kGroupThreads;
constexpr int kMathWarps = kMathThreads / 32;
//: the loader is a warpgroup, so its registers move to the math warpgroups (`setmaxnreg` trades whole warpgroups)
constexpr int kThreads = kMathThreads + kGroupThreads;
//: FIXED by the loader's one thread of work: its warpgroup's registers a thread after the trade
constexpr int kLoaderRegisters = 40;
//: FIXED by the solve: the registers its widest class is built and shown spill-free at (128 accumulators and its set)
constexpr int kSolveRegisters = 232;
//: FIXED by the ISA: the most registers a thread holds (255), by `setmaxnreg`'s eights
constexpr int kMostRegisters = 248;

//: THE REGISTER TRADE: a math thread's share of the card's file -- see docs/specs/kernels/producer.md
template <class Bt, int CTAS>
struct Registers {
  static constexpr int kLeft =
      (Bt::kTraits.caps.regs_per_sm / CTAS - kGroupThreads * kLoaderRegisters) / kMathThreads / 8
      * 8;
  static constexpr int kMath = kLeft < kMostRegisters ? kLeft : kMostRegisters;
  static_assert(kMath >= kSolveRegisters,
                "the solve's registers fit one CTA an SM on this card, not CTAS of them");
};

//: FIXED by the plan's parameter: the levels a plan holds (its `__grid_constant__` arrays)
constexpr int kMaxLevels = 4;
//: FIXED by the plan's parameter: the read heads a write head a plan holds
constexpr int kMaxGroup = 16;
constexpr int kMaxRows = kMaxGroup + 1;
constexpr int kMaxJobs = kMaxLevels * kMaxRows + 1;
//: FIXED by the barriers' room: the most stages the ring holds, whatever the card leaves
constexpr int kMaxStages = 8;

//: a level's two sides, each one tensor over its heads (the read side's query head `w G + g`)
enum Side : int { kRead = 0, kWrite, kSides };

enum JobKind : uint8_t { kWriteJob = 0, kReadJob, kValueJob };

//: FIXED by the step's widest n: the most weight rows a job stages
constexpr int kMostColumns = 256;
//: FIXED by the 128-byte swizzle: a stage's operand starts on its atom's 1,024-byte boundary, a row's K-step one line
constexpr int kSwizzleAtom = 1024;
constexpr int kLine = kKStep * 2;
//: FIXED by the copies' boxes: a stage's `x` [128 x 64] in one box, a job's weights in boxes of 64 rows (or 16, a class
//: narrower than 64)
constexpr int kXBytes = kTileTokens * kLine;
constexpr int kWideBox = 64, kNarrowBox = 16;
static_assert(kWideBox == 1 << 6 && kNarrowBox == 1 << 4, "a job's box count is its rows' shift");

//: FIXED by the stage's form: the gain's 16-row box after the widest class's weights, on a swizzle atom's boundary
constexpr int kGainRow = kTileTokens + kMostColumns;

//: A SWIZZLED ROW'S 16-BYTE CHUNK `c` of a stage's row `row`, where the copies' 128-byte swizzle lands it and the gain's reads
//: take it: tests/unit/test_produce_ring_layout.py holds it to the tensor map's swizzle -- see docs/specs/kernels/producer.md
__host__ __device__ constexpr uint32_t ring_chunk(int row, int c) {
  return static_cast<uint32_t>(row * kLine + 16 * (c ^ (row & 7)));
}

//: A RING STAGE: `x` [128 x 64], a job's weights [256 x 64], the gain's box [16 x 64]: bf16 128-byte swizzled lines
struct Stage {
  uint8_t bytes[(kGainRow + kNarrowBox) * kLine];
};

//: A TENSOR MAP (the driver's `CUtensorMap`, encoded by the host): opaque to the device code, its 128 bytes on a
//: 64-byte boundary in the plan's parameter space
struct alignas(64) Map {
  unsigned long long bits[16];
};

struct Bars;
struct Live;
struct Biases;
struct Ring;
struct CursorSlots;

//: a parked cursor: warpline's 16 bytes (a static_assert in produce.cu holds the size)
struct alignas(16) StampSlot {
  uint64_t words[2];
};

//: THE BIAS ROWS: a math warpgroup's two, a job's in the one its parity names, a column pair a thread
constexpr int kBiasRows = 2 * 2;

//: THE CTA'S LIVE WORDS: a (row, level)'s live digits
constexpr int kLiveWords = kMaxRows * kMaxLevels;

//: THE CTA'S SHARED MEMORY on the build `Bt`, `CTAS` CTAs an SM: the ring takes what the card leaves -- see
//: docs/specs/kernels/producer.md. The stamped variant adds the `CursorSlots` tile (docs/specs/measurement/stamps.md)
#if FSLA_STAMPED
template <class Bt, int CTAS>
using Smem =
    SmemLayout<Bt, CTAS, Fixed<Bars, uint64_t, 2 * kMaxStages>, Fixed<Live, unsigned, kLiveWords>,
               Fixed<Biases, float2, kBiasRows * kGroupThreads>,
               Fixed<CursorSlots, StampSlot, kMathWarps>, Rest<Ring, uint8_t>>;
#else
template <class Bt, int CTAS>
using Smem =
    SmemLayout<Bt, CTAS, Fixed<Bars, uint64_t, 2 * kMaxStages>, Fixed<Live, unsigned, kLiveWords>,
               Fixed<Biases, float2, kBiasRows * kGroupThreads>, Rest<Ring, uint8_t>>;
#endif

//: the ring's stages on the build: what its bytes hold past the swizzle atom's slack
template <class Bt, int CTAS>
constexpr int kFitStages = static_cast<int>((Smem<Bt, CTAS>::template kCount<Ring> - kSwizzleAtom)
                                            / static_cast<long long>(sizeof(Stage)));
template <class Bt, int CTAS>
constexpr int kStages = kFitStages<Bt, CTAS> < kMaxStages ? kFitStages<Bt, CTAS> : kMaxStages;

//: the bytes a launch reserves: the ring's stages and the slack that puts the first on the swizzle atom's boundary
template <class Bt, int CTAS>
constexpr int kReserved = static_cast<int>(Smem<Bt, CTAS>::template reserved_to<Ring>(
    kStages<Bt, CTAS> * static_cast<long long>(sizeof(Stage)) + kSwizzleAtom));

//: ONE JOB of a write head: a row span of its columns -- see docs/specs/kernels/producer.md
struct Job {
  uint8_t kind, level, head, activation;
  //: a write job's tied read heads, a bit each: their planes take copies of its rows
  uint16_t tied;
  //: a level job's first column of `route_W` (and of `route_bias`); the value job's first channel and its channels
  uint16_t column, span;
};

//: THE LAUNCH'S PLAN, its one `__grid_constant__` parameter -- see docs/specs/kernels/producer.md
struct Plan {
  //: `x` {hidden, T, B} in boxes {64, 128, 1}; `route_W` {hidden, C, H_w} in boxes {64, 64, 1} and {64, 16, 1}; bf16,
  //: 128-byte swizzled
  Map x, weights, weights16;
  //: `v_W` {hidden, d_v, H_w} in boxes {64, 16, 1}
  Map values_w;
  int batch, tokens, write_heads, group, levels, hidden, d_v, jobs;
  //: `route_bias` [H_w, bias_columns] fp32, or none
  const float* route_bias;
  int bias_columns;
  //: the gain's column of `route_W` (-1: none), its `gain_bias` [H_w], and the gain saved with the lo plane [B, H_w, T]
  int gain_column;
  const float* gain_bias;
  float* gain;
  //: TWO TOPOLOGIES (docs/specs/state/format.md#two-topologies): a level's ALIGNED width, the next power of two at or above 16
  //: holding its logical width -- the data format: its width class and its rows' and masks' layout (every block and mask
  //: column written, the digits past the logical width zero); and its LOGICAL width, 1 to 256: its projection's columns, its
  //: solve's (`pad` from it on) and the density's digits
  int widths[kMaxLevels];
  int logical_widths[kMaxLevels];
  bool masked[kMaxRows][kMaxLevels];
  Job job[kMaxJobs];
  //: a level-side's rows, scales and lo plane over its heads; its masks a row (read head `g`, the write side at `group`)
  uint8_t* rows[kSides][kMaxLevels];
  float* scales[kSides][kMaxLevels];
  uint8_t* lo[kSides][kMaxLevels];
  uint32_t* masks[kMaxRows][kMaxLevels];
  __nv_bfloat16* values;
  uint8_t* density;
  unsigned long long* counts;
  uint32_t* ticket;
};

//: THE LIBRARY'S TRACER: nothing -- see docs/specs/kernels/producer.md
struct NoTrace {
  __device__ __forceinline__ void phase(int) {}

  __device__ __forceinline__ void park() {}

  __device__ __forceinline__ void resume() {}

  __device__ __forceinline__ void wait_begin(int) {}

  __device__ __forceinline__ void wait_end(int) {}

  __device__ __forceinline__ void arrive(int) {}
};

//: a CTA's phases, as its tracer names them
enum Site : int {
  kSiteEntry = 0,
  kSiteSetup,
  kSiteWindow,
  kSiteSolve,
  kSiteEpilogue,
  kSiteTicket,
  kSiteExit,
  kSiteLoad
};

//: a ring barrier's number, as its tracer names it: a stage's FULL `slot`, its EMPTY `kMaxStages + slot`
constexpr int kEmptyId = kMaxStages;
//: a rendezvous' number, as its tracer names it: the CTA's setup's and its exit's `__syncthreads`, a math warpgroup `group`'s
//: bias row's `kBiasId + group`
constexpr int kStartId = 2 * kMaxStages, kExitId = kStartId + 1, kBiasId = kStartId + 2;

//: A WARPGROUP'S SHARE: sequence `b`'s row tile `tile` (tokens `[t0, t1)`) and write head `w`; `none` where it holds
//: no token, a vote's (warp-uniform, so a job's early exit leaves no warp partial before its collectives)
struct Share {
  int b, tile, t0, t1, w;
  bool none;
};

//: A CTA'S ITEM: sequence `b`'s 128-token tile `tile` and write head `w`, tiles fastest -- see
//: docs/specs/kernels/producer.md
struct Item {
  int b, tile, w;
};

//: CTA `item`'s item: the grid is 1-D, tiles fastest, then sequences, then write heads
__device__ __forceinline__ Item item_of(const Plan& p, int item) {
  const int tiles = (p.tokens + kTileTokens - 1) / kTileTokens, sequences = p.batch * tiles;
  return Item{item % sequences / tiles, item % tiles, item / sequences};
}

//: a math thread `tid`'s warpgroup share of its CTA's item: the tile's 64 tokens of its warpgroup
__device__ __forceinline__ Share share_of(const Plan& p, const Item& it, int tid) {
  const int group = tid / kGroupThreads, t0 = it.tile * kTileTokens + group * kGroupTokens;
  return Share{it.b,
               2 * it.tile + group,
               min(t0, p.tokens),
               min(t0 + kGroupTokens, p.tokens),
               it.w,
               ops::lane_ballot(t0 >= p.tokens) != 0u};
}

//: the bytes of one (sequence, write head)'s row tile of a level: its 16-digit blocks of 64 tokens' 16 bytes
__device__ __forceinline__ long long tile_bytes(int width) {
  return static_cast<long long>((width + kBlockDigits - 1) / kBlockDigits) * kGroupTokens
         * kBlockDigits;
}

//: A LEVEL ROW'S SCALES FOR ONE SHARE: quad lane 0 its two tokens' (a warp's 8 consecutive tokens one 32-byte sector,
//: head-major) -- see docs/specs/kernels/producer.md
__device__ __forceinline__ void store_scales(const Plan& p, const Share& s, int row, int level,
                                             int mine, const float (&scale)[2]) {
  if ((mine & 3) != 0) return;
  const int side = row == p.group ? kWrite : kRead;
  const int heads = side == kWrite ? p.write_heads : p.write_heads * p.group;
  const int head = side == kWrite ? s.w : s.w * p.group + row;
  float* const scales =
      p.scales[side][level] + (static_cast<long long>(s.b) * heads + head) * p.tokens;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int token = s.t0 + 16 * (mine >> 5) + ((mine & 31) >> 2) + 8 * j;
    if (token < s.t1) scales[token] = scale[j];
  }
}

//: A LEVEL JOB'S SCALES on a share, `scale` the solve's and `gain` the write row's: its own row's and each tied read
//: head's copy (ungained) -- see docs/specs/kernels/producer.md
__device__ __forceinline__ void epilogue(const Plan& p, const Job& job, const Share& s, int mine,
                                         const float (&scale)[2], const float (&gain)[2]) {
  if (s.none || job.kind == kValueJob) return;
  if (job.kind == kReadJob) {
    store_scales(p, s, job.head, job.level, mine, scale);
    return;
  }
  const float gained[2] = {scale[0] * gain[0], scale[1] * gain[1]};
  store_scales(p, s, p.group, job.level, mine, gained);
#pragma unroll 1
  for (int g = 0; g < p.group; ++g)
    if ((job.tied >> g) & 1u) store_scales(p, s, g, job.level, mine, scale);
}

//: a job's K-steps over the hidden axis
__device__ __forceinline__ int k_steps(const Plan& p) { return (p.hidden + kKStep - 1) / kKStep; }

//: the job carrying the gain's column: write level 0's, whose scale it multiplies (docs/specs/interface/operands.md)
__device__ __forceinline__ bool carries_gain(const Plan& p, const Job& job) {
  return job.kind == kWriteJob && job.level == 0 && p.gain_column >= 0;
}

//: a value job's channel rows, in the copies' 16-row boxes
__device__ __forceinline__ int span_rows(const Job& job) {
  return (job.span + kNarrowBox - 1) / kNarrowBox * kNarrowBox;
}

//: a job's width class: a level's, or a value job's channels'
__device__ __forceinline__ int job_rows(const Plan& p, const Job& job) {
  return class_width(class_of(job.kind == kValueJob ? span_rows(job) : p.widths[job.level]));
}

//: THE LOADER, its warpgroup's thread 0: each job's K-steps into the ring by tensor copies -- see
//: docs/specs/kernels/producer.md
template <int STAGES, class Tr>
__device__ __forceinline__ void load_role(const Plan& p, const Item& it, ops::SmemAddr ring,
                                          ops::SmemAddr full, ops::SmemAddr empty, int lane,
                                          Tr& tr) {
  if (lane != 0) return;
  tr.phase(kSiteLoad);

  int i = 0;
#pragma unroll 1
  for (int j = 0; j < p.jobs; ++j) {
    const Job& job = p.job[j];
    const int steps = k_steps(p), rows = job_rows(p, job);
    const bool value = job.kind == kValueJob, gain = carries_gain(p, job);
    const bool wide = !value && rows >= kWideBox;
    //: a box is 64 rows or 16: its count a shift, no division
    const int box = wide ? kWideBox : kNarrowBox;
    const int boxes = (value ? span_rows(job) : rows) >> (wide ? 6 : 4);
    const void* const map = value  ? static_cast<const void*>(&p.values_w)
                            : wide ? static_cast<const void*>(&p.weights)
                                   : static_cast<const void*>(&p.weights16);
    const uint32_t bytes = static_cast<uint32_t>(
        kXBytes + ((value ? span_rows(job) : rows) + (gain ? kNarrowBox : 0)) * kLine);
#pragma unroll 1
    for (int k = 0; k < steps; ++k, ++i) {
      const int slot = i % STAGES;
      if (i >= STAGES) {
        tr.wait_begin(kEmptyId + slot);
        ops::mbar_wait(empty + 8 * slot, ((i / STAGES) - 1) & 1);
        tr.wait_end(kEmptyId + slot);
      }
      const ops::SmemAddr at = ring + slot * static_cast<uint32_t>(sizeof(Stage)),
                          bar = full + 8 * slot;
      tr.arrive(slot);
      ops::mbar_expect_bytes(bar, ops::ByteCount{bytes});
      ops::stage_box_3d(at, &p.x, k * kKStep, it.tile * kTileTokens, it.b, bar);
#pragma unroll 1
      for (int r = 0; r < boxes; ++r)
        ops::stage_box_3d(at + kXBytes + r * box * kLine, map, k * kKStep, job.column + r * box,
                          it.w, bar);
      //: the gain's column, the first row of its box after the weights
      if (gain)
        ops::stage_box_3d(at + kGainRow * kLine, &p.weights16, k * kKStep, p.gain_column, it.w,
                          bar);
    }
  }
}

//: A LEVEL ROW'S BIAS, a thread's column pair, loaded before the steps -- see
//: docs/specs/kernels/producer.md
__device__ __forceinline__ float2 bias_pair(const Plan& p, const Job& job, int w, int mine) {
  const int width = p.logical_widths[job.level], c = 2 * mine;
  if (p.route_bias == nullptr || job.kind == kValueJob) return make_float2(0.0f, 0.0f);
  const float* const at =
      p.route_bias + static_cast<long long>(w) * p.bias_columns + job.column + c;
  return make_float2(c < width ? __ldg(at) : 0.0f, c + 1 < width ? __ldg(at + 1) : 0.0f);
}

//: A LEVEL ROW'S BIAS added behind the wait through the warpgroup's row for the job (a parity's: one rendezvous a job),
//: a column pair a shared load at an immediate offset -- see docs/specs/kernels/producer.md
template <int V, class Tr>
__device__ __forceinline__ void add_bias(const Plan& p, float2* row, const float2& own, int group,
                                         int mine, float (&d)[2 * V], Tr& tr) {
  if (p.route_bias == nullptr) return;
  row[mine] = own;
  //: the row's stores ordered before the steps' proxy reads the ring (the row is never a step's operand)
  ops::async_fence();
  tr.wait_begin(kBiasId + group);
  ops::rendezvous_group(1 + group, kGroupThreads);
  tr.wait_end(kBiasId + group);
  const float2* const lane = row + (mine & 3);
#pragma unroll
  for (int v = 0; v < V; v += 2) {
    const float2 b = lane[4 * (v >> 1)];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      d[acc(j, v)] += b.x;
      d[acc(j, v + 1)] += b.y;
    }
  }
}

//: FIXED by the descriptor: its address field counts 16-byte lines: a stage, a k16 step, a 64-column slice of B
constexpr uint32_t kStageLines = static_cast<uint32_t>(sizeof(Stage)) / 16, kStepLines = 2,
                   kSliceLines = 64 * kLine / 16;
//: FIXED by the ring's form: a stage's k16 steps
constexpr int kKSlices = kKStep / 16;
//: FIXED by docs/specs/kernels/carry-execution-tile.md: no step is wider than 64 columns
constexpr int kWidestStep = 64;

//: A STAGE'S STEPS: its FULL edge, the fence, a step a k16 slice and 64 columns, the commit -- see
//: docs/specs/kernels/producer.md
template <int N, int STAGES, bool FIRST, class Tr>
__device__ __forceinline__ void issue(float (&d)[N / 2], uint32_t i, uint64_t a0, uint64_t b0,
                                      ops::SmemAddr full, Tr& tr) {
  const uint32_t slot = i % STAGES;
  tr.wait_begin(static_cast<int>(slot));
  ops::mbar_wait(full + 8 * slot, (i / STAGES) & 1u);
  tr.wait_end(static_cast<int>(slot));
  //: a step's descriptor moves in its low word alone: a CTA's shared memory is under 2^14 lines
  const uint32_t at = slot * kStageLines;
  constexpr uint64_t kHigh = ~uint64_t{0} << 32;
  ops::steps_fence();
  constexpr int kStep = N < kWidestStep ? N : kWidestStep, kSlices = N / kStep;
#pragma unroll
  for (int s = 0; s < kKSlices; ++s)
#pragma unroll
    for (int c = 0; c < kSlices; ++c)
      ops::step_k<kStep>(
          reinterpret_cast<float(&)[kStep / 2]>(d[c * (kStep / 2)]),
          (a0 & kHigh) | (static_cast<uint32_t>(a0) + at + kStepLines * s),
          (b0 & kHigh) | (static_cast<uint32_t>(b0) + at + kStepLines * s + kSliceLines * c),
          !FIRST || s > 0);
  ops::steps_commit();
}

//: a stage's release: every math thread's arrival (a lane's branch inside the steps' pipeline serializes them)
template <int STAGES, class Tr>
__device__ __forceinline__ void release(uint32_t i, ops::SmemAddr empty, Tr& tr) {
  tr.arrive(static_cast<int>(kEmptyId + i % STAGES));
  ops::mbar_arrive(empty + 8 * (i % STAGES));
}

//: THE GAIN'S PART OF A STAGE on the CUDA cores under its steps: lane `t`'s products of token `t & 1` with the gain's
//: row over half `t >> 1`, its chunks bank-distinct under the swizzle -- see docs/specs/kernels/producer.md
//: FIXED by the line: a lane's half of a stage's 64 hidden, in 16-byte chunks
constexpr int kHalfChunks = kLine / 32;

__device__ __forceinline__ void gain_part(ops::SmemAddr stage, int group, int mine, float& z) {
  const int t = mine & 3;
  const int row = group * kGroupTokens + 16 * (mine >> 5) + ((mine & 31) >> 2) + 8 * (t & 1);
#pragma unroll
  for (int q = 0; q < kHalfChunks; ++q) {
    const int c = kHalfChunks * (t >> 1) + (q ^ (2 * (t & 1)));
    const uint4 a = ops::load_shared_vec16(stage + ring_chunk(row, c)),
                b = ops::load_shared_vec16(stage + ring_chunk(kGainRow, c));
    const uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      z = fmaf(ops::pair_lo(av[u]), ops::pair_lo(bv[u]), z);
      z = fmaf(ops::pair_hi(av[u]), ops::pair_hi(bv[u]), z);
    }
  }
}

//: THE PROJECTION of a job on a math warpgroup (`group` warp-uniform), a stage issued before the one before is
//: released, the gain's part (`z`) under every job's steps -- see docs/specs/kernels/producer.md
template <int N, int STAGES, class Tr>
__device__ __forceinline__ void project(float (&d)[N / 2], int steps, uint32_t& i,
                                        ops::SmemAddr ring, ops::SmemAddr full, ops::SmemAddr empty,
                                        int group, int mine, float& z, Tr& tr) {
  constexpr int kValues = N / 2;
  if (steps == 0) {
#pragma unroll
    for (int v = 0; v < kValues; ++v) d[v] = 0.0f;
    return;
  }
  const uint64_t a0 = ops::step_operand_k128(ring + group * kGroupTokens * kLine),
                 b0 = ops::step_operand_k128(ring + kXBytes);
  const auto stage = [&](uint32_t n) {
    return ring + (n % STAGES) * static_cast<uint32_t>(sizeof(Stage));
  };
  issue<N, STAGES, true>(d, i, a0, b0, full, tr);
  gain_part(stage(i), group, mine, z);
  ++i;
#pragma unroll 1
  for (int k = 1; k < steps; ++k) {
    issue<N, STAGES, false>(d, i, a0, b0, full, tr);
    gain_part(stage(i), group, mine, z);
    ++i;
    ops::steps_wait<1>();
    release<STAGES>(i - 2, empty, tr);
  }
  ops::steps_wait<0>();
  release<STAGES>(i - 1, empty, tr);
#pragma unroll
  for (int v = 0; v < kValues; ++v) ops::step_hold(d[v]);
}

//: THE GAIN of a quad's two tokens from its lanes' parts (`gain_part`): `softplus(z + gain_bias)` in fp32,
//: `max(y, 0) + log1p(e^-|y|)`, every lane of the quad holding both -- see docs/specs/kernels/producer.md
__device__ __forceinline__ void form_gain(const Plan& p, const Share& s, int mine, float z,
                                          float (&g)[2]) {
  z += ops::lane_xor(z, 2);
  const float y = z + __ldg(p.gain_bias + s.w);
  const float own = fmaxf(y, 0.0f) + log1pf(__expf(-fabsf(y)));
#pragma unroll
  for (int j = 0; j < 2; ++j) g[j] = ops::lane_broadcast(own, (mine & 28) + j);
}

//: THE GAIN SAVED for the backward with the lo plane, head-major, quad lane 0 its two tokens'
__device__ __forceinline__ void save_gain(const Plan& p, const Share& s, int mine,
                                          const float (&g)[2]) {
  if ((mine & 3) != 0) return;
  const long long run = (static_cast<long long>(s.b) * p.write_heads + s.w) * p.tokens;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int token = s.t0 + 16 * (mine >> 5) + ((mine & 31) >> 2) + 8 * j;
    if (token < s.t1) p.gain[run + token] = g[j];
  }
}

//: THE VALUES' SHARE: each token's channels raw, a channel pair a 4-byte store -- see
//: docs/specs/kernels/producer.md
template <int V>
__device__ __forceinline__ void store_values(const Plan& p, const Job& job, const Share& s,
                                             int mine, const float (&d)[2 * V]) {
  const int t = mine & 3, row = s.t0 + 16 * (mine >> 5) + ((mine & 31) >> 2);
  const long long stride = static_cast<long long>(p.write_heads) * p.d_v;
  __nv_bfloat16* const base =
      p.values + ((static_cast<long long>(s.b) * p.tokens + row) * p.write_heads + s.w) * p.d_v
      + job.column + 2 * t;
#pragma unroll
  for (int v = 0; v < V; v += 2) {
    const bool live = column(v, t) < job.span;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const __nv_bfloat162 pair = __floats2bfloat162_rn(d[acc(j, v)], d[acc(j, v + 1)]);
      if (live && row + 8 * j < s.t1)
        *reinterpret_cast<__nv_bfloat162*>(base + 8 * j * stride + column(v, 0)) = pair;
    }
  }
}

//: FIXED by the format: `rint` of a value under 2^22 is the low bits of the FFMA that adds 1.5 x 2^23 (docs/guides/ilp.md), a negative one's low byte its two's complement
constexpr float kRound = 12582912.0f;

//: A LEVEL'S TWO BYTES, `r` its level over the max: the digit `hi = rint(255 r)` and the signed residual
//: `lo = rint(254 (255 r - hi))`, each the low byte of its rounded float (`p = (hi + lo / 254) max / 255`; an exact zero
//: is (0, 0)) -- see docs/specs/kernels/producer.md
__device__ __forceinline__ void level_bytes(float r, float& hi, float& lo) {
  hi = fmaf(r, 255.0f, kRound);
  lo = fmaf(fmaf(r, 255.0f, kRound - hi), 254.0f, kRound);
}

//: a level-side row's tile of the share in `plane` (the rows or the lo plane): its first byte
__device__ __forceinline__ uint8_t* row_tile(const Plan& p, const Share& s,
                                             uint8_t* const (&plane)[kSides][kMaxLevels], int row,
                                             int level) {
  const int side = row == p.group ? kWrite : kRead;
  const int heads = side == kWrite ? p.write_heads : p.write_heads * p.group;
  const int head = side == kWrite ? s.w : s.w * p.group + row;
  const int tiles = (p.tokens + kGroupTokens - 1) / kGroupTokens;
  return plane[side][level]
         + ((static_cast<long long>(s.b) * heads + head) * tiles + s.tile)
               * tile_bytes(p.widths[level]);
}

//: four rounded values' low bytes as one word, in order
__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d) {
  return __byte_perm(__byte_perm(__float_as_uint(a), __float_as_uint(b), 0x0040),
                     __byte_perm(__float_as_uint(c), __float_as_uint(d), 0x0040), 0x5410);
}

//: A BLOCK'S LINE WORD for lane `t`: a quad's 16 bytes of a token's block lie two a lane at `2 t` and `8 + 2 t` (`ab`
//: the lane's two pairs); lane `t` takes the line's word `t` by two shuffles -- see
//: docs/specs/kernels/producer.md
__device__ __forceinline__ uint32_t line_word(uint32_t ab, int mine) {
  const int t = mine & 3, from = (mine & 28) + ((2 * t) & 3);
  const uint32_t x = ops::lane_broadcast(ab, from), y = ops::lane_broadcast(ab, from + 1);
  return __byte_perm(x, y, t < 2 ? 0x5410 : 0x7632);
}

//: a ballot's bits `t, t + 4, ..., t + 28` (a column's 8 tokens of a warp) as 8 bits
__device__ __forceinline__ uint32_t column_bits(uint32_t x, int t) {
  x = (x >> t) & 0x11111111u;
  x = (x | (x >> 3)) & 0x03030303u;
  x = (x | (x >> 6)) & 0x000F000Fu;
  return (x | (x >> 12)) & 0xFFu;
}

//: THE FORMAT AND THE MASK of a level job's two rows, `d` their levels over the max: a mask bit is set exactly where
//: the stored digit is nonzero -- see docs/specs/kernels/producer.md
template <int V, bool LO>
__device__ __forceinline__ void format(const Plan& p, const Job& job, const Share& s, int mine,
                                       const float (&d)[2 * V], unsigned* live) {
  constexpr int kBlocks = V / 4, kSlots = (V + 7) / 8;
  const int t = mine & 3, warp = mine >> 5, g = (mine & 31) >> 2, level = job.level;
  //: the row's blocks and tied heads as votes: uniform branches, never joins
  const int width = p.widths[level];
  const int blocks =
      ops::bit_count(ops::lane_ballot((mine & 31) < (width + kBlockDigits - 1) / kBlockDigits));
  const uint32_t tied =
      job.kind == kWriteJob
          ? ops::lane_ballot((mine & 31) < p.group && ((job.tied >> (mine & 31)) & 1u) != 0u)
          : 0u;
  const int line = 16 * warp + g;
  const int own = job.kind == kWriteJob ? p.group : job.head;
  uint32_t* const rows =
      reinterpret_cast<uint32_t*>(row_tile(p, s, p.rows, own, level)) + 4 * line + t;
  uint32_t* const los =
      LO ? reinterpret_cast<uint32_t*>(row_tile(p, s, p.lo, own, level)) + 4 * line + t : nullptr;

  //: the mask, the own row's: a column's half word of the warp's 16 tokens, formed as each slot's values land
  const bool masked = ops::lane_ballot(p.masked[own][level]) != 0u;
  const int words = (p.tokens + kWordTokens - 1) / kWordTokens,
            word = s.t0 / kWordTokens + (warp >> 1);
  const long long stream = static_cast<long long>(s.b) * p.write_heads + s.w;
  uint16_t* const halves =
      masked ? reinterpret_cast<uint16_t*>(p.masks[own][level] + (stream * words + word) * width)
                   + (warp & 1)
             : nullptr;
  uint32_t ballot[2] = {0u, 0u}, half[kSlots];
#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const bool token = s.t0 + line + 8 * j < s.t1;
      float f[4], l[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        level_bytes(token ? d[acc(j, 4 * b + u)] : 0.0f, f[u], l[u]);
        const uint32_t bits = ops::lane_ballot(f[u] > kRound);
        ballot[j] = ((4 * b + u) & 7) == g ? bits : ballot[j];
      }
      const uint32_t hi = line_word(pack4(f[0], f[1], f[2], f[3]), mine);
      const uint32_t lo = LO ? line_word(pack4(l[0], l[1], l[2], l[3]), mine) : 0u;
      if (b < blocks) {
        rows[b * kGroupTokens * 4 + 32 * j] = hi;
        if constexpr (LO) los[b * kGroupTokens * 4 + 32 * j] = lo;
      }
    }
    if ((b & 1) == 1 || b == kBlocks - 1) {
      half[b >> 1] = column_bits(ballot[0], t) | (column_bits(ballot[1], t) << 8);
      ballot[0] = ballot[1] = 0u;
    }
  }

  //: each tied read head's copy: the lane's own stored words read back (program order)
#pragma unroll 1
  for (uint32_t rest = tied; rest != 0u; rest &= rest - 1u) {
    const int head = ops::first_set(rest);
    uint32_t* const to =
        reinterpret_cast<uint32_t*>(row_tile(p, s, p.rows, head, level)) + 4 * line + t;
    uint32_t* const lo_to =
        LO ? reinterpret_cast<uint32_t*>(row_tile(p, s, p.lo, head, level)) + 4 * line + t
           : nullptr;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b)
#pragma unroll
      for (int j = 0; j < 2; ++j)
        if (b < blocks) {
          to[b * kGroupTokens * 4 + 32 * j] = rows[b * kGroupTokens * 4 + 32 * j];
          if constexpr (LO)
            lo_to[b * kGroupTokens * 4 + 32 * j] = los[b * kGroupTokens * 4 + 32 * j];
        }
  }
  if (!masked) return;

  //: the count's sum before the predicated stores: no collective follows a lane's branch
  unsigned count = 0u;
#pragma unroll
  for (int k = 0; k < kSlots; ++k) {
    const int v = 8 * k + g;
    count += v < V && column(v, t) < width && word < words ? __popc(half[k]) : 0u;
  }
  count = ops::lane_sum(count);
#pragma unroll
  for (int k = 0; k < kSlots; ++k) {
    const int v = 8 * k + g, c = column(v, t);
    if (v < V && c < width && word < words) halves[2 * c] = static_cast<uint16_t>(half[k]);
  }
  if ((mine & 31) == 0) atomicAdd(live + own * kMaxLevels + level, count);
}

//: A JOB on a math thread's two tokens at its width class: its projection, then a level job's bias, pads and solve, or
//: the value job's values (one projection a class: a second makes ptxas serialize every step, C7511)
//: -- see docs/specs/kernels/producer.md
template <int STAGES, bool LO, class Tr>
__device__ __forceinline__ void run_job(const Plan& p, const Job& job, const Share& s, uint32_t& i,
                                        ops::SmemAddr ring, ops::SmemAddr full, ops::SmemAddr empty,
                                        int group, int mine, float2* bias_row, unsigned* live,
                                        float (&scale)[2], float& z, Tr& tr) {
  const int t = mine & 3;
  const float2 bias = bias_pair(p, job, s.w, mine);
  uniform_switch<kClasses>(class_of(job_rows(p, job)), [&](auto c) __attribute__((always_inline)) {
    constexpr int V = class_width(decltype(c)::value) / 4;
    float d[2 * V];
    //: the cursor held through the window, whose waits and releases it stamps (a job's accumulators, under the solve's peak)
    tr.resume();
    tr.phase(kSiteWindow);
    project<4 * V, STAGES>(d, k_steps(p), i, ring, full, empty, group, mine, z, tr);
    tr.park();
    if (s.none) return;
    if (job.kind == kValueJob) {
      tr.phase(kSiteEpilogue);
      store_values<V>(p, job, s, mine, d);
      return;
    }

    tr.phase(kSiteSolve);
    add_bias<V>(p, bias_row, bias, group, mine, d, tr);
    pad<V>(d, p.logical_widths[job.level], t);
    uniform_switch<kActivations>(job.activation, [&](auto a) __attribute__((always_inline)) {
      constexpr int A = decltype(a)::value;
      if constexpr (A == kSoftmax) {
        softmax<V>(d, scale);
      } else {
        float tau[2];
        int first[2];
        entmax<V, A>(d, t, tau, scale, first);
        //: the levels over the max in place, `(1 - z / tau)_+` to the activation's power (`z` shifted by the max)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float inv = __fdividef(1.0f, tau[j]);
#pragma unroll
          for (int v = 0; v < V; ++v) {
            const float m = fmaxf(fmaf(d[acc(j, v)], -inv, 1.0f), 0.0f);
            d[acc(j, v)] = A == kEntmax15 ? m * m : m;
          }
        }
      }
    });

    tr.phase(kSiteEpilogue);
    format<V, LO>(p, job, s, mine, d, live);
  });
}

//: A MATH WARPGROUP: each job's projection and solve, then its epilogue -- see docs/specs/kernels/producer.md
template <int STAGES, bool LO, class Tr>
__device__ __forceinline__ void math_role(const Plan& p, const Share& s, ops::SmemAddr ring,
                                          ops::SmemAddr full, ops::SmemAddr empty, int group,
                                          int mine, float2* bias_rows, unsigned* live, Tr& tr) {
  uint32_t i = 0;
  //: the warp's cursor parked between its stamps, so the jobs' working sets hold none of it
  tr.park();
#pragma unroll 1
  for (int j = 0; j < p.jobs; ++j) {
    const Job& job = p.job[j];
    float scale[2] = {0.0f, 0.0f}, gain[2] = {1.0f, 1.0f}, z = 0.0f;
    run_job<STAGES, LO>(p, job, s, i, ring, full, empty, group, mine,
                        bias_rows + (j & 1) * kGroupThreads, live, scale, z, tr);
    //: after the solve, its working set holding the lane's one part (the job's kind read again, not held)
    if (!s.none && ops::lane_ballot(carries_gain(p, job)) != 0u) {
      form_gain(p, s, mine, z, gain);
      if constexpr (LO) save_gain(p, s, mine, gain);
    }
    epilogue(p, job, s, mine, scale, gain);
  }
  tr.resume();
}

//: the row whose count is `row`'s on level `l`: a read head the level's write job ties takes the write side's mask, so its
//: count -- read off the job's tied bits, whatever buffer its mask entry names
__device__ __forceinline__ int counted_row(const Plan& p, int row, int l) {
  int from = row;
#pragma unroll 1
  for (int j = 0; j < p.jobs; ++j) {
    const Job& job = p.job[j];
    const bool ties = row < p.group && ((job.tied >> row) & 1u) != 0u;
    if (job.kind == kWriteJob && job.level == l && ties) from = p.group;
  }
  return from;
}

//: a level's density byte from its live digits `n` of `total`: the nearest 256th, a half up, held to 1..256, less one
//: -- the library's rule (docs/specs/interface/density.md)
__device__ __forceinline__ uint8_t density_byte(unsigned long long n, unsigned long long total) {
  const unsigned long long share = (2ull * 256ull * n + total) / (2ull * total);
  return static_cast<uint8_t>((share < 1ull ? 1ull : share > 256ull ? 256ull : share) - 1ull);
}

//: THE TICKET by the CTA's thread 0 after its stores: the masked rows' counts, then the launch's ticket, the last CTA
//: the density -- see docs/specs/kernels/producer.md
__device__ __forceinline__ void tickets(const Plan& p, const unsigned* live, int tid, int ctas) {
  if (tid != 0) return;
#pragma unroll 1
  for (int row = 0; row <= p.group; ++row)
#pragma unroll 1
    for (int l = 0; l < p.levels; ++l)
      if (p.masked[row][l])
        atomicAdd(&p.counts[row * kMaxLevels + l],
                  static_cast<unsigned long long>(live[row * kMaxLevels + l]));
  __threadfence();
  if (atomicAdd(p.ticket, 1u) != static_cast<unsigned>(ctas) - 1u) return;
  __threadfence();
#pragma unroll 1
  for (int row = 0; row <= p.group; ++row)
#pragma unroll 1
    for (int l = 0; l < p.levels; ++l) {
      const unsigned long long total =
          static_cast<unsigned long long>(p.batch) * p.tokens * p.write_heads * p.logical_widths[l];
      const int from = counted_row(p, row, l);
      const unsigned long long n = from == row ? atomicExch(&p.counts[row * kMaxLevels + l], 0ull)
                                               : p.counts[from * kMaxLevels + l];
      p.density[row * p.levels + l] = p.masked[row][l] ? density_byte(n, total) : uint8_t{255};
    }
  *p.ticket = 0u;
}

//: ONE CTA, `cta` of the grid's `ctas` and `tid` its thread (the entry's indices): a sequence's token tile and a write head,
//: tiles fastest -- see docs/specs/kernels/producer.md
template <class Bt, int CTAS, bool LO, class Tr>
__device__ __forceinline__ void produce_cta(const Plan& p, int cta, int ctas, int tid, Tr& tr) {
  using S = Smem<Bt, CTAS>;
  constexpr int kDepth = kStages<Bt, CTAS>;
  static_assert(kDepth >= 2, "the ring holds two stages on every card");
  tr.phase(kSiteEntry);
  const Item it = item_of(p, cta);
  unsigned* const live = S::template get<Live>();
  const ops::SmemAddr full = ops::smem_addr(S::template get<Bars>()), empty = full + 8 * kMaxStages;
  const ops::SmemAddr ring =
      (ops::smem_addr(S::template get<Ring>()) + kSwizzleAtom - 1) & ~(kSwizzleAtom - 1u);
  tr.phase(kSiteSetup);
  if (tid < kLiveWords) live[tid] = 0u;

  //: each stage's gain row zeroed once: a job staging no gain box reads a written row under its steps
  constexpr int kGainLineWords = kLine / 4;
  if (tid < kDepth * kGainLineWords)
    ops::store_shared_u32(ring + (tid / kGainLineWords) * static_cast<uint32_t>(sizeof(Stage))
                              + kGainRow * kLine + 4 * (tid % kGainLineWords),
                          0u);
  if (tid == 0)
#pragma unroll
    for (int s = 0; s < kDepth; ++s) {
      ops::mbar_init(full + 8 * s, 1);
      ops::mbar_init(empty + 8 * s, kMathThreads);
    }
  //: the barriers', live words' and gain rows' stores seen by the copies' proxy before any copy or step
  ops::async_fence();
  tr.wait_begin(kStartId);
  __syncthreads();
  tr.wait_end(kStartId);
  //: the role as a vote: ptxas then knows each role's warps converged and guards no collective in them
  if (ops::lane_ballot(tid < kMathThreads) != 0u) {
    ops::registers_up<Registers<Bt, CTAS>::kMath>();
    //: the warpgroup as a warp-uniform value (a vote's count) for the steps' descriptors
    const int group = ops::bit_count(ops::lane_ballot(tid >= kGroupThreads)) / 32;
    math_role<kDepth, LO>(p, share_of(p, it, tid), ring, full, empty, group, tid % kGroupThreads,
                          S::template get<Biases>() + 2 * kGroupThreads * (tid / kGroupThreads),
                          live, tr);
  } else {
    ops::registers_down<kLoaderRegisters>();
    load_role<kDepth>(p, it, ring, full, empty, tid - kMathThreads, tr);
  }
  tr.phase(kSiteTicket);
  tr.wait_begin(kExitId);
  __syncthreads();
  tr.wait_end(kExitId);
  tickets(p, live, tid, ctas);
  tr.phase(kSiteExit);
}

}  // namespace detail
}  // namespace produce
}  // namespace fsla
