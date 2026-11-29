// csrc/fsla/src/produce/produce.cuh -- THE PRODUCER'S FUSED FORWARD, one launch from the hidden states to the op's
// operands: its SKELETON, the projection, the solve and the stores built, every other component a stub. see
// docs/internals/produce/produce.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "common/smem_layout.cuh"
#include "common/structure_switch.cuh"
#include "produce/solve.cuh"

namespace fsla {
namespace produce {
namespace detail {

//: FIXED by the roles: a CTA's token tile, two warpgroups' m64 steps
constexpr int kTileTokens = 128;
//: FIXED by the step: a warpgroup's tokens, `wgmma`'s m64, and a row tile of the format
constexpr int kGroupTokens = 64;
//: FIXED by the ring's form: the hidden a stage carries, a 128-byte swizzled line of bf16
constexpr int kKStep = 64;
//: FIXED by the format: a mask word is 32 tokens
constexpr int kWordTokens = 32;
//: FIXED by the format: a row block is a token's 16 bytes, the integer step's K
constexpr int kBlockDigits = 16;
//: FIXED by the roles: a warpgroup's threads -- see docs/internals/produce/produce.md#roles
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

//: THE REGISTER TRADE: a math thread's share of the card's file -- see docs/internals/produce/produce.md#roles
template <class Bt, int CTAS>
struct Registers {
  static constexpr int kLeft =
      (Bt::traits.caps.regs_per_sm / CTAS - kGroupThreads * kLoaderRegisters) / kMathThreads / 8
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

//: A RING STAGE: a tile's `x` [128 x 64] and a job's weights [256 x 64], bf16, each row a 128-byte swizzled line
struct Stage {
  uint8_t bytes[(kTileTokens + kMostColumns) * kLine];
};

//: A TENSOR MAP (the driver's `CUtensorMap`, encoded by the host): opaque to the device code, its 128 bytes on a
//: 64-byte boundary in the plan's parameter space
struct alignas(64) Map {
  unsigned long long bits[16];
};

struct Bars;
struct Live;
struct Ring;

//: THE CTA'S LIVE WORDS: a (row, level)'s live digits, then the flag the tickets raise where the CTA is its write head's
//: sequence's last
constexpr int kLastSlot = kMaxRows * kMaxLevels, kLiveWords = kLastSlot + 1;

//: THE CTA'S SHARED MEMORY on the build `Bt`, `CTAS` CTAs an SM: the ring takes what the card leaves -- see
//: docs/internals/produce/produce.md#ring
template <class Bt, int CTAS>
using Smem = SmemLayout<Bt, CTAS, Fixed<Bars, uint64_t, 2 * kMaxStages>,
                        Fixed<Live, unsigned, kLiveWords>, Rest<Ring, uint8_t>>;

//: the ring's stages on the build: what its bytes hold past the swizzle atom's slack
template <class Bt, int CTAS>
constexpr int kFitStages = static_cast<int>((Smem<Bt, CTAS>::template count<Ring> - kSwizzleAtom)
                                            / static_cast<long long>(sizeof(Stage)));
template <class Bt, int CTAS>
constexpr int kStages = kFitStages<Bt, CTAS> < kMaxStages ? kFitStages<Bt, CTAS> : kMaxStages;

//: the bytes a launch reserves: the ring's stages and the slack that puts the first on the swizzle atom's boundary
template <class Bt, int CTAS>
constexpr int kReserved = static_cast<int>(Smem<Bt, CTAS>::template reserved_to<Ring>(
    kStages<Bt, CTAS> * static_cast<long long>(sizeof(Stage)) + kSwizzleAtom));

//: ONE JOB of a write head: a row span of its columns -- see docs/internals/produce/produce.md#jobs
struct Job {
  uint8_t kind, level, head, activation;
  //: a write job's tied read heads, a bit each: their planes take copies of its rows
  uint16_t tied;
  //: a level job's first column of `route_W` (and of `route_bias`)
  uint16_t column;
};

//: THE LAUNCH'S PLAN, its one `__grid_constant__` parameter -- see docs/internals/produce/produce.md#plan
struct Plan {
  //: `x` {hidden, T, B} in boxes {64, 128, 1}; `route_W` {hidden, C, H_w} in boxes {64, 64, 1} and {64, 16, 1}; bf16,
  //: 128-byte swizzled
  Map x, weights, weights16;
  int batch, tokens, write_heads, group, levels, hidden, d_v, jobs;
  //: `route_bias` [H_w, bias_columns] fp32, or none
  const float* route_bias;
  int bias_columns;
  int widths[kMaxLevels];
  bool masked[kMaxRows][kMaxLevels];
  Job job[kMaxJobs];
  //: a level-side's rows, scales and lo plane over its heads; its masks a row (read head `g`, the write side at `group`)
  uint8_t* rows[kSides][kMaxLevels];
  float* scales[kSides][kMaxLevels];
  uint8_t* lo[kSides][kMaxLevels];
  uint32_t* masks[kMaxRows][kMaxLevels];
  __nv_bfloat16* values;
  float* growth;
  float* growth_sums;
  uint32_t* sequence_tickets;
  uint8_t* density;
  unsigned long long* counts;
  uint32_t* ticket;
};

//: THE LIBRARY'S TRACER: nothing -- see docs/internals/produce/produce.md#trace
struct NoTrace {
  __device__ __forceinline__ void phase(int) {}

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
  kSiteExit
};

//: a ring barrier's number, as its tracer names it: a stage's FULL `slot`, its EMPTY `kMaxStages + slot`
constexpr int kEmptyId = kMaxStages;

//: FIXED by the stores' latency: the 16-byte stores a thread keeps in flight, each its own address (a 16 KB row tile is
//: 8 a thread: a share's tile in one trip) -- see
//: docs/internals/produce/produce.md#stores
constexpr int kStoresInFlight = 8;

//: A CONTIGUOUS RUN'S ZEROS by a warpgroup (`mine` its thread): `bytes` and the start a multiple of 4; words to a 16-byte
//: boundary, 16 bytes a store, then the tail's words -- see docs/internals/produce/produce.md#stores
__device__ __forceinline__ void zero_run(uint8_t* at, int bytes, int mine) {
  const uintptr_t off = reinterpret_cast<uintptr_t>(at) & 15u;
  const int lead = min(bytes, static_cast<int>((16u - off) & 15u));
  if (mine < (lead >> 2)) reinterpret_cast<uint32_t*>(at)[mine] = 0u;
  uint4* const body = reinterpret_cast<uint4*>(at + lead);
  const int chunks = (bytes - lead) >> 4;
#pragma unroll 1
  for (int c = mine; c < chunks; c += kGroupThreads * kStoresInFlight) {
#pragma unroll
    for (int u = 0; u < kStoresInFlight; ++u)
      if (c + u * kGroupThreads < chunks) body[c + u * kGroupThreads] = make_uint4(0u, 0u, 0u, 0u);
  }
  const int tail = (bytes - lead - (chunks << 4)) >> 2;
  if (mine < tail) reinterpret_cast<uint32_t*>(at + lead + (chunks << 4))[mine] = 0u;
}

//: A SHARE'S TOKENS' ZEROS by a warpgroup: `tokens` runs of `bytes`, `stride` apart, each a multiple of 4: a token's
//: run by consecutive threads (`lanes` a token, the call's one quotient; a run wider than the warpgroup a lane loop),
//: 16 bytes a store where the runs allow, else a
//: word -- see docs/internals/produce/produce.md#stores
__device__ __forceinline__ void zero_tokens(uint8_t* at, int tokens, int bytes, long long stride,
                                            int mine) {
  const long long where = static_cast<long long>(reinterpret_cast<uintptr_t>(at));
  const int shift = ((bytes | stride | where) & 15) == 0 ? 4 : 2;
  const int lanes = bytes >> shift, per = max(1, kGroupThreads / lanes), token = mine / lanes;
  if (token >= per) return;
  const int first = mine - token * lanes;
#pragma unroll 1
  for (int t = token; t < tokens; t += per * kStoresInFlight) {
#pragma unroll
    for (int u = 0; u < kStoresInFlight; ++u) {
      uint8_t* const run = at + (t + u * per) * stride;
      if (t + u * per >= tokens) continue;
#pragma unroll 1
      for (int lane = first; lane < lanes; lane += kGroupThreads) {
        if (shift == 4) {
          reinterpret_cast<uint4*>(run)[lane] = make_uint4(0u, 0u, 0u, 0u);
        } else {
          reinterpret_cast<uint32_t*>(run)[lane] = 0u;
        }
      }
    }
  }
}

//: A WARPGROUP'S SHARE: sequence `b`'s row tile `tile` (tokens `[t0, t1)`) and write head `w`
struct Share {
  int b, tile, t0, t1, w;
};

//: A CTA'S ITEM: sequence `b`'s 128-token tile `tile` of its `tiles` and write head `w`, tiles fastest -- see
//: docs/internals/produce/produce.md#cta
struct Item {
  int b, tile, w, tiles;
};

//: CTA `item`'s item: the grid is 1-D, tiles fastest, then sequences, then write heads
__device__ __forceinline__ Item item_of(const Plan& p, int item) {
  const int tiles = (p.tokens + kTileTokens - 1) / kTileTokens, sequences = p.batch * tiles;
  return Item{item % sequences / tiles, item % tiles, item / sequences, tiles};
}

//: a math thread `tid`'s warpgroup share of its CTA's item: the tile's 64 tokens of its warpgroup
__device__ __forceinline__ Share share_of(const Plan& p, const Item& it, int tid) {
  const int group = tid / kGroupThreads, t0 = it.tile * kTileTokens + group * kGroupTokens;
  return Share{it.b, 2 * it.tile + group, min(t0, p.tokens), min(t0 + kGroupTokens, p.tokens),
               it.w};
}

//: the bytes of one (sequence, write head)'s row tile of a level: its 16-digit blocks of 64 tokens' 16 bytes
__device__ __forceinline__ long long tile_bytes(int width) {
  return static_cast<long long>((width + kBlockDigits - 1) / kBlockDigits) * kGroupTokens
         * kBlockDigits;
}

//: A LEVEL ROW'S OUTPUTS FOR ONE SHARE: the scales the solve made (`scale` a thread's two tokens', lane 0 of a quad
//: storing its tokens'), the rows, lo plane and mask the format's and mask's stubs -- see
//: docs/internals/produce/produce.md#format
template <bool LO>
__device__ __forceinline__ void store_level(const Plan& p, const Share& s, int row, int level,
                                            bool own_mask, int mine, const float (&scale)[2]) {
  const int width = p.widths[level], tiles = (p.tokens + kGroupTokens - 1) / kGroupTokens;
  const int side = row == p.group ? kWrite : kRead;
  const int heads = side == kWrite ? p.write_heads : p.write_heads * p.group;
  const int head = side == kWrite ? s.w : s.w * p.group + row;
  const long long stream = static_cast<long long>(s.b) * p.write_heads + s.w;
  const long long at =
      ((static_cast<long long>(s.b) * heads + head) * tiles + s.tile) * tile_bytes(width);
  zero_run(p.rows[side][level] + at, static_cast<int>(tile_bytes(width)), mine);
  if constexpr (LO) zero_run(p.lo[side][level] + at, static_cast<int>(tile_bytes(width)), mine);
  if ((mine & 3) == 0) {
    float* const scales =
        p.scales[side][level] + (static_cast<long long>(s.b) * heads + head) * p.tokens;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int token = s.t0 + 16 * (mine >> 5) + ((mine & 31) >> 2) + 8 * j;
      if (token < s.t1) scales[token] = scale[j];
    }
  }
  if (own_mask && p.masked[row][level]) {
    const int words = (p.tokens + kWordTokens - 1) / kWordTokens, w0 = s.t0 / kWordTokens;
    const int w1 = (s.t1 + kWordTokens - 1) / kWordTokens;
    uint32_t* const m = p.masks[row][level] + (stream * words + w0) * width;
    zero_run(reinterpret_cast<uint8_t*>(m), (w1 - w0) * width * 4, mine);
  }
}

//: THE VALUES' SHARE and its growth's part (the values' stub) -- see
//: docs/internals/produce/produce.md#values
__device__ __forceinline__ void store_values(const Plan& p, const Share& s, int mine) {
  const long long first = (static_cast<long long>(s.b) * p.tokens + s.t0) * p.write_heads + s.w;
  zero_tokens(reinterpret_cast<uint8_t*>(p.values + first * p.d_v), s.t1 - s.t0, p.d_v * 2,
              static_cast<long long>(p.write_heads) * p.d_v * 2, mine);
  float* const sums = p.growth_sums + (static_cast<long long>(s.b) * p.write_heads + s.w) * p.d_v;
#pragma unroll 1
  for (int ch = mine; ch < p.d_v; ch += kGroupThreads) atomicAdd(sums + ch, 0.0f);
}

//: A JOB'S EPILOGUE on a warpgroup's share, a level job's `scale` its solve's -- see
//: docs/internals/produce/produce.md#epilogue
template <bool LO>
__device__ __forceinline__ void epilogue(const Plan& p, const Job& job, const Share& s, int mine,
                                         const float (&scale)[2]) {
  if (s.t1 <= s.t0) return;
  if (job.kind == kWriteJob) {
    store_level<LO>(p, s, p.group, job.level, true, mine, scale);
#pragma unroll 1
    for (int g = 0; g < p.group; ++g)
      if ((job.tied >> g) & 1u) store_level<LO>(p, s, g, job.level, false, mine, scale);
  } else if (job.kind == kReadJob) {
    store_level<LO>(p, s, job.head, job.level, true, mine, scale);
  } else {
    store_values(p, s, mine);
  }
}

//: a job's K-steps: a level job's over the hidden axis (the value job's projection is a stub: none)
__device__ __forceinline__ int k_steps(const Plan& p, const Job& job) {
  return job.kind == kValueJob ? 0 : (p.hidden + kKStep - 1) / kKStep;
}

//: a level job's weight rows: its width class
__device__ __forceinline__ int job_rows(const Plan& p, const Job& job) {
  return class_width(class_of(p.widths[job.level]));
}

//: THE LOADER, its warpgroup's thread 0: each job's K-steps into the ring by tensor copies -- see
//: docs/internals/produce/produce.md#projection
template <int STAGES, class Tr>
__device__ __forceinline__ void load_role(const Plan& p, const Item& it, ops::SmemAddr ring,
                                          ops::SmemAddr full, ops::SmemAddr empty, int lane,
                                          Tr& tr) {
  if (lane != 0) return;
  int i = 0;
#pragma unroll 1
  for (int j = 0; j < p.jobs; ++j) {
    const Job& job = p.job[j];
    const int steps = k_steps(p, job), rows = job_rows(p, job);
    const bool wide = rows >= kWideBox;
    const int box = wide ? kWideBox : kNarrowBox, boxes = rows / box;
    const void* const map =
        wide ? static_cast<const void*>(&p.weights) : static_cast<const void*>(&p.weights16);
    const uint32_t bytes = static_cast<uint32_t>(kXBytes + rows * kLine);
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
      ops::mbar_expect_bytes(bar, bytes);
      ops::stage_box_3d(at, &p.x, k * kKStep, it.tile * kTileTokens, it.b, bar);
#pragma unroll 1
      for (int r = 0; r < boxes; ++r)
        ops::stage_box_3d(at + kXBytes + r * box * kLine, map, k * kKStep, job.column + r * box,
                          it.w, bar);
    }
  }
}

//: A LEVEL ROW'S BIAS added behind the projection's wait, a column pair a load where the row fills its class -- see
//: docs/internals/produce/produce.md#projection
template <int V>
__device__ __forceinline__ void add_bias(const Plan& p, const Job& job, int w, int t,
                                         float (&d)[2 * V]) {
  const int width = p.widths[job.level];
  if (p.route_bias == nullptr) return;
  const float* const bias = p.route_bias + static_cast<long long>(w) * p.bias_columns + job.column;
  if (width == 4 * V && ((p.bias_columns | job.column) & 1) == 0) {
    const float2* const lane = reinterpret_cast<const float2*>(bias + 2 * t);
#pragma unroll
    for (int v = 0; v < V; v += 2) {
      const float2 b = __ldg(lane + 2 * v);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        d[acc(j, v)] += b.x;
        d[acc(j, v + 1)] += b.y;
      }
    }
  } else {
#pragma unroll
    for (int v = 0; v < V; ++v) {
      const int c = column(v, t);
      const float b = c < width ? __ldg(bias + c) : 0.0f;
      d[acc(0, v)] += b;
      d[acc(1, v)] += b;
    }
  }
}

//: FIXED by the descriptor: its address field counts 16-byte lines: a stage, a k16 step, a 64-column slice of B
constexpr uint32_t kStageLines = static_cast<uint32_t>(sizeof(Stage)) / 16, kStepLines = 2,
                   kSliceLines = 64 * kLine / 16;
//: FIXED by the ring's form: a stage's k16 steps
constexpr int kKSlices = kKStep / 16;
//: FIXED by CONSTITUTION R25: no step is wider than 64 columns
constexpr int kWidestStep = 64;

//: A STAGE'S STEPS: its FULL edge, the fence, a step a k16 slice and 64 columns, the commit -- see
//: docs/internals/produce/produce.md#projection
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

//: THE PROJECTION of a level job on a math warpgroup (`group` warp-uniform), a stage issued before the one before is
//: released -- see docs/internals/produce/produce.md#projection
template <int N, int STAGES, class Tr>
__device__ __forceinline__ void project(float (&d)[N / 2], int steps, uint32_t& i,
                                        ops::SmemAddr ring, ops::SmemAddr full, ops::SmemAddr empty,
                                        int group, Tr& tr) {
  constexpr int kValues = N / 2;
  if (steps == 0) {
#pragma unroll
    for (int v = 0; v < kValues; ++v) d[v] = 0.0f;
    return;
  }
  const uint64_t a0 = ops::step_operand_k128(ring + group * kGroupTokens * kLine),
                 b0 = ops::step_operand_k128(ring + kXBytes);
  issue<N, STAGES, true>(d, i++, a0, b0, full, tr);
#pragma unroll 1
  for (int k = 1; k < steps; ++k) {
    issue<N, STAGES, false>(d, i++, a0, b0, full, tr);
    ops::steps_wait<1>();
    release<STAGES>(i - 2, empty, tr);
  }
  ops::steps_wait<0>();
  release<STAGES>(i - 1, empty, tr);
#pragma unroll
  for (int v = 0; v < kValues; ++v) ops::step_hold(d[v]);
}

//: A LEVEL JOB on a math thread's two tokens: its projection, bias, pads and solve -- see
//: docs/internals/produce/produce.md#solve
template <int STAGES, class Tr>
__device__ __forceinline__ void level_job(const Plan& p, const Job& job, const Share& s,
                                          uint32_t& i, ops::SmemAddr ring, ops::SmemAddr full,
                                          ops::SmemAddr empty, int group, int mine,
                                          float (&scale)[2], Tr& tr) {
  const int width = p.widths[job.level], t = mine & 3, steps = k_steps(p, job);
  uniform_switch<kClasses>(class_of(width), [&](auto c) __attribute__((always_inline)) {
    constexpr int V = class_width(decltype(c)::value) / 4;
    float d[2 * V];
    tr.phase(kSiteWindow);
    project<4 * V, STAGES>(d, steps, i, ring, full, empty, group, tr);
    if (s.t1 <= s.t0) return;
    tr.phase(kSiteSolve);
    add_bias<V>(p, job, s.w, t, d);
    pad<V>(d, width, t);
    uniform_switch<kActivations>(job.activation, [&](auto a) __attribute__((always_inline)) {
      constexpr int A = decltype(a)::value;
      if constexpr (A == kSoftmax) {
        softmax<V>(d, scale);
      } else {
        float tau[2];
        int first[2];
        entmax<V, A>(d, t, tau, scale, first);
      }
    });
  });
}

//: A MATH WARPGROUP: each job's projection and solve, then its epilogue -- see docs/internals/produce/produce.md#math
template <int STAGES, bool LO, class Tr>
__device__ __forceinline__ void math_role(const Plan& p, const Share& s, ops::SmemAddr ring,
                                          ops::SmemAddr full, ops::SmemAddr empty, int group,
                                          int mine, Tr& tr) {
  uint32_t i = 0;
#pragma unroll 1
  for (int j = 0; j < p.jobs; ++j) {
    const Job& job = p.job[j];
    float scale[2] = {0.0f, 0.0f};
    if (job.kind != kValueJob) {
      level_job<STAGES>(p, job, s, i, ring, full, empty, group, mine, scale, tr);
    } else {
      tr.phase(kSiteWindow);
    }
    tr.phase(kSiteEpilogue);
    epilogue<LO>(p, job, s, mine, scale);
  }
}

//: THE TICKETS by the CTA's threads (`tid`) after its stores: thread 0 the masked rows' counts and its write head's
//: sequence ticket; the sequence's last CTA (the flag at `kLastSlot`) copies the growth a thread a channel; thread 0
//: the launch's ticket and the density -- see docs/internals/produce/produce.md#density
__device__ __forceinline__ void tickets(const Plan& p, unsigned* live, int b, int w, int tiles,
                                        int tid) {
  const long long stream = static_cast<long long>(b) * p.write_heads + w;
  if (tid == 0) {
#pragma unroll 1
    for (int row = 0; row <= p.group; ++row)
#pragma unroll 1
      for (int l = 0; l < p.levels; ++l)
        if (p.masked[row][l])
          atomicAdd(&p.counts[row * kMaxLevels + l],
                    static_cast<unsigned long long>(live[row * kMaxLevels + l]));
    __threadfence();
    live[kLastSlot] =
        atomicAdd(p.sequence_tickets + stream, 1u) == static_cast<unsigned>(tiles - 1) ? 1u : 0u;
  }
  __syncthreads();
  if (live[kLastSlot] != 0u) {
    __threadfence();
#pragma unroll 1
    for (int ch = tid; ch < p.d_v; ch += kThreads)
      p.growth[stream * p.d_v + ch] = atomicExch(p.growth_sums + stream * p.d_v + ch, 0.0f);
    __syncthreads();
    if (tid == 0) p.sequence_tickets[stream] = 0u;
  }
  if (tid != 0 || atomicAdd(p.ticket, 1u) != gridDim.x - 1) return;
  __threadfence();
#pragma unroll 1
  for (int row = 0; row <= p.group; ++row)
#pragma unroll 1
    for (int l = 0; l < p.levels; ++l) {
      const unsigned long long total =
          static_cast<unsigned long long>(p.batch) * p.tokens * p.write_heads * p.widths[l];
      const unsigned long long n = atomicExch(&p.counts[row * kMaxLevels + l], 0ull);
      p.density[row * p.levels + l] =
          p.masked[row][l] ? static_cast<uint8_t>((2ull * 255ull * n + total) / (2ull * total))
                           : uint8_t{255};
    }
  *p.ticket = 0u;
}

//: ONE CTA: a sequence's token tile and a write head, tiles fastest -- see
//: docs/internals/produce/produce.md#cta
template <class Bt, int CTAS, bool LO, class Tr>
__device__ __forceinline__ void produce_cta(const Plan& p, Tr& tr) {
  using S = Smem<Bt, CTAS>;
  constexpr int kDepth = kStages<Bt, CTAS>;
  static_assert(kDepth >= 2, "the ring holds two stages on every card");
  tr.phase(kSiteEntry);
  const int tid = static_cast<int>(threadIdx.x);
  const Item it = item_of(p, static_cast<int>(blockIdx.x));
  unsigned* const live = S::template get<Live>();
  const ops::SmemAddr full = ops::smem_addr(S::template get<Bars>()), empty = full + 8 * kMaxStages;
  const ops::SmemAddr ring =
      (ops::smem_addr(S::template get<Ring>()) + kSwizzleAtom - 1) & ~(kSwizzleAtom - 1u);
  tr.phase(kSiteSetup);
  if (tid < kLiveWords) live[tid] = 0u;
  if (tid == 0)
#pragma unroll
    for (int s = 0; s < kDepth; ++s) {
      ops::mbar_init(full + 8 * s, 1);
      ops::mbar_init(empty + 8 * s, kMathThreads);
    }
  //: the barriers' and live words' stores seen by the copies' proxy before any copy or step
  ops::async_fence();
  __syncthreads();
  if (tid < kMathThreads) {
    ops::registers_up<Registers<Bt, CTAS>::kMath>();
    //: the warpgroup as a warp-uniform value (a vote's count) for the steps' descriptors
    const int group = ops::bit_count(ops::lane_ballot(tid >= kGroupThreads)) / 32;
    math_role<kDepth, LO>(p, share_of(p, it, tid), ring, full, empty, group, tid % kGroupThreads,
                          tr);
  } else {
    ops::registers_down<kLoaderRegisters>();
    load_role<kDepth>(p, it, ring, full, empty, tid - kMathThreads, tr);
  }
  tr.phase(kSiteTicket);
  __syncthreads();
  tickets(p, live, it.b, it.w, it.tiles, tid);
  tr.phase(kSiteExit);
}

}  // namespace detail
}  // namespace produce
}  // namespace fsla
