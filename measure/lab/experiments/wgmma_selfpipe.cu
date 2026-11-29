// measure/lab/experiments/wgmma_selfpipe.cu -- QUESTION: does a warpgroup that pipelines itself -- every m64n64k16 its
// own commit group, two groups in flight, its descriptors held outside the loop, the next step's register A expanded
// from bytes under the running step -- reach the tensor pipe's 32 cycles a step; where do wgmma_regs' 40 unexplained
// cycles come from (A in registers loaded once: 136 there, 96 in wgmma_rate); and do a readout's red.global adds from
// its registers overlap its next block's steps? METHOD: one or two warpgroups a CTA, a CTA an SM. The step rows: (1) A
// held, a wait for every group after each step (wgmma_rate's K = 1 row, the anchor); (2) A from shared memory, the same;
// (3) A held, a wait for all but one group: two in flight; (4) A shared, the same; (5) A EXPANDED each step from u8
// bytes held in registers (byte_expand's form: a PRMT to 2^23 + byte, an FFMA less the bias, a rounding pair) into the
// third of three A buffers, after the wait that retires the step two back (written inside an open stage ptxas
// serializes the steps, C7513: carry_roles' compile); (6) row 3 with B's descriptor derived inside the loop from a base
// ptxas cannot hold (wgmma_regs' candidate). The adds rows, one warpgroup: a block is 8 steps (K = 128 leaves, 64
// readers on M) into one of two accumulator sets, then its 64 readers' lines added to the CTA's own output rows by
// red.global.add.v2.f32 (16 KB a block); (7) the steps alone, (8) the adds alone, (9) both, the adds of a block issued
// before the next block's steps. Every accumulator and every output line is checked against the host's.
// TIMELINE: no load: the tiles and the bytes are written once before the clock. A step row's trip is three steps,
// each the fence, one wgmma, its commit and the wait (for every group in rows 1 and 2, for all but one in rows 3 to 6);
// row 5's expansion follows each wait. An adds row's trip is a block: 8 steps on the block's set, the wait for all
// but the last, the wait for every group, then the block's 16 adds a thread. Live registers: 32 accumulators (64 in
// the adds rows), A 4 (12 in row 5: three buffers), the bytes 4, the descriptors 2 (held).
//
// PREDICTION, WRITTEN BEFORE ANY RUN (2026-11-29; cycles a step, one warpgroup / two):
//   row 1  96 / 98    (wgmma_rate's K = 1 rows: the anchor; a miss here stops the experiment)
//   row 2  105 / 103
//   row 3  48 / 64    (the 96-cycle round trip covered by a second group: two steps a round trip; with two warpgroups
//                     the pipe binds at 32 a wgmma, 64 a warpgroup's step)
//   row 4  53 / 64
//   row 5  48 / 64    (the expansion, ~20 instructions a thread a step, ~25 issue cycles a warpgroup, under the step)
//   row 6  136 / 140 if the descriptor derived in the loop is the 40 cycles, else 48 / 64
// (cycles a block, one warpgroup):
//   row 7  ~430      (8 steps at row 3's 48, and one round trip)
//   row 8  ~1,230    (128 lines of 128 B at drain_rate's 9.6 cycles a line an SM)
//   row 9  ~1,290 if the adds overlap the next block's steps (the larger of 7 and 8, +5%); ~1,660 if they serialize
// A MISS of rows 3, 5 or 9 by more than 10% stops the carry desk model's pricing of a lone warpgroup's step
// (measure/floors/carry_model/desk.py's PREDICTED_LONE_STEP, 48) and of the readout's adds until the wrong price is named.
// see docs/lab/wgmma_selfpipe.md
#include "lab.cuh"

namespace wgmma_selfpipe {

constexpr int kM = 64, kK = 16, kN = 64, kGroupThreads = 128, kBlockSteps = 8;
enum Form : int { kHeld = 1, kShared = 2, kHeldPiped = 3, kSharedPiped = 4, kExpanded = 5, kDescInLoop = 6 };
enum Adds : int { kStepsAlone = 7, kAddsAlone = 8, kBoth = 9 };

constexpr int read_a(int m, int k) { return (m + k) % 7 - 3; }
constexpr int read_b(int k, int n) { return (k + 2 * n) % 3 - 1; }
//: the expanded rows' bytes: byte - 3 is read_a
constexpr int byte_of(int m, int k) { return (m + k) % 7; }
constexpr int tile_at(int n, int k) { return 16 * ((n % 8) + 16 * (n / 8) + 8 * (k / 8)) + 2 * (k % 8); }
constexpr int kTileA = 0, kTileB = 2048, kSmem = 4096;

__device__ __forceinline__ uint16_t bf16_of(int v) {
  return static_cast<uint16_t>(__float_as_uint(static_cast<float>(v)) >> 16);
}

//: a pair of A from two bytes: (2^23 + byte) - (2^23 + 3), each by a PRMT and an FFMA, rounded to a bf16 pair
__device__ __forceinline__ uint32_t expand_pair(uint32_t bytes, float scale, float bias) {
  const float lo = fmaf(__uint_as_float(__byte_perm(bytes, 0x4b000000u, 0x7650)), scale, -bias);
  const float hi = fmaf(__uint_as_float(__byte_perm(bytes, 0x4b000000u, 0x7651)), scale, -bias);
  return lab::bf16x2_round(lo, hi);
}

__device__ __forceinline__ void fill(uint8_t* smem, int tid) {
  auto* tile = reinterpret_cast<uint16_t*>(smem);
#pragma unroll 1
  for (int i = tid; i < kM * kK; i += blockDim.x) tile[(kTileA + tile_at(i / kK, i % kK)) / 2] = bf16_of(read_a(i / kK, i % kK));
#pragma unroll 1
  for (int i = tid; i < kN * kK; i += blockDim.x) tile[(kTileB + tile_at(i / kK, i % kK)) / 2] = bf16_of(read_b(i % kK, i / kK));
  lab::bulk_fence();
  __syncthreads();
}

__device__ __forceinline__ void a_words(int tid, uint32_t (&a)[4], uint32_t (&bytes)[4]) {
  const int lane = tid & 31, g = 16 * ((tid >> 5) & 3) + lane / 4, kt = lane & 3;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int m = g + 8 * (w & 1), k = 8 * (w >> 1) + 2 * kt;
    a[w] = lab::held(bf16_of(read_a(m, k)) | static_cast<uint32_t>(bf16_of(read_a(m, k + 1))) << 16);
    bytes[w] = lab::held(static_cast<uint32_t>(byte_of(m, k)) | static_cast<uint32_t>(byte_of(m, k + 1)) << 8);
  }
}

template <int FORM>
__device__ __forceinline__ void one_step(float (&d)[32], uint32_t (&a)[4], uint64_t da, uint64_t db, uint32_t base, int it,
                                         uint32_t opaque) {
  lab::wg_fence();
  if constexpr (FORM == kShared || FORM == kSharedPiped) lab::wg_bf16_n64_ss(d, da, db);
  else if constexpr (FORM == kDescInLoop) lab::wg_bf16_n64_rs(d, a, lab::wg_desc(base + kTileB + (static_cast<uint32_t>(it) & opaque), 8, 16));
  else lab::wg_bf16_n64_rs(d, a, db);
  lab::wg_commit();
  if constexpr (FORM == kHeld || FORM == kShared) lab::wg_wait<0>();
  else lab::wg_wait<1>();
}

template <int FORM>
__global__ void __launch_bounds__(2 * kGroupThreads, 1) step(long long* times, float* out, int trips, uint32_t opaque) {
  __shared__ alignas(128) uint8_t smem[kSmem];
  const int tid = threadIdx.x;
  fill(smem, tid);
  //: `opaque` is 0 at run time; ptxas cannot fold it, so row 6's descriptor is derived in the loop from `it & opaque`
  const uint32_t base = lab::smem(smem);
  const uint64_t da = lab::held(lab::wg_desc(base + kTileA, 8, 16)), db = lab::held(lab::wg_desc(base + kTileB, 8, 16));
  uint32_t a[3][4], bytes[4];
  a_words(tid, a[0], bytes);
#pragma unroll
  for (int w = 0; w < 4; ++w) a[1][w] = a[2][w] = a[0][w];
  const float scale = 1.0f, bias = 8388611.0f;
  float d[32] = {};
  lab::WarpSpan clock;
  clock.start();
#pragma unroll 1
  for (int it = 0; it < trips; ++it) {
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      one_step<FORM>(d, a[s], da, db, base, it, opaque);
      if constexpr (FORM == kExpanded) {
        //: the step two back retired: its buffer takes the next step's A
#pragma unroll
        for (int w = 0; w < 4; ++w) a[(s + 1) % 3][w] = expand_pair(bytes[w], scale, bias);
      }
    }
  }
  lab::wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 32; ++i) lab::wg_hold(d[i]);
  clock.stop(times);
  float* mine = out + (static_cast<long long>(blockIdx.x) * blockDim.x + tid) * 32;
#pragma unroll
  for (int i = 0; i < 32; ++i) mine[i] = d[i];
}

template <int ADDS>
__global__ void __launch_bounds__(kGroupThreads, 1) adds(long long* times, float* lines, int blocks) {
  __shared__ alignas(128) uint8_t smem[kSmem];
  const int tid = threadIdx.x, lane = tid & 31, g = 16 * (tid >> 5) + lane / 4, t = lane & 3;
  fill(smem, tid);
  const uint32_t base = lab::smem(smem);
  const uint64_t db = lab::held(lab::wg_desc(base + kTileB, 8, 16));
  uint32_t a[4], bytes[4];
  a_words(tid, a, bytes);
  float d[2][32] = {};
  float* rows = lines + static_cast<long long>(blockIdx.x) * kM * kN;
  lab::WarpSpan clock;
  clock.start();
#pragma unroll 1
  for (int it = 0; it < blocks; it += 2) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      if constexpr (ADDS != kAddsAlone) {
#pragma unroll
        for (int k = 0; k < kBlockSteps; ++k) {
          lab::wg_fence();
          lab::wg_bf16_n64_rs(d[blk], a, db, k != 0);
          lab::wg_commit();
          lab::wg_wait<1>();
        }
        lab::wg_wait<0>();
#pragma unroll
        for (int i = 0; i < 32; ++i) lab::wg_hold(d[blk][i]);
      }
      if constexpr (ADDS != kStepsAlone) {
        //: the block's lines from registers: a thread's 2 rows, 8 pairs of channels each
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            float* at = rows + (g + 8 * r) * kN + 8 * q + 2 * t;
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(at), "f"(d[blk][4 * q + 2 * r]), "f"(d[blk][4 * q + 2 * r + 1]) : "memory");
          }
      }
    }
  }
  clock.stop(times);
  //: the steps-alone row's accumulators stored after the clock, so the toolkit keeps the steps' shape (unused, it
  //: shrinks them); the adds rows' are their output lines
  if constexpr (ADDS == kStepsAlone) {
#pragma unroll
    for (int i = 0; i < 32; ++i) rows[tid * 32 + i] = d[0][i] + d[1][i];
  }
}

}  // namespace wgmma_selfpipe

template <int FORM>
void run_step(lab::Bench& b, float* out, int groups) {
  using namespace wgmma_selfpipe;
  constexpr int kCheckTrips = 6, kTrips = 1365;
  const int threads = kGroupThreads * groups, warps = threads / 32;
  const char* names[] = {"", "A held, a wait for every group", "A shared, a wait for every group", "A held, two groups in flight",
                         "A shared, two groups in flight", "A expanded under the running step, two groups in flight",
                         "A held, B's descriptor derived in the loop, two groups in flight"};
  const std::string name = std::string(names[FORM]) + (groups == 1 ? ", one warpgroup" : ", two warpgroups");
  step<FORM><<<b.sms, threads>>>(b.times, out, kCheckTrips, 0u);
  LAB_CHECK(cudaDeviceSynchronize());
  std::vector<float> got(static_cast<size_t>(b.sms) * threads * 32);
  LAB_CHECK(cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (int blk = 0; blk < b.sms; ++blk)
    for (int tid = 0; tid < threads; ++tid) {
      const int g = 16 * ((tid >> 5) & 3) + (tid & 31) / 4, t = tid & 3;
      for (int j = 0; j < 32; ++j) {
        const int m = g + 8 * ((j >> 1) & 1), n = 8 * (j >> 2) + 2 * t + (j & 1);
        double want = 0;
        for (int k = 0; k < kK; ++k) want += 3.0 * kCheckTrips * read_a(m, k) * read_b(k, n);
        wrong += got[(static_cast<size_t>(blk) * threads + tid) * 32 + j] != static_cast<float>(want);
      }
    }
  b.check(name, wrong == 0, std::to_string(wrong) + " accumulators differ from the host's at " + std::to_string(3 * kCheckTrips) + " steps");
  const lab::Samples cycles = b.variant([&] { step<FORM><<<b.sms, threads>>>(b.times, out, kTrips, 0u); },
                                        [&] { return b.span(warps) / (3.0 * kTrips); });
  b.record(name, "cycles a step", cycles);
}

template <int ADDS>
void run_adds(lab::Bench& b, float* lines) {
  using namespace wgmma_selfpipe;
  constexpr int kCheckBlocks = 4, kBlocks = 512;
  const char* names[] = {"a block's 8 steps alone", "a block's 64 readers' adds alone", "a block's 8 steps, then its adds before the next block's steps"};
  const std::string name = std::string(names[ADDS - kStepsAlone]) + ", one warpgroup";
  LAB_CHECK(cudaMemset(lines, 0, sizeof(float) * b.sms * kM * kN));
  adds<ADDS><<<b.sms, kGroupThreads>>>(b.times, lines, kCheckBlocks);
  LAB_CHECK(cudaDeviceSynchronize());
  if constexpr (ADDS == kBoth) {
    std::vector<float> got(static_cast<size_t>(b.sms) * kM * kN);
    LAB_CHECK(cudaMemcpy(got.data(), lines, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    long long wrong = 0;
    for (int blk = 0; blk < b.sms; ++blk)
      for (int m = 0; m < kM; ++m)
        for (int n = 0; n < kN; ++n) {
          double want = 0;
          for (int k = 0; k < kK; ++k) want += 1.0 * kCheckBlocks * kBlockSteps * read_a(m, k) * read_b(k, n);
          wrong += got[(static_cast<size_t>(blk) * kM + m) * kN + n] != static_cast<float>(want);
        }
    b.check(name, wrong == 0, std::to_string(wrong) + " output sums differ from the host's after " + std::to_string(kCheckBlocks) + " blocks");
  } else {
    b.unchecked(name, "an isolation: the steps' accumulators or the adds of zeros feed no compared output; row 9 is checked");
  }
  const lab::Samples cycles = b.variant([&] { adds<ADDS><<<b.sms, kGroupThreads>>>(b.times, lines, kBlocks); },
                                        [&] { return b.span(kGroupThreads / 32) / kBlocks; });
  b.record(name, "cycles a block", cycles);
}

int main(int argc, char** argv) {
  using namespace wgmma_selfpipe;
  lab::Bench b(argc, argv);
  for (int form = kHeld; form <= kDescInLoop; ++form) {
    const std::string k = lab::kernel("step", {form});
    b.expect(k, "HGMMA", "==", 3);
    b.exempt(k, "a rate probe: a step's own time in each form, no kernel's step");
    //: rows 1 and 2 are the anchors: each step waited out on purpose
    if (form == kHeld || form == kShared) {
      b.expect(k, "WAIT_AFTER_ISSUE", "<=", 3);
      b.expect(k, "STEP_SERIALIZED", "<=", 1);
    }
  }
  for (int a = kStepsAlone; a <= kBoth; ++a) {
    const std::string k = lab::kernel("adds", {a});
    if (a != kAddsAlone) b.expect(k, "HGMMA", "==", 2 * kBlockSteps);
    b.exempt(k, "an isolation: a readout block's steps and its adds from registers");
    //: THE QUESTION of rows 8 and 9: the adds from registers between a readout's blocks
    if (a != kStepsAlone) b.expect(k, "STEP_GLOBAL", "<=", 40);
  }
  if (b.expect_only) return 0;
  float *out = nullptr, *lines = nullptr;
  LAB_CHECK(cudaMalloc(&out, sizeof(float) * b.sms * 2 * kGroupThreads * 32));
  LAB_CHECK(cudaMalloc(&lines, sizeof(float) * b.sms * kM * kN));
  for (int groups = 1; groups <= 2; ++groups) {
    run_step<kHeld>(b, out, groups);
    run_step<kShared>(b, out, groups);
    run_step<kHeldPiped>(b, out, groups);
    run_step<kSharedPiped>(b, out, groups);
    run_step<kExpanded>(b, out, groups);
    run_step<kDescInLoop>(b, out, groups);
  }
  run_adds<kStepsAlone>(b, lines);
  run_adds<kAddsAlone>(b, lines);
  run_adds<kBoth>(b, lines);
  return 0;
}
