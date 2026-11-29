// measure/lab/experiments/entmax_solve.cu -- QUESTION: which method solves the producer's entmax-1.5 threshold fastest
// on a `wgmma` m64n256 accumulator's rows, held to fp64's outputs: today's Newton from the left, Newton with a one-pass
// support test, Halley, Newton from a better start, or the SUPPORT-FIRST solve (each lane's top candidates, the
// threshold exact on them in closed form, the support verified, a bracketed fallback where it is larger), Halley from 8
// candidates, or THE JUMP (a pass's next bound the closed form from the left and the larger lower bound from the right,
// each pass testing its side) from 8 candidates, from the threshold of each lane's BINS' maxima, or from the bins after
// one half-precision steering pass? And THE PRODUCER'S SOLVE (`produce/solve.cuh`, the library's one body this lab and the
// producer's kernel call): the 16 bins' jump at entmax 1.5 and 2 and the softmax, at the width classes 256, 64 and 16
// (13 columns, the rest pads), on the kinds and on a value placed at the threshold, held to fp64's outputs. THE
// MATHEMATICS: a row shifted by its max (`x = z - max`) has the level `((x - tau) / 2)_+^2`, and `f(tau)
// = sum level - 1` is convex, decreasing and piecewise quadratic with root `tau*` in `[-2, 0)`. At a bound `lo`, with `n`,
// `P`, `Q` the count, sum and sum of squares of `{x > lo}`, `F = Q - 2 P lo + n lo^2 - 4` is `4 f(lo)`, `G = P - n lo` is
// `-2 f'(lo)`, and the closed form `tau = (P - sqrt(P^2 - n (Q - 4))) / n` is that piece's root: an UPPER bound on
// `tau*` when `lo <= tau*`, and `tau*` itself when no member of `{x > lo}` lies below it, which the support's least
// member against `tau` decides in the same pass (the LEAST test; today's form counts `x >= tau` in a second pass).
// Newton's step `lo + F / (2 G)` never passes `tau*`; Halley's `lo + 2 F G / (4 G^2 - F n)` may, so it is taken only
// where `F >= 0`, clamped to the upper bound `tau`, a Newton step where `F < 0` (the BRACKET), and a row settles only
// at a bound with `F` not below -1e-3. THE SUBSET BOUND: the threshold of any subset of the row is at most `tau*`
// (dropping members only lowers `f`), so the exact threshold of a few candidates is a safe start; when every lane's
// `m`-th candidate is at or below it, no other value of the row can be in the support, and it IS `tau*` (the FREE test,
// no pass over the row at all). METHOD: a warpgroup holds a 64-token block of 256 logits a token in the m64n256
// accumulator's layout (a thread's `d[4 q + 2 j + i]` is row `16 w + g + 8 j`, column `8 q + 2 t + i`: `wgmma_regs`),
// loaded before the clock; two warpgroups a CTA, a CTA an SM; the fixtures and fp64 oracle of `fixture` and `oracle` below (the desk, `measure/lab/desks/entmax_solve.py`, holds the same generator and oracle). A lane's top `m`
// of its 64 values a row come from a bitonic network (groups of `m` sorted, each merged into the running top `m`), the
// four lanes' `4 m` are merged across the quad into one descending order, and the candidate support is `{s_j : f_C(s_j)
// < 0}` from the prefix sums (no root a candidate), its threshold one closed form. Every row's levels, threshold and
// passes are written and checked as the producer writes them: its outputs against fp64's.
// TIMELINE: no load in the clock: the block is in registers before it. A trip is one solve: the max (or the candidates'
// network or bins, the quad's merge and the candidate threshold) and the shift, the steer where the arm has it, then
// the passes -- each a pass over the 128
// values a thread, its sums' shuffles, the closed form, the warp's vote -- none where the free test holds for the
// warp's 16 rows. Live: the 128 accumulators, the two rows' bounds and sums, a row's `2 m` candidates.
// see docs/internals/tools/lab.md#entmax-solve
#include <algorithm>
#include <cmath>

#include <cuda_fp16.h>

#include "common/atoms/math.cuh"
#include "lab.cuh"
#include "produce/solve.cuh"

namespace entmax_solve {

namespace ps = ::fsla::produce::detail;

constexpr int kWidth = 256, kBlockRows = 64, kValues = 128, kCap = ps::kCap, kWG = 2;

//: THE KINDS: the stress kinds, and (the producer's entmax arms alone) a value placed AT the row's fp64 threshold, which
//: fp32 cannot place on either side: its jump alternates sides about it, so only the fp32-resolution stop settles it
enum Kind : int { kRandom = 0, kNear, kCollapsed, kLarge, kTie, kKinds };

const char* kKindName[kKinds] = {"random", "near the boundary", "a collapsed support",
                                 "five times the scale", "a value at the threshold"};
//: the producer's widths: its widest class whole, a class of 64 whole, and 13 columns of the narrowest (16) class
constexpr int kProducerWidths[] = {256, 64, 13};

//: THE ARMS: today's Newton (from -2, the settled count a second pass); Newton with the
//: least test (one pass a step); Halley, bracketed, with the least test; Newton from the threshold of each lane's top 1 or
//: top 2 (4 or 8 candidates a row); the support-first solve on each lane's top 4 or top 8 (16 or 32 candidates a row)
//: THE ARMS FROM 8 CANDIDATES AND FROM BINS: Halley from the 8 candidates; THE JUMP from the 8 candidates (a pass's next
//: bound the closed form from the left, the larger lower bound from the right, each pass testing its side); the jump
//: from the threshold of each lane's 4 or 8 BINS' maxima (16 or 32 candidates a row, the max's own one FMNMX a value, no
//: top-2 network); and the 16 bins' jump steered first by one HALF-PRECISION pass
//: THE PRODUCER'S: the 16 bins' jump (the climb's pick) is the library's entmax 1.5; its entmax 2 and its softmax beside it
enum Arm : int {
  kNewton = 0,
  kLeast,
  kHalley,
  kStart4,
  kStart8,
  kSupport16,
  kSupport32,
  kStart8Halley,
  kStart8Jump,
  kBins16Jump,
  kBins32Jump,
  kBins16Half,
  kEntmax2Jump,
  kSoftmax,
  kArms
};

const char* kArmName[kArms] = {
    "Newton from -2, a second pass counts the support",
    "Newton from -2, the least member tests the support",
    "Halley from -2, bracketed, the least member tests the support",
    "Newton from the threshold of 4 candidates",
    "Newton from the threshold of 8 candidates",
    "support-first on 16 candidates",
    "support-first on 32 candidates",
    "Halley from the threshold of 8 candidates",
    "the jump from the threshold of 8 candidates",
    "the jump from the threshold of 16 bins' maxima",
    "the jump from the threshold of 32 bins' maxima",
    "the jump from 16 bins' maxima, steered by a half-precision pass",
    "entmax 2: the jump from the threshold of 16 bins' maxima",
    "softmax: the exponent and its sum",
};
//: the producer's arms (the library's body) and their activations
constexpr bool kProducer[kArms] = {false, false, false, false, false, false, false,
                                   false, false, true,  false, false, true,  true};
constexpr int kActivation[kArms] = {ps::kEntmax15, ps::kEntmax15, ps::kEntmax15, ps::kEntmax15,
                                    ps::kEntmax15, ps::kEntmax15, ps::kEntmax15, ps::kEntmax15,
                                    ps::kEntmax15, ps::kEntmax15, ps::kEntmax15, ps::kEntmax15,
                                    ps::kEntmax2,  ps::kSoftmax};
//: a lane's candidates a row (0: none, the max pass alone): its top `M` values, or the maxima of its `M` BINS (`64 / M`
//: consecutive values each); whether the free test may skip the passes
constexpr int kLaneTop[kArms] = {0, 0, 0, 1, 2, 4, 8, 2, 2, 4, 8, 4, 4, 0};
constexpr bool kBins[kArms] = {false, false, false, false, false, false, false,
                               false, false, true,  true,  true,  true,  false};
constexpr bool kFree[kArms] = {false, false, false, false, false, true,  true,
                               false, false, false, false, false, false, false};

//: THE STEP: Newton (today's and the one-pass arms), Halley bracketed, or THE JUMP with the side's test; and the
//: half-precision steering pass before the first
enum Step : int { kStepNewton = 0, kStepHalley, kStepJump };

constexpr int kStep[kArms] = {0, 0, 1, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 0};
constexpr bool kHalf[kArms] = {false, false, false, false, false, false, false,
                               false, false, false, false, true,  false, false};
//: A ROW SETTLES where the least member is past the closed form, or where the bound's `4 f` is not above 0: fp32's
//: resolution, a bound within rounding of `tau*` that Newton's step no longer moves (a value within a few units of the
//: last place of `tau*` is then a member whose level is ~0 on either side). HALLEY SETTLES only at a bound whose `4 f`
//: is at least this: a bound past `tau*` by `delta` drops members whose level is below `(delta / 2)^2`, and `delta <=
//: 1e-3 / (2 G)` with `G >= 2` (the max alone) keeps that under 1e-7
constexpr float kHalleySettle = -1e-3f;
//: the half-precision steer's bound is kept inside `[lo, -1/16]`: `tau*` is at most -1/8 (256 values at most), so the
//: max stays a member and `n >= 1`
constexpr float kSteerCeiling = -0.0625f;

//: ACCUMULATED PAST `lo` (today's form): where `x > lo`, one more member, its value and its square
__device__ __forceinline__ void accumulate_past(float x, float lo, float& n, float& P, float& Q) {
  asm("{\n .reg .pred in;\n setp.gt.f32 in, %3, %4;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
      " @in add.rn.f32 %1, %1, %3;\n @in fma.rn.f32 %2, %3, %3, %2;\n}"
      : "+f"(n), "+f"(P), "+f"(Q)
      : "f"(x), "f"(lo));
}

//: ACCUMULATED PAST `lo` WITH BOTH NEIGHBOURS (the half-steered arm's first pass, its bound on either side): six a value
__device__ __forceinline__ void accumulate_both(float x, float lo, float& n, float& P, float& Q,
                                                float& l, float& u) {
  asm("{\n .reg .pred in;\n setp.gt.f32 in, %5, %6;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
      " @in add.rn.f32 %1, %1, %5;\n @in fma.rn.f32 %2, %5, %5, %2;\n @in min.f32 %3, %3, %5;\n"
      " @!in max.f32 %4, %4, %5;\n}"
      : "+f"(n), "+f"(P), "+f"(Q), "+f"(l), "+f"(u)
      : "f"(x), "f"(lo));
}

//: COUNTED FROM `tau` (today's second pass): one more where `x >= tau`
__device__ __forceinline__ void count_from(float x, float tau, float& n) {
  asm("{\n .reg .pred in;\n setp.ge.f32 in, %1, %2;\n @in add.rn.f32 %0, %0, 0f3F800000;\n}"
      : "+f"(n)
      : "f"(x), "f"(tau));
}

//: A LANE'S TOP `M` of its 64 values of row `j`, descending: groups of `M` sorted, each merged into the running top --
//: the larger of `A_i` and `B_{M-1-i}` is the union's top `M` as a bitonic sequence, which the half-cleaners sort
template <int M>
__device__ __forceinline__ void lane_top(const float (&d)[kValues], int j, float (&A)[M]) {
#pragma unroll
  for (int i = 0; i < M; ++i) A[i] = d[ps::acc(j, i)];
  ps::sort_desc(A);
#pragma unroll
  for (int g0 = M; g0 < 64; g0 += M) {
    float B[M];
#pragma unroll
    for (int i = 0; i < M; ++i) B[i] = d[ps::acc(j, g0 + i)];
    ps::sort_desc(B);
#pragma unroll
    for (int i = 0; i < M; ++i) A[i] = fmaxf(A[i], B[M - 1 - i]);
    ps::clean(A);
  }
}

//: THE BOTH-SIDED PASS (the half-steered arm's first, its bound on either side): the jump's pass (`ps::jump_sums`) with
//: the least member and the greatest non-member both, six a value; `r` as the library's pass lays it out
constexpr int kBoth = 2;

__device__ __forceinline__ void both_sums(const float (&d)[kValues], const float (&lo)[2],
                                          float (&r)[10]) {
  float n[2][2] = {}, P[2][2] = {}, Q[2][2] = {}, l[2][2] = {}, u[2][2];
#pragma unroll
  for (int j = 0; j < 2; ++j) u[j][0] = u[j][1] = -3.0e38f;
#pragma unroll
  for (int v = 0; v < 64; ++v)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = v & 1;
      accumulate_both(d[ps::acc(j, v)], lo[j], n[j][c], P[j][c], Q[j][c], l[j][c], u[j][c]);
    }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    r[5 * j] = n[j][0] + n[j][1];
    r[5 * j + 1] = P[j][0] + P[j][1];
    r[5 * j + 2] = Q[j][0] + Q[j][1];
    r[5 * j + 3] = fminf(l[j][0], l[j][1]);
    r[5 * j + 4] = fmaxf(u[j][0], u[j][1]);
  }
#pragma unroll
  for (int s = 1; s <= 2; s <<= 1) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      r[5 * j] += __shfl_xor_sync(0xffffffffu, r[5 * j], s);
      r[5 * j + 1] += __shfl_xor_sync(0xffffffffu, r[5 * j + 1], s);
      r[5 * j + 2] += __shfl_xor_sync(0xffffffffu, r[5 * j + 2], s);
      r[5 * j + 3] = fminf(r[5 * j + 3], __shfl_xor_sync(0xffffffffu, r[5 * j + 3], s));
      r[5 * j + 4] = fmaxf(r[5 * j + 4], __shfl_xor_sync(0xffffffffu, r[5 * j + 4], s));
    }
  }
}

//: THE HALF-PRECISION STEER (one pass before the first): a pair of values packed to f16x2, `y = relu(x - lo)` (one
//: HFMA2.RELU), `Q += y y`, `P += y`, `n += (y > 0)` in f16x2, two chains, summed in fp32 over the halves, the chains and
//: the quad; the next bound `lo` plus the piece's root in `y` where `4 f >= 0` and the root is real, else Newton's step --
//: kept in `[lo, kSteerCeiling]`. Only a start: the fp32 passes after it test either side and step from it
__device__ __forceinline__ void steer(const float (&d)[kValues], float (&lo)[2]) {
  const __half2 one = __float2half2_rn(1.0f), zero = __float2half2_rn(0.0f);
  float r[6];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const __half2 neg = __float2half2_rn(-lo[j]);
    __half2 hn[2] = {zero, zero}, hp[2] = {zero, zero}, hq[2] = {zero, zero};
#pragma unroll
    for (int q = 0; q < 32; ++q) {
      const __half2 y =
          __hfma2_relu(__floats2half2_rn(d[4 * q + 2 * j], d[4 * q + 2 * j + 1]), one, neg);
      hq[q & 1] = __hfma2(y, y, hq[q & 1]);
      hp[q & 1] = __hadd2(hp[q & 1], y);
      hn[q & 1] = __hadd2(hn[q & 1], __hgt2(y, zero));
    }
    const float2 n0 = __half22float2(hn[0]), n1 = __half22float2(hn[1]), p0 = __half22float2(hp[0]),
                 p1 = __half22float2(hp[1]), q0 = __half22float2(hq[0]), q1 = __half22float2(hq[1]);
    r[3 * j] = (n0.x + n0.y) + (n1.x + n1.y);
    r[3 * j + 1] = (p0.x + p0.y) + (p1.x + p1.y);
    r[3 * j + 2] = (q0.x + q0.y) + (q1.x + q1.y);
  }
#pragma unroll
  for (int s = 1; s <= 2; s <<= 1)
#pragma unroll
    for (int k = 0; k < 6; ++k) r[k] += __shfl_xor_sync(0xffffffffu, r[k], s);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float nn = r[3 * j], PP = r[3 * j + 1], QQ = r[3 * j + 2], F = QQ - 4.0f;
    const bool root = (F >= 0.0f) & (PP * PP - nn * F >= 0.0f);
    //: both steps formed and one kept by a select: a ternary lets ptxas branch around the root, a join in the trip loop
    const float cf = ps::closed_form(nn, PP, QQ), nt = __fdividef(F, 2.0f * PP);
    float step;
    asm("{\n .reg .pred r;\n setp.ne.u32 r, %3, 0;\n selp.f32 %0, %1, %2, r;\n}"
        : "=f"(step)
        : "f"(cf), "f"(nt), "r"(static_cast<unsigned>(root)));
    lo[j] = fminf(fmaxf(lo[j] + step, lo[j]), kSteerCeiling);
  }
}

//: THE LAB'S OWN ARMS, at the full 256 columns
template <int ARM>
__global__ void __launch_bounds__(128 * kWG, 1) solve(long long* times, const float* logits,
                                                      float* taus, int* steps, float* levels,
                                                      int trips) {
  constexpr int M = kLaneTop[ARM];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const long long block = static_cast<long long>(blockIdx.x) * kWG + (warp >> 2);
  const long long row0 = block * kBlockRows + 16 * (warp & 3) + g;
  float d[kValues];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int q = 0; q < 32; ++q) {
      const float2 v =
          *reinterpret_cast<const float2*>(logits + (row0 + 8 * j) * kWidth + 8 * q + 2 * t);
      d[4 * q + 2 * j] = v.x;
      d[4 * q + 2 * j + 1] = v.y;
    }
  float tau[2] = {0.0f, 0.0f};
  int first[2] = {0, 0};
  lab::WarpSpan clock;
  clock.start();
#pragma unroll 1
  for (int trip = 0; trip < trips; ++trip) {
    float lo[2];
    bool skip = false;
    if constexpr (M == 0) {
      //: THE ROW'S MAX AND SHIFT, the start -2 (the max alone at level 1)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float m = d[ps::acc(j, 0)];
#pragma unroll
        for (int v = 1; v < 64; ++v) m = fmaxf(m, d[ps::acc(j, v)]);
        m = ps::quad_max(m);
#pragma unroll
        for (int v = 0; v < 64; ++v) d[ps::acc(j, v)] -= m;
        lo[j] = -2.0f;
      }
    } else {
      //: THE CANDIDATES: the lane's top `M` (its first the lane's max), the row's max from the quad, the shift, the quad's
      //: merge and the candidates' exact threshold; the lane's own `M`-th, shifted, for the free test
      bool free_rows = true;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float A[M];
        if constexpr (kBins[ARM])
          ps::lane_bins<64, M>(d, j, A);
        else
          lane_top<M>(d, j, A);
        const float m = ps::quad_max(A[0]);
        const float own_last = A[M - 1] - m;
#pragma unroll
        for (int v = 0; v < 64; ++v) d[ps::acc(j, v)] -= m;
        ps::quad_merge<M>(A, t);
#pragma unroll
        for (int i = 0; i < M; ++i) A[i] -= m;
        lo[j] = ps::candidate_tau<M, ps::kEntmax15>(A, t);
        free_rows = free_rows & (own_last <= lo[j]);
      }
      //: THE FREE TEST over the warp's 16 rows: every lane's `M`-th candidate at or below its row's candidate threshold
      if constexpr (kFree[ARM])
        skip = __all_sync(0xffffffffu, free_rows);
      else
        (void)free_rows;
    }
    if (skip) {
      tau[0] = lo[0];
      tau[1] = lo[1];
    }
    if constexpr (kHalf[ARM]) steer(d, lo);
    bool fixed[2] = {false, false};
#pragma unroll
    for (int j = 0; j < 2; ++j) first[j] = 0;
#pragma unroll 1
    for (int step = skip ? kCap : 0; step < kCap; ++step) {
      bool settled = true;
      if constexpr (ARM == kNewton) {
        //: TODAY'S PASS (interleaved): both rows' sums in one pass, two chains a sum, the six sums'
        //: shuffles together, then both rows' settled counts in a second pass
        float n[2][2] = {}, P[2][2] = {}, Q[2][2] = {};
#pragma unroll
        for (int v = 0; v < 64; ++v)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            accumulate_past(d[ps::acc(j, v)], lo[j], n[j][v & 1], P[j][v & 1], Q[j][v & 1]);
        float r[6], here[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          here[j] = n[j][0] + n[j][1];
          r[3 * j] = here[j];
          r[3 * j + 1] = P[j][0] + P[j][1];
          r[3 * j + 2] = Q[j][0] + Q[j][1];
        }
#pragma unroll
        for (int k = 0; k < 6; ++k) r[k] += __shfl_xor_sync(0xffffffffu, r[k], 1);
#pragma unroll
        for (int k = 0; k < 6; ++k) r[k] += __shfl_xor_sync(0xffffffffu, r[k], 2);
#pragma unroll
        for (int j = 0; j < 2; ++j) tau[j] = ps::closed_form(r[3 * j], r[3 * j + 1], r[3 * j + 2]);
        float past[2][2] = {};
#pragma unroll
        for (int v = 0; v < 64; ++v)
#pragma unroll
          for (int j = 0; j < 2; ++j) count_from(d[ps::acc(j, v)], tau[j], past[j][v & 1]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float nn = r[3 * j], PP = r[3 * j + 1], QQ = r[3 * j + 2];
          const bool done = (tau[j] <= lo[j]) | (past[j][0] + past[j][1] == here[j]);
          settled = settled & done;
          first[j] = (first[j] == 0 && done) ? step + 1 : first[j];
          lo[j] = lo[j]
                  + __fdividef(QQ - 2.0f * PP * lo[j] + nn * lo[j] * lo[j] - 4.0f,
                               2.0f * (PP - nn * lo[j]));
        }
      } else if constexpr (kStep[ARM] == kStepJump) {
        //: THE JUMP'S PASS, its side by the pass's parity: the least member on even passes (the bound left of `tau*`),
        //: the greatest non-member on odd ones (right of it); the half-steered arm's first, its bound on either side, both
        const int side = (kHalf[ARM] && step == 0) ? kBoth : ((step & 1) ? ps::kRight : ps::kLeft);
        float r[10];
        if (side == kBoth)
          both_sums(d, lo, r);
        else if (side == ps::kLeft)
          ps::jump_sums<64, ps::kEntmax15, ps::kLeft>(d, lo, r);
        else
          ps::jump_sums<64, ps::kEntmax15, ps::kRight>(d, lo, r);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float nn = r[5 * j], PP = r[5 * j + 1], QQ = r[5 * j + 2], least = r[5 * j + 3],
                      great = r[5 * j + 4];
          const float t = ps::closed_form(nn, PP, QQ);
          const float F = QQ - 2.0f * PP * lo[j] + nn * lo[j] * lo[j] - 4.0f, G = PP - nn * lo[j];
          const float newton = lo[j] + __fdividef(F, 2.0f * G);
          //: THE SIDE'S TEST, valid only where the bound is on that side (`4 f >= 0` left, `< 0` right): the closed form
          //: is `tau*` when no value lies between the bound and it; a token off its pass's side steps once more
          const bool left = F >= 0.0f;
          bool ok = side == ps::kLeft    ? (left & (t <= least))
                    : side == ps::kRight ? (!left & (great <= t))
                                         : ((t <= least) & (great <= t));
          ok = ok | (fabsf(F) <= ps::kSettle15);
          //: THE JUMP: from the left the closed form (an upper bound) where its root is real, else Newton; from the
          //: right the larger of Newton's step and the subset's closed form (both lower bounds)
          const bool real = PP * PP - nn * (QQ - 4.0f) >= 0.0f;
          const float next = left ? (real ? t : newton) : fmaxf(newton, t);
          tau[j] = fixed[j] ? tau[j] : t;
          lo[j] = (fixed[j] | ok) ? lo[j] : next;
          first[j] = (!fixed[j] && ok) ? step + 1 : first[j];
          fixed[j] = fixed[j] | ok;
          settled = settled & fixed[j];
        }
      } else {
        //: THE ONE-PASS STEP: both rows' sums and least members in one pass, two chains each, the eight values' shuffles
        //: together (the least by its minimum), the closed form, and the least test
        //: the least starts at 0, the row's max: every bound is below it, so the max is a member of every support
        float n[2][2] = {}, P[2][2] = {}, Q[2][2] = {}, l[2][2] = {};
#pragma unroll
        for (int v = 0; v < 64; ++v)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            ps::accumulate_least<true>(d[ps::acc(j, v)], lo[j], n[j][v & 1], P[j][v & 1],
                                       Q[j][v & 1], l[j][v & 1]);
        float r[8];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          r[4 * j] = n[j][0] + n[j][1];
          r[4 * j + 1] = P[j][0] + P[j][1];
          r[4 * j + 2] = Q[j][0] + Q[j][1];
          r[4 * j + 3] = fminf(l[j][0], l[j][1]);
        }
#pragma unroll
        for (int s = 1; s <= 2; s <<= 1) {
          float o[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) o[k] = __shfl_xor_sync(0xffffffffu, r[k], s);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            r[4 * j] += o[4 * j];
            r[4 * j + 1] += o[4 * j + 1];
            r[4 * j + 2] += o[4 * j + 2];
            r[4 * j + 3] = fminf(r[4 * j + 3], o[4 * j + 3]);
          }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float nn = r[4 * j], PP = r[4 * j + 1], QQ = r[4 * j + 2], least = r[4 * j + 3];
          tau[j] = ps::closed_form(nn, PP, QQ);
          const float F = QQ - 2.0f * PP * lo[j] + nn * lo[j] * lo[j] - 4.0f, G = PP - nn * lo[j];
          const float newton = lo[j] + __fdividef(F, 2.0f * G);
          bool done = (tau[j] <= least) | (F <= 0.0f);
          if constexpr (kStep[ARM] == kStepHalley) {
            done = done & (F >= kHalleySettle);
            //: HALLEY where the bound is left of the root, no further than the piece's upper bound; Newton where it is
            //: right (a bound past the root has `F < 0`, and Newton's step from it lands left)
            const float halley = lo[j] + __fdividef(2.0f * F * G, 4.0f * G * G - F * nn);
            lo[j] = F >= 0.0f ? fminf(fmaxf(halley, newton), tau[j]) : newton;
          } else {
            lo[j] = newton;
          }
          settled = settled & done;
          first[j] = (first[j] == 0 && done) ? step + 1 : first[j];
        }
      }
      const bool all = __all_sync(0xffffffffu, settled);
      if (all) break;
    }
  }
#pragma unroll
  for (int i = 0; i < kValues; ++i) lab::wg_hold(d[i]);
  clock.stop(times);
  //: a row settles at the pass every lane holding it settled: the most of its 4 lanes'; 0 where the free test settled
  //: the warp with no pass
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int b = max(first[j], __shfl_xor_sync(0xffffffffu, first[j], 1));
    first[j] = max(b, __shfl_xor_sync(0xffffffffu, b, 2));
  }
  //: every row's threshold and passes (its quad's first lane), and every value's level `relu((x - tau) / 2)^2`
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const long long row = row0 + 8 * j;
    if (t == 0) {
      taus[row] = tau[j];
      steps[row] = first[j];
    }
#pragma unroll
    for (int v = 0; v < 64; ++v) {
      const float base = fmaxf(fmaf(0.5f, d[ps::acc(j, v)], -0.5f * tau[j]), 0.0f);
      levels[row * kWidth + 8 * (v >> 1) + 2 * t + (v & 1)] = base * base;
    }
  }
}

//: THE PRODUCER'S ARMS: the library's body (`ps::pad`, then `ps::entmax` or `ps::softmax`) on a width class of `N`
//: columns, `width` of them the row's, a thread's two rows of `N / 4` values a lane; each row's threshold, scale and
//: passes, and every value's level
template <int ARM, int N>
__global__ void __launch_bounds__(128 * kWG, 1) produce(long long* times, const float* logits,
                                                        int width, float* taus, float* scales,
                                                        int* steps, float* levels, int trips) {
  constexpr int V = N / 4, A = kActivation[ARM];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const long long block = static_cast<long long>(blockIdx.x) * kWG + (warp >> 2);
  const long long row0 = block * kBlockRows + 16 * (warp & 3) + g;
  float d[2 * V];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int v = 0; v < V; ++v) {
      const int c = ps::column(v, t);
      d[ps::acc(j, v)] = c < width ? logits[(row0 + 8 * j) * width + c] : 0.0f;
    }
  float tau[2] = {0.0f, 0.0f}, scale[2] = {0.0f, 0.0f};
  int first[2] = {0, 0};
  lab::WarpSpan clock;
  clock.start();
#pragma unroll 1
  for (int trip = 0; trip < trips; ++trip) {
    ps::pad<V>(d, width, t);
    if constexpr (A == ps::kSoftmax)
      ps::softmax<V>(d, scale);
    else
      ps::entmax<V, A>(d, t, tau, scale, first);
  }
#pragma unroll
  for (int i = 0; i < 2 * V; ++i) lab::wg_hold(d[i]);
  clock.stop(times);
  //: every row's threshold, scale and passes (its quad's first lane), and every value's level: `relu((x - tau) / 2)^2`,
  //: `relu(x - tau)`, or `e` times the scale
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const long long row = row0 + 8 * j;
    if (t == 0) {
      taus[row] = tau[j];
      scales[row] = scale[j];
      steps[row] = first[j];
    }
#pragma unroll
    for (int v = 0; v < V; ++v) {
      const int c = ps::column(v, t);
      const float x = d[ps::acc(j, v)];
      float level;
      if constexpr (A == ps::kSoftmax) {
        level = x * scale[j];
      } else if constexpr (A == ps::kEntmax15) {
        const float base = fmaxf(fmaf(0.5f, x, -0.5f * tau[j]), 0.0f);
        level = base * base;
      } else {
        level = fmaxf(x - tau[j], 0.0f);
      }
      if (c < width) levels[row * width + c] = level;
    }
  }
}

}  // namespace entmax_solve

#if LAB_HOST
namespace entmax_solve {

//: ONE SEEDED GENERATOR a kind (the desk's `Gen` makes the same numbers, bit for bit)
struct Gen {
  uint64_t s;

  explicit Gen(int kind) : s(0x9e3779b97f4a7c15ull * (kind + 17)) {}

  double next() {
    s += 0x9e3779b97f4a7c15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
  }

  double normal() {
    const double u1 = next(), u2 = next();
    return std::sqrt(-2.0 * std::log(1.0 - u1)) * std::cos(6.283185307179586 * u2);
  }
};

//: THE ORACLE: a row's fp64 levels at the activation `act` (entmax's sorted closed form on the shifted row, entmax 1.5
//: in its own units `X = x / 2`; softmax's exponent over its sum) and its threshold in `x`'s units (0 for softmax)
double levels64(const float* z, int width, int act, std::vector<double>& p) {
  double m = z[0];
  for (int c = 1; c < width; ++c) m = std::max(m, static_cast<double>(z[c]));
  std::vector<double> x(width);
  for (int c = 0; c < width; ++c) x[c] = static_cast<double>(z[c]) - m;
  p.assign(width, 0.0);
  if (act == ps::kSoftmax) {
    double sum = 0;
    for (int c = 0; c < width; ++c) sum += (p[c] = std::exp(x[c]));
    for (int c = 0; c < width; ++c) p[c] /= sum;
    return 0.0;
  }
  std::vector<double> s(x);
  std::sort(s.begin(), s.end(), std::greater<double>());
  double sum = 0, sq = 0, tau = 0;
  for (int k = 1; k <= width; ++k) {
    if (act == ps::kEntmax15) {
      const double X = s[k - 1] / 2;
      sum += X;
      sq += X * X;
      const double mean = sum / k, delta = std::max((1.0 - k * (sq / k - mean * mean)) / k, 0.0);
      const double cand = mean - std::sqrt(delta);
      if (cand <= X) tau = 2 * cand;
    } else {
      sum += s[k - 1];
      const double cand = (sum - 1.0) / k;
      if (cand < s[k - 1]) tau = cand;
    }
  }
  for (int c = 0; c < width; ++c) {
    const double base =
        act == ps::kEntmax15 ? std::max((x[c] - tau) / 2, 0.0) : std::max(x[c] - tau, 0.0);
    p[c] = act == ps::kEntmax15 ? base * base : base;
  }
  return tau;
}

//: THE FIXTURES: the stress kinds of `test_production_levels.py`'s `_stress_logits`, `width` columns a row, from one
//: seeded generator a kind; THE TIE (the producer's entmax arms) a random row whose greatest non-member is moved to the
//: fp32 value nearest its fp64 threshold at `act`
std::vector<float> fixture(int kind, long long rows, int width, int act) {
  Gen g(kind);
  std::vector<float> z(static_cast<size_t>(rows) * width);
  std::vector<double> p;
  for (long long r = 0; r < rows; ++r) {
    float* row = z.data() + r * width;
    const int top = static_cast<int>(g.next() * width) % width;
    for (int c = 0; c < width; ++c) {
      const double base = g.normal();
      double v = base;
      if (kind == kNear) v = std::round(base * 2.0) / 2.0 + 1.0e-4 * g.normal();
      if (kind == kCollapsed) v = c == top ? 20.0 : -20.0;
      if (kind == kLarge) v = 5.0 * base;
      row[c] = static_cast<float>(v);
    }
    if (kind == kTie) {
      const double tau = levels64(row, width, act, p);
      double m = row[0];
      for (int c = 1; c < width; ++c) m = std::max(m, static_cast<double>(row[c]));
      int at = -1;
      for (int c = 0; c < width; ++c)
        if (row[c] - m <= tau && (at < 0 || row[c] > row[at])) at = c;
      if (at >= 0) row[at] = static_cast<float>(m + tau);
    }
  }
  return z;
}

//: THE DEVICE'S OUTPUTS of one variant: each row's threshold, scale (the producer's arms) and passes, every level
struct Outputs {
  std::vector<float> tau, scale, lev;
  std::vector<int> st;
};

//: THE CHECK AND THE RECORD of one variant: WHAT THE PRODUCER OUTPUTS, against fp64's -- every level under the stored
//: entmax values' clause (`tests/oracle/tolerances.py`'s ENTMAX_VALUES: off by at most max(2e-5 |p|, 2e-6)), every row's
//: scale (the producer's arms) its fp64 level's max within that clause, every u8 digit (`rint(255 p / max)`) equal to
//: fp64's or one off where fp64's value lies within that allowance of the digits' half-point, the mask bits (a digit
//: nonzero) and the density (the nonzero digits' count) the digits' own, no row past the cap; then the launch timed
template <class Go>
void graded(lab::Bench& b, const std::string& name, const std::vector<float>& z, long long rows,
            int width, int act, bool free_arm, const Outputs& o, Go go) {
  std::vector<double> p64(width);
  long long off = 0, scales_off = 0, digit_flips = 0, digit_wrong = 0, mask_flips = 0, live_dev = 0,
            live64 = 0, capped = 0, row_steps = 0, most = 0, warp_steps = 0, block_steps = 0,
            free_rows = 0, warps = rows / 16;
  double worst = 0;
  const bool entmax = act != ps::kSoftmax;
  const auto allowance = [](double v) { return std::max(2e-5 * std::fabs(v), 2e-6); };
  for (long long r = 0; r < rows; ++r) {
    const double t64 = levels64(z.data() + r * width, width, act, p64);
    double top64 = 0, top = 0;
    for (int c = 0; c < width; ++c) {
      top64 = std::max(top64, p64[c]);
      top = std::max(top, static_cast<double>(o.lev[r * width + c]));
    }
    for (int c = 0; c < width; ++c) {
      const double p = o.lev[r * width + c];
      off += std::fabs(p - p64[c]) > allowance(p64[c]);
      const double v = 255.0 * p64[c] / top64;
      const long long dd = std::llrint(255.0 * p / top), d64 = std::llrint(v);
      if (dd != d64) {
        ++digit_flips;
        const double half = 0.5 * static_cast<double>(dd + d64);
        const double slack = 255.0 * allowance(p64[c]) / top64 + v * allowance(top64) / top64;
        digit_wrong += std::llabs(dd - d64) > 1 || std::fabs(v - half) > slack;
      }
      mask_flips += (dd != 0) != (d64 != 0);
      live_dev += dd != 0;
      live64 += d64 != 0;
    }
    if (!o.scale.empty()) scales_off += std::fabs(o.scale[r] - top64) > allowance(top64);
    if (entmax) worst = std::max(worst, std::fabs(o.tau[r] - t64));
    capped += entmax && !free_arm && o.st[r] == 0;
    free_rows += o.st[r] == 0;
    row_steps += o.st[r];
    most = std::max<long long>(most, o.st[r]);
  }
  for (long long w = 0; w < warps; ++w) {
    int m = 0;
    for (int r = 0; r < 16; ++r) m = std::max(m, o.st[w * 16 + r]);
    warp_steps += m;
  }
  for (long long blk = 0; blk < rows / kBlockRows; ++blk) {
    int m = 0;
    for (int r = 0; r < kBlockRows; ++r) m = std::max(m, o.st[blk * kBlockRows + r]);
    block_steps += m;
  }
  char detail[400];
  std::snprintf(
      detail, sizeof detail,
      "%lld of %lld levels off fp64 past the stored values' clause; %lld scales off; %lld digits differ from "
      "fp64's, %lld past its allowance; %lld mask bits differ, the density %lld nonzero digits against fp64's "
      "%lld; %lld capped; the threshold within %.2e of fp64",
      off, rows * width, scales_off, digit_flips, digit_wrong, mask_flips, live_dev, live64, capped,
      worst);
  b.check(name, off == 0 && scales_off == 0 && digit_wrong == 0 && capped == 0, detail);
  constexpr int kTrips = 64;
  const lab::Samples cycles =
      b.variant([&] { go(kTrips); }, [&] { return b.span(4 * kWG) / kTrips / kWG; });
  b.record(name + ": a 64-token block", "cycles a block (the CTA's span over its blocks)", cycles);
  if (entmax) {
    b.record(name + ": passes a token, the mean", "passes",
             lab::Samples{{static_cast<double>(row_steps) / rows}});
    b.record(name + ": passes a token, the most", "passes",
             lab::Samples{{static_cast<double>(most)}});
    b.record(name + ": passes a warp (its 16 tokens' vote), the mean", "passes",
             lab::Samples{{static_cast<double>(warp_steps) / warps}});
    b.record(name + ": passes a block (its 4 warps' most), the mean", "passes",
             lab::Samples{{static_cast<double>(block_steps) / (rows / kBlockRows)}});
    b.record(name + ": tokens settled with no pass", "tokens",
             lab::Samples{{static_cast<double>(free_rows)}});
  }
  b.record(name + ": digits that differ from fp64's", "digits",
           lab::Samples{{static_cast<double>(digit_flips)}});
  b.record(name + ": mask bits that differ from fp64's", "bits",
           lab::Samples{{static_cast<double>(mask_flips)}});
}

//: the device buffers every variant writes
struct Device {
  float *logits, *taus, *scales, *levels;
  int* steps;
};

//: a variant's outputs, copied from the device
Outputs fetch(const Device& dv, long long rows, int width, bool scales) {
  Outputs o;
  o.tau.resize(rows);
  o.st.resize(rows);
  o.lev.resize(static_cast<size_t>(rows) * width);
  LAB_CHECK(cudaMemcpy(o.tau.data(), dv.taus, rows * 4, cudaMemcpyDeviceToHost));
  LAB_CHECK(cudaMemcpy(o.st.data(), dv.steps, rows * 4, cudaMemcpyDeviceToHost));
  LAB_CHECK(cudaMemcpy(o.lev.data(), dv.levels, o.lev.size() * 4, cudaMemcpyDeviceToHost));
  if (scales) {
    o.scale.resize(rows);
    LAB_CHECK(cudaMemcpy(o.scale.data(), dv.scales, rows * 4, cudaMemcpyDeviceToHost));
  }
  return o;
}

}  // namespace entmax_solve

//: ONE OF THE LAB'S OWN ARMS at 256 columns on a kind
template <int ARM>
void run(lab::Bench& b, int kind, const entmax_solve::Device& dv) {
  using namespace entmax_solve;
  const long long rows = static_cast<long long>(b.sms) * kWG * kBlockRows;
  const std::vector<float> z = fixture(kind, rows, kWidth, ps::kEntmax15);
  LAB_CHECK(cudaMemcpy(dv.logits, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
  const auto go = [&](int trips) {
    solve<ARM><<<b.sms, 128 * kWG>>>(b.times, dv.logits, dv.taus, dv.steps, dv.levels, trips);
  };
  go(1);
  LAB_CHECK(cudaDeviceSynchronize());
  graded(b, std::string(kArmName[ARM]) + ", " + kKindName[kind], z, rows, kWidth, ps::kEntmax15,
         kFree[ARM], fetch(dv, rows, kWidth, false), go);
}

//: ONE OF THE PRODUCER'S ARMS (the library's body) at `width` columns of the class of `N` on a kind
template <int ARM, int N>
void run_producer(lab::Bench& b, int kind, int width, const entmax_solve::Device& dv) {
  using namespace entmax_solve;
  const long long rows = static_cast<long long>(b.sms) * kWG * kBlockRows;
  const std::vector<float> z = fixture(kind, rows, width, kActivation[ARM]);
  LAB_CHECK(cudaMemcpy(dv.logits, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
  const auto go = [&](int trips) {
    produce<ARM, N><<<b.sms, 128 * kWG>>>(b.times, dv.logits, width, dv.taus, dv.scales, dv.steps,
                                          dv.levels, trips);
  };
  go(1);
  LAB_CHECK(cudaDeviceSynchronize());
  const std::string wide = width == kWidth ? "" : ", " + std::to_string(width) + " columns";
  graded(b, std::string(kArmName[ARM]) + wide + ", " + kKindName[kind], z, rows, width,
         kActivation[ARM], false, fetch(dv, rows, width, true), go);
}

//: a producer arm at its three widths (the classes 256, 64 and 16) on every kind it takes: the tie where it has a
//: threshold
template <int ARM>
void run_widths(lab::Bench& b, const entmax_solve::Device& dv) {
  using namespace entmax_solve;
  const int kinds = kActivation[ARM] == ps::kSoftmax ? kTie : kKinds;
  for (int kind = 0; kind < kinds; ++kind) {
    run_producer<ARM, 256>(b, kind, kProducerWidths[0], dv);
    run_producer<ARM, 64>(b, kind, kProducerWidths[1], dv);
    run_producer<ARM, 16>(b, kind, kProducerWidths[2], dv);
  }
}

int main(int argc, char** argv) {
  using namespace entmax_solve;
  lab::Bench b(argc, argv);
  for (int arm = 0; arm < kArms; ++arm) {
    if (kProducer[arm]) continue;
    const std::string k = lab::kernel("solve", {arm});
    b.expect(k, "SHFL", ">=", 8);
    b.expect(k, "VOTE", ">=", 1);
    //: the candidates' network: a lane's 64 values a row through it, two rows
    if (kLaneTop[arm] >= 2 && !kBins[arm]) b.expect(k, "FMNMX", ">=", 256);
    //: the steer's pairs: each through one packed fma with the relu
    if (kHalf[arm]) b.expect(k, "HFMA2", ">=", 64);
  }
  for (int arm :
       {static_cast<int>(kBins16Jump), static_cast<int>(kEntmax2Jump), static_cast<int>(kSoftmax)})
    for (int n : {256, 64, 16}) {
      const std::string k = lab::kernel("produce", {arm, n});
      b.expect(k, "SHFL", ">=", 4);
      //: the entmax solve's vote ends its passes; the softmax's exponent is one MUFU a value
      if (arm == kSoftmax)
        b.expect(k, "MUFU", ">=", n / 2);
      else
        b.expect(k, "VOTE", ">=", 1);
    }
  if (b.expect_only) return 0;
  Device dv{};
  const size_t rows = static_cast<size_t>(b.sms) * kWG * kBlockRows;
  LAB_CHECK(cudaMalloc(&dv.logits, rows * kWidth * 4));
  LAB_CHECK(cudaMalloc(&dv.taus, rows * 4));
  LAB_CHECK(cudaMalloc(&dv.scales, rows * 4));
  LAB_CHECK(cudaMalloc(&dv.steps, rows * 4));
  LAB_CHECK(cudaMalloc(&dv.levels, rows * kWidth * 4));
  for (int kind = 0; kind < kTie; ++kind) {
    run<kNewton>(b, kind, dv);
    run<kLeast>(b, kind, dv);
    run<kHalley>(b, kind, dv);
    run<kStart4>(b, kind, dv);
    run<kStart8>(b, kind, dv);
    run<kSupport16>(b, kind, dv);
    run<kSupport32>(b, kind, dv);
    run<kStart8Halley>(b, kind, dv);
    run<kStart8Jump>(b, kind, dv);
    run<kBins32Jump>(b, kind, dv);
    run<kBins16Half>(b, kind, dv);
  }
  run_widths<kBins16Jump>(b, dv);
  run_widths<kEntmax2Jump>(b, dv);
  run_widths<kSoftmax>(b, dv);
  return 0;
}
#endif
