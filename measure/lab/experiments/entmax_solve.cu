// measure/lab/experiments/entmax_solve.cu -- QUESTION: which method solves the producer's entmax-1.5 threshold fastest
// on a `wgmma` m64n256 accumulator's rows, held to fp64's outputs: today's Newton from the left, Newton with a one-pass
// support test, Halley, Newton from a better start, or the SUPPORT-FIRST solve (each lane's top candidates, the
// threshold exact on them in closed form, the support verified, a bracketed fallback where it is larger), or the hill
// climb's from start 8 (Halley; THE JUMP, a pass's next bound the closed form from the left and the larger lower bound
// from the right, each pass testing its side; the threshold of each lane's BINS' maxima as the start; one
// half-precision steering pass before the first)? THE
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

namespace entmax_solve {

constexpr int kWidth = 256, kBlockRows = 64, kValues = 128, kCap = 16, kWG = 2;
enum Kind : int { kRandom = 0, kNear, kCollapsed, kLarge, kKinds };
const char* kKindName[kKinds] = {"random", "near the boundary", "a collapsed support", "five times the scale"};
//: THE ARMS: today's Newton (the producer's interleaved form: from -2, the settled count a second pass); Newton with the
//: least test (one pass a step); Halley, bracketed, with the least test; Newton from the threshold of each lane's top 1 or
//: top 2 (4 or 8 candidates a row); the support-first solve on each lane's top 4 or top 8 (16 or 32 candidates a row)
//: THE CLIMB'S ARMS (from start 8, the first run's fastest): Halley from the 8 candidates; THE JUMP from the 8
//: candidates (a pass's next bound the closed form from the left, the larger lower bound from the right, each pass
//: testing its side); the jump from the threshold of each lane's 4 or 8 BINS' maxima (16 or 32 candidates a row, the
//: max's own one FMNMX a value, no top-2 network); and the 16 bins' jump steered first by one HALF-PRECISION pass
enum Arm : int {
  kNewton = 0, kLeast, kHalley, kStart4, kStart8, kSupport16, kSupport32,
  kStart8Halley, kStart8Jump, kBins16Jump, kBins32Jump, kBins16Half, kArms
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
};
//: a lane's candidates a row (0: none, the max pass alone): its top `M` values, or the maxima of its `M` BINS (`64 / M`
//: consecutive values each); whether the free test may skip the passes
constexpr int kLaneTop[kArms] = {0, 0, 0, 1, 2, 4, 8, 2, 2, 4, 8, 4};
constexpr bool kBins[kArms] = {false, false, false, false, false, false, false, false, false, true, true, true};
constexpr bool kFree[kArms] = {false, false, false, false, false, true, true, false, false, false, false, false};
//: THE STEP: Newton (today's and the one-pass arms), Halley bracketed, or THE JUMP with the side's test; and the
//: half-precision steering pass before the first
enum Step : int { kStepNewton = 0, kStepHalley, kStepJump };
constexpr int kStep[kArms] = {0, 0, 1, 0, 0, 0, 0, 1, 2, 2, 2, 2};
constexpr bool kHalf[kArms] = {false, false, false, false, false, false, false, false, false, false, false, true};
//: A ROW SETTLES where the least member is past the closed form, or where the bound's `4 f` is not above 0: fp32's
//: resolution, a bound within rounding of `tau*` that Newton's step no longer moves (a value within a few units of the
//: last place of `tau*` is then a member whose level is ~0 on either side). HALLEY SETTLES only at a bound whose `4 f`
//: is at least this: a bound past `tau*` by `delta` drops members whose level is below `(delta / 2)^2`, and `delta <=
//: 1e-3 / (2 G)` with `G >= 2` (the max alone) keeps that under 1e-7
constexpr float kHalleySettle = -1e-3f;
//: THE JUMP SETTLES where its side's test holds, or where `|4 f|` at the bound is at most this: the bound is then within
//: `1e-4 / (2 G) <= 2.5e-5` of `tau*` (`G >= 2`), so a value it misplaces has a level under 2e-10 and the closed form moves
//: by less than that over `G`
constexpr float kJumpSettle = 1e-4f;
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

//: ACCUMULATED PAST `lo` WITH THE LEAST MEMBER: the same compare and three adds, and the member's minimum under the same
//: predicate, so a value costs five instructions and the support's test needs no second pass
__device__ __forceinline__ void accumulate_least(float x, float lo, float& n, float& P, float& Q, float& l) {
  asm("{\n .reg .pred in;\n setp.gt.f32 in, %4, %5;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
      " @in add.rn.f32 %1, %1, %4;\n @in fma.rn.f32 %2, %4, %4, %2;\n @in min.f32 %3, %3, %4;\n}"
      : "+f"(n), "+f"(P), "+f"(Q), "+f"(l)
      : "f"(x), "f"(lo));
}

//: ACCUMULATED PAST `lo` WITH THE GREATEST NON-MEMBER (the jump's pass from the right): the same compare and three adds,
//: and the maximum of the values NOT past `lo` under the complement, five instructions a value
__device__ __forceinline__ void accumulate_greatest(float x, float lo, float& n, float& P, float& Q, float& u) {
  asm("{\n .reg .pred in;\n setp.gt.f32 in, %4, %5;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
      " @in add.rn.f32 %1, %1, %4;\n @in fma.rn.f32 %2, %4, %4, %2;\n @!in max.f32 %3, %3, %4;\n}"
      : "+f"(n), "+f"(P), "+f"(Q), "+f"(u)
      : "f"(x), "f"(lo));
}

//: ACCUMULATED PAST `lo` WITH BOTH NEIGHBOURS (the half-steered arm's first pass, its bound on either side): six a value
__device__ __forceinline__ void accumulate_both(float x, float lo, float& n, float& P, float& Q, float& l, float& u) {
  asm("{\n .reg .pred in;\n setp.gt.f32 in, %5, %6;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
      " @in add.rn.f32 %1, %1, %5;\n @in fma.rn.f32 %2, %5, %5, %2;\n @in min.f32 %3, %3, %5;\n"
      " @!in max.f32 %4, %4, %5;\n}"
      : "+f"(n), "+f"(P), "+f"(Q), "+f"(l), "+f"(u)
      : "f"(x), "f"(lo));
}

//: COUNTED FROM `tau` (today's second pass): one more where `x >= tau`
__device__ __forceinline__ void count_from(float x, float tau, float& n) {
  asm("{\n .reg .pred in;\n setp.ge.f32 in, %1, %2;\n @in add.rn.f32 %0, %0, 0f3F800000;\n}" : "+f"(n) : "f"(x), "f"(tau));
}

__device__ __forceinline__ float row_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

//: a thread's value `v` of its row `j`: accumulator `4 q + 2 j + i`, `v = 2 q + i`
__device__ __forceinline__ int at(int j, int v) { return 4 * (v >> 1) + 2 * j + (v & 1); }

//: the piece's closed form: the smaller root of `n tau^2 - 2 P tau + Q - 4`
__device__ __forceinline__ float closed_form(float n, float P, float Q) {
  return __fdividef(P - ::denseref::ops::sqrt_approx(fmaxf(P * P - n * (Q - 4.0f), 0.0f)), n);
}

//: A COMPARE-EXCHANGE: the larger to `a`
__device__ __forceinline__ void exchange(float& a, float& b) {
  const float hi = fmaxf(a, b), lo = fminf(a, b);
  a = hi;
  b = lo;
}

//: A BITONIC SEQUENCE OF `M` sorted descending: the half-cleaners at distances `M / 2` down to 1
template <int M>
__device__ __forceinline__ void clean(float (&g)[M]) {
#pragma unroll
  for (int j = M / 2; j > 0; j >>= 1)
#pragma unroll
    for (int i = 0; i < M; ++i)
      if ((i ^ j) > i) exchange(g[i], g[i ^ j]);
}

//: `M` values sorted descending by the bitonic network
template <int M>
__device__ __forceinline__ void sort_desc(float (&g)[M]) {
#pragma unroll
  for (int k = 2; k <= M; k <<= 1)
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1)
#pragma unroll
      for (int i = 0; i < M; ++i) {
        const int l = i ^ j;
        if (l > i) {
          if ((i & k) == 0)
            exchange(g[i], g[l]);
          else
            exchange(g[l], g[i]);
        }
      }
}

//: A LANE'S TOP `M` of its 64 values of row `j`, descending: groups of `M` sorted, each merged into the running top --
//: the larger of `A_i` and `B_{M-1-i}` is the union's top `M` as a bitonic sequence, which the half-cleaners sort
template <int M>
__device__ __forceinline__ void lane_top(const float (&d)[kValues], int j, float (&A)[M]) {
#pragma unroll
  for (int i = 0; i < M; ++i) A[i] = d[at(j, i)];
  sort_desc(A);
#pragma unroll
  for (int g0 = M; g0 < 64; g0 += M) {
    float B[M];
#pragma unroll
    for (int i = 0; i < M; ++i) B[i] = d[at(j, g0 + i)];
    sort_desc(B);
#pragma unroll
    for (int i = 0; i < M; ++i) A[i] = fmaxf(A[i], B[M - 1 - i]);
    clean(A);
  }
}

//: A LANE'S `M` BINS' MAXIMA of row `j`, descending: bin `b` the `64 / M` consecutive values `v` from `b 64 / M` -- each
//: value through one FMNMX (the max's own price), then the `M` maxima sorted. Any subset's threshold is a safe start
template <int M>
__device__ __forceinline__ void lane_bins(const float (&d)[kValues], int j, float (&A)[M]) {
  constexpr int kSpan = 64 / M;
#pragma unroll
  for (int b = 0; b < M; ++b) {
    //: two chains a bin, so the maxima's dependences are half its span
    float h0 = d[at(j, b * kSpan)], h1 = d[at(j, b * kSpan + 1)];
#pragma unroll
    for (int v = 2; v < kSpan; v += 2) {
      h0 = fmaxf(h0, d[at(j, b * kSpan + v)]);
      h1 = fmaxf(h1, d[at(j, b * kSpan + v + 1)]);
    }
    A[b] = fmaxf(h0, h1);
  }
  sort_desc(A);
}

//: the larger of `a` and `b` where `hi`, else the smaller
__device__ __forceinline__ float keep(bool hi, float a, float b) { return hi ? fmaxf(a, b) : fminf(a, b); }

//: THE QUAD'S MERGE: the four lanes' descending tops into one descending order, lane `t` holding positions `t M` to `t M
//: + M - 1`. The pairs (t, t ^ 1) first (the lower lane keeps the larger half), then the two pairs' halves (lane t
//: against t ^ 3, element i against M - 1 - i, lanes 0 and 1 keep the larger), then the half-cleaner across the pair
//: and within each lane
template <int M>
__device__ __forceinline__ void quad_merge(float (&A)[M], int t) {
  float B[M];
#pragma unroll
  for (int i = 0; i < M; ++i) B[i] = __shfl_xor_sync(0xffffffffu, A[M - 1 - i], 1);
#pragma unroll
  for (int i = 0; i < M; ++i) A[i] = keep((t & 1) == 0, A[i], B[i]);
  clean(A);
#pragma unroll
  for (int i = 0; i < M; ++i) B[i] = __shfl_xor_sync(0xffffffffu, A[M - 1 - i], 3);
#pragma unroll
  for (int i = 0; i < M; ++i) A[i] = keep(t < 2, A[i], B[i]);
#pragma unroll
  for (int i = 0; i < M; ++i) B[i] = __shfl_xor_sync(0xffffffffu, A[i], 1);
#pragma unroll
  for (int i = 0; i < M; ++i) A[i] = keep((t & 1) == 0, A[i], B[i]);
  clean(A);
}

//: THE CANDIDATES' EXACT THRESHOLD, `s` the quad's descending order shifted by the row's max (lane `t` its positions `t M`
//: on): `s_j` is in the candidates' support when `4 f_C(s_j) = Q_j + s_j (n_j s_j - 2 P_j) < 4`, `n_j`, `P_j`, `Q_j` the
//: count, sum and sum of squares of the positions up to `j` (its own term zero), and the support's one closed form
template <int M>
__device__ __forceinline__ float candidate_tau(const float (&s)[M], int t) {
  float P[M], Q[M];
  P[0] = s[0];
  Q[0] = s[0] * s[0];
#pragma unroll
  for (int i = 1; i < M; ++i) {
    P[i] = P[i - 1] + s[i];
    Q[i] = fmaf(s[i], s[i], Q[i - 1]);
  }
  //: the lanes before this one in the quad: an inclusive scan of the lanes' totals over distances 1 and 2, less its own
  const float tp = P[M - 1], tq = Q[M - 1];
  const float up1p = __shfl_up_sync(0xffffffffu, tp, 1, 4), up1q = __shfl_up_sync(0xffffffffu, tq, 1, 4);
  const float ip = tp + (t >= 1 ? up1p : 0.0f), iq = tq + (t >= 1 ? up1q : 0.0f);
  const float up2p = __shfl_up_sync(0xffffffffu, ip, 2, 4), up2q = __shfl_up_sync(0xffffffffu, iq, 2, 4);
  const float before_p = ip + (t >= 2 ? up2p : 0.0f) - tp, before_q = iq + (t >= 2 ? up2q : 0.0f) - tq;
  float n = 0.0f, Pk = 0.0f, Qk = 0.0f;
  const float base = static_cast<float>(t * M + 1);
#pragma unroll
  for (int i = 0; i < M; ++i) {
    const float Pj = P[i] + before_p, Qj = Q[i] + before_q, nj = base + static_cast<float>(i);
    if (fmaf(s[i], fmaf(nj, s[i], -2.0f * Pj), Qj) < 4.0f) {
      n += 1.0f;
      Pk += s[i];
      Qk = fmaf(s[i], s[i], Qk);
    }
  }
  n += __shfl_xor_sync(0xffffffffu, n, 1);
  Pk += __shfl_xor_sync(0xffffffffu, Pk, 1);
  Qk += __shfl_xor_sync(0xffffffffu, Qk, 1);
  n += __shfl_xor_sync(0xffffffffu, n, 2);
  Pk += __shfl_xor_sync(0xffffffffu, Pk, 2);
  Qk += __shfl_xor_sync(0xffffffffu, Qk, 2);
  return closed_form(n, Pk, Qk);
}

//: THE JUMP PASS'S SIDE: the least member (a bound left of `tau*`), the greatest non-member (right of it), or both
enum Side : int { kLeft = 0, kRight, kBoth };

//: THE JUMP'S PASS: both rows' sums past their bounds and the side's neighbours, two chains each, the shuffles together:
//: `r[5 j]` to `r[5 j + 4]` the row's count, sum, sum of squares, least member and greatest non-member (the side's alone
//: meaningful). The least starts at 0, the row's max, a member of every support; the greatest at -3e38, below every value
template <int SIDE>
__device__ __forceinline__ void jump_sums(const float (&d)[kValues], const float (&lo)[2], float (&r)[10]) {
  float n[2][2] = {}, P[2][2] = {}, Q[2][2] = {}, l[2][2] = {}, u[2][2];
#pragma unroll
  for (int j = 0; j < 2; ++j) u[j][0] = u[j][1] = -3.0e38f;
#pragma unroll
  for (int v = 0; v < 64; ++v)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = v & 1;
      if constexpr (SIDE == kLeft)
        accumulate_least(d[at(j, v)], lo[j], n[j][c], P[j][c], Q[j][c], l[j][c]);
      else if constexpr (SIDE == kRight)
        accumulate_greatest(d[at(j, v)], lo[j], n[j][c], P[j][c], Q[j][c], u[j][c]);
      else
        accumulate_both(d[at(j, v)], lo[j], n[j][c], P[j][c], Q[j][c], l[j][c], u[j][c]);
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
      if constexpr (SIDE != kRight) r[5 * j + 3] = fminf(r[5 * j + 3], __shfl_xor_sync(0xffffffffu, r[5 * j + 3], s));
      if constexpr (SIDE != kLeft) r[5 * j + 4] = fmaxf(r[5 * j + 4], __shfl_xor_sync(0xffffffffu, r[5 * j + 4], s));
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
      const __half2 y = __hfma2_relu(__floats2half2_rn(d[4 * q + 2 * j], d[4 * q + 2 * j + 1]), one, neg);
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
    const float cf = closed_form(nn, PP, QQ), nt = __fdividef(F, 2.0f * PP);
    float step;
    asm("{\n .reg .pred r;\n setp.ne.u32 r, %3, 0;\n selp.f32 %0, %1, %2, r;\n}"
        : "=f"(step)
        : "f"(cf), "f"(nt), "r"(static_cast<unsigned>(root)));
    lo[j] = fminf(fmaxf(lo[j] + step, lo[j]), kSteerCeiling);
  }
}

template <int ARM>
__global__ void __launch_bounds__(128 * kWG, 1)
    solve(long long* times, const float* logits, float* taus, int* steps, float* levels, int trips) {
  constexpr int M = kLaneTop[ARM];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const long long block = static_cast<long long>(blockIdx.x) * kWG + (warp >> 2);
  const long long row0 = block * kBlockRows + 16 * (warp & 3) + g;
  float d[kValues];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int q = 0; q < 32; ++q) {
      const float2 v = *reinterpret_cast<const float2*>(logits + (row0 + 8 * j) * kWidth + 8 * q + 2 * t);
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
        float m = d[at(j, 0)];
#pragma unroll
        for (int v = 1; v < 64; ++v) m = fmaxf(m, d[at(j, v)]);
        m = row_max(m);
#pragma unroll
        for (int v = 0; v < 64; ++v) d[at(j, v)] -= m;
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
          lane_bins<M>(d, j, A);
        else
          lane_top<M>(d, j, A);
        const float m = row_max(A[0]);
        const float own_last = A[M - 1] - m;
#pragma unroll
        for (int v = 0; v < 64; ++v) d[at(j, v)] -= m;
        quad_merge<M>(A, t);
#pragma unroll
        for (int i = 0; i < M; ++i) A[i] -= m;
        lo[j] = candidate_tau<M>(A, t);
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
        //: TODAY'S PASS (the producer's interleaved form): both rows' sums in one pass, two chains a sum, the six sums'
        //: shuffles together, then both rows' settled counts in a second pass
        float n[2][2] = {}, P[2][2] = {}, Q[2][2] = {};
#pragma unroll
        for (int v = 0; v < 64; ++v)
#pragma unroll
          for (int j = 0; j < 2; ++j) accumulate_past(d[at(j, v)], lo[j], n[j][v & 1], P[j][v & 1], Q[j][v & 1]);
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
        for (int j = 0; j < 2; ++j) tau[j] = closed_form(r[3 * j], r[3 * j + 1], r[3 * j + 2]);
        float past[2][2] = {};
#pragma unroll
        for (int v = 0; v < 64; ++v)
#pragma unroll
          for (int j = 0; j < 2; ++j) count_from(d[at(j, v)], tau[j], past[j][v & 1]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float nn = r[3 * j], PP = r[3 * j + 1], QQ = r[3 * j + 2];
          const bool done = (tau[j] <= lo[j]) | (past[j][0] + past[j][1] == here[j]);
          settled = settled & done;
          first[j] = (first[j] == 0 && done) ? step + 1 : first[j];
          lo[j] = lo[j] + __fdividef(QQ - 2.0f * PP * lo[j] + nn * lo[j] * lo[j] - 4.0f, 2.0f * (PP - nn * lo[j]));
        }
      } else if constexpr (kStep[ARM] == kStepJump) {
        //: THE JUMP'S PASS, its side by the pass's parity: the least member on even passes (the bound left of `tau*`),
        //: the greatest non-member on odd ones (right of it); the half-steered arm's first, its bound on either side, both
        const int side = (kHalf[ARM] && step == 0) ? kBoth : ((step & 1) ? kRight : kLeft);
        float r[10];
        if (side == kBoth)
          jump_sums<kBoth>(d, lo, r);
        else if (side == kLeft)
          jump_sums<kLeft>(d, lo, r);
        else
          jump_sums<kRight>(d, lo, r);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float nn = r[5 * j], PP = r[5 * j + 1], QQ = r[5 * j + 2], least = r[5 * j + 3], great = r[5 * j + 4];
          const float t = closed_form(nn, PP, QQ);
          const float F = QQ - 2.0f * PP * lo[j] + nn * lo[j] * lo[j] - 4.0f, G = PP - nn * lo[j];
          const float newton = lo[j] + __fdividef(F, 2.0f * G);
          //: THE SIDE'S TEST, valid only where the bound is on that side (`4 f >= 0` left, `< 0` right): the closed form
          //: is `tau*` when no value lies between the bound and it; a token off its pass's side steps once more
          const bool left = F >= 0.0f;
          bool ok = side == kLeft ? (left & (t <= least))
                    : side == kRight ? (!left & (great <= t))
                                     : ((t <= least) & (great <= t));
          ok = ok | (fabsf(F) <= kJumpSettle);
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
            accumulate_least(d[at(j, v)], lo[j], n[j][v & 1], P[j][v & 1], Q[j][v & 1], l[j][v & 1]);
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
          tau[j] = closed_form(nn, PP, QQ);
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
      const float base = fmaxf(fmaf(0.5f, d[at(j, v)], -0.5f * tau[j]), 0.0f);
      levels[row * kWidth + 8 * (v >> 1) + 2 * t + (v & 1)] = base * base;
    }
  }
}

}  // namespace entmax_solve

#if LAB_HOST
namespace entmax_solve {

//: THE FIXTURES: the stress kinds of `test_production_levels.py`'s `_stress_logits`, at 256 columns, from one
//: seeded generator (the desk's `gen` makes the same rows, bit for bit)
std::vector<float> fixture(int kind, long long rows) {
  uint64_t s = 0x9e3779b97f4a7c15ull * (kind + 17);
  const auto next = [&] {
    s += 0x9e3779b97f4a7c15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
  };
  const auto normal = [&] {
    const double u1 = next(), u2 = next();
    return std::sqrt(-2.0 * std::log(1.0 - u1)) * std::cos(6.283185307179586 * u2);
  };
  std::vector<float> z(static_cast<size_t>(rows) * kWidth);
  for (long long r = 0; r < rows; ++r) {
    const int top = static_cast<int>(next() * kWidth) % kWidth;
    for (int c = 0; c < kWidth; ++c) {
      const double base = normal();
      double v = base;
      if (kind == kNear) v = std::round(base * 2.0) / 2.0 + 1.0e-4 * normal();
      if (kind == kCollapsed) v = c == top ? 20.0 : -20.0;
      if (kind == kLarge) v = 5.0 * base;
      z[r * kWidth + c] = static_cast<float>(v);
    }
  }
  return z;
}

//: THE ORACLE: entmax15's sorted closed form in fp64 on the shifted row, in its own units `X = x / 2`;
//: the threshold in `x`'s
double oracle(const float* z, std::vector<double>& x) {
  double m = z[0];
  for (int c = 1; c < kWidth; ++c) m = std::max(m, static_cast<double>(z[c]));
  for (int c = 0; c < kWidth; ++c) x[c] = static_cast<double>(z[c]) - m;
  std::vector<double> s(x);
  std::sort(s.begin(), s.end(), std::greater<double>());
  double sum = 0, sq = 0, tau = 0;
  for (int k = 1; k <= kWidth; ++k) {
    const double X = s[k - 1] / 2;
    sum += X;
    sq += X * X;
    const double mean = sum / k, delta = std::max((1.0 - k * (sq / k - mean * mean)) / k, 0.0);
    const double cand = mean - std::sqrt(delta);
    if (cand <= X) tau = 2 * cand;
  }
  return tau;
}

}  // namespace entmax_solve

template <int ARM>
void run(lab::Bench& b, int kind, float* logits, float* taus, int* steps, float* levels) {
  using namespace entmax_solve;
  const long long blocks = static_cast<long long>(b.sms) * kWG, rows = blocks * kBlockRows;
  const std::vector<float> z = fixture(kind, rows);
  LAB_CHECK(cudaMemcpy(logits, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
  const std::string name = std::string(kArmName[ARM]) + ", " + kKindName[kind];
  const auto kernel = solve<ARM>;
  kernel<<<b.sms, 128 * kWG>>>(b.times, logits, taus, steps, levels, 1);
  LAB_CHECK(cudaDeviceSynchronize());
  std::vector<float> tau(rows);
  std::vector<int> st(rows);
  std::vector<float> lev(z.size());
  LAB_CHECK(cudaMemcpy(tau.data(), taus, rows * 4, cudaMemcpyDeviceToHost));
  LAB_CHECK(cudaMemcpy(st.data(), steps, rows * 4, cudaMemcpyDeviceToHost));
  LAB_CHECK(cudaMemcpy(lev.data(), levels, lev.size() * 4, cudaMemcpyDeviceToHost));
  //: THE CHECK: WHAT THE PRODUCER OUTPUTS, against fp64's -- every level under the stored entmax values'
  //: clause (`tests/oracle/tolerances.py`'s ENTMAX_VALUES: off by at most max(2e-5 |p|, 2e-6)), every u8 digit
  //: (`rint(255 p / max)`) equal to fp64's or one off where fp64's value lies within that allowance of the digits'
  //: half-point, the mask bits (a digit nonzero) and the density (the nonzero digits' count) the digits' own, no row
  //: past the cap
  std::vector<double> x(kWidth), p64(kWidth);
  long long off = 0, digit_flips = 0, digit_wrong = 0, mask_flips = 0, live_dev = 0, live64 = 0, capped = 0,
            row_steps = 0, most = 0, warp_steps = 0, block_steps = 0, free_rows = 0, warps = rows / 16;
  double worst = 0;
  const auto allowance = [](double v) { return std::max(2e-5 * std::fabs(v), 2e-6); };
  for (long long r = 0; r < rows; ++r) {
    const double t64 = oracle(z.data() + r * kWidth, x);
    double top64 = 0, top = 0;
    for (int c = 0; c < kWidth; ++c) {
      const double base = std::max((x[c] - t64) / 2, 0.0);
      p64[c] = base * base;
      top64 = std::max(top64, p64[c]);
      top = std::max(top, static_cast<double>(lev[r * kWidth + c]));
    }
    for (int c = 0; c < kWidth; ++c) {
      const double p = lev[r * kWidth + c];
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
    worst = std::max(worst, std::fabs(tau[r] - t64));
    capped += st[r] > kCap;
    free_rows += st[r] == 0;
    row_steps += st[r];
    most = std::max<long long>(most, st[r]);
  }
  for (long long w = 0; w < warps; ++w) {
    int m = 0;
    for (int r = 0; r < 16; ++r) m = std::max(m, st[w * 16 + r]);
    warp_steps += m;
  }
  for (long long blk = 0; blk < rows / kBlockRows; ++blk) {
    int m = 0;
    for (int r = 0; r < kBlockRows; ++r) m = std::max(m, st[blk * kBlockRows + r]);
    block_steps += m;
  }
  char detail[320];
  std::snprintf(detail, sizeof detail,
                "%lld of %lld levels off fp64 past the stored values' clause; %lld digits differ from fp64's, %lld past "
                "its allowance; %lld mask bits differ, the density %lld nonzero digits against fp64's %lld; %lld capped; "
                "the threshold within %.2e of fp64",
                off, rows * kWidth, digit_flips, digit_wrong, mask_flips, live_dev, live64, capped, worst);
  b.check(name, off == 0 && digit_wrong == 0 && capped == 0, detail);
  constexpr int kTrips = 64;
  const lab::Samples cycles = b.variant([&] { kernel<<<b.sms, 128 * kWG>>>(b.times, logits, taus, steps, levels, kTrips); },
                                        [&] { return b.span(4 * kWG) / kTrips / kWG; });
  b.record(name + ": a 64-token block", "cycles a block (the CTA's span over its blocks)", cycles);
  b.record(name + ": passes a token, the mean", "passes", lab::Samples{{static_cast<double>(row_steps) / rows}});
  b.record(name + ": passes a token, the most", "passes", lab::Samples{{static_cast<double>(most)}});
  b.record(name + ": passes a warp (its 16 tokens' vote), the mean", "passes",
           lab::Samples{{static_cast<double>(warp_steps) / warps}});
  b.record(name + ": passes a block (its 4 warps' most), the mean", "passes",
           lab::Samples{{static_cast<double>(block_steps) / (rows / kBlockRows)}});
  b.record(name + ": tokens settled with no pass", "tokens", lab::Samples{{static_cast<double>(free_rows)}});
  b.record(name + ": digits that differ from fp64's", "digits", lab::Samples{{static_cast<double>(digit_flips)}});
  b.record(name + ": mask bits that differ from fp64's", "bits", lab::Samples{{static_cast<double>(mask_flips)}});
}

int main(int argc, char** argv) {
  using namespace entmax_solve;
  lab::Bench b(argc, argv);
  for (int arm = 0; arm < kArms; ++arm) {
    const std::string k = lab::kernel("solve", {arm});
    b.expect(k, "SHFL", ">=", 8);
    b.expect(k, "VOTE", ">=", 1);
    //: the candidates' network: a lane's 64 values a row through it, two rows
    if (kLaneTop[arm] >= 2) b.expect(k, "FMNMX", ">=", 256);
    //: the steer's pairs: each through one packed fma with the relu
    if (kHalf[arm]) b.expect(k, "HFMA2", ">=", 64);
  }
  if (b.expect_only) return 0;
  float *logits = nullptr, *taus = nullptr;
  int* steps = nullptr;
  float* levels = nullptr;
  const size_t rows = static_cast<size_t>(b.sms) * kWG * kBlockRows;
  LAB_CHECK(cudaMalloc(&logits, rows * kWidth * 4));
  LAB_CHECK(cudaMalloc(&taus, rows * 4));
  LAB_CHECK(cudaMalloc(&steps, rows * 4));
  LAB_CHECK(cudaMalloc(&levels, rows * kWidth * 4));
  for (int kind = 0; kind < kKinds; ++kind) {
    run<kNewton>(b, kind, logits, taus, steps, levels);
    run<kLeast>(b, kind, logits, taus, steps, levels);
    run<kHalley>(b, kind, logits, taus, steps, levels);
    run<kStart4>(b, kind, logits, taus, steps, levels);
    run<kStart8>(b, kind, logits, taus, steps, levels);
    run<kSupport16>(b, kind, logits, taus, steps, levels);
    run<kSupport32>(b, kind, logits, taus, steps, levels);
    run<kStart8Halley>(b, kind, logits, taus, steps, levels);
    run<kStart8Jump>(b, kind, logits, taus, steps, levels);
    run<kBins16Jump>(b, kind, logits, taus, steps, levels);
    run<kBins32Jump>(b, kind, logits, taus, steps, levels);
    run<kBins16Half>(b, kind, logits, taus, steps, levels);
  }
  return 0;
}
#endif
