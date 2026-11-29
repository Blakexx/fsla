// csrc/fsla/src/produce/solve.cuh -- THE PRODUCER'S SOLVE: a level row's entmax or softmax on its job's `wgmma`
// accumulators, its threshold and its scale. see docs/internals/produce/solve.md
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/math.cuh"

namespace fsla {
namespace produce {
namespace detail {

namespace ops = ::denseref::ops;

enum Activation : uint8_t { kSoftmax = 0, kEntmax15, kEntmax2, kActivations };

//: FIXED by the bins: the narrowest accumulator a row takes, a lane's four bins one value each
constexpr int kNarrowest = 16;
//: FIXED by the step: the width classes, 16 to 256 (`wgmma`'s widest n on every card) by doublings -- see
//: docs/internals/produce/solve.md#classes
constexpr int kClasses = 5;
//: FIXED by the jump: the passes a row is given (no fixture of the solve's reaches a fifth)
constexpr int kCap = 16;
//: FIXED by the jump's start: a lane's bins, a row's candidates four times as many
constexpr int kBins = 4;
//: A ROW SETTLES at a bound whose `|4 f|` is at most this (entmax 1.5): within `1e-4 / (2 G) <= 2.5e-5` of `tau*`, so a
//: value it misplaces has a level under 2e-10 -- see docs/internals/produce/solve.md#stop
constexpr float kSettle15 = 1e-4f;
//: ... and at entmax 2 where `|f|` is at most this times the bound's members: within 1e-6 of `tau*`, a misplaced level
//: under 1e-6
constexpr float kSettle2 = 1e-6f;
//: a pad column's logit: past the row's every value by more than any threshold reaches, its square finite
constexpr float kPad = -1.0e15f;

//: a class's width
__host__ __device__ constexpr int class_width(int c) { return kNarrowest << c; }

//: the narrowest class that holds `width` columns
__device__ __forceinline__ int class_of(int width) {
  return 28 - __clz(max(width, kNarrowest) - 1);
}

//: a thread's accumulator of its row `j`'s value `v`: `wgmma`'s accumulator `4 q + 2 j + i` is row `16 w + g + 8 j`,
//: column `8 q + 2 t + i`, `v = 2 q + i`
__host__ __device__ constexpr int acc(int j, int v) { return 4 * (v >> 1) + 2 * j + (v & 1); }

//: the column of lane `t`'s value `v`
__host__ __device__ constexpr int column(int v, int t) { return 8 * (v >> 1) + 2 * t + (v & 1); }

//: a quad's maximum: the four lanes holding one row
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

//: THE PADS: a row's columns from `width` on, so no threshold counts them and no exponent sums them
template <int V>
__device__ __forceinline__ void pad(float (&d)[2 * V], int width, int t) {
  if (width >= 4 * V) return;
#pragma unroll
  for (int v = 0; v < V; ++v)
    if (column(v, t) >= width) d[acc(0, v)] = d[acc(1, v)] = kPad;
}

//: entmax 1.5's piece's closed form: the smaller root of `n tau^2 - 2 P tau + Q - 4`
__device__ __forceinline__ float closed_form(float n, float P, float Q) {
  return __fdividef(P - ops::sqrt_approx(fmaxf(P * P - n * (Q - 4.0f), 0.0f)), n);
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

//: A LANE'S `M` BINS' MAXIMA of row `j`, descending: bin `b` the `V / M` consecutive values from `b V / M`, each value
//: through one FMNMX, two chains a bin
template <int V, int M>
__device__ __forceinline__ void lane_bins(const float (&d)[2 * V], int j, float (&A)[M]) {
  constexpr int kSpan = V / M;
  static_assert(kSpan >= 1 && kSpan * M == V, "a bin is a whole run of a lane's values");
#pragma unroll
  for (int b = 0; b < M; ++b) {
    if constexpr (kSpan == 1) {
      A[b] = d[acc(j, b)];
    } else {
      float h0 = d[acc(j, b * kSpan)], h1 = d[acc(j, b * kSpan + 1)];
#pragma unroll
      for (int v = 2; v < kSpan; v += 2) {
        h0 = fmaxf(h0, d[acc(j, b * kSpan + v)]);
        h1 = fmaxf(h1, d[acc(j, b * kSpan + v + 1)]);
      }
      A[b] = fmaxf(h0, h1);
    }
  }
  sort_desc(A);
}

//: the larger of `a` and `b` where `hi`, else the smaller
__device__ __forceinline__ float keep(bool hi, float a, float b) {
  return hi ? fmaxf(a, b) : fminf(a, b);
}

//: THE QUAD'S MERGE: the four lanes' descending runs into one descending order, lane `t` holding positions `t M` to
//: `t M + M - 1`. The pairs (t, t ^ 1) first (the lower lane keeps the larger half), then the two pairs' halves (lane t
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

//: THE CANDIDATES' EXACT THRESHOLD, `s` the quad's descending order shifted by the row's max (lane `t` its positions
//: `t M` on), `n_j`, `P_j`, `Q_j` the count, sum and sum of squares of the positions up to `j`: at entmax 1.5 `s_j` is in
//: the candidates' support when `Q_j + s_j (n_j s_j - 2 P_j) < 4`, at entmax 2 when `1 + n_j s_j - P_j > 0`; the support's
//: one closed form
template <int M, int A>
__device__ __forceinline__ float candidate_tau(const float (&s)[M], int t) {
  constexpr bool kSq = A == kEntmax15;
  float P[M], Q[M];
  P[0] = s[0];
  Q[0] = kSq ? s[0] * s[0] : 0.0f;
#pragma unroll
  for (int i = 1; i < M; ++i) {
    P[i] = P[i - 1] + s[i];
    if constexpr (kSq) Q[i] = fmaf(s[i], s[i], Q[i - 1]);
  }
  //: the lanes before this one in the quad: an inclusive scan of the lanes' totals over distances 1 and 2, less its own
  const float tp = P[M - 1];
  const float up1p = __shfl_up_sync(0xffffffffu, tp, 1, 4);
  const float ip = tp + (t >= 1 ? up1p : 0.0f);
  const float up2p = __shfl_up_sync(0xffffffffu, ip, 2, 4);
  const float before_p = ip + (t >= 2 ? up2p : 0.0f) - tp;
  float before_q = 0.0f;
  if constexpr (kSq) {
    const float tq = Q[M - 1], up1q = __shfl_up_sync(0xffffffffu, tq, 1, 4);
    const float iq = tq + (t >= 1 ? up1q : 0.0f);
    const float up2q = __shfl_up_sync(0xffffffffu, iq, 2, 4);
    before_q = iq + (t >= 2 ? up2q : 0.0f) - tq;
  }

  float n = 0.0f, Pk = 0.0f, Qk = 0.0f;
  const float base = static_cast<float>(t * M + 1);
#pragma unroll
  for (int i = 0; i < M; ++i) {
    const float Pj = P[i] + before_p, nj = base + static_cast<float>(i);
    bool in;
    if constexpr (kSq)
      in = fmaf(s[i], fmaf(nj, s[i], -2.0f * Pj), Q[i] + before_q) < 4.0f;
    else
      in = fmaf(nj, s[i], 1.0f - Pj) > 0.0f;
    if (in) {
      n += 1.0f;
      Pk += s[i];
      if constexpr (kSq) Qk = fmaf(s[i], s[i], Qk);
    }
  }
#pragma unroll
  for (int d = 1; d <= 2; d <<= 1) {
    n += __shfl_xor_sync(0xffffffffu, n, d);
    Pk += __shfl_xor_sync(0xffffffffu, Pk, d);
    if constexpr (kSq) Qk += __shfl_xor_sync(0xffffffffu, Qk, d);
  }
  if constexpr (kSq)
    return closed_form(n, Pk, Qk);
  else
    return __fdividef(Pk - 1.0f, n);
}

//: ACCUMULATED PAST `lo` WITH THE LEAST MEMBER: where `x > lo`, one more member, its value, its square (entmax 1.5) and
//: the members' minimum, all under one predicate
template <bool SQ>
__device__ __forceinline__ void accumulate_least(float x, float lo, float& n, float& P, float& Q,
                                                 float& l) {
  if constexpr (SQ)
    asm("{\n .reg .pred in;\n setp.gt.f32 in, %4, %5;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
        " @in add.rn.f32 %1, %1, %4;\n @in fma.rn.f32 %2, %4, %4, %2;\n @in min.f32 %3, %3, %4;\n}"
        : "+f"(n), "+f"(P), "+f"(Q), "+f"(l)
        : "f"(x), "f"(lo));
  else
    asm("{\n .reg .pred in;\n setp.gt.f32 in, %3, %4;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
        " @in add.rn.f32 %1, %1, %3;\n @in min.f32 %2, %2, %3;\n}"
        : "+f"(n), "+f"(P), "+f"(l)
        : "f"(x), "f"(lo));
}

//: ACCUMULATED PAST `lo` WITH THE GREATEST NON-MEMBER: the same compare and adds, and the maximum of the values NOT
//: past `lo` under the complement
template <bool SQ>
__device__ __forceinline__ void accumulate_greatest(float x, float lo, float& n, float& P, float& Q,
                                                    float& u) {
  if constexpr (SQ)
    asm("{\n .reg .pred in;\n setp.gt.f32 in, %4, %5;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
        " @in add.rn.f32 %1, %1, %4;\n @in fma.rn.f32 %2, %4, %4, %2;\n @!in max.f32 %3, %3, %4;\n}"
        : "+f"(n), "+f"(P), "+f"(Q), "+f"(u)
        : "f"(x), "f"(lo));
  else
    asm("{\n .reg .pred in;\n setp.gt.f32 in, %3, %4;\n @in add.rn.f32 %0, %0, 0f3F800000;\n"
        " @in add.rn.f32 %1, %1, %3;\n @!in max.f32 %2, %2, %3;\n}"
        : "+f"(n), "+f"(P), "+f"(u)
        : "f"(x), "f"(lo));
}

//: THE JUMP PASS'S SIDE: the least member tests a bound left of `tau*`, the greatest non-member one right of it
enum JumpSide : int { kLeft = 0, kRight };

//: THE JUMP'S PASS: both rows' sums past their bounds and the side's neighbour, two chains each, the shuffles together:
//: `r[5 j]` to `r[5 j + 4]` the row's count, sum, sum of squares (entmax 1.5), least member and greatest non-member (the
//: side's alone meaningful). The least starts at 0, the row's max, a member of every support; the greatest below every
//: value
template <int V, int A, int SIDE>
__device__ __forceinline__ void jump_sums(const float (&d)[2 * V], const float (&lo)[2],
                                          float (&r)[10]) {
  constexpr bool kSq = A == kEntmax15;
  float n[2][2] = {}, P[2][2] = {}, Q[2][2] = {}, l[2][2] = {}, u[2][2];
#pragma unroll
  for (int j = 0; j < 2; ++j) u[j][0] = u[j][1] = -3.0e38f;
#pragma unroll
  for (int v = 0; v < V; ++v)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = v & 1;
      if constexpr (SIDE == kLeft)
        accumulate_least<kSq>(d[acc(j, v)], lo[j], n[j][c], P[j][c], Q[j][c], l[j][c]);
      else
        accumulate_greatest<kSq>(d[acc(j, v)], lo[j], n[j][c], P[j][c], Q[j][c], u[j][c]);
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
      if constexpr (kSq) r[5 * j + 2] += __shfl_xor_sync(0xffffffffu, r[5 * j + 2], s);
      if constexpr (SIDE == kLeft)
        r[5 * j + 3] = fminf(r[5 * j + 3], __shfl_xor_sync(0xffffffffu, r[5 * j + 3], s));
      if constexpr (SIDE == kRight)
        r[5 * j + 4] = fmaxf(r[5 * j + 4], __shfl_xor_sync(0xffffffffu, r[5 * j + 4], s));
    }
  }
}

//: THE ENTMAX SOLVE, BINS 16 JUMP (`A` entmax 1.5 or 2), on a thread's two rows of `V` values a lane: the rows shifted
//: by their max in place, each row's threshold `tau`, its SCALE (the level's max: `tau^2 / 4`, `-tau`) and the pass it
//: settled at (0 where the cap ended it) -- see docs/internals/produce/solve.md#entmax
template <int V, int A>
__device__ __forceinline__ void entmax(float (&d)[2 * V], int t, float (&tau)[2], float (&scale)[2],
                                       int (&first)[2]) {
  static_assert(A == kEntmax15 || A == kEntmax2, "an entmax solve is alpha 1.5 or 2");
  float lo[2];
  //: THE START: the lane's bins' maxima (its first the lane's max), the row's max from the quad, the shift, the quad's
  //: merge and the candidates' exact threshold
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float B[kBins];
    lane_bins<V, kBins>(d, j, B);
    const float m = quad_max(B[0]);
#pragma unroll
    for (int v = 0; v < V; ++v) d[acc(j, v)] -= m;
    quad_merge<kBins>(B, t);
#pragma unroll
    for (int i = 0; i < kBins; ++i) B[i] -= m;
    lo[j] = candidate_tau<kBins, A>(B, t);
    first[j] = 0;
  }

  bool fixed[2] = {false, false};
#pragma unroll 1
  for (int step = 0; step < kCap; ++step) {
    //: THE PASS'S SIDE by its parity: the least member on even passes, the greatest non-member on odd ones
    const int side = (step & 1) ? kRight : kLeft;
    float r[10];
    if (side == kLeft)
      jump_sums<V, A, kLeft>(d, lo, r);
    else
      jump_sums<V, A, kRight>(d, lo, r);

    bool settled = true;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float nn = r[5 * j], PP = r[5 * j + 1], QQ = r[5 * j + 2], least = r[5 * j + 3],
                  great = r[5 * j + 4];
      float closed, F, next;
      bool stop;
      if constexpr (A == kEntmax15) {
        closed = closed_form(nn, PP, QQ);
        F = QQ - 2.0f * PP * lo[j] + nn * lo[j] * lo[j] - 4.0f;
        const float newton = lo[j] + __fdividef(F, 2.0f * (PP - nn * lo[j]));
        //: THE JUMP: from the left the closed form (an upper bound) where its root is real, else Newton; from the
        //: right the larger of Newton's step and the subset's closed form (both lower bounds)
        const bool real = PP * PP - nn * (QQ - 4.0f) >= 0.0f;
        next = F >= 0.0f ? (real ? closed : newton) : fmaxf(newton, closed);
        stop = fabsf(F) <= kSettle15;
      } else {
        //: entmax 2's piece is linear: its closed form is Newton's step from either side
        closed = __fdividef(PP - 1.0f, nn);
        F = PP - nn * lo[j] - 1.0f;
        next = closed;
        stop = fabsf(F) <= kSettle2 * nn;
      }
      //: THE SIDE'S TEST, valid only where the bound is on that side (`f >= 0` left, `< 0` right): the closed form is
      //: `tau*` when no value lies between the bound and it; a row off its pass's side steps once more
      const bool left = F >= 0.0f;
      const bool ok =
          (side == kLeft ? (left & (closed <= least)) : (!left & (great <= closed))) | stop;
      tau[j] = fixed[j] ? tau[j] : closed;
      lo[j] = (fixed[j] | ok) ? lo[j] : next;
      first[j] = (!fixed[j] && ok) ? step + 1 : first[j];
      fixed[j] = fixed[j] | ok;
      settled = settled & fixed[j];
    }
    if (__all_sync(0xffffffffu, settled)) break;
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) scale[j] = A == kEntmax15 ? 0.25f * tau[j] * tau[j] : -tau[j];
}

//: THE SOFTMAX on a thread's two rows: each value made `e = 2^((x - max) log2 e)` in place and each row's SCALE the
//: level's max, `1 / sum e` -- see docs/internals/produce/solve.md#softmax
template <int V>
__device__ __forceinline__ void softmax(float (&d)[2 * V], float (&scale)[2]) {
  constexpr float kLog2e = 1.4426950408889634f;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float h0 = d[acc(j, 0)], h1 = d[acc(j, 1)];
#pragma unroll
    for (int v = 2; v < V; v += 2) {
      h0 = fmaxf(h0, d[acc(j, v)]);
      h1 = fmaxf(h1, d[acc(j, v + 1)]);
    }
    const float mk = quad_max(fmaxf(h0, h1)) * kLog2e;
    float s[2] = {0.0f, 0.0f};
#pragma unroll
    for (int v = 0; v < V; ++v) {
      const float e = ops::exp2_approx(fmaf(d[acc(j, v)], kLog2e, -mk));
      d[acc(j, v)] = e;
      s[v & 1] += e;
    }
    float sum = s[0] + s[1];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    scale[j] = __fdividef(1.0f, sum);
  }
}

}  // namespace detail
}  // namespace produce
}  // namespace fsla
