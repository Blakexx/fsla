// csrc/fsla/src/readout/readout_kernel.cuh -- THE PREFILL'S READOUT: a CTA one read head's tile of tokens, a thread a token's 8 channels
// a step, `y = num / (den + eps / r)` in fp32 written bf16. see docs/specs/kernels/intra.md#readout
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/math.cuh"
#include "common/static_for.cuh"

namespace fsla {
namespace readout {
namespace detail {

namespace ops = ::fsla::ops;

//: FIXED by the design, no card's fact: a CTA's threads
constexpr int kThreads = 256;
//: FIXED by the access: a thread's channels a step, two 16-byte loads of `num` and one 16-byte store of `y`
constexpr int kStepChannels = 8;
//: FIXED by the design, no card's fact: a CTA's tokens of its read head
constexpr int kTileTokens = 64;
//: FIXED by the contract: a call's levels, one to four
constexpr int kMaxLevels = 4;

struct Args {
  //: the planes the carry and the intra reduced into: `num` [B, T, H, DV] and `den` [B, T, H], fp32, each over the reader factor
  const float* num;
  const float* den;
  //: a read level's scales, head-major [B, H, T], fp32
  const float* scales[kMaxLevels];
  //: the readout [B, T, H, DV], bf16
  __nv_bfloat16* y;
  int tokens, heads, channels;
  //: a token-head's 8-channel steps (DV / 8), and a thread's advance a step: the tokens and the steps past them that `kThreads` covers
  int steps, advance_tokens, advance_steps;
  //: the readout's constant (`fsla.ops.constants.READOUT_EPS`), handed by the caller
  float eps;
};

//: THE ENTRY'S INDICES, read once at the kernel's entry -- see docs/rules/style/cuda.md
struct Who {
  int tid, cta, batch;
};

//: THE LIBRARY'S TRACER: nothing
struct NoTrace {
  __device__ __forceinline__ void phase(int) {}
};

//: a warp's phase, as its tracer names it
enum Site : int { kSiteStream = 0 };

//: THE READER FACTOR of a token: its read levels' scales multiplied in level order, each product rounded (the host model's order,
//: `fsla.ops.readout.model`)
template <int LEVELS>
__device__ __forceinline__ float reader_factor(const float* const (&scale)[LEVELS], int t) {
  float r = scale[0][t];
  static_for<LEVELS - 1>([&](auto l) { r = __fmul_rn(r, scale[l + 1][t]); });
  return r;
}

//: A CTA'S TILE: read head `cta % H`'s tokens of tile `cta / H` in sequence `batch`, a thread a token's 8 channels a step, `kThreads` steps
//: apart; a token that reads nothing (`r` 0) reads zero -- see docs/specs/kernels/intra.md#readout
template <int LEVELS, class Trace>
__device__ __forceinline__ void readout_cta(const Args& a, const Who& who, Trace& tr) {
  tr.phase(kSiteStream);
  const int tile = who.cta / a.heads;
  const int head = who.cta - tile * a.heads;
  const int first = tile * kTileTokens;
  const int here = min(kTileTokens, a.tokens - first);
  //: the tile's first token-head of the planes, and its first token of the head's scales
  const long long row = (static_cast<long long>(who.batch) * a.tokens + first) * a.heads + head;
  const long long stream = (static_cast<long long>(who.batch) * a.heads + head) * a.tokens + first;
  const float* const num = a.num + row * a.channels;
  const float* const den = a.den + row;
  __nv_bfloat16* const y = a.y + row * a.channels;
  const float* scale[LEVELS];
  static_for<LEVELS>([&](auto l) { scale[l] = a.scales[l] + stream; });
  //: a token's floats in the planes, every head's channels
  const int pitch = a.heads * a.channels;
  const int count = here * a.steps;
  int t = who.tid / a.steps;
  int c = who.tid - t * a.steps;
#pragma unroll 1
  for (int v = who.tid; v < count; v += kThreads) {
    const int at = t * pitch + c * kStepChannels;
    const float4 lo = *reinterpret_cast<const float4*>(num + at);
    const float4 hi = *reinterpret_cast<const float4*>(num + at + 4);
    const float d = den[t * a.heads];
    const float r = reader_factor<LEVELS>(scale, t);
    //: the token's weight `1 / (den + eps / r)` as `r / (den r + eps)`, each operation rounded once (the host model's), zero where `r` is;
    //: the denominator is at least eps, so its reciprocal is normal
    const float w = __fmul_rn(r, ops::rcp_rn_normal(__fadd_rn(__fmul_rn(d, r), a.eps)));
    uint4 out;
    out.x = ops::pack_bf16x2(__fmul_rn(lo.x, w), __fmul_rn(lo.y, w));
    out.y = ops::pack_bf16x2(__fmul_rn(lo.z, w), __fmul_rn(lo.w, w));
    out.z = ops::pack_bf16x2(__fmul_rn(hi.x, w), __fmul_rn(hi.y, w));
    out.w = ops::pack_bf16x2(__fmul_rn(hi.z, w), __fmul_rn(hi.w, w));
    *reinterpret_cast<uint4*>(y + at) = out;
    //: the next step's token and channels, `kThreads` steps on: past the token's last step it carries into the next token
    c += a.advance_steps;
    t += a.advance_tokens;
    const bool carry = c >= a.steps;
    c -= carry ? a.steps : 0;
    t += carry ? 1 : 0;
  }
}

}  // namespace detail
}  // namespace readout
}  // namespace fsla
