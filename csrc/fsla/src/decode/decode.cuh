#pragma once

// THE T=1 DECODE STEP: its plan and its parameter block; see docs/specs/kernels/decode.md

#include <cuda_bf16.h>

#include <cstdint>

#include "common/hardware.cuh"
#include "plan/decode_launch.h"
#include "plan/levels.h"

namespace fsla {
namespace decode {

//: FIXED by the state's page: a page holds 16 leaves of the storage-innermost level -- see docs/specs/state/format.md
constexpr int kAtomLeaves = 16;
//: 1 <= D <= 4 -- see docs/specs/kernels/decode.md
constexpr int kMaxLevels = plan::kDecodeMaxLevels;

//: THE STEP'S PLAN at build `B` and an arm's group: ONE CTA an SM, of the threads the build's registers hold at the
//: arm's registers a thread (`plan::decode_threads`, the launch arguments' one function) -- see
//: docs/specs/kernels/decode.md#the-launch
template <::denseref::arch::Build B, int GROUP>
struct DecodePlan {
  static constexpr int kThreads =
      ::fsla::plan::decode_threads(::denseref::arch::traits_of(B).caps.regs_per_sm, GROUP);
  static constexpr int kWarps = kThreads / 32;
  static_assert(kThreads % 32 == 0 && kThreads <= 1024,
                "the step's CTA is whole warps, at most 1024 threads");
};

//: THE ROWS' TILE-MAJOR GRAINS, the format's (plan/levels.h)
constexpr int kTileTokens = plan::kRowTileTokens, kBlockDigits = plan::kRowBlockDigits,
              kRowBlock = plan::kRowBlockBytes;

//: one operand's address as the producer left it: a view's strides, in elements, 32-bit (a level's tile-major rows: a
//: sequence's and a head's, the digit's from its block); the entry refuses a view whose farthest element is 2^31 elements
//: or more past its base -- see docs/specs/kernels/decode.md
struct Span {
  const void* base;
  int32_t sb;
  int32_t sh;
  int32_t sw;
};

//: A DIVISOR MADE ONCE ON THE HOST: `n / d` for every `0 <= n < 2^31` as `(umulhi(n, m) >> s) + n x one`, `m` =
//: `ceil(2^(31 + l) / d)` and `s = l - 1` for `l = ceil(log2 d)` (Granlund and Montgomery's round-up multiplier, which
//: fits 32 bits at a 31-bit numerator); `d = 1` is `one` alone -- see docs/specs/kernels/decode.md
struct Divisor {
  uint32_t m;
  uint32_t s;
  uint32_t one;
};

inline Divisor divisor_of(int d) {
  if (d <= 1) return Divisor{0u, 0u, 1u};
  int l = 0;
  while ((int64_t{1} << l) < d) ++l;
  const uint64_t big = uint64_t{1} << (31 + l);
  return Divisor{
      static_cast<uint32_t>((big + static_cast<uint64_t>(d) - 1) / static_cast<uint64_t>(d)),
      static_cast<uint32_t>(l - 1), 0u};
}

//: EVERY POINTER AND EXTENT ONE STEP NEEDS -- see docs/specs/kernels/decode.md
struct DecodeParams {
  Span read[kMaxLevels];         // the read side's u8 rows over the H query heads
  Span write[kMaxLevels];        // the write side's over the H_w write heads
  Span read_scale[kMaxLevels];   // fp32 row maxima, head-major [B, H, 1]
  Span write_scale[kMaxLevels];  // [B, H_w, 1]
  Span v;                        // the raw bf16 value, [B, 1, H_w, d_v]
  uint8_t* state;                // [B H_w, atoms, page bytes], in the state's level order
  __nv_bfloat16* y;  // [B H, d_v]: every query head's output, written by its write head's finisher
  float* yacc;       // [B H, DV + 1]: a query head's sums, zeroed by its finisher
  int32_t* queue;    // [3 B H_w + 2]: the work queue's counters (docs/specs/kernels/decode.md)
  int widths[kMaxLevels];       // B_l, declared order
  int row_offsets[kMaxLevels];  // into the flattened per-level rows
  int stored[kMaxLevels];       // the declared level at storage position k, outermost first
  int atoms;        // the pages a write head (the state's B H_w x atoms pages are under 2^31)
  int bh_w;         // B H_w: the write heads, the queue's extent
  int write_heads;  // H_w
  Divisor by_bh_w;  // a ticket's write head: `ticket mod B H_w`
  Divisor by_write_heads;  // a write head's sequence and head: `w / H_w`, `w mod H_w`
  int d_v;                 // the call's value width (the arm's DV pads it)
  int levels;
  int ctas;
  int visits;  // the CTAs that visit each write head (`plan::decode_grid`)
  int total_rows;
  float eps;
};

}  // namespace decode
}  // namespace fsla
