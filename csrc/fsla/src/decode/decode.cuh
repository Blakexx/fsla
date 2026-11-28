#pragma once

// THE T=1 DECODE STEP: its plan and its parameter block; see docs/internals/decode/decode.md

#include <cuda_bf16.h>

#include <cstdint>

#include "common/hardware.cuh"
#include "common/select.cuh"
#include "plan/decode_launch.h"

namespace fsla {
namespace decode {

//: FIXED by the state's page: a page holds 16 leaves of the storage-innermost level -- see docs/internals/state.md#format
constexpr int kAtomLeaves = 16;
//: 1 <= D <= 4 -- see docs/internals/decode/decode.md#kmaxlevels
constexpr int kMaxLevels = plan::kDecodeMaxLevels;

//: THE STEP'S PLAN at build `B`: ONE CTA an SM, of the threads the build's registers hold (`plan::decode_threads`)
//: -- see docs/internals/decode/decode.md#declared-residency
template <::denseref::arch::Build B>
struct DecodePlan {
  static constexpr int kThreads =
      ::fsla::plan::decode_threads(::denseref::arch::traits_of(B).caps.regs_per_sm);
  static constexpr int kWarps = kThreads / 32;
  static_assert(kThreads % 32 == 0 && kThreads <= 1024,
                "the step's CTA is whole warps, at most 1024 threads");
};

//: one operand's address as the producer left it: a `[B, 1, heads, w]` view's strides, in elements
struct Span {
  const void* base;
  int64_t sb;
  int64_t sh;
  int64_t sw;
};

//: EVERY POINTER AND EXTENT ONE STEP NEEDS -- see docs/internals/decode/decode.md#decodeparams
struct DecodeParams {
  Span read[kMaxLevels];         // the read side's u8 rows over the H query heads
  Span write[kMaxLevels];        // the write side's over the H_w write heads
  Span read_scale[kMaxLevels];   // fp32 row maxima, [B, 1, H]
  Span write_scale[kMaxLevels];  // [B, 1, H_w]
  Span v;                        // the raw bf16 value, [B, 1, H_w, d_v]
  const float* dials;            // [H_w, total_rows] or nullptr
  uint8_t* state;                // [B H_w, atoms, page bytes], in the state's level order
  __nv_bfloat16* y;  // [B H, d_v]: every query head's output, written by its write head's finisher
  float* yacc;       // [B H, DV + 1]: a query head's sums, zeroed by its finisher
  int32_t*
      queue;  // [3 B H_w + 2]: the work queue's counters -- see docs/internals/decode/decode.md#queue
  int widths[kMaxLevels];       // B_l, declared order
  int row_offsets[kMaxLevels];  // into the flattened per-level rows
  int stored[kMaxLevels];       // the declared level at storage position k, outermost first
  int64_t atoms;                // the pages a write head
  int bh_w;                     // B H_w: the write heads, the queue's extent
  int heads;                    // H, the query heads a sequence
  int write_heads;              // H_w
  int d_v;                      // the call's value width (the arm's DV pads it)
  int levels;
  int ctas;
  int total_rows;
  float eps;
};

namespace detail {
//: THE STEP'S WARPS at a card's build, for the host (`DecodePlan`)
int step_warps(const Card& card);
}  // namespace detail

}  // namespace decode
}  // namespace fsla
