// THE CARRY'S VALUE LINES, their copies into a slot -- docs/internals/carry/carry_values.md
#pragma once

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"

namespace fsla {
namespace carry {
namespace detail {

namespace ops = ::denseref::ops;

//: FIXED by the step's operand: a row's piece is 16 bytes, 8 channels
constexpr int kPieceChannels = 8;
constexpr int kPieceBytes = 2 * kPieceChannels;
//: A ROUND'S TILE: its 32 tokens' value lines, a row each as they lie in global memory -- see docs/internals/carry/carry_values.md#tile
template <int CHANNELS>
constexpr int kRowBytes = 2 * CHANNELS;

template <int CHANNELS>
constexpr int kRoundBytes = ops::kBallotLanes * kRowBytes<CHANNELS>;

//: A SLOT'S VALUE LINES: its `count` listed tokens' 128-byte lines (`list` their 2-byte places; `from` the window's first line's byte of `values` and
//: `stride` a token's bytes on, 32-bit offsets) copied by 8 lanes a line, 4 lines an instruction, each a row of `rows` in the rows form; uncommitted copies of the warp -- see
//: docs/internals/carry/carry_values.md#copies
__device__ __forceinline__ void copy_lines(ops::SmemAddr rows, ops::SmemAddr list,
                                           const void* values, std::uint32_t from,
                                           std::uint32_t stride, int count) {
  constexpr int kLines = 64, kLanes = ops::kBallotLanes, kAtOnce = kLanes / 8;
  const int lane = static_cast<int>(threadIdx.x) & (kLanes - 1);
  const int piece = lane & 7, which = lane >> 3;
  const std::uint32_t lane_from = from + static_cast<std::uint32_t>(piece * kPieceBytes);
  //: a copy's place in the rows form formed at the copy: held across the trips, the two places cost the supply's ring a register it does not have
#pragma unroll 2
  for (int i = 0; i < kLines / kAtOnce; ++i) {
    const int place = kAtOnce * i + which;
    const bool live = place < count;
    const std::uint32_t token =
        ops::load_shared_u16(list + static_cast<ops::SmemAddr>(2 * place)) & 0x3FFu;
    const ops::SmemAddr to =
        ops::step_row_piece(rows + static_cast<ops::SmemAddr>(place * kRowBytes<64>),
                            static_cast<std::uint32_t>(piece));
    ops::stage_run_lanes<16>(to, ops::gather_ptr(values, lane_from + token * stride), live);
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
