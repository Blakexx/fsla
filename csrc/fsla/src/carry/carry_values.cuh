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

//: A SLOT'S VALUE LINES: its listed tokens' 128-byte lines (`lines` a lane's two tokens' lines of `values`, the list's at the lane and 32 on, a pad past
//: the count a real line; the second where `kTwo`, the count past 32) copied by 8 lanes a line, 4 lines an instruction, each a row of `rows` in the rows form:
//: instruction `m` of a half copies its places `8 g + m` (`g` an 8-lane group), each line its own group's lane's by a shuffle within the group, so a
//: copy's row turns its piece by `m` alone; uncommitted copies of the warp -- see docs/internals/carry/carry_values.md#copies
template <bool kTwo>
__device__ __forceinline__ void copy_lines(ops::SmemAddr rows, const std::uint32_t (&lines)[2],
                                           const void* values) {
  constexpr int kLanes = ops::kBallotLanes, kGroupLanes = 8, kHalves = kTwo ? 2 : 1;
  constexpr int kRowBytes64 = kRowBytes<64>, kHalf = kLanes * kRowBytes64;
  const int lane = static_cast<int>(threadIdx.x) & (kLanes - 1);
  const int piece = lane & (kGroupLanes - 1), group = lane / kGroupLanes;
  const void* const from = ops::gather_ptr(values, static_cast<std::uint32_t>(piece * kPieceBytes));
  //: the group's first row and the lane's piece in it: a row's swizzle is its place's low 3 bits, `m`
  const ops::SmemAddr at =
      ops::step_row_piece(rows + static_cast<ops::SmemAddr>(group * kGroupLanes * kRowBytes64),
                          static_cast<std::uint32_t>(piece));
#pragma unroll
  for (int h = 0; h < kHalves; ++h) {
#pragma unroll
    for (int m = 0; m < kGroupLanes; ++m) {
      const ops::SmemAddr to = ops::step_group_piece(at, static_cast<std::uint32_t>(m))
                               + static_cast<ops::SmemAddr>(h * kHalf);
      const auto line = static_cast<std::uint32_t>(
          __shfl_sync(0xFFFFFFFFu, static_cast<int>(lines[h]), m, kGroupLanes));
      ops::stage_run_lanes<16>(to, ops::gather_wide(from, line, kRowBytes64), true);
    }
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
