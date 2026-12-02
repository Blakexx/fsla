// THE CARRY'S VALUE LINES, their copies into a slot -- docs/specs/kernels/carry-supply.md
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

namespace ops = ::fsla::ops;

//: FIXED by the step's operand: a row's piece is 16 bytes, 8 channels
constexpr int kPieceChannels = 8;
constexpr int kPieceBytes = 2 * kPieceChannels;

//: A SLOT'S VALUE LINES: its listed tokens' lines of the slice (`lines` a lane's two tokens' rows, `row_bytes` apart from `values`), a group of a
//: line's pieces' lanes a line, instruction `m` of a half its places `P g + m`; a piece past the slice's `live` channels is never copied (the slot's
//: zeros from the CTA's start). Uncommitted copies of the warp -- see docs/specs/kernels/carry-supply.md
template <int CHANNELS, bool kTwo>
__device__ __forceinline__ void copy_lines(ops::SmemAddr rows, const std::uint32_t (&lines)[2],
                                           const void* values, std::uint32_t row_bytes, int live,
                                           int lane) {
  using R = ops::RowsForm<CHANNELS>;
  constexpr int kLanes = ops::kBallotLanes, kGroupLanes = static_cast<int>(R::kPieces),
                kHalves = kTwo ? 2 : 1;
  constexpr int kRowBytes = static_cast<int>(R::kRowBytes), kHalf = kLanes * kRowBytes;
  const int piece = lane & (kGroupLanes - 1), group = lane / kGroupLanes;
  const bool copied = piece * kPieceChannels < live;
  const void* const from = ops::gather_ptr(values, static_cast<std::uint32_t>(piece * kPieceBytes));
  const ops::SmemAddr at = ops::step_row_piece<CHANNELS>(
      rows + static_cast<ops::SmemAddr>(group * kGroupLanes * kRowBytes),
      static_cast<std::uint32_t>(piece));
  //: a window's value lines are a read-once stream: evict first (docs/specs/kernels/carry.md#platform-features)
  const std::uint64_t stream = ops::l2_evict_first();
#pragma unroll
  for (int h = 0; h < kHalves; ++h) {
#pragma unroll
    for (int m = 0; m < kGroupLanes; ++m) {
      const ops::SmemAddr to = ops::step_group_piece<CHANNELS>(at, static_cast<std::uint32_t>(m))
                               + static_cast<ops::SmemAddr>(h * kHalf);
      const auto line = static_cast<std::uint32_t>(
          __shfl_sync(0xFFFFFFFFu, static_cast<int>(lines[h]), m, kGroupLanes));
      ops::stage_run_lanes<16>(to, ops::gather_wide(from, line, row_bytes), copied, stream);
    }
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
