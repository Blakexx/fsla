// THE CARRY'S LISTING, its device code -- docs/internals/carry/carry_list.md
#pragma once

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"

namespace fsla {
namespace carry {
namespace detail {

namespace ops = ::denseref::ops;

//: A (TILE, WINDOW) AS A WARP HOLDS IT, a lane a token word -- see docs/internals/carry/carry_list.md#listing
struct Listing {
  std::uint32_t word;
  int before;
  int through;
  int total;
};

//: THE LISTING OF A WINDOW from a lane's word of it (the tile's range words ANDed) -- see docs/internals/carry/carry_list.md#listing
template <int WORDS>
__device__ __forceinline__ Listing listing_of(std::uint32_t word) {
  static_assert(WORDS == ops::kBallotLanes, "a window's mask words are a warp's lanes");
  const int live = __popc(word);
  const int through = ops::lane_prefix_incl<WORDS>(live);
  return {word, through - live, through, ops::lane_broadcast(through, WORDS - 1)};
}

//: FIXED by the mask: a word is 32 tokens
constexpr int kWordTokens = 32;

//: THE LISTING'S TOKENS OF RANK `from` TO `to` LAID at places `place + rank - from` of `list` (2 bytes a token: its token of the window and `high`),
//: lane by lane in rank order: `rest` a lane's word left to lay and `rank` the rank of its next token, both carried from the span before; a trip a
//: token of the lane with the most in the span -- see docs/internals/carry/carry_list.md#lay
__device__ __forceinline__ void lay(std::uint32_t& rest, int& rank, int from, int to, int place,
                                    std::uint32_t high, ops::SmemAddr list) {
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  const int mine = max(0, min(__popc(rest), to - rank));
  const int trips = __reduce_max_sync(0xFFFFFFFFu, mine);
#pragma unroll 1
  for (int trip = 0; trip < trips; ++trip) {
    const bool on = trip < mine;
    const auto token =
        static_cast<std::uint32_t>(kWordTokens * lane + __ffs(static_cast<int>(rest)) - 1);
    ops::store_shared_u16_if(list + static_cast<ops::SmemAddr>(2 * (place + rank - from)),
                             token | high, on);
    rank += on ? 1 : 0;
    rest &= on ? rest - 1u : ~0u;
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
