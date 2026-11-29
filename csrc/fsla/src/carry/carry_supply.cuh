// THE CARRY'S SUPPLY, its device code -- docs/internals/carry/carry_supply.md
// The light supply (docs/architecture/hopper-carry.md#supply): a warp a ring, each (tile, window)'s live tokens from the planning launch's range words,
// compacted 64 a slot, and every copy a slot's consumer reads -- the value lines, the routing bytes on the tile's digits and the rows' scales.
#pragma once

#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_list.cuh"
#include "carry/carry_values.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "plan/carry_plan.h"

namespace fsla {
namespace carry {
namespace detail {

//: FIXED by the mask: a window's words are a warp's lanes
constexpr int kWindowTokens = kWordTokens * ops::kBallotLanes;
//: FIXED by a read slot's places: a reader is its token in the window (10 bits) and its read head of the write head's (3 bits)
constexpr int kPlaceHeadShift = 10;

//: A SIDE'S FEED, what a supply warp holds for its ring, packed: a level's tile bits, its tiles' grid bits and its box's first digit a byte each, its
//: staged place 16 bits, and the side's tiles -- see docs/internals/carry/carry_supply.md#feed
struct Feed {
  std::uint32_t bits, grid, stage0, stage1, first;
  int tiles;
};

//: THE SIDE'S HEADS, read where used: its heads a batch, the read heads a write head (1 for the fold), the CTA's write batch-head and its first side head
//: of the batch
template <bool kFold>
__device__ __forceinline__ int heads_of(const ce::CarryArgs& a) {
  return kFold ? a.write_heads : a.read_heads;
}

template <bool kFold>
__device__ __forceinline__ int group_of(const ce::CarryArgs& a) {
  return kFold ? 1 : a.group;
}

__device__ __forceinline__ int write_head(const ce::CarryArgs& a) {
  return static_cast<int>(blockIdx.z) * a.write_heads + static_cast<int>(blockIdx.y);
}

__device__ __forceinline__ int byte_of(std::uint32_t packed, int l) {
  return static_cast<int>((packed >> (8 * l)) & 0xFFu);
}

__device__ __forceinline__ Feed feed_of(const Place& p, const Tiling& t) {
  Feed f{};
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    f.bits |= static_cast<std::uint32_t>(t.bits[l]) << (8 * l);
    f.grid |= static_cast<std::uint32_t>(t.grid[l]) << (8 * l);
    f.first |= static_cast<std::uint32_t>(p.first[l]) << (8 * l);
  }
  f.stage0 = static_cast<std::uint32_t>(t.stage[0]) | static_cast<std::uint32_t>(t.stage[1]) << 16;
  f.stage1 = static_cast<std::uint32_t>(t.stage[2]) | static_cast<std::uint32_t>(t.stage[3]) << 16;
  f.tiles = t.tiles;
  return f;
}

__device__ __forceinline__ int stage_of(const Feed& f, int l) {
  const std::uint32_t pair = l < 2 ? f.stage0 : f.stage1;
  return static_cast<int>((pair >> (16 * (l & 1))) & 0xFFFFu);
}

//: A TILE'S FIRST DIGIT A LEVEL, packed a byte each, from the tile's index (level 0 the most significant)
__device__ __forceinline__ std::uint32_t tile_first(const Feed& f, int tile) {
  std::uint32_t first = 0;
#pragma unroll
  for (int l = kLevels - 1; l >= 0; --l) {
    const int grid = byte_of(f.grid, l);
    const int along = tile & ((1 << grid) - 1);
    tile >>= grid;
    first |= static_cast<std::uint32_t>(byte_of(f.first, l) + (along << byte_of(f.bits, l)))
             << (8 * l);
  }
  return first;
}

//: A LANE'S WORD OF A (tile, window) on one side head: the AND of its masked levels' range words, and the call's tokens alone -- see
//: docs/internals/carry/carry_supply.md#words
template <bool kFold>
__device__ __forceinline__ std::uint32_t tile_word(const ce::CarryArgs& a, const Feed& f,
                                                   std::uint32_t first, int side_head, int window) {
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  const std::int64_t word = static_cast<std::int64_t>(window) * ops::kBallotLanes + lane;
  std::uint32_t live = ~0u;
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    //: the call's facts of the level read where used (an opaque index), never held across the loops
    const int at = ops::opaque(l);
    const std::int64_t region = a.layout.region[(kFold ? kLevels : 0) + at];
    const bool masked = l < a.levels && region >= 0;
    const int bits = byte_of(f.bits, l);
    const int ranges = (1 << a.width_bits[at]) >> bits;
    const std::int64_t place =
        plan::carry_range_word(a.layout.words, ranges, side_head, byte_of(first, l) >> bits, word);
    const auto* const from =
        reinterpret_cast<const std::uint32_t*>(a.workspace + (masked ? region : 0)) + place;
    live &= ops::load_global_u32_if(from, masked, ~0u);
  }
  const std::int64_t left = a.tokens - word * kWordTokens;
  const std::uint32_t tail = left >= kWordTokens ? ~0u : left > 0 ? (1u << left) - 1u : 0u;
  return live & tail;
}

//: A TILE'S LEVEL TABLE written, lane `l` level `l`: the level's rows and scales of the side, the width's shift and the tile's size, the first byte the
//: copies read (a tile of under 4 digits from the word that holds them) and the place its bytes take in a staged row -- see
//: docs/internals/carry/carry_supply.md#copies
template <bool kFold>
__device__ __forceinline__ void level_table(const ce::CarryArgs& a, const Feed& f,
                                            std::uint32_t first, ops::SmemAddr table) {
  const int l = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  //: the last tile's copies read the table: every lane's reads before any lane's rewrite
  __syncwarp();
  if (l < a.levels) {
    const int bits = byte_of(f.bits, l), digit = byte_of(first, l);
    const ops::SmemAddr at = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);
    const auto rows = reinterpret_cast<std::uintptr_t>(a.rows[kFold ? 1 : 0][l]);
    const auto scales = reinterpret_cast<std::uintptr_t>(a.scales[kFold ? 1 : 0][l]);
    ops::store_shared_u64(at, static_cast<std::uint32_t>(rows),
                          static_cast<std::uint32_t>(rows >> 32));
    ops::store_shared_u64(at + 8, static_cast<std::uint32_t>(scales),
                          static_cast<std::uint32_t>(scales >> 32));
    ops::store_shared_u32(at + 16, static_cast<std::uint32_t>(a.width_bits[l] | bits << 8));
    ops::store_shared_u32(at + 20, static_cast<std::uint32_t>(bits < 2 ? digit & ~3 : digit));
    ops::store_shared_u32(at + 24, static_cast<std::uint32_t>(stage_of(f, l)));
  }
  __syncwarp();
}

//: A SLOT'S STAGED ROWS: a lane a token, two a lane, a level at a time from the tile's level table -- the token's bytes on the tile's digits and its
//: row's scale; uncommitted copies of the warp -- see docs/internals/carry/carry_supply.md#copies
template <bool kFold>
__device__ __forceinline__ void copy_staged(const ce::CarryArgs& a, std::uint32_t row0,
                                            ops::SmemAddr table, ops::SmemAddr list,
                                            ops::SmemAddr staged, int count) {
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
#pragma unroll 1
  for (int half = 0; half < kSlotTokens / ops::kBallotLanes; ++half) {
    const int at = half * ops::kBallotLanes + lane;
    const bool live = at < count;
    const std::uint32_t place = ops::load_shared_u16(list + static_cast<ops::SmemAddr>(2 * at));
    const std::uint32_t row =
        (row0 + (place & (kWindowTokens - 1))) * static_cast<std::uint32_t>(heads_of<kFold>(a))
        + blockIdx.y * static_cast<std::uint32_t>(group_of<kFold>(a)) + (place >> kPlaceHeadShift);
    const ops::SmemAddr to = staged + static_cast<ops::SmemAddr>(at * kStagedRow);
#pragma unroll 1
    for (int l = 0; l < a.levels; ++l) {
      const ops::SmemAddr d = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);
      const uint2 rows = ops::load_shared_u64(d), scales = ops::load_shared_u64(d + 8);
      const uint4 fact = ops::load_shared_u128(d + 16);
      const int bits = static_cast<int>(fact.x >> 8);
      const auto* const bytes = static_cast<const std::uint8_t*>(ops::gather_ptr(
          reinterpret_cast<const void*>((static_cast<std::uint64_t>(rows.y) << 32) | rows.x),
          (row << (fact.x & 0xFFu)) + fact.y));
      const ops::SmemAddr into = to + static_cast<ops::SmemAddr>(fact.z);
      ops::stage_run_lanes<4>(into, bytes, live && bits < 3);
      ops::stage_run_lanes<8>(into, bytes, live && bits == 3);
#pragma unroll 1
      for (int c = 0; c < (bits >= 4 ? 1 << (bits - 4) : 0); ++c) {
        ops::stage_run_lanes<16>(into + static_cast<ops::SmemAddr>(16 * c), bytes + 16 * c, live);
      }
      ops::stage_run_lanes<4>(
          to + static_cast<ops::SmemAddr>(kStagedScalesAt + 4 * l),
          ops::gather_ptr(reinterpret_cast<const void*>((static_cast<std::uint64_t>(scales.y) << 32)
                                                        | scales.x),
                          4 * row),
          live);
    }
  }
}

//: A SLOT CLOSED: its copies issued, its word stored, every lane's arrival as its copies land and behind its stores
template <bool kFold>
__device__ __forceinline__ void close_slot(const ce::CarryArgs& a, ops::SmemAddr table, int window,
                                           ops::SmemAddr slot, ops::SmemAddr full, int list_at,
                                           int word_at, int count, bool last) {
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  //: the window's first token of the batch, its row and its value line
  const std::uint32_t row0 =
      static_cast<std::uint32_t>(blockIdx.z) * static_cast<std::uint32_t>(a.tokens)
      + static_cast<std::uint32_t>(window) * kWindowTokens;
  __syncwarp();
  const ops::SmemAddr list = slot + static_cast<ops::SmemAddr>(list_at);
  if constexpr (kFold) {
    const auto heads = static_cast<std::uint32_t>(a.write_heads);
    copy_lines(slot, list, a.values, (row0 * heads + blockIdx.y) * kLineBytes, heads * kLineBytes,
               count);
  }
  copy_staged<kFold>(a, row0, table, list,
                     slot + static_cast<ops::SmemAddr>(kFold ? kFoldStagedAt : 0), count);
  ops::store_shared_u32_if(slot + static_cast<ops::SmemAddr>(word_at), slot_word(count, last),
                           lane == 0);
  ops::mbar_arrive_landed(full);
  ops::mbar_arrive(full);
}

//: A SUPPLY WARP'S RING: its consumer's tiles a window, a slot at a time once its consumers released it; a (tile, window)'s list is each read head's
//: live tokens in turn, 64 a slot -- see docs/internals/carry/carry_supply.md#ring
template <bool kFold>
__device__ __forceinline__ void supply_ring(const ce::CarryArgs& a, const Feed& f, int consumer,
                                            int first_tile, int tile_step, bool shared,
                                            ops::SmemAddr ring, ops::SmemAddr table,
                                            ops::SmemAddr bars) {
  constexpr int slot_bytes = kFold ? kFoldSlot : kReadSlot;
  constexpr int word_at = kFold ? kFoldWordAt : kReadWordAt;
  constexpr int list_at = kFold ? kFoldListAt : kReadPlacesAt;
  int fill = 0;
#pragma unroll 1
  for (int w = 0; w < a.windows; ++w) {
#pragma unroll 1
    for (int tile = first_tile; tile < f.tiles; tile += tile_step) {
      const std::uint32_t first = tile_first(f, tile);
      level_table<kFold>(a, f, first, table);
      int g = 0, filled = 0, done = 0;
      Listing k = listing_of<ops::kBallotLanes>(
          tile_word<kFold>(a, f, first, write_head(a) * group_of<kFold>(a), w));
      std::uint32_t rest = k.word;
      int rank = k.before;
      ops::mbar_wait(empty_of(bars, consumer, slot_of(fill)), parity_of(fill) ^ 1u);
      ops::mbar_wait(empty_of(bars, shared ? 1 : consumer, slot_of(fill)), parity_of(fill) ^ 1u);
      //: a trip lays what fits of the head's tokens; a full slot or the last head's end closes it, and a head's end lists the next head
#pragma unroll 1
      while (true) {
        const ops::SmemAddr at = ring + static_cast<ops::SmemAddr>(slot_of(fill) * slot_bytes);
        const int take = min(kSlotTokens - filled, k.total - done);
        lay(rest, rank, done, done + take, filled, static_cast<std::uint32_t>(g) << kPlaceHeadShift,
            at + static_cast<ops::SmemAddr>(list_at));
        done += take;
        filled += take;
        const bool head_end = done == k.total, last = head_end && g + 1 == group_of<kFold>(a);
        if (filled == kSlotTokens || last) {
          close_slot<kFold>(a, table, w, at, full_of(bars, consumer, slot_of(fill)), list_at,
                            word_at, filled, last);
          ++fill;
          if (last) break;
          filled = 0;
          ops::mbar_wait(empty_of(bars, consumer, slot_of(fill)), parity_of(fill) ^ 1u);
          ops::mbar_wait(empty_of(bars, shared ? 1 : consumer, slot_of(fill)),
                         parity_of(fill) ^ 1u);
        }
        if (head_end) {
          ++g;
          k = listing_of<ops::kBallotLanes>(
              tile_word<kFold>(a, f, first, write_head(a) * group_of<kFold>(a) + g, w));
          rest = k.word;
          rank = k.before;
          done = 0;
        }
      }
    }
  }
}

//: THE SUPPLY'S FOUR WARPS: warp 0 fold ring 0 (both folds' where they share the tiles), warp 1 fold ring 1, warp 2 the readout's ring; warp 3 holds
//: no ring -- see docs/internals/carry/carry_supply.md#warps
__device__ __forceinline__ void supply_role(const ce::CarryArgs& a, const Place& p,
                                            ops::SmemAddr base, ops::SmemAddr bars) {
  const int warp = (static_cast<int>(threadIdx.x) - kSupplyRole * kGroup) / ops::kBallotLanes;
  if (warp < kFolds) {
    const FoldShare share = fold_share(p.fold, warp);
    if (share.ring != warp) return;
    const Feed f = feed_of(p, p.fold);
    supply_ring<true>(
        a, f, warp, share.first_tile, share.tile_step, share.shared,
        base + static_cast<ops::SmemAddr>(kFoldRingsAt + warp * kSlots * kFoldSlot),
        base + static_cast<ops::SmemAddr>(kTablesAt + warp * kLevels * kLevelCopyBytes), bars);
  } else if (warp == kReadRole) {
    const Feed f = feed_of(p, p.read);
    supply_ring<false>(
        a, f, kReadRole, 0, 1, false, base + kReadRingAt,
        base + static_cast<ops::SmemAddr>(kTablesAt + kReadRole * kLevels * kLevelCopyBytes), bars);
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
