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
//: FIXED by the table's word, no card's fact: a level's copy kind is 0 (a 4-byte copy), `kKindEight` (8 bytes) or its count of 16-byte copies
constexpr std::uint32_t kKindEight = 0x100u;

//: A SIDE'S FEED, what a ring's level table is written from, packed: a level's tile bits, its tiles' grid bits and its box's first digit a byte each,
//: its staged place 16 bits, and the side's tiles -- see docs/internals/carry/carry_supply.md#feed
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

//: A 64-BIT ADDRESS FROM ITS TWO WORDS as the level table holds it
__device__ __forceinline__ const void* address_of(std::uint32_t lo, std::uint32_t hi) {
  return reinterpret_cast<const void*>(static_cast<std::uint64_t>(hi) << 32 | lo);
}

__device__ __forceinline__ void store_address(ops::SmemAddr at, std::uintptr_t p) {
  ops::store_shared_u64(at, static_cast<std::uint32_t>(p), static_cast<std::uint32_t>(p >> 32));
}

//: A RING'S LEVEL TABLE, ITS SIDE'S FACTS, written once, lane `l` level `l`: the scales plane, the rows plane's row stride, the place a level's bytes take
//: in a staged row, its copy's kind and a head's stride of its range words (0 where the level-side has no mask), and what a tile's facts are formed
//: from -- the rows plane, the range words of the CTA's first side head, a range's stride of them, and the level's place in a tile's index and in the
//: box -- see docs/internals/carry/carry_supply.md#table
template <bool kFold>
__device__ __forceinline__ void level_facts(const ce::CarryArgs& a, const Feed& f,
                                            ops::SmemAddr table) {
  const int l = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  if (l < kLevels) {
    const bool in = l < a.levels;
    const int bits = byte_of(f.bits, l), width = in ? a.width_bits[l] : 0;
    const std::int64_t region = a.layout.region[(kFold ? kLevels : 0) + l];
    const bool masked = in && region >= 0;
    const int ranges = (1 << width) >> bits;
    //: a tile's index holds the levels' places along the box, level 0 the most significant
    int shift = 0;
#pragma unroll
    for (int m = 0; m < kLevels; ++m) shift += m > l ? byte_of(f.grid, m) : 0;
    const ops::SmemAddr at = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);
    store_address(at + kScalesAt, reinterpret_cast<std::uintptr_t>(a.scales[kFold ? 1 : 0][l]));
    ops::store_shared_u64(at + kFactsAt, 1u << width,
                          static_cast<std::uint32_t>(in ? stage_of(f, l) : 0));
    ops::store_shared_u64(at + kFactsAt + 8,
                          bits >= 4   ? 1u << (bits - 4)
                          : bits == 3 ? kKindEight
                                      : 0u,
                          masked ? static_cast<std::uint32_t>(4 * ranges * a.layout.words) : 0u);
    store_address(at + kRowsBaseAt, reinterpret_cast<std::uintptr_t>(a.rows[kFold ? 1 : 0][l]));
    store_address(at + kWordsBaseAt,
                  reinterpret_cast<std::uintptr_t>(a.workspace) + (masked ? region : 0)
                      + 4
                            * static_cast<std::uintptr_t>(plan::carry_range_word(
                                a.layout.words, ranges, write_head(a) * group_of<kFold>(a), 0, 0)));
    ops::store_shared_u64(at + kPlaceAt,
                          static_cast<std::uint32_t>(shift | byte_of(f.grid, l) << 8 | bits << 16
                                                     | byte_of(f.first, l) << 24),
                          static_cast<std::uint32_t>(4 * a.layout.words));
  }
}

//: A TILE'S FACTS IN THE LEVEL TABLE, lane `l` level `l`: the tile's first digit on the level, the first byte the copies read in the rows plane (a tile
//: of under 4 digits from the word that holds them) and the tile's range words -- see docs/internals/carry/carry_supply.md#table
__device__ __forceinline__ void level_tile(ops::SmemAddr table, int tile) {
  const int l = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  //: the last tile's copies read the table: every lane's reads before any lane's rewrite
  __syncwarp();
  if (l < kLevels) {
    const ops::SmemAddr at = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);
    const uint2 rows = ops::load_shared_u64(at + kRowsBaseAt);
    const uint4 words = ops::load_shared_u128(at + kWordsBaseAt);
    const std::uint32_t shift = words.z & 0xFFu, grid = (words.z >> 8) & 0xFFu,
                        bits = (words.z >> 16) & 0xFFu;
    const std::uint32_t digit =
        (words.z >> 24)
        + (((static_cast<std::uint32_t>(tile) >> shift) & ((1u << grid) - 1u)) << bits);
    store_address(at, reinterpret_cast<std::uintptr_t>(ops::gather_ptr(
                          address_of(rows.x, rows.y), bits < 2 ? digit & ~3u : digit)));
    store_address(at + kWordsAt, reinterpret_cast<std::uintptr_t>(ops::gather_wide(
                                     address_of(words.x, words.y), digit >> bits, words.w)));
  }
  __syncwarp();
}

//: A LANE'S WORD OF A (tile, window) on the CTA's side head `g`: the AND of the tile's range words on its masked levels from the level table (`at`
//: the lane's word's byte), and the call's tokens alone (`tail`) -- see docs/internals/carry/carry_supply.md#words
template <bool kFold>
__device__ __forceinline__ std::uint32_t tile_word(ops::SmemAddr table, std::uint32_t masks, int g,
                                                   std::uint32_t at, std::uint32_t tail) {
  std::uint32_t live = tail;
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    if (masks & 1u << l) {
      const ops::SmemAddr d = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);
      const uint2 base = ops::load_shared_u64(d + kWordsAt);
      const void* const words =
          kFold ? address_of(base.x, base.y)
                : ops::gather_wide(address_of(base.x, base.y), static_cast<std::uint32_t>(g),
                                   ops::load_shared_u32(d + kFactsAt + 12));
      live &= *static_cast<const std::uint32_t*>(ops::gather_ptr(words, at));
    }
  }
  return live;
}

//: A LEVEL'S COPIES OF A SLOT: a lane a token, its first 32 tokens' and, where `two`, its next 32's (`row` their rows of the plane) -- see
//: docs/internals/carry/carry_supply.md#copies
template <int kBytes, bool kTwo>
__device__ __forceinline__ void level_copies(ops::SmemAddr into, const void* plane,
                                             std::uint32_t stride, const std::uint32_t (&row)[2]) {
  constexpr int kHalf = ops::kBallotLanes * kStagedRow;
  ops::stage_run_lanes<kBytes>(into, ops::gather_wide(plane, row[0], stride), true);
  if constexpr (kTwo) {
    ops::stage_run_lanes<kBytes>(into + kHalf, ops::gather_wide(plane, row[1], stride), true);
  }
}

//: A SLOT'S STAGED ROWS: a level at a time, its copy's kind the warp's -- a lane a token, two a lane (`row` their rows of the plane; the second where
//: `kTwo`, compiled so a slot's copies hold no branch on it), the token's bytes on the tile's digits and its row's scale; uncommitted copies of the
//: warp -- see docs/internals/carry/carry_supply.md#copies
template <bool kTwo>
__device__ __forceinline__ void copy_staged(const ce::CarryArgs& a, ops::SmemAddr table,
                                            ops::SmemAddr staged, const std::uint32_t (&row)[2]) {
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  const ops::SmemAddr to = staged + static_cast<ops::SmemAddr>(lane * kStagedRow);
#pragma unroll 1
  for (int l = 0; l < a.levels; ++l) {
    const ops::SmemAddr d = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);
    const uint4 planes = ops::load_shared_u128(d), fact = ops::load_shared_u128(d + 16);
    const void* const bytes = address_of(planes.x, planes.y);
    const ops::SmemAddr into = to + fact.y;
    if (fact.z == 0) {
      level_copies<4, kTwo>(into, bytes, fact.x, row);
    } else if (fact.z == kKindEight) {
      level_copies<8, kTwo>(into, bytes, fact.x, row);
    } else {
#pragma unroll 1
      for (std::uint32_t c = 0; c < fact.z; ++c) {
        level_copies<16, kTwo>(into + 16 * c, ops::gather_ptr(bytes, 16 * c), fact.x, row);
      }
    }
    level_copies<4, kTwo>(to + static_cast<ops::SmemAddr>(kStagedScalesAt + 4 * l),
                          address_of(planes.z, planes.w), 4, row);
  }
}

//: A SLOT CLOSED: its list padded with place 0 to the next 32, a lane's two tokens' rows, its copies issued, its word stored, every lane's
//: arrival as its copies land and behind its stores
template <bool kFold>
__device__ __forceinline__ void close_slot(const ce::CarryArgs& a, ops::SmemAddr table, int window,
                                           ops::SmemAddr slot, ops::SmemAddr full, int list_at,
                                           int word_at, int count, bool last) {
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  //: the window's first token of the batch, its row
  const std::uint32_t row0 =
      static_cast<std::uint32_t>(blockIdx.z) * static_cast<std::uint32_t>(a.tokens)
      + static_cast<std::uint32_t>(window) * kWindowTokens;
  const ops::SmemAddr list = slot + static_cast<ops::SmemAddr>(list_at);
  ops::store_shared_u16_if(list + static_cast<ops::SmemAddr>(2 * (count + lane)), 0u,
                           count + lane < ((count + ops::kBallotLanes - 1) & -ops::kBallotLanes));
  __syncwarp();
  if (count > 0) {
    const bool two = count > ops::kBallotLanes;
    const auto heads = static_cast<std::uint32_t>(heads_of<kFold>(a));
    //: a token's row of the side's planes; on the fold side its value line's too
    std::uint32_t row[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const std::uint32_t place = ops::load_shared_u16(
          list + static_cast<ops::SmemAddr>(2 * (h * ops::kBallotLanes + lane)));
      row[h] = kFold ? (row0 + place) * heads + blockIdx.y
                     : (row0 + (place & (kWindowTokens - 1))) * heads
                           + blockIdx.y * static_cast<std::uint32_t>(group_of<kFold>(a))
                           + (place >> kPlaceHeadShift);
    }
    const ops::SmemAddr staged = slot + static_cast<ops::SmemAddr>(kFold ? kFoldStagedAt : 0);
    if (two) {
      if constexpr (kFold) copy_lines<true>(slot, row, a.values);
      copy_staged<true>(a, table, staged, row);
    } else {
      if constexpr (kFold) copy_lines<false>(slot, row, a.values);
      copy_staged<false>(a, table, staged, row);
    }
  }
  ops::store_shared_u32_if(slot + static_cast<ops::SmemAddr>(word_at), slot_word(count, last),
                           lane == 0);
  ops::mbar_arrive_landed(full);
  ops::mbar_arrive(full);
}

//: A SUPPLY WARP'S RING: its consumer's tiles a window, a slot at a time once its consumers released it; a (tile, window)'s list is each read head's
//: live tokens in turn, 64 a slot -- see docs/internals/carry/carry_supply.md#ring
template <bool kFold>
__device__ __forceinline__ void supply_ring(const ce::CarryArgs& a, int tiles, int consumer,
                                            int first_tile, int tile_step, bool shared,
                                            ops::SmemAddr ring, ops::SmemAddr table,
                                            ops::SmemAddr bars) {
  constexpr int slot_bytes = kFold ? kFoldSlot : kReadSlot;
  constexpr int word_at = kFold ? kFoldWordAt : kReadWordAt;
  constexpr int list_at = kFold ? kFoldListAt : kReadPlacesAt;
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  //: the side's masked levels, a bit each
  std::uint32_t masks = 0;
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    masks |= l < a.levels && a.layout.region[(kFold ? kLevels : 0) + l] >= 0 ? 1u << l : 0u;
  }
  int fill = 0;
#pragma unroll 1
  for (int w = 0; w < a.windows; ++w) {
    //: a lane's word of the window: its byte in a range's words, and the call's tokens of it
    const int word = w * ops::kBallotLanes + lane;
    const auto at = static_cast<std::uint32_t>(4 * word);
    const std::int64_t left = a.tokens - static_cast<std::int64_t>(word) * kWordTokens;
    const std::uint32_t tail = left >= kWordTokens ? ~0u : left > 0 ? (1u << left) - 1u : 0u;
#pragma unroll 1
    for (int tile = first_tile; tile < tiles; tile += tile_step) {
      level_tile(table, tile);
      int g = 0, filled = 0, done = 0;
      Listing k = listing_of<ops::kBallotLanes>(tile_word<kFold>(table, masks, 0, at, tail));
      std::uint32_t rest = k.word;
      int rank = k.before;
      ops::mbar_wait(empty_of(bars, consumer, slot_of(fill)), parity_of(fill) ^ 1u);
      ops::mbar_wait(empty_of(bars, shared ? 1 : consumer, slot_of(fill)), parity_of(fill) ^ 1u);
      //: a trip lays what fits of the head's tokens; a full slot or the last head's end closes it, and a head's end lists the next head
#pragma unroll 1
      while (true) {
        const ops::SmemAddr slot = ring + static_cast<ops::SmemAddr>(slot_of(fill) * slot_bytes);
        const int take = min(kSlotTokens - filled, k.total - done);
        lay(rest, rank, done, done + take, filled, static_cast<std::uint32_t>(g) << kPlaceHeadShift,
            slot + static_cast<ops::SmemAddr>(list_at));
        done += take;
        filled += take;
        const bool head_end = done == k.total, last = head_end && g + 1 == group_of<kFold>(a);
        if (filled == kSlotTokens || last) {
          close_slot<kFold>(a, table, w, slot, full_of(bars, consumer, slot_of(fill)), list_at,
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
          k = listing_of<ops::kBallotLanes>(tile_word<kFold>(table, masks, g, at, tail));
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
    const ops::SmemAddr table =
        base + static_cast<ops::SmemAddr>(kTablesAt + warp * kLevels * kLevelCopyBytes);
    level_facts<true>(a, feed_of(p, p.fold), table);
    supply_ring<true>(a, p.fold.tiles, warp, share.first_tile, share.tile_step, share.shared,
                      base + static_cast<ops::SmemAddr>(kFoldRingsAt + warp * kSlots * kFoldSlot),
                      table, bars);
  } else if (warp == kReadRole) {
    const ops::SmemAddr table =
        base + static_cast<ops::SmemAddr>(kTablesAt + kReadRole * kLevels * kLevelCopyBytes);
    level_facts<false>(a, feed_of(p, p.read), table);
    supply_ring<false>(a, p.read.tiles, kReadRole, 0, 1, false, base + kReadRingAt, table, bars);
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
