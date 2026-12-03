// THE CARRY'S SUPPLY, its device code -- docs/specs/kernels/carry-supply.md
// The light supply (docs/specs/kernels/carry-supply.md): a warp a ring, each (tile, window)'s live tokens from the planning launch's range words,
// compacted 64 a slot, and every copy a slot's consumer reads -- the value lines, the routing bytes on the tile's digits and the rows' scales.
#pragma once

#include <cstddef>
#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_list.cuh"
#include "carry/carry_stamps.cuh"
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

//: FIXED by the table's word, no card's fact: a level's copy kind is 0 (a 4-byte copy), `kKindEight` (8 bytes) or its count of 16-byte copies
constexpr std::uint32_t kKindEight = 0x100u;
//: FIXED by the words' bytes, no card's fact: a word's byte no window has, the prefetch's none
constexpr std::uint32_t kNoWords = ~0u;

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

__device__ __forceinline__ int write_head(const ce::CarryArgs& a, const ce::Who& who) {
  return who.batch * a.write_heads + who.head;
}

//: LEVEL `l`'S ENTRY of a fact a level, `l` a lane's: a select a level, so no fact is indexed at run time (local memory) -- see
//: docs/specs/kernels/carry-supply.md
__device__ __forceinline__ int level_pick(const int (&v)[kLevels], int l) {
  int out = 0;
#pragma unroll
  for (int m = 0; m < kLevels; ++m) out = m == l ? v[m] : out;
  return out;
}

//: A 64-BIT ADDRESS FROM ITS TWO WORDS as the level table holds it
__device__ __forceinline__ const void* address_of(std::uint32_t lo, std::uint32_t hi) {
  return reinterpret_cast<const void*>(static_cast<std::uint64_t>(hi) << 32 | lo);
}

//: THE ROWS' TILE-MAJOR FORM (docs/specs/interface/bundle.md, the bundle): a level-side's rows u8 `[B, H, ceil(T / 64), ceil(width / 16), 64, 16]`, a token's 16 digits
//: of a block one 16-byte line of its 64-token tile, a tile's blocks 1 KB apart. A token's TILE PLACE `q` is `(b H + h) ceil(T / 64) 64 + t`; its
//: line of block 0 is the `q + (q >> 6) skip`-th 16-byte line of the plane, `skip` 64 (`ceil(width / 16) - 1`) a level -- see
//: docs/specs/kernels/carry-supply.md
constexpr int kTileTokens = 64, kBlockDigits = 16, kBlockBytes = kTileTokens * kBlockDigits;

__device__ __forceinline__ int tile_skip(int width_bits) {
  return kTileTokens * ((width_bits > 4 ? 1 << (width_bits - 4) : 1) - 1);
}

//: a digit's byte from its token's line of block 0: its block's 1 KB, its place in the line
__device__ __forceinline__ std::uint32_t digit_byte(std::uint32_t digit) {
  return (digit / kBlockDigits) * kBlockBytes + digit % kBlockDigits;
}

__device__ __forceinline__ void store_address(ops::SmemAddr at, std::uintptr_t p) {
  ops::store_shared_u64(at, static_cast<std::uint32_t>(p), static_cast<std::uint32_t>(p >> 32));
}

//: A RING'S LEVEL TABLE, ITS SIDE'S FACTS, written once, lane `l` level `l`: the scales plane, the rows plane's tile skip, the place a level's bytes take
//: in a staged row, its copy's kind, what a tile's facts are formed from (the rows plane, the range words of the CTA's first side head, a range's
//: stride of them, the level's place in a tile's index and in the box) and a masked level's entry in the words table, where its head's stride of the
//: range words and its place in a half are written -- see docs/specs/kernels/carry-supply.md
template <bool kFold>
__device__ __forceinline__ void level_facts(const ce::CarryArgs& a, const ce::Who& who,
                                            const Place& p, const Tiling& t, ops::SmemAddr table,
                                            ops::SmemAddr words_table) {
  const int l = who.thread & (ops::kBallotLanes - 1);
  //: the side's masked levels, a bit each, every lane's: a masked level's entry in the words table is its rank among them
  std::uint32_t masked_levels = 0;
#pragma unroll
  for (int m = 0; m < kLevels; ++m) {
    masked_levels |= m < a.levels && a.layout.region[(kFold ? kLevels : 0) + m] >= 0 ? 1u << m : 0u;
  }
  ops::store_shared_u32_if(words_table + kLevels * kWordEntry, __popc(masked_levels), l == 0);

  if (l < kLevels) {
    const bool in = l < a.levels;
    const int bits = level_pick(t.bits, l), grid = level_pick(t.grid, l),
              width = in ? a.width_bits[l] : 0;
    const std::int64_t region = a.layout.region[(kFold ? kLevels : 0) + l];
    const bool masked = in && region >= 0;
    const int ranges = (1 << width) >> bits;
    //: a tile's index holds the levels' places along the box, level 0 the most significant
    int shift = 0;
#pragma unroll
    for (int m = 0; m < kLevels; ++m) shift += m > l ? t.grid[m] : 0;
    const ops::SmemAddr at = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);

    if constexpr (kFold)
      store_address(at + kScalesField, reinterpret_cast<std::uintptr_t>(a.scales[l]));
    ops::store_shared_u64(at + kFactsField, static_cast<std::uint32_t>(tile_skip(width)),
                          static_cast<std::uint32_t>(in ? level_pick(t.stage, l) : 0));
    ops::store_shared_u32(at + kKindField, bits >= 4   ? 1u << (bits - 4)
                                           : bits == 3 ? kKindEight
                                                       : 0u);
    store_address(at + kRowsBaseField, reinterpret_cast<std::uintptr_t>(a.rows[kFold ? 1 : 0][l]));
    //: the CTA's first side head's range words (`plan::carry_range_word`'s place of its first range): its ranges' index by a range's bytes, one
    //: widening multiply-add
    store_address(at + kWordsBaseField,
                  reinterpret_cast<std::uintptr_t>(ops::gather_wide(
                      a.workspace + (masked ? region : 0),
                      static_cast<std::uint32_t>(write_head(a, who) * group_of<kFold>(a) * ranges),
                      static_cast<std::uint32_t>(4 * a.layout.words))));
    ops::store_shared_u64(
        at + kPlaceField,
        static_cast<std::uint32_t>(shift | grid << 8 | bits << 16 | level_pick(p.first, l) << 24),
        static_cast<std::uint32_t>(4 * a.layout.words));
    const auto entry =
        static_cast<std::uint32_t>(kWordEntry * __popc(masked_levels & ((1u << l) - 1u)));
    ops::store_shared_u32(at + kRankField, masked ? entry : kNoWords);
    ops::store_shared_u64_if(words_table + entry + 16,
                             static_cast<std::uint32_t>(4 * ranges * a.layout.words),
                             static_cast<std::uint32_t>(4 * l * ops::kBallotLanes), masked);
  }
}

//: A TILE'S FACTS IN THE LEVEL TABLE, lane `l` level `l`: the tile's first byte the copies read in the rows plane (a tile of under 4 digits from the
//: word that holds them), its range words, and the next tile's range words, which the ring's prefetch reads -- see
//: docs/specs/kernels/carry-supply.md
__device__ __forceinline__ void level_tile(ops::SmemAddr table, ops::SmemAddr words_table, int tile,
                                           int next, int l) {
  //: the last tile's copies read the table: every lane's reads before any lane's rewrite
  __syncwarp();
  if (l < kLevels) {
    const ops::SmemAddr at = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);
    const uint2 rows = ops::load_shared_u64(at + kRowsBaseField);
    const uint4 words = ops::load_shared_u128(at + kWordsBaseField);
    const std::uint32_t shift = words.z & 0xFFu, grid = (words.z >> 8) & 0xFFu,
                        bits = (words.z >> 16) & 0xFFu, along = (1u << grid) - 1u;
    const std::uint32_t digit =
        (words.z >> 24) + (((static_cast<std::uint32_t>(tile) >> shift) & along) << bits);
    const std::uint32_t then =
        (words.z >> 24) + (((static_cast<std::uint32_t>(next) >> shift) & along) << bits);
    const void* const base = address_of(words.x, words.y);
    store_address(at + kTileField,
                  reinterpret_cast<std::uintptr_t>(ops::gather_ptr(
                      address_of(rows.x, rows.y), digit_byte(bits < 2 ? digit & ~3u : digit))));
    //: a masked level's this tile's and next tile's range words, at its entry of the words table
    const std::uint32_t entry = ops::load_shared_u32(at + kRankField);
    const auto now =
        reinterpret_cast<std::uintptr_t>(ops::gather_wide(base, digit >> bits, words.w));
    const auto later =
        reinterpret_cast<std::uintptr_t>(ops::gather_wide(base, then >> bits, words.w));
    ops::store_shared_u64_if(words_table + entry, static_cast<std::uint32_t>(now),
                             static_cast<std::uint32_t>(now >> 32), entry != kNoWords);
    ops::store_shared_u64_if(words_table + entry + 8, static_cast<std::uint32_t>(later),
                             static_cast<std::uint32_t>(later >> 32), entry != kNoWords);
  }
  __syncwarp();
}

//: A (TILE, HEAD)'S RANGE WORDS ISSUED a head ahead of their listing, a lane's word a masked level copied into its warp's word buffer `into` (a
//: head's half of two), committed as a group: side head `g` of the tile whose range words the words table's entries hold at `which` (0 this
//: tile's, 8 the next's), `at` the lane's word's byte; none where it is `kNoWords` (past the last window) -- see
//: docs/specs/kernels/carry-supply.md
template <bool kFold>
__device__ __forceinline__ void issue_words(ops::SmemAddr words_table, int which, int g,
                                            std::uint32_t at, ops::SmemAddr into, int lane) {
  const int masked = static_cast<int>(ops::load_shared_u32(words_table + kLevels * kWordEntry));
#pragma unroll 1
  for (int i = 0; i < masked; ++i) {
    const ops::SmemAddr e = words_table + static_cast<ops::SmemAddr>(i * kWordEntry);
    const uint2 base = ops::load_shared_u64(e + static_cast<ops::SmemAddr>(which));
    const uint2 place = ops::load_shared_u64(e + 16);
    const void* const words = kFold ? address_of(base.x, base.y)
                                    : ops::gather_wide(address_of(base.x, base.y),
                                                       static_cast<std::uint32_t>(g), place.x);
    ops::stage_run_lanes<4>(into + place.y + static_cast<ops::SmemAddr>(4 * lane),
                            ops::gather_ptr(words, at), at != kNoWords);
  }
  ops::stage_commit();
}

//: THE CALL'S TOKENS OF A LANE'S WORD at byte `at` of a range's words: every bit, the call's last word's first, or none
__device__ __forceinline__ std::uint32_t lane_tail(const ce::CarryArgs& a, std::uint32_t at) {
  const std::int64_t left = a.tokens - static_cast<std::int64_t>(at / 4) * kWordTokens;
  return left >= kWordTokens ? ~0u : left > 0 ? (1u << left) - 1u : 0u;
}

//: A LANE'S WORD OF A (tile, window) on a side head: the AND of its levels' range words landed in `from` (every committed group waited: the words'
//: and the copies committed with them; a level with no mask a whole word, set once), and the call's tokens alone (`tail`)
__device__ __forceinline__ std::uint32_t tile_word(ops::SmemAddr from, std::uint32_t tail,
                                                   int lane) {
  ops::stage_wait<0>();
  std::uint32_t live = tail;
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    const std::uint32_t word =
        ops::load_shared_u32(from + static_cast<ops::SmemAddr>(4 * (l * ops::kBallotLanes + lane)));
    live &= word;
  }
  return live;
}

//: A LEVEL'S COPIES OF A SLOT: a lane a token, its first 32 tokens' and, where `two`, its next 32's (`line` their 16-byte lines of the plane) -- see
//: docs/specs/kernels/carry-supply.md
template <int kBytes, bool kTwo>
__device__ __forceinline__ void level_copies(ops::SmemAddr into, const void* plane,
                                             const std::uint32_t (&line)[2]) {
  constexpr int kHalf = ops::kBallotLanes * kStagedRow;
  ops::stage_run_lanes<kBytes>(into, ops::gather_wide(plane, line[0], kBlockDigits), true);
  if constexpr (kTwo) {
    ops::stage_run_lanes<kBytes>(into + kHalf, ops::gather_wide(plane, line[1], kBlockDigits),
                                 true);
  }
}

//: A LEVEL'S SCALES OF A SLOT, a lane a token as `level_copies` (`scale` their places in the head-major scales); a place at or past the slot's count copies none and stores a zero (the slot's
//: arrival behind its stores): its staged row's coefficients are zero, the pad the fold steps over -- see docs/specs/kernels/carry-supply.md
template <bool kTwo>
__device__ __forceinline__ void scale_copies(ops::SmemAddr into, const void* plane,
                                             const std::uint32_t (&scale)[2], int lane, int count) {
  constexpr int kHalf = ops::kBallotLanes * kStagedRow;
  ops::stage_run_lanes<4>(into, ops::gather_wide(plane, scale[0], 4), lane < count);
  ops::store_shared_u32_if(into, 0u, lane >= count);
  if constexpr (kTwo) {
    const int second = lane + ops::kBallotLanes;
    ops::stage_run_lanes<4>(into + kHalf, ops::gather_wide(plane, scale[1], 4), second < count);
    ops::store_shared_u32_if(into + kHalf, 0u, second >= count);
  }
}

//: A SLOT'S STAGED ROWS: a level at a time, its copy's kind the warp's -- a lane a token, two a lane (the second where
//: `kTwo`, compiled so a slot's copies hold no branch on it; `place` their tile places, `scale` their places in the head-major scales), the token's bytes on the tile's digits
//: and its row's scale, a pad's scale zero; on a
//: fold ring a place's row is `staged_row`'s; uncommitted copies of the warp -- see docs/specs/kernels/carry-supply.md
template <bool kFold, bool kTwo>
__device__ __forceinline__ void copy_staged(const ce::CarryArgs& a, ops::SmemAddr table,
                                            ops::SmemAddr staged, const std::uint32_t (&place)[2],
                                            const std::uint32_t (&scale)[2], int count, int lane) {
  const ops::SmemAddr to =
      staged + static_cast<ops::SmemAddr>((kFold ? staged_row(lane) : lane) * kStagedRow);
  //: a read slot's row turned for the readout's loads (a lane's two rows 32 apart share it); a fold slot's not
  const std::uint32_t turn = kFold ? 0u : static_cast<std::uint32_t>(staged_turn(lane));
#pragma unroll 1
  for (int l = 0; l < a.levels; ++l) {
    const ops::SmemAddr d = table + static_cast<ops::SmemAddr>(l * kLevelCopyBytes);
    const uint4 planes = ops::load_shared_u128(d), fact = ops::load_shared_u128(d + kFactsField);
    const void* const bytes = address_of(planes.x, planes.y);
    const ops::SmemAddr into = to + (fact.y ^ turn);
    //: the tokens' lines of block 0 by their tile places and the level's skip
    const std::uint32_t line[2] = {place[0] + (place[0] / kTileTokens) * fact.x,
                                   place[1] + (place[1] / kTileTokens) * fact.x};
    if (fact.z == 0) {
      level_copies<4, kTwo>(into, bytes, line);
    } else if (fact.z == kKindEight) {
      level_copies<8, kTwo>(into, bytes, line);
    } else {
#pragma unroll 1
      for (std::uint32_t c = 0; c < fact.z; ++c) {
        level_copies<16, kTwo>(to + ((fact.y + 16 * c) ^ turn),
                               ops::gather_ptr(bytes, kBlockBytes * c), line);
      }
    }
    if constexpr (kFold) {
      scale_copies<kTwo>(to + kStagedScalesField + 4 * l, address_of(planes.z, planes.w), scale,
                         lane, count);
    }
  }
}

//: A SLOT CLOSED: its list padded with place 0 to the next 32, a lane's two tokens' rows, its copies issued, every lane's arrival as its copies
//: land; its word and the arrival behind its stores are its hand-over (`hand_over`)
template <class F, bool kFold>
__device__ __forceinline__ void close_slot(const ce::CarryArgs& a, const ce::Who& who,
                                           ops::SmemAddr table, int window, ops::SmemAddr slot,
                                           ops::SmemAddr full, int ring, int count) {
  const int lane = who.thread & (ops::kBallotLanes - 1);
  const ops::SmemAddr list_at = list_in<F>(ring);
  //: the batch opaque: its products formed at a slot's close, not held across the ring (docs/specs/kernels/carry.md#register-budget)
  const auto batch = static_cast<std::uint32_t>(ops::opaque(who.batch));
  //: the window's first token of the batch, its row
  const std::uint32_t row0 = batch * static_cast<std::uint32_t>(a.tokens)
                             + static_cast<std::uint32_t>(window) * F::kWindow;
  const ops::SmemAddr list = slot + list_at;
  ops::store_shared_u16_if(list + static_cast<ops::SmemAddr>(2 * (count + lane)), 0u,
                           count + lane < ((count + ops::kBallotLanes - 1) & -ops::kBallotLanes));
  __syncwarp();
  if (count > 0) {
    const bool two = count > ops::kBallotLanes;
    const auto heads = static_cast<std::uint32_t>(heads_of<kFold>(a));
    //: a token's tile place in the side's rows (`tile0` the window's first token's of the CTA's first side head, the call's tokens padded to the
    //: tile), its place in the side's head-major scales `[B, H, T]` (`scale0` the same) and, on the fold side, its value line's row (the values
    //: `[B, T, H_w, d_v]`); 32 bits each
    const std::uint32_t tokens = static_cast<std::uint32_t>(a.tokens),
                        padded = (tokens + kTileTokens - 1)
                                 & ~static_cast<std::uint32_t>(kTileTokens - 1);
    const std::uint32_t head0 =
        batch * heads
        + static_cast<std::uint32_t>(who.head) * static_cast<std::uint32_t>(group_of<kFold>(a));
    const std::uint32_t first = static_cast<std::uint32_t>(window) * F::kWindow;
    const std::uint32_t tile0 = head0 * padded + first, scale0 = head0 * tokens + first;

    std::uint32_t row[2], place[2], scale[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const std::uint32_t at = ops::load_shared_u16(
          list + static_cast<ops::SmemAddr>(2 * (h * ops::kBallotLanes + lane)));
      if constexpr (kFold) {
        row[h] = (row0 + at) * heads + static_cast<std::uint32_t>(who.head);
        place[h] = tile0 + at;
        scale[h] = scale0 + at;
      } else {
        const std::uint32_t token = at & (F::kWindow - 1), head = at >> F::kPlaceHeadShift;
        place[h] = tile0 + head * padded + token;
        scale[h] = scale0 + head * tokens + token;
      }
    }

    const ops::SmemAddr staged = slot + staged_in<F>(ring);
    //: the value lines of the CTA's slice (the fold side's): its first channel's, a token's row the head's `d_v` channels, its channels past the
    //: head's not copied
    const int first_channel = who.slice * F::kChannels;
    [[maybe_unused]] const int live = a.d_v - first_channel;
    [[maybe_unused]] const void* const values =
        ops::gather_ptr(a.values, static_cast<std::uint32_t>(2 * first_channel));
    [[maybe_unused]] const auto row_bytes = static_cast<std::uint32_t>(2 * a.d_v);
    if (two) {
      if constexpr (kFold) copy_lines<F::kChannels, true>(slot, row, values, row_bytes, live, lane);
      copy_staged<kFold, true>(a, table, staged, place, scale, count, lane);
    } else {
      if constexpr (kFold)
        copy_lines<F::kChannels, false>(slot, row, values, row_bytes, live, lane);
      copy_staged<kFold, false>(a, table, staged, place, scale, count, lane);
    }
  }
  ops::mbar_arrive_landed(full);
}

//: A SLOT HANDED OVER: its word stored and every lane's arrival behind its stores -- the slot's stores (its list, word and pads' scales) ordered
//: before the arrival, as every shared store before a step's hand-off is (the steps read the slot's rows through the asynchronous proxy)
__device__ __forceinline__ void hand_over(ops::SmemAddr word_at, ops::SmemAddr full,
                                          std::uint32_t word, int lane) {
  ops::store_shared_u32_if(word_at, word, lane == 0);
  ops::async_fence();
  ops::mbar_arrive(full);
}

//: FIXED by the ring's form word, no card's fact: the ring in its two low bits, the folds' sharing of its tiles above them
constexpr int kSharedBit = 4;

//: A SUPPLY WARP'S RING: its consumer's tiles a window, a slot at a time once its consumers released it; a (tile, window)'s list is each read head's
//: live tokens in turn, 64 a slot; its regions, waits and hand-overs on its probe (carry_stamps.cuh) -- see docs/specs/kernels/carry-supply.md
template <class F, int kSlots, bool kFold>
__device__ __forceinline__ void supply_ring(const ce::CarryArgs& a, const ce::Who& who, int tiles,
                                            int ring, bool shared, const Tiles& t) {
  [[maybe_unused]] sites::Probe probe{stamp_at<F>(t, who.thread)};
  //: THE RING'S FORM, one word, its facts formed where used: its tiles (carry_form.md#share), every tile where the folds share them or on the
  //: read side, else every other from its fold's; the second consumer of a fold ring the folds share, fold 1's empty barrier
  const int form = ring | (kFold && shared ? kSharedBit : 0);
  const auto is_shared = [&] { return (ops::opaque(form) & kSharedBit) != 0; };
  const auto first_tile = [&] {
    return kFold ? share_first(is_shared(), ops::opaque(form) & 3) : 0;
  };
  const auto tile_step = [&] { return kFold ? share_step(is_shared()) : 1; };
  const auto other = [&] { return is_shared() ? 1 : ops::opaque(form) & 3; };
  const int lane = who.thread & (ops::kBallotLanes - 1);
  const ops::SmemAddr table = levels_of<F>(t, ring), buffer = words_of<F>(t, ring);

  //: a level with no mask is a whole word in both halves of the word buffer, which no copy writes
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    const bool whole = l >= a.levels || a.layout.region[(kFold ? kLevels : 0) + l] < 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      ops::store_shared_u32_if(
          buffer + static_cast<ops::SmemAddr>(h * kWordHead + 4 * (l * ops::kBallotLanes + lane)),
          ~0u, whole);
    }
  }
  int fill = 0;

  //: each warp preloads its next operands: a (tile, head)'s range words issued a head ahead, as the head before is listed and copied; `words` the
  //: half of the warp's word buffer the head being listed reads, the other the next head's
  const ops::SmemAddr words_table = buffer + kWordsTableField;
  level_tile(table, words_table, first_tile(), first_tile(), lane);
  ops::SmemAddr words = buffer;
  issue_words<kFold>(words_table, 0, 0,
                     a.windows > 0 ? static_cast<std::uint32_t>(4 * lane) : kNoWords, words, lane);

  //: A TILE'S LAST SLOT IS HELD until the ring's next slot closes or the window ends, so its word can say whether it ends the window: a tile with
  //: no live token in the window closes no slot (docs/specs/kernels/carry-execution-tile.md)
  //: the held slot by its fill (-1 where none), its word's bits: its addresses re-derived at its release
  int held = -1;
  std::uint32_t held_bits = 0;
  //: the ring's sites: its slots' full and empty barriers, its copies
  const auto full = [&] { return sites::kFull + static_cast<std::uint32_t>(ring); };
  const auto empty = [&] { return sites::kEmpty + static_cast<std::uint32_t>(ring); };
  const auto copies = [&] { return sites::kCopies + static_cast<std::uint32_t>(ring); };
  const auto release = [&](std::uint32_t end) {
    if (held >= 0) {
      hand_over(slot_at<F>(t, ring, slot_of(held, kSlots)) + word_in<F>(ring),
                full_of<F>(t, ring, slot_of(held, kSlots)), held_bits | end, lane);
      FSLA_CARRY_STAMP(probe.at(sites::arrive(full())));
    }
    held = -1;
  };

#pragma unroll 1
  //: a window a trip, the lane's word's byte of the window in a range's words the loop's one count (a window's words are 128 bytes)
  for (std::uint32_t at = static_cast<std::uint32_t>(4 * lane);
       at < static_cast<std::uint32_t>(4 * ops::kBallotLanes * a.windows);
       at += 4 * ops::kBallotLanes) {
    const int w = static_cast<int>(at / (4 * ops::kBallotLanes));
    FSLA_CARRY_STAMP(probe.window(w, a.windows));
    bool listed = false;
    //: the tile's place in the ring's tiles, the word's, the loop's one count: its tile is formed from it
#pragma unroll 1
    for (int place = 0; first_tile() + place * tile_step() < tiles; ++place) {
      const int tile = first_tile() + place * tile_step();
      //: the next (tile, head) after this tile's last head: the next tile of the window, or the first of the next window
      level_tile(table, words_table, tile,
                 tile + tile_step() < tiles ? tile + tile_step() : first_tile(), lane);

      //: the next head's words, into the other half: this tile's next head, or the next tile's first (its byte of the next window's words where
      //: this tile is the window's last; `kNoWords` past the last window), formed where it is issued, so no register holds it across the tile
      const auto next_words = [&](int g_now) {
        words ^= kWordHead;
        const bool same = g_now + 1 < group_of<kFold>(a);
        const std::uint32_t next_at = same || tile + tile_step() < tiles ? at
                                      : w + 1 < a.windows ? at + 4 * ops::kBallotLanes
                                                          : kNoWords;
        issue_words<kFold>(words_table, same ? 0 : 8, same ? g_now + 1 : 0, next_at, words, lane);
      };
      int g = 0, filled = 0, done = 0;
      bool closed = false;
      FSLA_CARRY_STAMP(probe.at(sites::wait_begin(copies())));
      Listing k = listing_of<ops::kBallotLanes>(tile_word(words, lane_tail(a, at), lane));
      FSLA_CARRY_STAMP(probe.at(sites::wait_end(copies())));
      next_words(g);
      std::uint32_t rest = k.word;
      int rank = k.before;
      FSLA_CARRY_STAMP(probe.at(sites::wait_begin(empty())));
      ops::mbar_wait_suspended(empty_of<F>(t, ring, slot_of(fill, kSlots)),
                               parity_of(fill, kSlots) ^ 1u);
      ops::mbar_wait_suspended(empty_of<F>(t, other(), slot_of(fill, kSlots)),
                               parity_of(fill, kSlots) ^ 1u);
      FSLA_CARRY_STAMP(probe.at(sites::wait_end(empty())));

      //: a trip lays what fits of the head's tokens; a full slot or the last head's end closes it (none where the tile listed nothing), and a
      //: head's end lists the next head
#pragma unroll 1
      while (true) {
        const ops::SmemAddr slot = slot_at<F>(t, ring, slot_of(fill, kSlots));
        const int take = min(kSlotTokens - filled, k.total - done);
        lay(rest, rank, done, done + take, filled,
            static_cast<std::uint32_t>(g) << F::kPlaceHeadShift, slot + list_in<F>(ring), lane);
        done += take;
        filled += take;
        const bool head_end = done == k.total, last = head_end && g + 1 == group_of<kFold>(a);
        if (filled == kSlotTokens || (last && (filled > 0 || closed))) {
          const ops::SmemAddr full_at = full_of<F>(t, ring, slot_of(fill, kSlots));
          FSLA_CARRY_STAMP(probe.at(sites::begin(sites::kClose)));
          close_slot<F, kFold>(a, who, table, w, slot, full_at, ring, filled);
          FSLA_CARRY_STAMP(probe.at(sites::end(sites::kClose)));
          release(0u);
          const std::uint32_t bits = slot_word(filled, last, place);
          if (last) {
            held = fill;
            held_bits = bits;
          } else {
            hand_over(slot + word_in<F>(ring), full_at, bits, lane);
            FSLA_CARRY_STAMP(probe.at(sites::arrive(full())));
          }
          closed = listed = true;
          ++fill;
          if (last) break;
          filled = 0;
          FSLA_CARRY_STAMP(probe.at(sites::wait_begin(empty())));
          ops::mbar_wait_suspended(empty_of<F>(t, ring, slot_of(fill, kSlots)),
                                   parity_of(fill, kSlots) ^ 1u);
          ops::mbar_wait_suspended(empty_of<F>(t, other(), slot_of(fill, kSlots)),
                                   parity_of(fill, kSlots) ^ 1u);
          FSLA_CARRY_STAMP(probe.at(sites::wait_end(empty())));
        } else if (last) {
          break;
        }
        if (head_end) {
          ++g;
          FSLA_CARRY_STAMP(probe.at(sites::wait_begin(copies())));
          k = listing_of<ops::kBallotLanes>(tile_word(words, lane_tail(a, at), lane));
          FSLA_CARRY_STAMP(probe.at(sites::wait_end(copies())));
          next_words(g);
          rest = k.word;
          rank = k.before;
          done = 0;
        }
      }
    }
    //: the window's end: its last tile's held slot says so, or, where no tile of the window listed a token, a lone empty slot does
    if (listed) {
      release(kEndBit);
    } else {
      const ops::SmemAddr slot = slot_at<F>(t, ring, slot_of(fill, kSlots)),
                          full_at = full_of<F>(t, ring, slot_of(fill, kSlots));
      FSLA_CARRY_STAMP(probe.at(sites::wait_begin(empty())));
      ops::mbar_wait_suspended(empty_of<F>(t, ring, slot_of(fill, kSlots)),
                               parity_of(fill, kSlots) ^ 1u);
      ops::mbar_wait_suspended(empty_of<F>(t, other(), slot_of(fill, kSlots)),
                               parity_of(fill, kSlots) ^ 1u);
      FSLA_CARRY_STAMP(probe.at(sites::wait_end(empty()), sites::begin(sites::kClose)));
      close_slot<F, kFold>(a, who, table, w, slot, full_at, ring, 0);
      hand_over(slot + word_in<F>(ring), full_at, slot_word(0, false, kNoTile) | kEndBit, lane);
      FSLA_CARRY_STAMP(probe.at(sites::end(sites::kClose), sites::arrive(full())));
      ++fill;
    }
  }
}

//: THE SUPPLY'S FOUR WARPS: warp 0 fold ring 0 (both folds' where they share the tiles), warp 1 fold ring 1, warp 2 the readout's ring; warp 3 holds
//: no ring -- see docs/specs/kernels/carry-supply.md
template <class F, int kSlots>
__device__ __forceinline__ void supply_role(const ce::CarryArgs& a, const ce::Who& who,
                                            const Place& p, const Tiles& t) {
  const int warp = (who.thread - kSupplyRole * kGroup) / ops::kBallotLanes;
  if (warp < kFolds) {
    const FoldShare share = fold_share(p.fold, warp);
    if (share.ring != warp) return;
    level_facts<true>(a, who, p, p.fold, levels_of<F>(t, warp),
                      words_of<F>(t, warp) + kWordsTableField);
    supply_ring<F, kSlots, true>(a, who, p.fold.tiles, warp, share.shared, t);
  } else if (warp == kReadRole) {
    level_facts<false>(a, who, p, p.read, levels_of<F>(t, kReadRole),
                       words_of<F>(t, kReadRole) + kWordsTableField);
    supply_ring<F, kSlots, false>(a, who, p.read.tiles, kReadRole, false, t);
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
