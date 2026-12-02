// THE CARRY'S FORM -- docs/specs/kernels/carry.md
// What every role of the carry's CTA shares: a compiled form's constants, its named tiles laid out from the card's budget, a slot's word, the
// CTA's place and the folds' share of the tiles.
#pragma once

#include <cstddef>
#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_list.cuh"
#include "common/atoms/address.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "common/smem_layout.cuh"
#include "plan/carry_plan.h"

namespace fsla {
namespace carry {
namespace detail {

namespace ops = ::fsla::ops;
namespace ce = ::fsla::carry::entry;

constexpr int kLevels = plan::kCarryMaxLevels;
constexpr int kGroup = ce::kGroup;
//: FIXED by the roles: the folds are warpgroups 0 and 1, the readout 2, the supply 3 -- see docs/specs/kernels/carry.md
constexpr int kFolds = 2, kReadRole = 2, kSupplyRole = 3;
//: FIXED by the roles: a ring a fold and the readout's, each consumer's empty barrier in the slot of its own index
constexpr int kRings = 3;
//: FIXED by the step: its M is 64 rows (a fold tile's leaves, a read tile's readers) and its K 16 (a fold step's tokens, a readout step's leaves)
constexpr int kStepM = 64, kStepK = 16;
//: FIXED by the step's M: a slot holds 64 of a list's tokens, four fold steps or one block of readers -- see docs/specs/kernels/carry.md
constexpr int kSlotTokens = 64;
//: FIXED by the bytes' product: a value under 2^23 lies in the low bits of the float 2^23's pattern, so `2^23 + P` is one integer add of its bits
constexpr std::uint32_t kMagicBits = 0x4B000000u;
constexpr float kMagic = 8388608.0f;
//: FIXED by the step's A fragment: a thread's 16 rows' warp, its row `g` and `g + 8`, its tokens `2 t`, `2 t + 1`, `2 t + 8`, `2 t + 9`
constexpr int kWarpRows = 16, kHalfRows = 8;
//: FIXED by the readout's den step: its N is 8 columns, column 0 a leaf's den
constexpr int kDenColumns = 8, kDenAccumulators = kStepM * kDenColumns / kGroup;

//: A TOKEN'S STAGED ROW: its bytes on a tile's digits a level (the widest level whole, each other at least a 4-byte word), its levels' scales, in whole 16 bytes
constexpr int kWidestLevel = 1 << plan::kCarryMaxWidthBits;
constexpr int kStagedScales = 4 * kLevels;
constexpr int kStagedBytes = (kWidestLevel + 4 * (kLevels - 1) + kStagedScales + 15) / 16 * 16;
//: the pitch its bytes: no pitch turns a copy's wavefronts -- see docs/specs/kernels/carry.md
constexpr int kStagedRow = kStagedBytes;

//: a staged row as its fields: the digits' bytes, then the levels' scales (the row's last `kStagedScales` bytes)
struct StagedRow {
  std::uint8_t bytes[kStagedRow - kStagedScales];
  std::uint8_t scales[kStagedScales];
};

static_assert(sizeof(StagedRow) == kStagedRow, "a staged row is its bytes and its scales");
constexpr int kStagedScalesField = offsetof(StagedRow, scales);

//: A FOLD SLOT'S STAGED ROW OF ITS PLACE `k`: a step's place `8 a + 2 t + b` at row `8 a + 4 b + t` -- see docs/specs/kernels/carry.md
__host__ __device__ constexpr int staged_row(int k) {
  return (k & ~15) | (k & 8) | ((k & 1) << 2) | ((k >> 1) & 3);
}

static_assert(staged_row(0) == 0 && staged_row(1) == 4 && staged_row(2) == 1 && staged_row(9) == 12
                  && staged_row(15) == 15 && staged_row(47) == 47,
              "a step's places a bijection on its rows");

//: A READ SLOT'S STAGED ROW `m`'S TURN: its bytes' 16-byte pieces exchanged in pairs (an XOR of the offset) where `m`'s bit 2 is set, so the readout's
//: 8 rows of a load (`g`, its banks `8 g` apart at the 288-byte pitch) meet on no bank -- see docs/specs/kernels/carry.md
__host__ __device__ constexpr int staged_turn(int m) { return (m & 4) << 2; }

static_assert(staged_turn(3) == 0 && staged_turn(4) == 16 && staged_turn(13) == 16
                  && kStagedRow % 32 == 0,
              "a turn exchanges a row's pieces within it");

//: THE ROUND TRIPS, at compile time over every place: `staged_row` takes a slot's 64 places onto its 64 rows one to one, and a row's turn, applied
//: twice, is no turn and keeps every byte in its row (the copies write a byte where the steps' loads read it)
constexpr bool staged_rows_round_trip() {
  bool hit[64] = {};
  for (int k = 0; k < 64; ++k) {
    const int r = staged_row(k);
    if (r < 0 || r >= 64 || hit[r]) return false;
    hit[r] = true;
  }
  return true;
}

constexpr bool staged_turns_round_trip() {
  for (int m = 0; m < 64; ++m) {
    for (int at = 0; at < kStagedRow; ++at) {
      const int turned = at ^ staged_turn(m);
      if (turned < 0 || turned >= kStagedRow || (turned ^ staged_turn(m)) != at) return false;
    }
  }
  return true;
}

static_assert(staged_rows_round_trip() && staged_turns_round_trip(),
              "a slot's staged places and turns round-trip");
//: FIXED by the step's operand: the rows form starts on a 1,024-byte boundary, and so does every tile
constexpr int kAlign = 1024;

//: THE IMAGE'S DEN PLANE as the den step's K-major B: a k-step's 16 leaves 256 bytes, its leaves 8 on 128 bytes on, column 0 a leaf's den, 2 bytes a leaf
constexpr int kDenStep = kStepK * kDenColumns * 2, kDenCore = kDenStep / 2;

//: A SUPPLY WARP'S WORD BLOCK: two heads' prefetched range words, then its WORDS TABLE, 32 bytes a masked level, and their count -- see
//: docs/specs/kernels/carry-supply.md
constexpr int kWordHead = kLevels * 32 * 4, kWordEntry = 32;

struct WordBlock {
  std::uint8_t head[2][kWordHead];
  std::uint8_t table[kLevels][kWordEntry];
  //: the table's count of masked levels, in its own 16 bytes
  std::uint32_t count;
  std::uint32_t spare[3];
};

constexpr int kWordBlock = sizeof(WordBlock), kWordsTableField = offsetof(WordBlock, table);

//: A SUPPLY WARP'S LEVEL TABLE: a level's entry, its fields where the supply and the copies read them -- see docs/specs/kernels/carry-supply.md
struct LevelEntry {
  //: the tile's first byte the copies read in the rows plane, rewritten each tile
  std::uint64_t tile;
  std::uint64_t scales;
  //: the tile's skip and its stage (a word each), then the kind word
  std::uint64_t facts;
  std::uint32_t kind;
  std::uint32_t unused_a[3];
  std::uint64_t rows_base;
  //: the first side head's range words' base, then the place word and the words' bytes (read as one 16-byte load with the base)
  std::uint64_t words_base;
  std::uint64_t place;
  std::uint64_t unused_b;
  std::uint32_t rank;
  std::uint32_t unused_c;
};

//: a level's entry the last field's end, no card's fact
constexpr int kLevelCopyBytes = sizeof(LevelEntry);
constexpr int kTileField = offsetof(LevelEntry, tile), kScalesField = offsetof(LevelEntry, scales),
              kFactsField = offsetof(LevelEntry, facts), kKindField = offsetof(LevelEntry, kind),
              kRowsBaseField = offsetof(LevelEntry, rows_base),
              kWordsBaseField = offsetof(LevelEntry, words_base),
              kPlaceField = offsetof(LevelEntry, place), kRankField = offsetof(LevelEntry, rank);

//: the log2 of a power of two
constexpr int log2_of(int x) { return x <= 1 ? 0 : 1 + log2_of(x / 2); }

//: A COMPILED FORM OF THE CARRY: its depth (its levels addressed at compile time), its channel share, its window and whether it carries a state
//: (its box loaded at entry and stored at exit; a stateless call runs a form with no state I/O), the arm's key -- each a form parameter
//: (docs/specs/kernels/carry.md, docs/specs/kernels/window.md, docs/specs/state/format.md)
template <int DEPTH, int CHANNELS, int WINDOW, int STATE>
struct Form {
  static constexpr int kDepth = DEPTH, kChannels = CHANNELS, kWindow = WINDOW;
  static constexpr bool kState = STATE != 0;
  static_assert(kDepth >= 1 && kDepth <= kLevels, "a form's depth is 1 to 4");
  //: a value line and an image row: the share's channels, 2 bytes each
  static constexpr int kLineBytes = 2 * kChannels;
  static constexpr int kStepRowsBytes = kStepK * kLineBytes;
  //: a fold warpgroup holds 128 accumulators a thread (hopper-carry.md#box), a block of 64 leaves by the share's channels
  static constexpr int kBlockAccumulators = kStepM * kChannels / kGroup;
  static constexpr int kFoldBlocks = 128 / kBlockAccumulators;
  static constexpr int kBoxLeaves = kFolds * kFoldBlocks * kStepM;
  //: the readout's sums a thread: a block of 64 readers by the share's channels
  static constexpr int kReadAccumulators = kStepM * kChannels / kGroup;
  static_assert(
      kWindow / kWordTokens == ops::kBallotLanes,
      "the supply's word geometry holds a window of a warp's lanes' words (W = 1,024): another W is another supply form");
  //: a read slot's place: its token in the window and its read head (one of the plan's 8) above it, 2 bytes
  static constexpr int kPlaceHeadShift = log2_of(kWindow);
  static_assert((1 << kPlaceHeadShift) == kWindow && kPlaceHeadShift + 3 <= 16,
                "a read slot's place is 2 bytes: the window's token and the read head");
};

//: A FOLD SLOT: 64 tokens' value lines (the step's B, the rows form), their staged rows, the slot's word and list (the supply's, 2 bytes a token), its
//: ring's full barrier and the empty barrier of the consumer of its index -- see docs/specs/kernels/carry.md
template <class F>
struct FoldSlot {
  alignas(kAlign) std::uint8_t values[kSlotTokens * F::kLineBytes];
  std::uint8_t staged[kSlotTokens * kStagedRow];
  std::uint32_t word[4];
  std::uint16_t list[kSlotTokens];
  std::uint64_t full, empty;
};

//: A READ SLOT: 64 readers' staged rows, their places (2 bytes each), the slot's word, the readout ring's full barrier and the readout's empty one
struct ReadSlot {
  alignas(kAlign) std::uint8_t staged[kSlotTokens * kStagedRow];
  std::uint16_t places[kSlotTokens];
  std::uint32_t word[4];
  std::uint64_t full, empty;
};

//: A RING STAGE: a slot of each ring, the two folds' and the readout's -- the rings' depth is the stages the budget leaves
template <class F>
struct Stage {
  FoldSlot<F> fold[kFolds];
  ReadSlot read;
};

//: THE IMAGE: the box's state, a row a leaf in the readout's order (the readout's B), and its den plane (the den step's B)
template <class F>
struct Image {
  alignas(kAlign) std::uint8_t rows[F::kBoxLeaves * F::kLineBytes];
  alignas(kAlign) std::uint8_t den[F::kBoxLeaves * kDenColumns * 2];
};

//: A FOLD'S FACTS, written once before its first publish: a block's place in the image (its first thread's), a lane's (a warp's first 16 lanes'), a
//: tile's narrow levels' shift at its first block; a block's first row's leaf in the state's order and a row's within a block -- see
//: docs/specs/kernels/carry-readout.md
template <class F>
struct FoldFacts {
  std::uint32_t block_place[F::kFoldBlocks];
  std::uint32_t tile_shift[F::kFoldBlocks];
  std::uint16_t lane_place[4 * kWarpRows];
  std::uint32_t block_leaf[F::kFoldBlocks];
  std::uint32_t row_leaf[kStepM];
};

//: the stamped variant's slot of a parked cursor, 16 bytes (warpline's `Cursor::Parked`; carry_kernel.cuh holds the size)
struct alignas(16) StampSlot {
  std::uint32_t words[4];
};

constexpr int kCtaWarps = ce::kThreads / 32;

//: THE SUPPLY'S TABLES and THE FOLDS' FACTS: a word block and a level table a ring, a fold's facts each, in whole 1,024 bytes so the ring
//: after them keeps its boundary
template <class F>
struct Tables {
  alignas(kAlign) WordBlock words[kRings];
  alignas(16) LevelEntry levels[kRings][kLevels];
  alignas(16) FoldFacts<F> facts[kFolds];
#if FSLA_STAMPED
  //: the stamped variant's: a slot a warp for its parked cursor, in the tile's slack
  alignas(16) StampSlot stamp_slots[kCtaWarps];
#endif
};

#if FSLA_STAMPED
template <class F>
inline constexpr bool kStampSlotsFit =
    sizeof(Tables<F>) == (offsetof(Tables<F>, stamp_slots) + kAlign - 1) / kAlign * kAlign;
#endif

struct Ring;

//: THE CTA'S SHARED MEMORY at form `F` on the build `Bt`, every allocation fixed at compile time: one tile of what the budget leaves, holding the
//: image, then the tables, then the ring stages, each a whole number of 1,024-byte boundaries, past the slack that puts the first on one -- see
//: docs/rules/kernels/memory-layout.md#allocation-not-use
template <class Bt, class F>
struct Layout {
  using Smem = SmemLayout<Bt, 1, Rest<Ring, std::uint8_t>>;
  static constexpr std::int64_t kHeld =
      static_cast<std::int64_t>(sizeof(Image<F>) + sizeof(Tables<F>));
  //: THE RINGS' DEPTH: the stages the budget leaves past the image, the tables and the slack (docs/rules/kernels/pipelines.md#depth)
  static constexpr int kSlots =
      static_cast<int>((Smem::template kCount<Ring> - kAlign - kHeld) / sizeof(Stage<F>));
  static_assert(kSlots >= 2, "a ring holds two stages at least: the form does not fit this card");
  static_assert(sizeof(Image<F>) % kAlign == 0 && sizeof(Tables<F>) % kAlign == 0
                    && sizeof(Stage<F>) % kAlign == 0,
                "the image, the tables and every stage keep the rows form's boundary");
};

//: THE CTA'S TILES AS A THREAD ADDRESSES THEM: the reserved bytes' first 1,024-byte boundary, each tile a constant on from it (the image, the
//: tables, the ring stages, each a whole number of boundaries)
struct Tiles {
  ops::SmemAddr base;
};

template <class Bt, class F>
__device__ __forceinline__ Tiles tiles_of() {
  using L = Layout<Bt, F>;
  return {(ops::smem_addr(L::Smem::base()) + kAlign - 1) & ~static_cast<ops::SmemAddr>(kAlign - 1)};
}

template <class F>
__device__ __forceinline__ ops::SmemAddr image_of(const Tiles& t) {
  return t.base + static_cast<ops::SmemAddr>(offsetof(Image<F>, rows));
}

template <class F>
__device__ __forceinline__ ops::SmemAddr den_of(const Tiles& t) {
  return t.base + static_cast<ops::SmemAddr>(offsetof(Image<F>, den));
}

template <class F>
__device__ __forceinline__ ops::SmemAddr tables_of(const Tiles& t) {
  return t.base + static_cast<ops::SmemAddr>(sizeof(Image<F>));
}

//: A WARP'S SLOT for its parked cursor, a slot of the tables' slack in the stamped variant; the shipped build's tables hold none and its slot is no
//: address
template <class F>
__device__ __forceinline__ ops::SmemAddr stamp_at([[maybe_unused]] const Tiles& t,
                                                  [[maybe_unused]] int thread) {
#if FSLA_STAMPED
  return tables_of<F>(t)
         + static_cast<ops::SmemAddr>(offsetof(Tables<F>, stamp_slots)
                                      + sizeof(StampSlot) * (thread / 32));
#else
  return 0;
#endif
}

template <class F>
__device__ __forceinline__ ops::SmemAddr ring_of(const Tiles& t) {
  return t.base + static_cast<ops::SmemAddr>(sizeof(Image<F>) + sizeof(Tables<F>));
}

//: A TABLE'S PLACE: ring `r`'s word block and its level table, fold `f`'s facts
template <class F>
__device__ __forceinline__ ops::SmemAddr words_of(const Tiles& t, int r) {
  return tables_of<F>(t) + static_cast<ops::SmemAddr>(offsetof(Tables<F>, words) + r * kWordBlock);
}

template <class F>
__device__ __forceinline__ ops::SmemAddr levels_of(const Tiles& t, int r) {
  return tables_of<F>(t)
         + static_cast<ops::SmemAddr>(offsetof(Tables<F>, levels) + r * kLevels * kLevelCopyBytes);
}

template <class F>
__device__ __forceinline__ ops::SmemAddr facts_of(const Tiles& t, int fold) {
  return tables_of<F>(t)
         + static_cast<ops::SmemAddr>(offsetof(Tables<F>, facts) + fold * sizeof(FoldFacts<F>));
}

//: RING `r`'S SLOT `slot`: a fold ring's (`r` below 2) or the readout's
template <class F>
__device__ __forceinline__ ops::SmemAddr slot_at(const Tiles& t, int r, int slot) {
  const ops::SmemAddr stage = ring_of<F>(t) + static_cast<ops::SmemAddr>(slot * sizeof(Stage<F>));
  return r < kFolds
             ? stage
                   + static_cast<ops::SmemAddr>(offsetof(Stage<F>, fold) + r * sizeof(FoldSlot<F>))
             : stage + static_cast<ops::SmemAddr>(offsetof(Stage<F>, read));
}

//: A SLOT'S FIELDS, a fold slot's or a read slot's by its ring
template <class F>
__device__ __forceinline__ ops::SmemAddr word_in(int r) {
  return static_cast<ops::SmemAddr>(r < kFolds ? offsetof(FoldSlot<F>, word)
                                               : offsetof(ReadSlot, word));
}

template <class F>
__device__ __forceinline__ ops::SmemAddr list_in(int r) {
  return static_cast<ops::SmemAddr>(r < kFolds ? offsetof(FoldSlot<F>, list)
                                               : offsetof(ReadSlot, places));
}

template <class F>
__device__ __forceinline__ ops::SmemAddr staged_in(int r) {
  return static_cast<ops::SmemAddr>(r < kFolds ? offsetof(FoldSlot<F>, staged)
                                               : offsetof(ReadSlot, staged));
}

//: THE BARRIERS' WORDS: ring `r`'s full barrier of a slot, consumer `c`'s empty one (in the slot of the consumer's own index)
template <class F>
__device__ __forceinline__ ops::SmemAddr full_of(const Tiles& t, int r, int slot) {
  return slot_at<F>(t, r, slot)
         + static_cast<ops::SmemAddr>(r < kFolds ? offsetof(FoldSlot<F>, full)
                                                 : offsetof(ReadSlot, full));
}

template <class F>
__device__ __forceinline__ ops::SmemAddr empty_of(const Tiles& t, int c, int slot) {
  return slot_at<F>(t, c, slot)
         + static_cast<ops::SmemAddr>(c < kFolds ? offsetof(FoldSlot<F>, empty)
                                                 : offsetof(ReadSlot, empty));
}

//: A RING'S TURN: its slot and the parity its barriers wait for, from the ring's count of fills and its depth
__device__ __forceinline__ int slot_of(int fill, int slots) { return fill % slots; }

__device__ __forceinline__ std::uint32_t parity_of(int fill, int slots) {
  return static_cast<std::uint32_t>(fill / slots) & 1u;
}

//: A SLOT'S WORD, what its supply tells its consumer beside the copies (docs/specs/kernels/carry-execution-tile.md: a tile with no live token in a
//: window is not visited): the slot's listed count, whether it is its tile's last of the window and the window's last of the ring, and its tile's
//: place in the ring's tiles (`kNoTile` on a window's lone end, where no tile of the window has a live token)
struct SlotWord {
  int count;
  bool last, end;
  int tile;
};

//: FIXED by the word's bits: the count in 16, the two flags, the tile's place in the 14 above them
constexpr std::uint32_t kLastBit = 1u << 16, kEndBit = 1u << 17;
constexpr int kTileShift = 18, kNoTile = (1 << 14) - 1;

__device__ __forceinline__ std::uint32_t slot_word(int count, bool last, int tile) {
  return static_cast<std::uint32_t>(count) | (last ? kLastBit : 0u)
         | static_cast<std::uint32_t>(tile) << kTileShift;
}

__device__ __forceinline__ SlotWord read_slot_word(ops::SmemAddr at) {
  const std::uint32_t w = ops::load_shared_u32(at);
  return {static_cast<int>(w & 0xFFFFu), (w & kLastBit) != 0u, (w & kEndBit) != 0u,
          static_cast<int>(w >> kTileShift)};
}

//: FIXED by the instruction: barrier 0 the CTA's, the image's two edges the next, a fold's own the two after -- see docs/specs/kernels/carry.md
constexpr int kImageReadyId = 1, kImageReadId = 2, kFoldPlacesId = 3;
constexpr int kImageThreads = (kFolds + 1) * kGroup;

//: A SIDE'S TILING OF THE BOX: a tile's extent a level and the box's tiles along it, as log2 -- see docs/specs/kernels/carry.md
struct Tiling {
  int bits[kLevels];
  int grid[kLevels];
  int stage[kLevels];
  int leaf_bits;
  int tiles;
};

//: A LEVEL'S BYTES IN A STAGED ROW: its tile's digits, at least a 4-byte word -- see docs/specs/kernels/carry.md
__device__ __forceinline__ int staged_bytes(int bits) { return bits < 2 ? 4 : 1 << bits; }

//: LEVEL `l`'S PLACE IN A TILE'S ROW: the tile's bits on the levels after it (the levels MSB-first)
__device__ __forceinline__ int below_of(const Tiling& t, int l) {
  int below = 0;
#pragma unroll
  for (int k = 0; k < kLevels; ++k) below += k > l ? t.bits[k] : 0;
  return below;
}

//: row `m` of a tiling's tile, its digit on level `l`
__device__ __forceinline__ int tile_digit(const Tiling& t, int m, int l) {
  return (m >> below_of(t, l)) & ((1 << t.bits[l]) - 1);
}

//: tile `tile`'s first digit on level `l`, box-local: its place along the level in the tile's index, level 0 the most significant
__device__ __forceinline__ int tile_origin(const Tiling& t, int tile, int l) {
  int below = 0;
#pragma unroll
  for (int k = 0; k < kLevels; ++k) below += k > l ? t.grid[k] : 0;
  return ((tile >> below) & ((1 << t.grid[l]) - 1)) << t.bits[l];
}

//: THE CTA'S PLACE: its write batch-head and its box (each level's first digit and extent as log2), and both sides' tilings
struct Place {
  int head;
  int first[kLevels];
  int box[kLevels];
  Tiling fold, read;
};

__device__ __forceinline__ int bits_of(int extent) { return 31 - __clz(extent); }

__device__ __forceinline__ Tiling tiling_of(const int* box_bits, const int* tile, int levels) {
  Tiling t{};
  int grid_bits = 0;
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    const bool in = l < levels;
    t.bits[l] = in ? bits_of(tile[l]) : 0;
    t.grid[l] = in ? box_bits[l] - t.bits[l] : 0;
    t.leaf_bits += t.bits[l];
    grid_bits += t.grid[l];
  }
  t.tiles = 1 << grid_bits;
  //: a staged row's levels: those of 16 digits or more first, then 8, then 4 or fewer, so each copy lands on its own size's boundary
  int at = 0;
#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
#pragma unroll
    for (int l = 0; l < kLevels; ++l) {
      const int b = t.bits[l];
      const bool here = l < levels && (pass == 0 ? b >= 4 : pass == 1 ? b == 3 : b < 3);
      t.stage[l] = here ? at : t.stage[l];
      at += here ? staged_bytes(b) : 0;
    }
  }
  return t;
}

//: the CTA's place from its index (read at the kernel's entry: the grid's x its box, y its write head, z its batch) and the plan -- see
//: docs/specs/kernels/carry.md
__device__ __forceinline__ Place place_of(const ce::CarryArgs& a, const ce::Who& who,
                                          const ce::Read& r) {
  Place p{};
  p.head = who.batch * a.write_heads + who.head;
  int box = who.box;
#pragma unroll
  for (int l = kLevels - 1; l >= 0; --l) {
    const bool in = l < a.levels;
    p.box[l] = in ? bits_of(r.box[l]) : 0;
    const int along = in ? a.width_bits[l] - p.box[l] : 0;
    p.first[l] = (box & ((1 << along) - 1)) << p.box[l];
    box >>= along;
  }
  p.fold = tiling_of(p.box, r.fold_tile, a.levels);
  p.read = tiling_of(p.box, r.read_tile, a.levels);
  return p;
}

//: THE FOLDS' SHARE OF THE TILES (ruled 2026-11-29): a tile of two blocks or more split by its blocks between them, one list both read from fold ring 0;
//: a tile of one block alternates the tiles, each fold its own ring. `tiles` a window are the plan's box's, its supply's; a fold holds `tiles * blocks`
struct FoldShare {
  int ring;
  int first_tile, tile_step, tiles;
  int first_block, blocks;
  bool shared;
};

//: a fold's first tile and its tiles' step: every tile where the folds share them, else every other from its own
__device__ __forceinline__ int share_first(bool shared, int fold) { return shared ? 0 : fold; }

__device__ __forceinline__ int share_step(bool shared) { return shared ? 1 : kFolds; }

__device__ __forceinline__ FoldShare fold_share(const Tiling& t, int fold) {
  const int tile_blocks = t.leaf_bits > 6 ? 1 << (t.leaf_bits - 6) : 1;
  const bool shared = tile_blocks >= 2;
  FoldShare s{};
  s.shared = shared;
  s.ring = shared ? 0 : fold;
  s.first_tile = share_first(shared, fold);
  s.tile_step = share_step(shared);
  s.tiles = shared ? t.tiles : (t.tiles - fold + kFolds - 1) / kFolds;
  s.blocks = shared ? tile_blocks / 2 : 1;
  s.first_block = shared ? fold * s.blocks : 0;
  return s;
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
