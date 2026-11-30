// THE CARRY'S FORM -- docs/internals/carry/carry_form.md
// What every role of the carry's CTA shares: its constants, its tenants, a slot's word, the CTA's place and the folds' share of the tiles.
#pragma once

#include <cstdint>

#include "carry/carry_entry.cuh"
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

namespace ops = ::denseref::ops;
namespace ce = ::fsla::carry::entry;

constexpr int kLevels = plan::kCarryMaxLevels;
constexpr int kGroup = ce::kGroup;
//: FIXED by the roles: the folds are warpgroups 0 and 1, the readout 2, the supply 3 -- see docs/internals/carry/carry_form.md#roles
constexpr int kFolds = 2, kReadRole = 2, kSupplyRole = 3;
//: FIXED by the step: its M is 64 rows (a fold tile's leaves, a read tile's readers) and its K 16 (a fold step's tokens, a readout step's leaves)
constexpr int kStepM = 64, kStepK = 16;
//: FIXED by the step's M: a slot holds 64 of a list's tokens, four fold steps or one block of readers -- see docs/internals/carry/carry_form.md#slots
constexpr int kSlotTokens = 64;
//: FIXED by the arm the kernel is built at: 64 channels, a value line and an image row 128 bytes (the rows form, `step_operand_rows`)
constexpr int kChannels = 64, kLineBytes = 2 * kChannels;
//: FIXED by the box: a fold warpgroup holds 128 accumulators a thread (hopper-carry.md#box), a block of 64 leaves by the channels 32 of them
constexpr int kBlockAccumulators = kStepM * kChannels / kGroup;
constexpr int kFoldBlocks = 128 / kBlockAccumulators;
constexpr int kBoxLeaves = kFolds * kFoldBlocks * kStepM;
//: FIXED by the readout's steps: a block of 64 readers' sums a thread, the channels' and the den step's 8 columns'
constexpr int kReadAccumulators = kStepM * kChannels / kGroup;
constexpr int kDenColumns = 8, kDenAccumulators = kStepM * kDenColumns / kGroup;
//: FIXED by the bytes' product: a value under 2^23 lies in the low bits of the float 2^23's pattern, so `2^23 + P` is one integer add of its bits
constexpr std::uint32_t kMagicBits = 0x4B000000u;
constexpr float kMagic = 8388608.0f;
//: FIXED by the step's A fragment: a thread's 16 rows' warp, its row `g` and `g + 8`, its tokens `2 t`, `2 t + 1`, `2 t + 8`, `2 t + 9`
constexpr int kWarpRows = 16, kHalfRows = 8, kStepRowsBytes = kStepK * kLineBytes;

//: A TOKEN'S STAGED ROW: its bytes on a tile's digits a level (the widest level whole, each other at least a 4-byte word), its levels' scales, in whole 16 bytes
constexpr int kWidestLevel = 1 << plan::kCarryMaxWidthBits;
constexpr int kStagedScales = 4 * kLevels;
constexpr int kStagedBytes = (kWidestLevel + 4 * (kLevels - 1) + kStagedScales + 15) / 16 * 16;
//: the pitch its bytes: no pitch turns a copy's wavefronts -- see docs/internals/carry/carry_form.md#access
constexpr int kStagedRow = kStagedBytes;
constexpr int kStagedScalesAt = kStagedRow - kStagedScales;

//: A FOLD SLOT'S STAGED ROW OF ITS PLACE `k`: a step's place `8 a + 2 t + b` at row `8 a + 4 b + t` -- see docs/internals/carry/carry_form.md#access
__host__ __device__ constexpr int staged_row(int k) {
  return (k & ~15) | (k & 8) | ((k & 1) << 2) | ((k >> 1) & 3);
}

static_assert(staged_row(0) == 0 && staged_row(1) == 4 && staged_row(2) == 1 && staged_row(9) == 12
                  && staged_row(15) == 15 && staged_row(47) == 47,
              "a step's places a bijection on its rows");

//: A READ SLOT'S STAGED ROW `m`'S TURN: its bytes' 16-byte pieces exchanged in pairs (an XOR of the offset) where `m`'s bit 2 is set, so the readout's
//: 8 rows of a load (`g`, its banks `8 g` apart at the 288-byte pitch) meet on no bank -- see docs/internals/carry/carry_form.md#access
__host__ __device__ constexpr int staged_turn(int m) { return (m & 4) << 2; }

static_assert(staged_turn(3) == 0 && staged_turn(4) == 16 && staged_turn(13) == 16
                  && kStagedRow % 32 == 0,
              "a turn exchanges a row's pieces within it");
//: FIXED by the step's operand: the rows form starts on a 1,024-byte boundary, and so does every tenant
constexpr int kAlign = 1024;

constexpr int align_up(int bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

//: A FOLD SLOT: 64 tokens' value lines (the step's B), their staged rows, the slot's word and its list (the supply's, 2 bytes a token)
constexpr int kFoldValues = kSlotTokens * kLineBytes;
constexpr int kFoldStagedAt = kFoldValues, kFoldWordAt = kFoldStagedAt + kSlotTokens * kStagedRow;
constexpr int kFoldListAt = kFoldWordAt + 16;
constexpr int kFoldSlot = align_up(kFoldListAt + 2 * kSlotTokens);
//: A READ SLOT: 64 readers' staged rows, their places (2 bytes each) and the slot's word
constexpr int kReadPlacesAt = kSlotTokens * kStagedRow,
              kReadWordAt = kReadPlacesAt + 2 * kSlotTokens;
constexpr int kReadSlot = align_up(kReadWordAt + 16);
//: THE IMAGE: the box's state, a 128-byte row a leaf in the readout's order, and its den plane, a step's 16 leaves by the den step's 8 columns
constexpr int kImageRows = kBoxLeaves * kLineBytes;
constexpr int kDenPlane = kBoxLeaves * kDenColumns * 2;
//: the den plane as the den step's K-major B: a k-step's 16 leaves 256 bytes, its leaves 8 on 128 bytes on, column 0 a leaf's den, 2 bytes a leaf
constexpr int kDenStep = kStepK * kDenColumns * 2, kDenCore = kDenStep / 2;
//: THE CTA'S SHARED MEMORY, one block of tenants at these offsets from a 1,024-byte boundary -- see docs/internals/carry/carry_form.md#smem
constexpr int kSlots = ce::kSlots;
constexpr int kFoldRingsAt = 0, kReadRingAt = kFoldRingsAt + kFolds * kSlots * kFoldSlot;
constexpr int kImageAt = kReadRingAt + kSlots * kReadSlot, kDenAt = kImageAt + kImageRows;
//: A SUPPLY WARP'S WORD BLOCK, on a 2,048-byte boundary: two heads' prefetched range words, then its WORDS TABLE, 32 bytes a masked level, and
//: their count -- see docs/internals/carry/carry_supply.md#words
constexpr int kWordHead = kLevels * 32 * 4, kWordEntry = 32, kWordsTableAt = 2 * kWordHead;
constexpr int kWordBlock = 2048, kWordsBufAt = kDenAt + kDenPlane;
static_assert(kWordsTableAt + kLevels * kWordEntry + 4 <= kWordBlock,
              "a word block holds its table");
//: A SUPPLY WARP'S LEVEL TABLE, a level's 64 bytes at these offsets, its entry 80 bytes on -- see docs/internals/carry/carry_supply.md#table
constexpr int kScalesAt = 8, kFactsAt = 16, kRowsBaseAt = 40, kWordsBaseAt = 48, kPlaceAt = 56,
              kRankAt = 72;
constexpr int kLevelCopyBytes = 80, kTablesAt = kWordsBufAt + (kFolds + 1) * kWordBlock;
constexpr int kTenants = align_up(kTablesAt + (kFolds + 1) * kLevels * kLevelCopyBytes);
//: A FOLD'S FACTS, 160 bytes a fold in the readout ring's word block past its supply's words -- see docs/internals/carry/carry_fold.md#facts
constexpr int kWordBlockUsed = kWordsTableAt + kLevels * kWordEntry + 4;
constexpr int kFoldFactsAt = kWordsBufAt + kReadRole * kWordBlock + 1280, kFoldFacts = 160;
constexpr int kBlockPlaces = 0, kLanePlaces = 16, kTileShift = 144;
static_assert(kWordBlockUsed <= 1280 && 1280 + kFolds * kFoldFacts <= kWordBlock,
              "the folds' facts lie in the read ring's word block past its supply's words");

struct Barriers;
struct Tenants;
template <class Bt>
using Smem = SmemLayout<Bt, 1, Fixed<Barriers, std::uint64_t, ce::kBarriers>,
                        Share<Tenants, std::uint8_t, kTenants + kAlign, 1>>;

//: the tenants' base, the reserved bytes' first 1,024-byte boundary
template <class Bt>
__device__ __forceinline__ ops::SmemAddr tenants() {
  const ops::SmemAddr at = ops::smem_addr(Smem<Bt>::template get<Tenants>());
  return (at + kAlign - 1) & ~static_cast<ops::SmemAddr>(kAlign - 1);
}

//: A SLOT'S WORD, what its supply tells its consumer beside the copies: the slot's listed count and whether it is its tile-window's last
struct SlotWord {
  int count;
  bool last;
};

__device__ __forceinline__ std::uint32_t slot_word(int count, bool last) {
  return static_cast<std::uint32_t>(count) | (last ? 0x10000u : 0u);
}

__device__ __forceinline__ SlotWord read_slot_word(ops::SmemAddr at) {
  const std::uint32_t w = ops::load_shared_u32(at);
  return {static_cast<int>(w & 0xFFFFu), (w & 0x10000u) != 0u};
}

//: FIXED by the instruction: named barrier 0 is the CTA's; the image's two edges the next, a fold's own (its facts before its first publish) the two
//: after -- see docs/internals/carry/carry_form.md#image
constexpr int kImageReadyId = 1, kImageReadId = 2, kFoldPlacesId = 3;
constexpr int kImageThreads = (kFolds + 1) * kGroup;

//: A SIDE'S TILING OF THE BOX: a tile's extent a level and the box's tiles along it, as log2 -- see docs/internals/carry/carry_form.md#place
struct Tiling {
  int bits[kLevels];
  int grid[kLevels];
  int stage[kLevels];
  int leaf_bits;
  int tiles;
};

//: A LEVEL'S BYTES IN A STAGED ROW: its tile's digits, at least a 4-byte word -- see docs/internals/carry/carry_form.md#slots
__device__ __forceinline__ int staged_bytes(int bits) { return bits < 2 ? 4 : 1 << bits; }

//: row `m` of a tiling's tile, its digit on level `l`: the tile's levels MSB-first, the levels after `l` its low bits
__device__ __forceinline__ int tile_digit(const Tiling& t, int m, int l) {
  int below = 0;
#pragma unroll
  for (int k = 0; k < kLevels; ++k) below += k > l ? t.bits[k] : 0;
  return (m >> below) & ((1 << t.bits[l]) - 1);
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

//: the CTA's place from its index and the plan (the grid's x its box, y its write head, z its batch) -- see docs/internals/carry/carry_form.md#place
__device__ __forceinline__ Place place_of(const ce::CarryArgs& a, const ce::Read& r) {
  Place p{};
  p.head = static_cast<int>(blockIdx.z) * a.write_heads + static_cast<int>(blockIdx.y);
  int box = static_cast<int>(blockIdx.x);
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

//: THE FOLDS' SHARE OF THE TILES (ruled 2026-11-29, the two fold warpgroups share one execution carve): a tile of two blocks or more is split by its blocks
//: between them, one list read by both from fold ring 0; a tile of one block alternates the tiles, each fold its own ring
struct FoldShare {
  int ring;
  int first_tile, tile_step;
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
  s.blocks = shared ? tile_blocks / 2 : 1;
  s.first_block = shared ? fold * s.blocks : 0;
  return s;
}

//: THE BARRIERS' WORDS: a ring's full barrier, a consumer's empty one (entry::barrier_at's)
__device__ __forceinline__ ops::SmemAddr full_of(ops::SmemAddr bars, int ring, int slot) {
  return ce::barrier_at(bars, 0, ring, slot);
}

__device__ __forceinline__ ops::SmemAddr empty_of(ops::SmemAddr bars, int consumer, int slot) {
  return ce::barrier_at(bars, 1, consumer, slot);
}

//: A RING'S TURN: its slot and the parity its barriers wait for, from the ring's count of fills
__device__ __forceinline__ int slot_of(int fill) { return fill & (kSlots - 1); }

__device__ __forceinline__ std::uint32_t parity_of(int fill) {
  return static_cast<std::uint32_t>(fill / kSlots) & 1u;
}

//: THE LIBRARY'S TRACER: nothing; told each slot a consumer thread takes (its count of slots taken before it) and, on the readout's threads, each window's image as it reads it -- see docs/internals/carry/carry_form.md#trace
struct NoTrace {
  __device__ __forceinline__ void slot(int /*role*/, int /*taken*/, const SlotWord& /*word*/,
                                       ops::SmemAddr /*at*/) {}

  __device__ __forceinline__ void image(int /*window*/, ops::SmemAddr /*image*/) {}
};

}  // namespace detail
}  // namespace carry
}  // namespace fsla
