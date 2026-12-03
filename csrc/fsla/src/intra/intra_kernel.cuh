// csrc/fsla/src/intra/intra_kernel.cuh -- THE INTRA'S CTA in FlashAttention-3's form: a producer warpgroup ringing each writer
// trip's pieces, two consumer warpgroups ping-ponging over them. see docs/specs/kernels/intra.md
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "common/smem_layout.cuh"
#include "common/structure_switch.cuh"
#include "plan/levels.h"

namespace fsla {
namespace intra {
namespace detail {

namespace ops = ::fsla::ops;

//: FIXED by the roles (docs/specs/kernels/intra.md#fa3): a warpgroup's threads, two consumer warpgroups, then the producer warpgroup
constexpr int kGroupThreads = 128;
//: FIXED by the roles: two consumer warpgroups ping-ponging (docs/specs/kernels/intra.md#fa3)
constexpr int kConsumers = 2;
constexpr int kConsumerThreads = kConsumers * kGroupThreads;
constexpr int kThreads = kConsumerThreads + kGroupThreads;
//: FIXED by the step and the format: an item's readers are `wgmma`'s m64, one row tile of the bundle
constexpr int kItemTokens = plan::kRowTileTokens;
//: FIXED by the design's start, no card's fact: the writers a trip, FlashAttention-3's causal tile at a head of at most 128 (a free axis,
//: docs/specs/kernels/intra.md#free-axes)
constexpr int kTripTokens = 128;
//: FIXED by the step: no step is wider than 64 columns, so a trip's level products are two halves of 64 writers, a row tile each
constexpr int kHalfTokens = 64;
constexpr int kHalves = kTripTokens / kHalfTokens;
static_assert(kHalfTokens == kItemTokens, "a half of a trip is one row tile of the writers");
//: FIXED by the design's start, no card's fact: the producer's registers a thread after the trade, FlashAttention-3's at two consumer
//: warpgroups (a free axis)
constexpr int kProducerRegisters = 24;
//: FIXED by the ISA: the most registers a thread holds (255), by `setmaxnreg`'s eights
constexpr int kMostRegisters = 248;

//: THE REGISTER TRADE: a consumer thread's share of the card's file, what the producer leaves -- see docs/specs/kernels/intra.md#free-axes
template <class Bt, int CTAS>
struct Registers {
  static constexpr int kLeft =
      (Bt::kTraits.caps.regs_per_sm / CTAS - kGroupThreads * kProducerRegisters) / kConsumerThreads
      / 8 * 8;
  static constexpr int kConsumer = kLeft < kMostRegisters ? kLeft : kMostRegisters;
};

//: FIXED by the format (docs/specs/interface/bundle.md#tile-major): a block is 16 digits of a row tile's 64 tokens, a kilobyte; a level
//: at most 256 digits; a call at most four levels
constexpr int kBlockBytes = plan::kRowBlockBytes;
constexpr int kMostBlocks = 256 / plan::kRowBlockDigits;
//: FIXED by the contract: a call's levels, one to four
constexpr int kMaxLevels = 4;
//: FIXED by the integer step's K: a step reads two blocks
constexpr int kStepBlocks = 2;
//: AN ITEM'S READERS in shared memory: a level's whole row tile at its own place, the widest level's room
constexpr int kLevelRoom = kMostBlocks * kBlockBytes;
constexpr int kItemRoom = kMaxLevels * kLevelRoom;

//: A PIECE, what one ring slot holds: a chunk of a trip's level (`kChunkBlocks` blocks of both its row tiles) or a value chunk (a
//: slice's 64 channels over one half's 64 writers, as 8 bricks of 8 channels), each 8 KB -- see docs/specs/kernels/intra.md#ring
//: FIXED by the piece, no card's fact: a level chunk's blocks of each row tile
constexpr int kChunkBlocks = 4;
constexpr int kPieceBytes = kHalves * kChunkBlocks * kBlockBytes;
//: FIXED by the value step: a brick is a tensor copy's box, 8 channels of 64 writers, a line a writer's 8 channels
constexpr int kBrickChannels = 8;
constexpr int kBrickBytes = kHalfTokens * kBrickChannels * 2;
//: FIXED by the whole-width ruling (docs/specs/kernels/intra.md#whole-width): a slice is at most 64 channels, a call at most two
constexpr int kSliceChannels = 64;
//: FIXED by the whole-width ruling: a call's 128 channels at most are two slices
constexpr int kMaxSlices = 2;
static_assert(kSliceChannels / kBrickChannels * kBrickBytes == kPieceBytes,
              "a value chunk fills a piece as a level chunk does");
//: FIXED by the barriers' room: the most slots the ring holds, whatever the card leaves
constexpr int kMaxSlots = 16;
//: the most pieces one tensor-step window reads: a level's chunks, or a trip's value chunks
constexpr int kMostLevelChunks = kMostBlocks / kChunkBlocks;
constexpr int kMostValuePieces = kMaxSlices * kHalves;
//: a producer lane's writers a trip, a half's k16 value steps
constexpr int kLaneWriters = kTripTokens / 32;
constexpr int kHalfSteps = kHalfTokens / 16;
//: FIXED by the format: a level's width classes, 16 to 256 digits by doublings
constexpr int kWidthClasses = 5;
static_assert(1 << (kWidthClasses - 1) == kMostBlocks, "the widest class is the widest level");

//: FIXED by the den's step: the ones column is a brick of 16 writers' lines (every K step reads the same lines), channel 0 one
constexpr int kOnesBytes = 16 * kBrickChannels * 2;
//: the bf16 one
constexpr uint16_t kBf16One = 0x3f80u;

struct Bars;
struct Coef;
struct Ones;
struct Ring;

//: THE ITEMS' READERS: each consumer's item, every level's row tile at its own place (the widest level's room), held for the CTA
struct Readers {
  alignas(1024) uint8_t rows[kConsumers][kItemRoom];
};

//: THE CTA'S SHARED MEMORY on the build `Bt`, `CTAS` CTAs an SM, every allocation fixed at compile time: the barriers (a slot's full and empty,
//: the readers' one), each slot's writer factors, the den's ones, and one tile of what the card leaves, holding the items' readers and then
//: the ring's slots past the slack that puts the readers on their boundary -- see docs/rules/kernels/memory-layout.md#allocation-not-use
template <class Bt, int CTAS>
using Smem = SmemLayout<Bt, CTAS, Fixed<Bars, uint64_t, 2 * kMaxSlots + 1>,
                        Fixed<Coef, float, kMaxSlots * kTripTokens>,
                        Aligned<Ones, uint8_t, kOnesBytes, 128>, Rest<Ring, uint8_t>>;

//: FIXED by the readers' boundary, which keeps every slot after them on the tensor copies' 128 bytes
constexpr int kReadersAlign = alignof(Readers);
constexpr long long kHeld = static_cast<long long>(sizeof(Readers));
static_assert(kHeld % 128 == 0,
              "the ring's slots after the readers keep the tensor copies' boundary");

//: THE RING'S DEPTH: the slots the budget leaves past the readers and the slack (docs/rules/kernels/pipelines.md#depth)
template <class Bt, int CTAS>
constexpr int kFitSlots =
    static_cast<int>((Smem<Bt, CTAS>::template kCount<Ring> - kReadersAlign - kHeld)
                     / static_cast<long long>(kPieceBytes));
template <class Bt, int CTAS>
constexpr int kSlots = kFitSlots<Bt, CTAS> < kMaxSlots ? kFitSlots<Bt, CTAS> : kMaxSlots;

//: the bytes a launch reserves: the slack, the readers and the ring's slots
template <class Bt, int CTAS>
constexpr int kReserved = static_cast<int>(Smem<Bt, CTAS>::template reserved_to<Ring>(
    kReadersAlign + kHeld + kSlots<Bt, CTAS> * static_cast<long long>(kPieceBytes)));

//: A TENSOR MAP (the driver's `CUtensorMap`, encoded by the host): opaque to the device code
struct alignas(64) Map {
  unsigned long long bits[16];
};

//: THE LAUNCH'S ARGUMENTS, its one `__grid_constant__` parameter -- see docs/specs/kernels/intra.md
struct Args {
  //: the values {H_w d_v, T, B} bf16, in boxes {8, 64, 1}, past every edge zeros
  Map values;
  int batch, tokens, write_heads, group, levels, d_v;
  //: the windows, the pairs a window (a CTA's two items), the row tiles of a stream
  int windows, pairs, tiles;
  //: a level's blocks (its width over 16); the digits' unit, `kRowTop^-2` a level to the call's depth (docs/specs/kernels/intra.md#trip)
  int blocks[kMaxLevels];
  float unit;
  //: a level-side's rows over its heads, tile-major; the write side's scales, head-major
  const uint8_t* read_rows[kMaxLevels];
  const uint8_t* write_rows[kMaxLevels];
  const float* write_scales[kMaxLevels];
  //: the planes the carry adds into: `num` [B, T, H, d_v] and `den` [B, T, H], fp32
  float* num;
  float* den;
};

//: THE ENTRY'S INDICES, read once at the kernel's entry -- see docs/rules/style/cuda.md
struct Who {
  int tid, cta, head, batch;
};

//: THE LIBRARY'S TRACER: nothing
struct NoTrace {
  __device__ __forceinline__ void phase(int) {}

  __device__ __forceinline__ void begin(int) {}

  __device__ __forceinline__ void end(int) {}

  __device__ __forceinline__ void wait_begin(int) {}

  __device__ __forceinline__ void wait_end(int) {}

  __device__ __forceinline__ void named_end(int) {}

  __device__ __forceinline__ void arrive(int) {}

  __device__ __forceinline__ void issue(int) {}
};

//: a warp's phases, as its tracer names them
enum Site : int { kSiteLoad = 0, kSiteTrips, kSiteAdds };

//: the regions inside a phase: a trip, a consumer's level and its value steps, the producer's writer factors
enum Region : int { kRegionTrip = 0, kRegionLevel, kRegionValue, kRegionFactors };

//: what a warp waits on: the readers' and a slot's full barrier (copies landing), a slot's empty barrier (the consumers'
//: releases), a consumer's turn (the other's pass), its own steps
enum Wait : int { kWaitReaders = 0, kWaitFull, kWaitEmpty, kWaitTurn0, kWaitTurn1, kWaitSteps };

//: the producer's copies: the items' readers, a ring piece
enum Copy : int { kCopyReaders = 0, kCopyPiece };

//: A CTA'S PAIR: window `window`'s items `2 pair` and `2 pair + 1` (the window's items reader tile outer, read head inner), a consumer
//: warpgroup each, over the writer trips up to the later item's diagonal -- see docs/specs/kernels/intra.md#grid
struct Pair {
  int window, pair, trips;
  //: the window's first token, its row tiles that hold a token, its first row tile in a stream
  int start, tiles, first_tile;
};

//: an item of the window: its reader tile, its read head, whether it holds a token
struct Item {
  int tile, head;
  bool present;
};

//: CTA `cta`'s pair: the windows outer, a window's pairs longest first (the later pairs reach more writers)
__device__ __forceinline__ Pair pair_of(const Args& a, int window_tokens, int cta) {
  Pair p{};
  p.window = cta / a.pairs;
  p.pair = a.pairs - 1 - cta % a.pairs;
  p.start = p.window * window_tokens;
  const int left = a.tokens - p.start;
  const int held = left < window_tokens ? left : window_tokens;
  p.tiles = (held + kItemTokens - 1) / kItemTokens;
  p.first_tile = p.start / kItemTokens;
  return p;
}

//: item `k` of a window of `tiles` live row tiles at `group` read heads a write head
__device__ __forceinline__ Item item_of(int k, int group, int tiles) {
  return Item{k / group, k % group, k / group < tiles};
}

//: THE PAIR'S TRIPS: the writer trips up to the later present item's diagonal, the same for both consumers (an item past its own diagonal
//: is masked whole)
__device__ __forceinline__ int trips_of(const Item& first, const Item& second) {
  const int last = second.present ? second.tile : first.tile;
  return last * kItemTokens / kTripTokens + 1;
}

//: a level's chunks: its blocks in fours
__device__ __forceinline__ int chunks_of(int blocks) {
  return (blocks + kChunkBlocks - 1) / kChunkBlocks;
}

//: chunk `q`'s blocks of a level of `blocks`
__device__ __forceinline__ int chunk_blocks(int blocks, int q) {
  const int left = blocks - q * kChunkBlocks;
  return left < kChunkBlocks ? left : kChunkBlocks;
}

//: THE SLICES of a call at `CHANNELS` channels: their count, each one's channels (a second of none where there is one), its accumulators a
//: thread (the second's a placeholder of 4 where it is none) and its n8 groups
template <int CHANNELS>
struct Slices {
  static constexpr int kCount = (CHANNELS + kSliceChannels - 1) / kSliceChannels;
  static constexpr int kFirst = CHANNELS < kSliceChannels ? CHANNELS : kSliceChannels;
  static constexpr int kSecond = CHANNELS - kFirst;
  static constexpr int kFirstValues = kFirst / 2;
  static constexpr int kSecondValues = kSecond > 0 ? kSecond / 2 : 4;
  static constexpr int kFirstGroups = kFirst / 8;
  static constexpr int kSecondGroups = kSecond / 8;
};

//: the ring's slot of piece `i` and its barriers: a slot's FULL at `bars + 8 slot`, its EMPTY `kMaxSlots` on, the readers' last
struct Slots {
  ops::SmemAddr base, bars;
  int slots;

  __device__ __forceinline__ ops::SmemAddr slot(uint32_t i) const {
    return base + (i % slots) * static_cast<uint32_t>(kPieceBytes);
  }

  __device__ __forceinline__ ops::SmemAddr full(uint32_t i) const { return bars + 8 * (i % slots); }

  __device__ __forceinline__ ops::SmemAddr empty(uint32_t i) const {
    return bars + 8 * (kMaxSlots + i % slots);
  }

  __device__ __forceinline__ uint32_t phase(uint32_t i) const { return (i / slots) & 1u; }

  __device__ __forceinline__ ops::SmemAddr readers() const { return bars + 8 * (2 * kMaxSlots); }
};

//: a stream's row tile `tile` of a level of `blocks` in a side's rows: `(b heads + head) tiles + tile` tiles of `blocks` kilobytes
__device__ __forceinline__ const uint8_t* row_tile(const uint8_t* rows, long long stream, int tiles,
                                                   int tile, int blocks) {
  return rows + (stream * tiles + tile) * static_cast<long long>(blocks) * kBlockBytes;
}

//: THE PRODUCER, its warpgroup's warp 0: the items' readers once, then each trip's pieces into the ring behind their empty barriers, the
//: trip's writer factors `c(s)` formed once into its first value chunk's row -- see docs/specs/kernels/intra.md#trip
template <int CHANNELS, class Tr>
__device__ __forceinline__ void produce_role(const Args& a, const Who& who, const Pair& p,
                                             const Item first, const Item second, const Slots& ring,
                                             ops::SmemAddr readers, float* coef, int lane, Tr& tr) {
  tr.phase(kSiteLoad);
  constexpr int kSliceCount = Slices<CHANNELS>::kCount;
  const long long write_stream = static_cast<long long>(who.batch) * a.write_heads + who.head;

  //: THE READERS: each present item's row tile of every level, a bulk copy each, on the readers' barrier
  if (lane == 0) {
    uint32_t bytes = 0;
#pragma unroll 1
    for (int l = 0; l < a.levels; ++l)
      bytes += ((first.present ? 1u : 0u) + (second.present ? 1u : 0u)) * a.blocks[l] * kBlockBytes;
    ops::mbar_expect_bytes(ring.readers(), ops::ByteCount{bytes});
    const auto copy_item = [&](const Item& it, int c) {
      if (!it.present) return;
      const long long stream = write_stream * a.group + it.head;
#pragma unroll 1
      for (int l = 0; l < a.levels; ++l)
        ops::stage_bulk(
            readers + c * kItemRoom + l * kLevelRoom,
            row_tile(a.read_rows[l], stream, a.tiles, p.first_tile + it.tile, a.blocks[l]),
            ops::ByteCount{static_cast<uint32_t>(a.blocks[l] * kBlockBytes)}, ring.readers());
    };
    copy_item(first, 0);
    copy_item(second, 1);
  }
  tr.issue(kCopyReaders);

  const int stream_tiles = a.tiles;
  //: the write head's row of a level's write scales, head-major
  const long long scales_row = write_stream * a.tokens;
  uint32_t i = 0;
#pragma unroll 1
  for (int n = 0; n < p.trips; ++n) {
    tr.begin(kRegionTrip);
    const int tile0 = p.first_tile + kHalves * n;
    const bool second = tile0 + 1 < stream_tiles;
    const int lane_token = p.start + kTripTokens * n + lane;
    //: the call's last writer as an offset from the lane's first (below zero past the call's end)
    const int last = a.tokens - 1 - lane_token;
    //: the trip's writer factors `c(s)`, a lane's four writers: 1, or 0 past the call's tokens, then each level's scale multiplied in order
    float c[kLaneWriters];
#pragma unroll
    for (int k = 0; k < kLaneWriters; ++k) c[k] = 32 * k <= last ? 1.0f : 0.0f;

    //: the level chunks: a chunk's blocks of the trip's two row tiles, a bulk copy a tile; a level's four write scales loaded before its
    //: chunks are issued and multiplied after them, so the loads land under the issue and the consumers' level steps
#pragma unroll 1
    for (int l = 0; l < a.levels; ++l) {
      const int blocks = a.blocks[l];
      const float* const scales = a.write_scales[l] + scales_row + lane_token;
      float x[kLaneWriters];
#pragma unroll
      for (int k = 0; k < kLaneWriters; ++k) x[k] = 32 * k <= last ? __ldg(scales + 32 * k) : 1.0f;
#pragma unroll 1
      for (int q = 0; q < chunks_of(blocks); ++q, ++i) {
        if (i >= static_cast<uint32_t>(ring.slots)) {
          tr.wait_begin(kWaitEmpty);
          ops::mbar_wait(ring.empty(i), ring.phase(i) ^ 1u);
          tr.wait_end(kWaitEmpty);
        }
        if (lane == 0) {
          const uint32_t nb = static_cast<uint32_t>(chunk_blocks(blocks, q));
          ops::mbar_expect_bytes(ring.full(i),
                                 ops::ByteCount{(second ? 2u : 1u) * nb * kBlockBytes});
#pragma unroll 1
          for (int h = 0; h < (second ? 2 : 1); ++h)
            ops::stage_bulk(ring.slot(i) + h * nb * kBlockBytes,
                            row_tile(a.write_rows[l], write_stream, stream_tiles, tile0 + h, blocks)
                                + q * kChunkBlocks * kBlockBytes,
                            ops::ByteCount{nb * kBlockBytes}, ring.full(i));
        }
        tr.issue(kCopyPiece);
      }
#pragma unroll
      for (int k = 0; k < kLaneWriters; ++k) c[k] *= x[k];
    }

    //: the factors' row: formed into the first value chunk's slot below
    tr.begin(kRegionFactors);

    //: the value chunks: a slice's bricks over a half's writers, tensor copies past the call's edges zeros; the first carries `c(s)`
#pragma unroll
    for (int s = 0; s < kSliceCount; ++s)
#pragma unroll
      for (int h = 0; h < kHalves; ++h, ++i) {
        if (i >= static_cast<uint32_t>(ring.slots)) {
          tr.wait_begin(kWaitEmpty);
          ops::mbar_wait(ring.empty(i), ring.phase(i) ^ 1u);
          tr.wait_end(kWaitEmpty);
        }
        if (s == 0 && h == 0) {
          float* const row = coef + (i % ring.slots) * kTripTokens;
#pragma unroll
          for (int k = 0; k < kLaneWriters; ++k) row[lane + 32 * k] = c[k];
          //: the row's stores before the slot's arrival (the arrival the consumers' wait reads them behind)
          ops::async_fence();
          ops::warp_sync();
          tr.end(kRegionFactors);
        }
        if (lane == 0) {
          //: THE HBM EDGE: the slice's bricks the head's `d_v` covers (`d_v` whole bricks); the tile's past it never copied, their columns
          //: never added (two-contracts.md#true-d-v)
          const int tile = (s == 0 ? (CHANNELS < kSliceChannels ? CHANNELS : kSliceChannels)
                                   : CHANNELS - kSliceChannels)
                           / kBrickChannels;
          const int covered = (a.d_v - s * kSliceChannels) / kBrickChannels;
          const int bricks = covered < tile ? covered : tile;
          ops::mbar_expect_bytes(ring.full(i),
                                 ops::ByteCount{static_cast<uint32_t>(bricks * kBrickBytes)});
#pragma unroll 1
          for (int k = 0; k < bricks; ++k)
            ops::stage_box_3d(ring.slot(i) + k * kBrickBytes, &a.values,
                              who.head * a.d_v + s * kSliceChannels + k * kBrickChannels,
                              p.start + kTripTokens * n + h * kHalfTokens, who.batch, ring.full(i));
        }
        tr.issue(kCopyPiece);
      }
    tr.end(kRegionTrip);
  }
}

//: FIXED by the descriptor: its address field counts 16-byte lines; a K-major operand's next 16 digits a block on, its next 8 rows a line
//: of 8 tokens on; an M|N-major operand's next 8 writers 8 lines on, its next 8 channels a brick on
constexpr uint32_t kLine = 16;
constexpr uint32_t kBlockLines = kBlockBytes / kLine, kRowsLines = 8;
constexpr ops::StepLines kBlockStride{kBlockLines}, kRowsStride{kRowsLines};
constexpr uint32_t kWriterLines = 8, kBrickLines = kBrickBytes / kLine;
constexpr ops::StepLines kWriterStride{kWriterLines}, kBrickStride{kBrickLines};

//: THE PING-PONG (FlashAttention-3's scheduler barriers): consumer `me` issues its steps at its turn, then passes the turn on; named
//: barriers 1 and 2, the two consumers' threads -- see docs/specs/kernels/intra.md#fa3
struct Turns {
  int me;

  __device__ __forceinline__ void take() const { ops::rendezvous_group(1 + me, kConsumerThreads); }

  __device__ __forceinline__ void pass(bool last) const {
    //: the second consumer's last pass is not taken by anyone: it is not made
    if (!(me == 1 && last)) ops::rendezvous_arrive(2 - me, kConsumerThreads);
  }
};

//: an accumulator's place: n8 group `j`, row half `r`, column parity `e` (row `16 warp + g + 8 r`, column `8 j + 2 t + e`)
__device__ __forceinline__ constexpr int acc(int j, int r, int e) { return 4 * j + 2 * r + e; }

//: THE LEVEL PRODUCTS OF ONE LEVEL on a consumer: each chunk's integer steps, both halves, its full edge waited before its steps, one
//: commit group a level issued in the consumer's turn -- see docs/specs/kernels/intra.md#trip
template <class Tr>
__device__ __forceinline__ void level_steps(int (&g)[kHalves][32], ops::SmemAddr item_level,
                                            int blocks, const Slots& ring, uint32_t& i, Tr& tr) {
  ops::steps_fence();
  //: the level's width class, its blocks 1 to 16 by doublings: its chunks and each chunk's steps compiled straight
  uniform_switch<kWidthClasses>(
      ops::bit_count(static_cast<uint32_t>(blocks - 1)),
      [&](auto klass) __attribute__((always_inline)) {
        constexpr int kBlocks = 1 << decltype(klass)::value;
        constexpr int kNb = kBlocks < kChunkBlocks ? kBlocks : kChunkBlocks;
        constexpr int kSteps = (kNb + kStepBlocks - 1) / kStepBlocks;
        constexpr int kChunks = (kBlocks + kChunkBlocks - 1) / kChunkBlocks;
#pragma unroll
        for (int q = 0; q < kChunks; ++q) {
          tr.wait_begin(kWaitFull);
          ops::mbar_wait(ring.full(i + q), ring.phase(i + q));
          tr.wait_end(kWaitFull);
          const uint64_t a0 = ops::step_operand(item_level + q * kChunkBlocks * kBlockBytes,
                                                kBlockStride, kRowsStride);
          const uint64_t b0 = ops::step_operand(ring.slot(i + q), kBlockStride, kRowsStride);
      //: a chunk's steps, two blocks each (a lone block's second is the reader's zeroed pad), its halves a row tile apart
#pragma unroll
          for (int s = 0; s < kSteps; ++s)
#pragma unroll
            for (int h = 0; h < kHalves; ++h)
              ops::step_u8_n64(g[h], a0 + s * kStepBlocks * kBlockLines,
                               b0 + (h * kNb + s * kStepBlocks) * kBlockLines, q > 0 || s > 0);
        }
      });
  i += chunks_of(blocks);
  ops::steps_commit();
}

//: THE WEIGHT of a trip in place: the levels' products multiplied in fp32, times each writer's factor `c(s)`, zero where the writer is
//: after the reader, rounded to bf16 pairs as the value steps' A (`P` relaid in place) -- see docs/specs/kernels/intra.md#trip
__device__ __forceinline__ void weigh(const float (&w)[kHalves][32], const float* coef, int writer0,
                                      int reader0, bool diagonal, int t,
                                      uint32_t (&pa)[kTripTokens / 16][4]) {
#pragma unroll
  for (int h = 0; h < kHalves; ++h)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 c = *reinterpret_cast<const float2*>(coef + kHalfTokens * h + 8 * j + 2 * t);
      float x[2][2];
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int writer = writer0 + kHalfTokens * h + 8 * j + 2 * t + e,
                    reader = reader0 + 8 * r;
          const float v = w[h][acc(j, r, e)] * (e == 0 ? c.x : c.y);
          x[r][e] = diagonal && writer > reader ? 0.0f : v;
        }
      //: k16 step `4 h + j / 2`: words 0 and 1 its first eight writers' (rows g, g + 8), words 2 and 3 its next eight's
      const int k = 4 * h + j / 2, word = 2 * (j & 1);
      pa[k][word] = ops::pack_bf16x2(x[0][0], x[0][1]);
      pa[k][word + 1] = ops::pack_bf16x2(x[1][0], x[1][1]);
    }
}

//: THE VALUE STEPS of a trip: each value chunk's k16 steps for its slice, A the weight in registers, B the values' bricks; the den's ones
//: column beside the first slice -- see docs/specs/kernels/intra.md#den
template <int CHANNELS, class Tr>
__device__ __forceinline__ void value_steps(float (&o0)[Slices<CHANNELS>::kFirstValues],
                                            float (&o1)[Slices<CHANNELS>::kSecondValues],
                                            float (&den)[4],
                                            const uint32_t (&pa)[kTripTokens / 16][4],
                                            ops::SmemAddr ones, const Slots& ring, uint32_t& i,
                                            Tr& tr) {
  ops::steps_fence();
  const uint64_t one = ops::step_operand(ones, kWriterStride, kBrickStride);
#pragma unroll
  for (int h = 0; h < kHalves; ++h, ++i) {
    tr.wait_begin(kWaitFull);
    ops::mbar_wait(ring.full(i), ring.phase(i));
    tr.wait_end(kWaitFull);
    const uint64_t b0 = ops::step_operand(ring.slot(i), kWriterStride, kBrickStride);
#pragma unroll
    for (int k = 0; k < kHalfSteps; ++k) {
      ops::step_ra_mn<Slices<CHANNELS>::kFirst>(o0, pa[4 * h + k], b0 + k * 2 * kWriterLines, true);
      ops::step_ra_mn<kBrickChannels>(den, pa[4 * h + k], one, true);
    }
  }
  if constexpr (CHANNELS > kSliceChannels) {
#pragma unroll
    for (int h = 0; h < kHalves; ++h, ++i) {
      tr.wait_begin(kWaitFull);
      ops::mbar_wait(ring.full(i), ring.phase(i));
      tr.wait_end(kWaitFull);
      const uint64_t b0 = ops::step_operand(ring.slot(i), kWriterStride, kBrickStride);
#pragma unroll
      for (int k = 0; k < kHalfSteps; ++k)
        ops::step_ra_mn<Slices<CHANNELS>::kSecond>(o1, pa[4 * h + k], b0 + k * 2 * kWriterLines,
                                                   true);
    }
  }
  ops::steps_commit();
}

//: a consumer thread's release of pieces `[from, to)`, after its own wait on the steps that read them
template <class Tr>
__device__ __forceinline__ void release(const Slots& ring, uint32_t from, uint32_t to, Tr& tr) {
#pragma unroll 1
  for (uint32_t k = from; k < to; ++k) {
    ops::mbar_arrive(ring.empty(k));
    tr.arrive(kWaitEmpty);
  }
}

//: THE ADDS of an item's sums into the planes, a reader's row a thread pair of channels at a time, past the call's tokens none -- see
//: docs/specs/kernels/intra.md#same-plane
template <int CHANNELS>
__device__ __forceinline__ void add_sums(const Args& a, const Who& who, const Pair& p,
                                         const Item& it, int mine,
                                         const float (&o0)[Slices<CHANNELS>::kFirstValues],
                                         const float (&o1)[Slices<CHANNELS>::kSecondValues],
                                         const float (&den)[4]) {
  constexpr int kFirstGroups = Slices<CHANNELS>::kFirstGroups,
                kSecondGroups = Slices<CHANNELS>::kSecondGroups;
  //: THE HBM EDGE: a channel group is added where the head's `d_v` covers it, at stride `d_v`; the arm's tile is `d_v`'s 32-channel group,
  //: so the channels below its last group's first and one past are covered at compile time (two-contracts.md#true-d-v)
  constexpr int kSure = CHANNELS - 31;
  const int warp = mine / 32, g = (mine & 31) / 4, t = mine & 3;
  const int heads = a.write_heads * a.group, head = who.head * a.group + it.head;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int token = p.start + it.tile * kItemTokens + 16 * warp + g + 8 * r;
    const bool live = it.present && token < a.tokens;
    const long long row = (static_cast<long long>(who.batch) * a.tokens + token) * heads + head;
    float* const out = a.num + row * a.d_v + 2 * t;
#pragma unroll
    for (int j = 0; j < kFirstGroups; ++j)
      ops::red_global_add_v2_f32_if(out + 8 * j, o0[acc(j, r, 0)], o0[acc(j, r, 1)],
                                    live && (8 * j < kSure || 8 * j < a.d_v));
    if constexpr (CHANNELS > kSliceChannels) {
#pragma unroll
      for (int j = 0; j < kSecondGroups; ++j) {
        const int first = kSliceChannels + 8 * j;
        ops::red_global_add_v2_f32_if(out + first, o1[acc(j, r, 0)], o1[acc(j, r, 1)],
                                      live && (first < kSure || first < a.d_v));
      }
    }
    ops::red_global_add_f32_if(a.den + row, den[acc(0, r, 0)], live && t == 0);
  }
}

//: A CONSUMER WARPGROUP: its item's trips -- each level's products in its turn, the weight, the value steps in its turn -- then its
//: sums' adds -- see docs/specs/kernels/intra.md#trip
template <int CHANNELS, class Tr>
__device__ __forceinline__ void consume_role(const Args& a, const Who& who, const Pair& p,
                                             const Item& it, const Slots& ring,
                                             ops::SmemAddr item_readers, ops::SmemAddr ones,
                                             const float* coef, int me, int mine, Tr& tr) {
  constexpr int kFirstValues = Slices<CHANNELS>::kFirstValues,
                kSecondValues = Slices<CHANNELS>::kSecondValues;
  const Turns turns{me};
  const int warp = mine / 32, g = (mine & 31) / 4, t = mine & 3;
  float o0[Slices<CHANNELS>::kFirstValues], o1[Slices<CHANNELS>::kSecondValues], den[4];
#pragma unroll
  for (int v = 0; v < kFirstValues; ++v) o0[v] = 0.0f;
#pragma unroll
  for (int v = 0; v < kSecondValues; ++v) o1[v] = 0.0f;
#pragma unroll
  for (int v = 0; v < 4; ++v) den[v] = 0.0f;
  tr.wait_begin(kWaitReaders);
  ops::mbar_wait(ring.readers(), 0);
  tr.wait_end(kWaitReaders);
  tr.phase(kSiteTrips);
  //: the item's first reader in the window, this thread's rows `16 warp + g` and 8 on
  const int reader0 = it.tile * kItemTokens + 16 * warp + g;
  //: the turns' waits as the tracer names them: this consumer's turn, the other's
  const int my_turn = kWaitTurn0 + me, other_turn = kWaitTurn1 - me;
  //: the first turn is the first consumer's: the second passes it on once
  if (me == 1) {
    ops::rendezvous_arrive(1, kConsumerThreads);
    tr.arrive(other_turn);
  }
  //: a turn taken: this consumer's arrival at its own barrier, then its wait for the other's pass
  const auto take = [&]() __attribute__((always_inline)) {
    tr.arrive(my_turn);
    tr.wait_begin(my_turn);
    turns.take();
    tr.named_end(my_turn);
  };
  float w[kHalves][32];
#pragma unroll
  for (int h = 0; h < kHalves; ++h)
#pragma unroll
    for (int v = 0; v < 32; ++v) w[h][v] = 0.0f;
  uint32_t i = 0;
#pragma unroll 1
  for (int n = 0; n < p.trips; ++n) {
    tr.begin(kRegionTrip);
#pragma unroll 1
    for (int l = 0; l < a.levels; ++l) {
      tr.begin(kRegionLevel);
      int gl[kHalves][32];
      const uint32_t from = i;
      take();
      level_steps(gl, item_readers + l * kLevelRoom, a.blocks[l], ring, i, tr);
      turns.pass(false);
      tr.arrive(other_turn);
      tr.wait_begin(kWaitSteps);
      ops::steps_wait<0>();
      tr.wait_end(kWaitSteps);
      release(ring, from, i, tr);
#pragma unroll
      for (int h = 0; h < kHalves; ++h)
#pragma unroll
        for (int v = 0; v < 32; ++v) {
          ops::step_hold_int(gl[h][v]);
          const float f = static_cast<float>(gl[h][v]);
          w[h][v] = l == 0 ? f * a.unit : w[h][v] * f;
        }
      tr.end(kRegionLevel);
    }
    tr.begin(kRegionValue);
    //: the weight waits on the first value chunk, whose row holds the trip's writer factors
    tr.wait_begin(kWaitFull);
    ops::mbar_wait(ring.full(i), ring.phase(i));
    tr.wait_end(kWaitFull);
    uint32_t pa[kTripTokens / 16][4];
    const int writer0 = kTripTokens * n;
    weigh(w, coef + (i % ring.slots) * kTripTokens, writer0, reader0,
          writer0 + kTripTokens - 1 > it.tile * kItemTokens, t, pa);
    const uint32_t from = i;
    take();
    value_steps<CHANNELS>(o0, o1, den, pa, ones, ring, i, tr);
    const bool last = n == p.trips - 1;
    turns.pass(last);
    if (!(me == 1 && last)) tr.arrive(other_turn);
    tr.wait_begin(kWaitSteps);
    ops::steps_wait<0>();
    tr.wait_end(kWaitSteps);
    release(ring, from, i, tr);
    tr.end(kRegionValue);
    tr.end(kRegionTrip);
  }
#pragma unroll
  for (int v = 0; v < kFirstValues; ++v) ops::step_hold(o0[v]);
#pragma unroll
  for (int v = 0; v < kSecondValues; ++v) ops::step_hold(o1[v]);
#pragma unroll
  for (int v = 0; v < 4; ++v) ops::step_hold(den[v]);
  tr.phase(kSiteAdds);
  add_sums<CHANNELS>(a, who, p, it, mine, o0, o1, den);
}

//: ONE CTA at `WINDOW` and `CHANNELS`, its indices `who` the entry's: a pair of items of a window, a write head and a sequence -- see
//: docs/specs/kernels/intra.md
template <class Bt, int CTAS, int CHANNELS, int WINDOW, class Tr>
__device__ __forceinline__ void intra_cta(const Args& a, const Who& who, Tr& tr) {
  using S = Smem<Bt, CTAS>;
  constexpr int kDepth = kSlots<Bt, CTAS>;
  static_assert(kDepth >= kMostLevelChunks && kDepth >= kMostValuePieces,
                "the ring holds a level's chunks and a trip's value chunks on every card");
  static_assert(WINDOW % kTripTokens == 0, "a window is whole trips");
  const Pair base = pair_of(a, WINDOW, who.cta);
  const Item first = item_of(2 * base.pair, a.group, base.tiles);
  const Item second = item_of(2 * base.pair + 1, a.group, base.tiles);
  //: a pair past the window's last item: the CTA leaves at once, every thread
  if (!first.present) return;
  Pair p = base;
  p.trips = trips_of(first, second);
  const ops::SmemAddr bars = ops::smem_addr(S::template get<Bars>());
  const ops::SmemAddr readers = (ops::smem_addr(S::template get<Ring>()) + kReadersAlign - 1)
                                & ~static_cast<ops::SmemAddr>(kReadersAlign - 1);
  const ops::SmemAddr ones = ops::smem_addr(S::template get<Ones>());
  float* const coef = S::template get<Coef>();
  const Slots ring{readers + static_cast<ops::SmemAddr>(kHeld), bars, kDepth};

  //: THE SETUP: the barriers, the den's ones, a lone-block level's zeroed second block in each item's readers
  if (who.tid == 0) {
#pragma unroll 1
    for (int s = 0; s < kDepth; ++s) {
      ops::mbar_init(ring.full(s), 1);
      ops::mbar_init(ring.empty(s), kConsumerThreads);
    }
    ops::mbar_init(ring.readers(), 1);
  }
  if (who.tid < kOnesBytes / 4)
    ops::store_shared_u32(ones + 4 * who.tid,
                          (who.tid % (kBrickChannels / 2)) == 0 ? kBf16One : 0u);
#pragma unroll 1
  for (int k = who.tid; k < kConsumers * kMaxLevels * (kBlockBytes / 4); k += kThreads) {
    const int c = k / (kMaxLevels * (kBlockBytes / 4)), l = k / (kBlockBytes / 4) % kMaxLevels;
    if (l < a.levels && a.blocks[l] == 1)
      ops::store_shared_u32(
          readers + c * kItemRoom + l * kLevelRoom + kBlockBytes + 4 * (k % (kBlockBytes / 4)), 0u);
  }
  //: the barriers' and the zeros' stores seen by the copies' and the steps' proxy before any copy or step
  ops::async_fence();
  ops::rendezvous();
  //: the role as a vote: ptxas then knows each role's warps converged
  if (ops::lane_ballot(who.tid < kConsumerThreads) != 0u) {
    ops::registers_up<Registers<Bt, CTAS>::kConsumer>();
    const int me = ops::bit_count(ops::lane_ballot(who.tid >= kGroupThreads)) / 32;
    consume_role<CHANNELS>(
        a, who, p,
        Item{me == 0 ? first.tile : second.tile, me == 0 ? first.head : second.head,
             me == 0 ? first.present : second.present},
        ring, readers + me * kItemRoom, ones, coef, me, who.tid % kGroupThreads, tr);
  } else {
    ops::registers_down<kProducerRegisters>();
    if (ops::lane_ballot(who.tid < kConsumerThreads + 32) != 0u)
      produce_role<CHANNELS>(a, who, p, first, second, ring, readers, coef, who.tid & 31, tr);
  }
}

}  // namespace detail
}  // namespace intra
}  // namespace fsla
