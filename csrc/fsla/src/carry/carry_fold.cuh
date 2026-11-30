// THE CARRY'S FOLDS, their device code -- docs/internals/carry/carry_fold.md
// A fold warpgroup (docs/architecture/hopper-carry.md#fold-operands): its blocks of the box's state in its accumulators, each slot's coefficients
// expanded from the staged bytes into register A and stepped on the slot's value lines (B, the rows form), the den its A fragments' sum, and the
// image of its state published a window in the readout's order.
#pragma once

#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "common/structure_switch.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"

namespace fsla {
namespace carry {
namespace detail {

//: THE FOLD'S STATE, a fold thread's accumulators for its blocks of the box and its rows' den, set aside before anything else (ruled 2026-11-25) -- see
//: docs/internals/carry/carry_kernel.md#registers
struct FoldState {
  float d[kFoldBlocks][kBlockAccumulators];
  float den[kFoldBlocks][2];
};

//: every accumulator held live where the steps' asynchronous writes would land: what reads them stands behind it
__device__ __forceinline__ void hold(FoldState& s) {
#pragma unroll
  for (int b = 0; b < kFoldBlocks; ++b) {
#pragma unroll
    for (int i = 0; i < kBlockAccumulators; ++i) ops::step_hold(s.d[b][i]);
    ops::step_hold(s.den[b][0]);
    ops::step_hold(s.den[b][1]);
  }
}

//: FIXED by the bytes' product: a value under 2^23 lies in the low bits of the float 2^23's pattern, so `2^23 + P` is one integer add of its bits
constexpr std::uint32_t kMagicBits = 0x4B000000u;
constexpr float kMagic = 8388608.0f;
//: FIXED by the step's A fragment: a thread's 16 rows' warp, its row `g` and `g + 8`, its tokens `2 t`, `2 t + 1`, `2 t + 8`, `2 t + 9`
constexpr int kWarpRows = 16, kHalfRows = 8, kStepRowsBytes = kStepK * kLineBytes;

//: A FOLD THREAD'S FACTS FOR THE CALL, set once from the place: `kMB` its share's blocks a tile, `kAlt` the level a second block's rows move on (its
//: rows the first's and 64 on: one level's digit holds that bit) -- see docs/internals/carry/carry_fold.md#lanes
template <int kDepth, int kMB, int kAlt>
struct FoldLanes {
  static constexpr int kBlocks = kMB, kLevelsOf = kDepth, kAltLevel = kAlt;
  //: its staged bytes' offsets in a slot (each under 2^15), two a word: the first block's row `r`'s level 0 in the low half, level 1 (depth 2) in
  //: the high, of the lane's first token's row
  std::uint32_t at[2];
  //: the second block's row 0 (low half) and row 1 (high) on level `kAlt` (its other levels' are the first's)
  std::uint32_t alt;
  //: the lane's first token's scales in a slot
  std::uint32_t scales;

  __device__ __forceinline__ std::uint32_t offset(int j, int r, int l) const {
    const std::uint32_t w = kMB > 1 && j == 1 && l == kAlt ? alt : at[r];
    const int half = kMB > 1 && j == 1 && l == kAlt ? r : l;
    return half == 0 ? w & 0xFFFFu : w >> 16;
  }
};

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

//: THE IMAGE'S ROW of fold tile `tile`'s row `m`: its leaf's place in the readout's order, the read tiles in their index's order and a tile's leaves
//: MSB-first -- see docs/internals/carry/carry_fold.md#image
__device__ __forceinline__ std::uint32_t image_place(const Place& p, int tile, int m) {
  int read_tile = 0, inner = 0;
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    const int x = tile_origin(p.fold, tile, l) + tile_digit(p.fold, m, l);
    read_tile = (read_tile << p.read.grid[l]) | (x >> p.read.bits[l]);
    inner = (inner << p.read.bits[l]) | (x & ((1 << p.read.bits[l]) - 1));
  }
  return static_cast<std::uint32_t>((read_tile << p.read.leaf_bits) | inner);
}

template <class Lanes>
__device__ __forceinline__ Lanes fold_lanes(const Place& p, const FoldShare& share) {
  constexpr int alt = Lanes::kAltLevel, kDepth = Lanes::kLevelsOf;
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  const int w = (static_cast<int>(threadIdx.x) / ops::kBallotLanes) & 3, g = lane >> 2,
            t = lane & 3;
  Lanes f{};
  const int row = kFoldStagedAt + t * kStagedRow;
  f.scales = static_cast<std::uint32_t>(row + kStagedScalesAt);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int m = share.first_block * kStepM + kWarpRows * w + g + kHalfRows * r;
#pragma unroll
    for (int l = 0; l < kDepth; ++l) {
      f.at[r] |= static_cast<std::uint32_t>(row + p.fold.stage[l] + tile_digit(p.fold, m, l))
                 << (16 * l);
    }
    f.alt |=
        static_cast<std::uint32_t>(row + p.fold.stage[alt] + tile_digit(p.fold, m + kStepM, alt))
        << (16 * r);
  }
  return f;
}

//: THE FOLD'S FACTS, written once before its first publish: a lane addresses row `lane % 16` of its warp's 16 in a publish, and a place is a
//: permutation of the leaf's bits, so its block's part (the fold's tile `b / kMB` and its share's block `b % kMB`, the first thread's) and its lane's
//: (a warp's first 16 lanes') are ORed; a tile's narrow levels' shift (its block's word) -- see docs/internals/carry/carry_fold.md#facts
template <int kMB>
__device__ __forceinline__ void fold_facts(const Place& p, const FoldShare& share,
                                           ops::SmemAddr facts) {
  const int thread = static_cast<int>(threadIdx.x) & (kGroup - 1), lane = thread & 31;
  const int w = thread / ops::kBallotLanes;
  if (lane < kWarpRows) {
    ops::store_shared_u16(
        facts + static_cast<ops::SmemAddr>(kLanePlaces + 2 * (kWarpRows * w + lane)),
        static_cast<std::uint16_t>(image_place(p, 0, kWarpRows * w + lane)));
  }
  if (thread != 0) return;
  std::uint32_t at[kFoldBlocks], shift[kFoldBlocks];
#pragma unroll
  for (int b = 0; b < kFoldBlocks; ++b) {
    const int tile = share.first_tile + (b / kMB) * share.tile_step;
    at[b] = image_place(p, tile, (share.first_block + b % kMB) * kStepM);
    shift[b] = 0;
#pragma unroll
    for (int l = 0; l < kLevels; ++l) {
      const int low = p.fold.bits[l] < 2 ? (p.first[l] + tile_origin(p.fold, tile, l)) & 3 : 0;
      shift[b] |= static_cast<std::uint32_t>(low) << (8 * l);
    }
  }
  ops::store_shared_u64(facts + kBlockPlaces, at[0], at[1]);
  ops::store_shared_u64(facts + kBlockPlaces + 8, at[2], at[3]);
  //: a tile's shift at its first block's word
  ops::store_shared_u64(facts + kTileShift, shift[0], shift[1]);
  ops::store_shared_u64(facts + kTileShift + 8, shift[2], shift[3]);
}

//: THE OFFSETS MOVED BY A TILE'S NARROW LEVELS' SHIFT, `sign` 1 onto it or -1 off it (a level of under 4 digits is staged from the word that holds
//: its tile's digits, its first digit's byte in it, a byte a level of `shift`)
template <class Lanes>
__device__ __forceinline__ void shift_by(Lanes& f, std::uint32_t shift, int sign) {
  constexpr int alt = Lanes::kAltLevel, kDepth = Lanes::kLevelsOf;
  //: a level's move in its half of each word: no half passes 2^16 (an offset and its move stay within the slot)
  std::uint32_t by = 0;
#pragma unroll
  for (int l = 0; l < kDepth; ++l) by |= ((shift >> (8 * l)) & 3u) << (16 * l);
  const std::uint32_t by_alt = ((shift >> (8 * alt)) & 3u) * 0x10001u;
  f.at[0] = sign > 0 ? f.at[0] + by : f.at[0] - by;
  f.at[1] = sign > 0 ? f.at[1] + by : f.at[1] - by;
  f.alt = sign > 0 ? f.alt + by_alt : f.alt - by_alt;
}

//: A STEP'S REGISTER A, a fold thread's 8 coefficients of share block `j` at step `step` of the slot at `slot`: a token's bytes on its rows' digits
//: multiplied (an integer under 2^23), times its scales' product in one rounding, narrowed to bf16 -- see docs/internals/carry/carry_fold.md#expand
template <class Lanes>
__device__ __forceinline__ void expand(const Lanes& f, ops::SmemAddr slot, int step, int j,
                                       std::uint32_t (&a)[4]) {
  constexpr int kDepth = Lanes::kLevelsOf;
  static_assert(kDepth == 1 || kDepth == 2,
                "depth 3 and 4: the bytes' product passes 2^23 (NOT BUILT)");
  float v[2][4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    //: token `2 t + q % 2 + 8 (q / 2)` of the step: `staged_row`'s row `16 step + 4 q + t`, the lane's `t` in its offsets
    const ops::SmemAddr row =
        slot + static_cast<ops::SmemAddr>((kStepK * step + 4 * q) * kStagedRow);
    float s;
    if constexpr (kDepth == 2) {
      const uint2 both = ops::load_shared_u64(row + f.scales);
      s = __uint_as_float(both.x) * __uint_as_float(both.y);
    } else {
      s = ops::load_shared_f32(row + f.scales);
    }
    const float bias = -kMagic * s;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      std::uint32_t bits = ops::load_shared_u8(row + f.offset(j, r, 0));
      if constexpr (kDepth == 2) {
        bits = bits * ops::load_shared_u8(row + f.offset(j, r, 1)) + kMagicBits;
      } else {
        bits += kMagicBits;
      }
      v[r][q] = fmaf(__uint_as_float(bits), s, bias);
    }
  }
  a[0] = ops::pack_bf16x2(v[0][0], v[0][1]);
  a[1] = ops::pack_bf16x2(v[1][0], v[1][1]);
  a[2] = ops::pack_bf16x2(v[0][2], v[0][3]);
  a[3] = ops::pack_bf16x2(v[1][2], v[1][3]);
}

//: THE DEN (ruled 2026-11-29: the fragment sum): a fold thread's sum of its A fragment's bf16 coefficients a row, `g`'s and `g + 8`'s
__device__ __forceinline__ void den_add(float (&den)[2], const std::uint32_t (&a)[4]) {
  den[0] += (ops::pair_lo(a[0]) + ops::pair_hi(a[0])) + (ops::pair_lo(a[2]) + ops::pair_hi(a[2]));
  den[1] += (ops::pair_lo(a[1]) + ops::pair_hi(a[1])) + (ops::pair_lo(a[3]) + ops::pair_hi(a[3]));
}

//: AN ISSUE on block `kB` of the fold's state: its fence, its step, its commit, its den -- one member of `issue_on`'s uniform switch, so no accumulator is
//: indexed at run time and no step's edge stands outside its case (a fence outside it, ptxas inserts its own and serializes: C7519)
template <int kB>
__device__ __forceinline__ void issue_at(FoldState& s, const std::uint32_t (&a)[4],
                                         std::uint64_t b) {
  ops::steps_fence();
  ops::step_ra_rows(s.d[kB], a, b, true);
  ops::steps_commit();
  den_add(s.den[kB], a);
}

__device__ __forceinline__ void issue_on(FoldState& s, int block, const std::uint32_t (&a)[4],
                                         std::uint64_t b) {
  uniform_switch<kFoldBlocks>(
      block, [&](auto k) __attribute__((always_inline)) { issue_at<decltype(k)::value>(s, a, b); });
}

//: A FOLD SLOT'S STEPS: the slot's listed tokens' steps (its count to 16, the pads' coefficients zero), each of the share's `kMB` blocks of the tile
//: (the fold's `block` on), A a ring of two -- an issue's A written after the wait that retires the issue before it -- see
//: docs/internals/carry/carry_fold.md#steps
template <class Lanes>
__device__ __forceinline__ void fold_slot(FoldState& s, const Lanes& f, int block,
                                          ops::SmemAddr slot, const SlotWord& word) {
  constexpr int kMB = Lanes::kBlocks;
  const int issues = ((word.count + kStepK - 1) / kStepK) * kMB;
  if (issues == 0) return;
  std::uint32_t a[2][4];
  //: a step's value rows 2,048 bytes on, its descriptor's address field 128 lines on (the field holds the slot's 16-byte lines, under 2^14)
  const std::uint64_t values = ops::step_operand_rows(slot);
  expand(f, slot, 0, 0, a[0]);
  constexpr int kMostIssues = (kSlotTokens / kStepK) * kMB;
#pragma unroll
  for (int i = 0; i < kMostIssues; ++i) {
    if (i >= issues) break;
    issue_on(s, block + i % kMB, a[i & 1],
             values + static_cast<std::uint64_t>((i / kMB) * (kStepRowsBytes / 16)));
    ops::steps_wait<1>();
    if (i + 1 < issues) expand(f, slot, (i + 1) / kMB, (i + 1) % kMB, a[(i + 1) & 1]);
  }
  ops::steps_wait<0>();
}

//: A BLOCK'S IMAGE: its accumulators narrowed to bf16 and stored by four matrix stores into its rows of the image (a lane's row its `place`, the
//: rows form's turn by the place's low bits), and its rows' den reduced over the row's four threads and stored bf16 at the den plane by lanes 0 to
//: 15 -- see docs/internals/carry/carry_fold.md#image
template <int kB>
__device__ __forceinline__ void publish_block(const FoldState& s, std::uint32_t place,
                                              ops::SmemAddr image, ops::SmemAddr den) {
  const int lane = static_cast<int>(threadIdx.x) & (ops::kBallotLanes - 1);
  //: the lane's row and its piece of a store's two: matrix `lane / 8`, pieces `2 q` and `2 q + 1` by the lane's fifth bit
  const ops::SmemAddr row =
      image
      + static_cast<ops::SmemAddr>(place * kLineBytes
                                   + ((static_cast<std::uint32_t>(lane >> 4) ^ (place & 7u)) << 4));
  constexpr int kStores = kChannels / 16;
#pragma unroll
  for (int q = 0; q < kStores; ++q) {
    const float* d = s.d[kB] + 8 * q;
    ops::store_matrix_x4(row ^ static_cast<ops::SmemAddr>(q << 5), ops::pack_bf16x2(d[0], d[1]),
                         ops::pack_bf16x2(d[2], d[3]), ops::pack_bf16x2(d[4], d[5]),
                         ops::pack_bf16x2(d[6], d[7]));
  }
  float sum[2] = {s.den[kB][0], s.den[kB][1]};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    sum[r] += __shfl_xor_sync(0xFFFFFFFFu, sum[r], 1);
    sum[r] += __shfl_xor_sync(0xFFFFFFFFu, sum[r], 2);
  }
  //: lane `i` < 16 stores row `i`'s: row `i % 8`'s threads' first or second sum
  const int from = 4 * (lane & 7);
  const float lo = __shfl_sync(0xFFFFFFFFu, sum[0], from),
              hi = __shfl_sync(0xFFFFFFFFu, sum[1], from);
  const ops::SmemAddr at =
      den
      + static_cast<ops::SmemAddr>((place >> 4) * kDenStep + ((place >> 3) & 1u) * kDenCore
                                   + 2 * (place & 7u));
  ops::store_shared_u16_if(at, ops::pack_bf16x2(lane & 8 ? hi : lo, 0.0f) & 0xFFFFu, lane < 16);
}

//: THE IMAGE: a fold warpgroup's blocks of the state as of the window's start, bf16, into the image's rows and den plane in the readout's order, a
//: block's rows its places' part ORed with the lane's
__device__ __forceinline__ void publish(const FoldState& s, ops::SmemAddr facts,
                                        ops::SmemAddr image, ops::SmemAddr den) {
  const int thread = static_cast<int>(threadIdx.x) & (kGroup - 1);
  const std::uint32_t lane_place = ops::load_shared_u16(
      facts
      + static_cast<ops::SmemAddr>(
          kLanePlaces + 2 * (kWarpRows * (thread / ops::kBallotLanes) + (thread & 15))));
  const uint4 at = ops::load_shared_u128(facts + kBlockPlaces);
  publish_block<0>(s, at.x | lane_place, image, den);
  publish_block<1>(s, at.y | lane_place, image, den);
  publish_block<2>(s, at.z | lane_place, image, den);
  publish_block<3>(s, at.w | lane_place, image, den);
}

//: A FOLD WARPGROUP: a window at a time, its image published behind the readout's read of the window before, then its tiles' slots in order -- see
//: docs/internals/carry/carry_fold.md#role
template <int kDepth, int kMB, int kAlt, class Tr>
__device__ __forceinline__ void fold_blocks(const ce::CarryArgs& a, const Place& p,
                                            const FoldShare& share, int fold, ops::SmemAddr base,
                                            ops::SmemAddr bars, Tr& tr) {
  //: the lanes' facts and the fold's from the place first, the state after: the place's registers are free before the accumulators are set
  using Lanes = FoldLanes<kDepth, kMB, kAlt>;
  Lanes f = fold_lanes<Lanes>(p, share);
  const ops::SmemAddr facts = base + static_cast<ops::SmemAddr>(kFoldFactsAt + kFoldFacts * fold);
  fold_facts<kMB>(p, share, facts);
  ops::rendezvous_group(kFoldPlacesId + fold, kGroup);
  FoldState s{};
  hold(s);

  const ops::SmemAddr ring =
      base + static_cast<ops::SmemAddr>(kFoldRingsAt + share.ring * kSlots * kFoldSlot);
  int fill = 0;
#pragma unroll 1
  for (int w = 0; w < a.windows; ++w) {
    if (w > 0) ops::rendezvous_group(kImageReadId, kImageThreads);
    publish(s, facts, base + kImageAt, base + kDenAt);
    //: the image the readout's steps read through their asynchronous proxy
    ops::publish_fence();
    ops::async_fence();
    ops::rendezvous_arrive(kImageReadyId, kImageThreads);

    //: a fold's tiles a window are its four blocks' over `kMB`: the box's 512 leaves are 8 blocks, half a fold's
#pragma unroll 1
    for (int block = 0; block < kFoldBlocks; block += kMB) {
      //: the tile's narrow levels' shift onto the offsets and, after its last slot, off them (none where every level is 4 digits or more)
      const ops::SmemAddr moved = facts + static_cast<ops::SmemAddr>(kTileShift + 4 * block);
      if (ops::load_shared_u32(moved) != 0) shift_by(f, ops::load_shared_u32(moved), 1);
      SlotWord word{};
      do {
        const int slot = slot_of(fill);
        const ops::SmemAddr at = ring + static_cast<ops::SmemAddr>(slot * kFoldSlot);
        ops::mbar_wait(full_of(bars, share.ring, slot), parity_of(fill));
        //: the value rows the copies landed, read by the steps' asynchronous proxy
        ops::async_fence();
        word = read_slot_word(at + kFoldWordAt);
        tr.slot(fold, fill, word, at);
        fold_slot(s, f, block, at, word);
        ops::mbar_arrive(empty_of(bars, fold, slot));
        ++fill;
      } while (!word.last);
      if (ops::load_shared_u32(moved) != 0) shift_by(f, ops::load_shared_u32(moved), -1);
    }
    hold(s);
  }
  //: NOT BUILT: the box's state stored at exit (hopper-carry.md#entry-and-exit)
}

//: the fold's share's blocks a tile, compiled: one (two folds alternating tiles of one block) or two (a tile of four split between them); the
//: plan's cap holds a fold tile at a fold's 256 leaves (carry_work.h's `fold_cap`)
//: FIXED by the fold's compiled forms, no card's fact: one block a tile (0), two with the second's rows on level 1 (1) or level 0 (2)
constexpr int kFoldForms = 3;

template <int kDepth, class Tr>
__device__ __forceinline__ void fold_role(const ce::CarryArgs& a, const Place& p, int fold,
                                          ops::SmemAddr base, ops::SmemAddr bars, Tr& tr) {
  static_assert(kDepth == 2, "the second block's level: depth 2's (depth 1 and 3 and 4 NOT BUILT)");
  const FoldShare share = fold_share(p.fold, fold);
  //: a tile's row bit 6 is its inner level's digit's where that level holds more than 6 bits; a share past two blocks takes the trap
  const int form = share.blocks == 1   ? 0
                   : share.blocks == 2 ? (p.fold.bits[1] > 6 ? 1 : 2)
                                       : kFoldForms;
  uniform_switch<kFoldForms>(form, [&](auto f) __attribute__((always_inline)) {
    constexpr int kForm = decltype(f)::value;
    fold_blocks<kDepth, kForm == 0 ? 1 : 2, kForm == 1 ? 1 : 0>(a, p, share, fold, base, bars, tr);
  });
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
