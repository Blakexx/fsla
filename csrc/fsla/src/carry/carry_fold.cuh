// THE CARRY'S FOLDS, their device code -- docs/specs/kernels/carry-readout.md
// A fold warpgroup (docs/specs/kernels/carry-readout.md): its blocks of the box's state in its accumulators, each slot's coefficients
// expanded from the staged bytes into register A and stepped on the slot's value lines (B, the rows form), the den its A fragments' sum, and the
// image of its state published a window in the readout's order.
#pragma once

#include <cstddef>
#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_stamps.cuh"
#include "carry/carry_state.cuh"
#include "common/structure_switch.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"

namespace fsla {
namespace carry {
namespace detail {

//: THE FOLD'S STATE, a fold thread's accumulators for its blocks of the box and its rows' den, set aside before anything else (ruled 2026-11-25) -- see
//: docs/specs/kernels/carry.md
template <class F>
struct FoldState {
  float d[F::kFoldBlocks][F::kBlockAccumulators];
  float den[F::kFoldBlocks][2];
};

//: every accumulator held live where the steps' asynchronous writes would land, the den's where the CTA's slice computes it (`kDen`): what reads
//: them stands behind it
template <class F, bool kDen>
__device__ __forceinline__ void hold(FoldState<F>& s) {
  constexpr int kBlocks = F::kFoldBlocks, kAccumulators = F::kBlockAccumulators;
#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
    for (int i = 0; i < kAccumulators; ++i) ops::step_hold(s.d[b][i]);
    if constexpr (kDen) {
      ops::step_hold(s.den[b][0]);
      ops::step_hold(s.den[b][1]);
    }
  }
}

//: A FOLD THREAD'S FACTS FOR THE CALL, set once from the place: `kMB` its share's blocks a tile; its staged bytes' offsets in a slot (each under
//: 2^15), two levels a word (the even level in the low half), of its first block's row `g` and `g + 8` of the lane's first token's row; a second
//: block's rows are the first's 64 on, so its offsets move on the one level that holds a row's bit 6 (`alt`, its move in that level's half); its
//: scales' -- see docs/specs/kernels/carry-readout.md
template <class F, int kMB>
struct FoldLanes {
  static constexpr int kBlocks = kMB, kPairs = (F::kDepth + 1) / 2;
  std::uint32_t at[2][kPairs];
  std::uint32_t alt[kPairs];
  std::uint32_t scales;

  __device__ __forceinline__ std::uint32_t offset(int j, int r, int l) const {
    const std::uint32_t w = j == 0 ? at[r][l / 2] : at[r][l / 2] + alt[l / 2];
    return (l & 1) != 0 ? w >> 16 : w & 0xFFFFu;
  }
};

//: THE IMAGE'S ROW of fold tile `tile`'s row `m`: its leaf's place in the readout's order, the read tiles in their index's order and a tile's leaves
//: MSB-first -- see docs/specs/kernels/carry-readout.md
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

template <class F, int kMB>
__device__ __forceinline__ FoldLanes<F, kMB> fold_lanes(const Place& p, const FoldShare& share,
                                                        int thread) {
  static_assert(kMB <= 2, "a share of one or two blocks: the second's rows are the first's 64 on");
  const int lane = thread & (ops::kBallotLanes - 1);
  const int w = (thread / ops::kBallotLanes) & 3, g = lane >> 2, t = lane & 3;
  FoldLanes<F, kMB> f{};
  const int row = static_cast<int>(offsetof(FoldSlot<F>, staged)) + t * kStagedRow;
  f.scales = static_cast<std::uint32_t>(row + kStagedScalesField);
  const int m0 = share.first_block * kStepM + kWarpRows * w + g;
  constexpr int kDepth = F::kDepth;
#pragma unroll
  for (int l = 0; l < kDepth; ++l) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      f.at[r][l / 2] |= static_cast<std::uint32_t>(row + p.fold.stage[l]
                                                   + tile_digit(p.fold, m0 + kHalfRows * r, l))
                        << (16 * (l & 1));
    }
    //: the first block's rows hold bit 6 clear (its first block is even), so the second's digit is the first's plus that bit's
    f.alt[l / 2] |=
        static_cast<std::uint32_t>(tile_digit(p.fold, m0 + kStepM, l) - tile_digit(p.fold, m0, l))
        << (16 * (l & 1));
  }
  return f;
}

//: THE FOLD'S FACTS, written once before its first publish: a lane addresses row `lane % 16` of its warp's 16 in a publish, and a place is a
//: permutation of the leaf's bits, so its block's part (the fold's tile `b / kMB` and its share's block `b % kMB`, the first thread's) and its lane's
//: (a warp's first 16 lanes') are ORed; a tile's narrow levels' shift (its block's word) -- see docs/specs/kernels/carry-readout.md
//: a leaf's index in the state's order from its digit `digit(l)` a level: each declared level's digit times its stride
template <class Digit>
__device__ __forceinline__ std::uint32_t state_index(const ce::CarryArgs& a, const Digit& digit) {
  std::uint32_t leaf = 0;
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    leaf += l < a.levels ? static_cast<std::uint32_t>(digit(l) * a.leaf_stride[l]) : 0u;
  }
  return leaf;
}

template <class F, int kMB>
__device__ __forceinline__ void fold_facts(const ce::CarryArgs& a, const Place& p,
                                           const FoldShare& share, ops::SmemAddr facts,
                                           int thread) {
  const int in_group = thread & (kGroup - 1), lane = in_group & 31;
  const int w = in_group / ops::kBallotLanes;
  if (lane < kWarpRows) {
    const int m = kWarpRows * w + lane;
    ops::store_shared_u16(
        facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, lane_place) + 2 * m),
        static_cast<std::uint16_t>(image_place(p, 0, m)));
    ops::store_shared_u32(
        facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, row_leaf) + 4 * m),
        state_index(a, [&](int l) { return tile_digit(p.fold, m, l); }));
  }
  if (in_group != 0) return;
#pragma unroll 1
  for (int b = 0; b < F::kFoldBlocks; ++b) {
    const int tile = share.first_tile + (b / kMB) * share.tile_step;
    std::uint32_t shift = 0;
#pragma unroll
    for (int l = 0; l < kLevels; ++l) {
      const int low = p.fold.bits[l] < 2 ? (p.first[l] + tile_origin(p.fold, tile, l)) & 3 : 0;
      shift |= static_cast<std::uint32_t>(low) << (8 * l);
    }
    ops::store_shared_u32(
        facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, block_place) + 4 * b),
        image_place(p, tile, (share.first_block + b % kMB) * kStepM));
    ops::store_shared_u32(
        facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, tile_shift) + 4 * b), shift);
    const int first = (share.first_block + b % kMB) * kStepM;
    ops::store_shared_u32(
        facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, block_leaf) + 4 * b),
        state_index(a, [&](int l) {
          return p.first[l] + tile_origin(p.fold, tile, l) + tile_digit(p.fold, first, l);
        }));
  }
}

//: THE OFFSETS MOVED BY A TILE'S NARROW LEVELS' SHIFT, `sign` 1 onto it or -1 off it (a level of under 4 digits is staged from the word that holds
//: its tile's digits, its first digit's byte in it, a byte a level of `shift`); no half passes 2^16
template <class F, int kMB>
__device__ __forceinline__ void shift_by(FoldLanes<F, kMB>& f, std::uint32_t shift, int sign) {
  constexpr int kPairs = FoldLanes<F, kMB>::kPairs;
#pragma unroll
  for (int q = 0; q < kPairs; ++q) {
    std::uint32_t by = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int l = 2 * q + i;
      by |= l < F::kDepth ? ((shift >> (8 * l)) & 3u) << (16 * i) : 0u;
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) f.at[r][q] = sign > 0 ? f.at[r][q] + by : f.at[r][q] - by;
  }
}

//: A TOKEN'S FACTOR, its levels' fp32 scales in its staged row multiplied and the digits' `unit` (`CarryArgs::unit`) once, so a coefficient is in its
//: operands' units (docs/specs/kernels/carry.md#expansion-form)
template <int kDepth>
__device__ __forceinline__ float scales_product(ops::SmemAddr at, float unit) {
  if constexpr (kDepth == 1) {
    return ops::load_shared_f32(at) * unit;
  } else if constexpr (kDepth == 2) {
    const uint2 s = ops::load_shared_u64(at);
    return (__uint_as_float(s.x) * __uint_as_float(s.y)) * unit;
  } else if constexpr (kDepth == 3) {
    //: three scales, two loads: no fourth register held for a word no level fills
    const uint2 s = ops::load_shared_u64(at);
    const float hi = ops::load_shared_f32(at + 8);
    return ((__uint_as_float(s.x) * __uint_as_float(s.y)) * hi) * unit;
  } else {
    const uint4 s = ops::load_shared_u128(at);
    return ((__uint_as_float(s.x) * __uint_as_float(s.y))
            * (__uint_as_float(s.z) * __uint_as_float(s.w)))
           * unit;
  }
}

//: A COEFFICIENT FROM ITS BYTES' PAIRS (docs/specs/kernels/carry.md, the expansion): the bytes multiplied in pairs as integers (`pair`, each under
//: 2^16; a lone last byte a pair of its own), the first pair's float times the scales' product `s` in one rounding (`bias` is `-2^23 s`), the
//: second pair's float multiplied in -- one form at every depth
template <int kDepth>
__device__ __forceinline__ float coefficient_of(const std::uint32_t (&pair)[(kDepth + 1) / 2],
                                                float s, float bias) {
  float v = fmaf(__uint_as_float(pair[0] + kMagicBits), s, bias);
  if constexpr (kDepth >= 3) v *= __uint_as_float(pair[1] + kMagicBits) - kMagic;
  return v;
}

//: the pairs of a coefficient's bytes `byte(l)`, a level at a time
template <int kDepth, class Byte>
__device__ __forceinline__ float coefficient(const Byte& byte, float s, float bias) {
  std::uint32_t pair[(kDepth + 1) / 2];
#pragma unroll
  for (int l = 0; l < kDepth; ++l) pair[l / 2] = (l & 1) != 0 ? pair[l / 2] * byte(l) : byte(l);
  return coefficient_of<kDepth>(pair, s, bias);
}

//: A STEP'S REGISTER A, a fold thread's 8 coefficients of share block `j` at step `step` of the slot at `slot`, narrowed to bf16 -- see
//: docs/specs/kernels/carry-readout.md
template <class F, int kMB>
__device__ __forceinline__ void expand(const FoldLanes<F, kMB>& f, ops::SmemAddr slot, int step,
                                       int j, float unit, std::uint32_t (&a)[4]) {
  float v[2][4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    //: token `2 t + q % 2 + 8 (q / 2)` of the step: `staged_row`'s row `16 step + 4 q + t`, the lane's `t` in its offsets
    const ops::SmemAddr row =
        slot + static_cast<ops::SmemAddr>((kStepK * step + 4 * q) * kStagedRow);
    const float s = scales_product<F::kDepth>(row + f.scales, unit);
    const float bias = -kMagic * s;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const auto byte = [&](int l) { return ops::load_shared_u8(row + f.offset(j, r, l)); };
      v[r][q] = coefficient<F::kDepth>(byte, s, bias);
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

//: AN ISSUE on block `kB` of the fold's state: its fence, its step (N the share's channels), its commit, its den where the CTA's slice computes it
//: (`kDen`, slice 0's) -- one member of `issue_on`'s uniform switch, so no accumulator is indexed at run time and no step's edge stands outside
//: its case (a fence outside it, ptxas inserts its own and serializes: C7519)
template <class F, int kB, bool kDen>
__device__ __forceinline__ void issue_at(FoldState<F>& s, const std::uint32_t (&a)[4],
                                         std::uint64_t b) {
  ops::steps_fence();
  ops::step_ra_rows<F::kChannels>(s.d[kB], a, b, true);
  ops::steps_commit();
  if constexpr (kDen) den_add(s.den[kB], a);
}

template <class F, bool kDen>
__device__ __forceinline__ void issue_on(FoldState<F>& s, int block, const std::uint32_t (&a)[4],
                                         std::uint64_t b) {
  uniform_switch<F::kFoldBlocks>(block, [&](auto k) __attribute__((always_inline)) {
    issue_at<F, decltype(k)::value, kDen>(s, a, b);
  });
}

//: A FOLD SLOT'S STEPS: the slot's listed tokens' steps (its count to 16, the pads' coefficients zero), each of the share's `kMB` blocks of the tile
//: (the fold's `block` on), A a ring of two -- an issue's A written after the wait that retires the issue before it -- see
//: docs/specs/kernels/carry-readout.md
template <class F, int kMB, bool kDen>
__device__ __forceinline__ void fold_slot(FoldState<F>& s, const FoldLanes<F, kMB>& f, int block,
                                          ops::SmemAddr slot, const SlotWord& word, float unit) {
  const int issues = ((word.count + kStepK - 1) / kStepK) * kMB;
  if (issues == 0) return;
  std::uint32_t a[2][4];
  //: a step's value rows `kStepRowsBytes` on, its descriptor's address field that many 16-byte lines on (the field holds the slot's lines, under 2^14)
  const std::uint64_t values = ops::step_operand_rows<F::kChannels>(
      slot + static_cast<ops::SmemAddr>(offsetof(FoldSlot<F>, values)));
  expand(f, slot, 0, 0, unit, a[0]);
  constexpr int kMostIssues = (kSlotTokens / kStepK) * kMB;
#pragma unroll
  for (int i = 0; i < kMostIssues; ++i) {
    if (i >= issues) break;
    issue_on<F, kDen>(s, block + i % kMB, a[i & 1],
                      values + static_cast<std::uint64_t>((i / kMB) * (F::kStepRowsBytes / 16)));
    ops::steps_wait<1>();
    if (i + 1 < issues) expand(f, slot, (i + 1) / kMB, (i + 1) % kMB, unit, a[(i + 1) & 1]);
  }
  ops::steps_wait<0>();
}

//: A BLOCK'S DEN: its rows' den reduced over the row's four threads and stored bf16 at the den plane by lanes 0 to 15
template <class F, int kB>
__device__ __forceinline__ void publish_den(const FoldState<F>& s, std::uint32_t place,
                                            ops::SmemAddr den, int lane) {
  float sum[2] = {s.den[kB][0], s.den[kB][1]};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    sum[r] += ops::lane_xor(sum[r], 1);
    sum[r] += ops::lane_xor(sum[r], 2);
  }
  //: lane `i` < 16 stores row `i`'s: row `i % 8`'s threads' first or second sum
  const int from = 4 * (lane & 7);
  const float lo = ops::lane_broadcast(sum[0], from), hi = ops::lane_broadcast(sum[1], from);
  const ops::SmemAddr at =
      den
      + static_cast<ops::SmemAddr>((place >> 4) * kDenStep + ((place >> 3) & 1u) * kDenCore
                                   + 2 * (place & 7u));
  ops::store_shared_u16_if(at, ops::pack_bf16x2(lane & 8 ? hi : lo, 0.0f) & 0xFFFFu, lane < 16);
}

//: A BLOCK'S IMAGE: its accumulators narrowed to bf16 and stored by matrix stores of four, a store a 16 channels, into its rows of the image (a
//: lane's row its `place`, the rows form's turn by its address), and its den where the CTA's slice computes it (`kDen`) -- see
//: docs/specs/kernels/carry-readout.md
template <class F, int kB, bool kDen>
__device__ __forceinline__ void publish_block(const FoldState<F>& s, std::uint32_t place,
                                              ops::SmemAddr image, ops::SmemAddr den, int lane) {
  //: the lane's row and its piece of a store's two: matrix `lane / 8`, pieces `2 q` and `2 q + 1` by the lane's fifth bit
  const ops::SmemAddr row =
      ops::step_row_piece<F::kChannels>(image + static_cast<ops::SmemAddr>(place * F::kLineBytes),
                                        static_cast<std::uint32_t>(lane >> 4));
  constexpr int kStores = F::kChannels / 16;
#pragma unroll
  for (int q = 0; q < kStores; ++q) {
    const float* d = s.d[kB] + 8 * q;
    ops::store_matrix_x4(row ^ static_cast<ops::SmemAddr>(q << 5), ops::pack_bf16x2(d[0], d[1]),
                         ops::pack_bf16x2(d[2], d[3]), ops::pack_bf16x2(d[4], d[5]),
                         ops::pack_bf16x2(d[6], d[7]));
  }
  if constexpr (kDen) publish_den<F, kB>(s, place, den, lane);
}

//: the blocks from `kB` on of a publish, those under `blocks`
template <class F, int kB, bool kDen>
__device__ __forceinline__ void publish_from(const FoldState<F>& s, ops::SmemAddr facts,
                                             std::uint32_t lane_place, ops::SmemAddr image,
                                             ops::SmemAddr den, int blocks, int lane) {
  if constexpr (kB < F::kFoldBlocks) {
    if (kB >= blocks) return;
    const std::uint32_t at = ops::load_shared_u32(
        facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, block_place) + 4 * kB));
    publish_block<F, kB, kDen>(s, at | lane_place, image, den, lane);
    publish_from<F, kB + 1, kDen>(s, facts, lane_place, image, den, blocks, lane);
  }
}

//: THE IMAGE: a fold warpgroup's `blocks` held blocks of the state as of the window's start, bf16, into the image's rows and den plane in the readout's
//: order, a block's rows its places' part ORed with the lane's
template <class F, bool kDen>
__device__ __forceinline__ void publish(const FoldState<F>& s, ops::SmemAddr facts, const Tiles& t,
                                        int blocks, int thread) {
  const int in_group = thread & (kGroup - 1);
  const std::uint32_t lane_place = ops::load_shared_u16(
      facts
      + static_cast<ops::SmemAddr>(
          offsetof(FoldFacts<F>, lane_place)
          + 2 * (kWarpRows * (in_group / ops::kBallotLanes) + (in_group & 15))));
  publish_from<F, 0, kDen>(s, facts, lane_place, image_of<F>(t), den_of<F>(t), blocks, thread & 31);
}

//: A FOLD WARPGROUP: a window at a time, its image published behind the readout's read of the window before, then its tiles' slots in order; its
//: den computed, published, loaded and stored where the CTA's slice is the head's first (`kDen`); its regions and waits on its probe (carry_stamps.cuh)
//: -- see docs/specs/kernels/carry-readout.md
template <class F, int kSlots, int kMB, bool kDen>
__device__ __forceinline__ void fold_blocks(const ce::CarryArgs& a, const Place& p,
                                            const FoldShare& share, int fold, int slice,
                                            const Tiles& t, int thread) {
  [[maybe_unused]] sites::Probe probe{stamp_at<F>(t, thread)};
  //: the lanes' facts and the fold's from the place first, the state after: the place's registers are free before the accumulators are set
  FSLA_CARRY_STAMP(probe.at(sites::begin(sites::kSetup)));
  FoldLanes<F, kMB> f = fold_lanes<F, kMB>(p, share, thread);
  const ops::SmemAddr facts = facts_of<F>(t, fold);
  fold_facts<F, kMB>(a, p, share, facts, thread);
  ops::rendezvous_group(kFoldPlacesId + fold, kGroup);
  FSLA_CARRY_STAMP(probe.at(sites::end(sites::kSetup), sites::begin(sites::kEntry)));
  //: THE STATE AT ENTRY: the box's blocks from the state's plane in a form that carries one, else zero (hopper-carry.md#entry-and-exit)
  FoldState<F> s{};
  if constexpr (F::kState)
    load_from<F, 0, kDen>(s, a, head_planes(a.state_in, a, p.head), facts, share.tiles * kMB, slice,
                          thread);
  hold<F, kDen>(s);
  FSLA_CARRY_STAMP(probe.at(sites::end(sites::kEntry)));

  const std::uint32_t ring = static_cast<std::uint32_t>(share.ring);
  int fill = 0;
#pragma unroll 1
  for (int w = 0; w < a.windows; ++w) {
    FSLA_CARRY_STAMP(probe.window(w, a.windows));
    if (w > 0) {
      FSLA_CARRY_STAMP(
          probe.at(sites::arrive(sites::kImageRead), sites::wait_begin(sites::kImageRead)));
      ops::rendezvous_group(kImageReadId, kImageThreads);
      FSLA_CARRY_STAMP(probe.after_barrier());
      FSLA_CARRY_STAMP(probe.at(sites::wait_end(sites::kImageRead)));
    }
    FSLA_CARRY_STAMP(probe.at(sites::begin(sites::kPublish)));
    publish<F, kDen>(s, facts, t, share.tiles * kMB, thread);
    //: the image the readout's steps read through their asynchronous proxy
    ops::publish_fence();
    ops::async_fence();
    ops::rendezvous_arrive(kImageReadyId, kImageThreads);
    FSLA_CARRY_STAMP(probe.at(sites::arrive(sites::kImageReady), sites::end(sites::kPublish)));

    //: a fold's slots a window, as its supply closes them: the tiles of its share with a live token, `kMB` blocks each, the slot's word naming
    //: its tile, the window's last saying so; a tile's narrow levels' shift onto the offsets at its first slot and off them after its last (none
    //: where every level is 4 digits or more)
    SlotWord word{};
    bool fresh = true;
    int block = 0;
    std::uint32_t moved = 0;
    do {
      const int slot = slot_of(fill, kSlots);
      const ops::SmemAddr at = slot_at<F>(t, share.ring, slot);
      FSLA_CARRY_STAMP(probe.at(sites::wait_begin(sites::kFull + ring)));
      ops::mbar_wait_suspended(full_of<F>(t, share.ring, slot), parity_of(fill, kSlots));
      FSLA_CARRY_STAMP(probe.at(sites::wait_end(sites::kFull + ring), sites::begin(sites::kSlot)));
      //: the value rows the copies landed, read by the steps' asynchronous proxy
      ops::async_fence();
      word = read_slot_word(at + word_in<F>(share.ring));
      if (word.tile != kNoTile) {
        if (fresh) {
          block = word.tile * kMB;
          moved = ops::load_shared_u32(
              facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, tile_shift) + 4 * block));
          if (moved != 0) shift_by(f, moved, 1);
        }
        fold_slot<F, kMB, kDen>(s, f, block, at, word, a.unit);
        if (word.last && moved != 0) shift_by(f, moved, -1);
        fresh = word.last;
      }
      ops::mbar_arrive(empty_of<F>(t, fold, slot));
      FSLA_CARRY_STAMP(probe.at(sites::arrive(sites::kEmpty + static_cast<std::uint32_t>(fold)),
                                sites::end(sites::kSlot)));
      ++fill;
    } while (!word.end);
    hold<F, kDen>(s);
  }
  //: THE STATE AT EXIT: what the box's blocks hold after the call's last window, stored into the state's plane in a form that carries one
  FSLA_CARRY_STAMP(probe.on = true);
  FSLA_CARRY_STAMP(probe.at(sites::begin(sites::kExit)));
  if constexpr (F::kState)
    store_from<F, 0, kDen>(s, a, head_planes(a.state_out, a, p.head), facts, share.tiles * kMB,
                           slice, thread);
  FSLA_CARRY_STAMP(probe.at(sites::end(sites::kExit)));
}

//: FIXED by the fold's compiled forms, no card's fact: the share's blocks a tile, one (two folds alternating tiles of one block) or two (a tile of four
//: split between them); the plan's cap holds a fold tile at their largest (`plan::kCarryFoldTileMost`)
constexpr int kFoldForms = 2;
//: THE LARGEST FOLD TILE THE FORMS HOLD, a share of two blocks a fold: the plan's fact (`kCarryFoldTileMost`)
static_assert(kFolds * kFoldForms * kStepM == plan::kCarryFoldTileMost,
              "the plan's largest fold tile is the fold's compiled forms' largest");

template <class F, int kSlots, bool kDen>
__device__ __forceinline__ void fold_role(const ce::CarryArgs& a, const Place& p, int fold,
                                          int slice, const Tiles& t, int thread) {
  const FoldShare share = fold_share(p.fold, fold);
  //: a share past two blocks, or a box past the fold's accumulators, takes the switch's trap
  const int form = share.tiles * share.blocks > F::kFoldBlocks || share.blocks > kFoldForms
                       ? kFoldForms
                       : share.blocks - 1;
  uniform_switch<kFoldForms>(form, [&](auto k) __attribute__((always_inline)) {
    fold_blocks<F, kSlots, decltype(k)::value + 1, kDen>(a, p, share, fold, slice, t, thread);
  });
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
