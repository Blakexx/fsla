// THE CARRY'S READOUT, its device code -- docs/specs/kernels/carry-readout.md
// The readout warpgroup (docs/specs/kernels/carry-readout.md): a read slot's 64 readers' coefficients expanded from the staged bytes into
// register A and stepped on the image's rows (B) over the read tile's leaves and on its den plane, the sums added at the readers' output lines.
#pragma once

#include <cstddef>
#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_fold.cuh"
#include "carry/carry_stamps.cuh"
#include "carry/carry_supply.cuh"
#include "common/structure_switch.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"

namespace fsla {
namespace carry {
namespace detail {

//: THE READOUT'S STEP AT FORM `F`: its sums a thread and its step on the image's rows, N the share's channels -- see
//: docs/specs/kernels/carry-readout.md
template <class F>
struct ReadStep {
  static constexpr int kSums = F::kReadAccumulators;

  __device__ __forceinline__ static void step(float (&d)[kSums], const std::uint32_t (&a)[4],
                                              std::uint64_t b, bool add) {
    ops::step_ra_rows<F::kChannels>(d, a, b, add);
  }
};

//: THE READOUT'S SUMS, a block of 64 readers' channels and their den step's columns
template <class F>
struct ReadSums {
  float d[ReadStep<F>::kSums];
  float den[kDenAccumulators];
};

template <class F, bool kDen>
__device__ __forceinline__ void hold(ReadSums<F>& s) {
  constexpr int kSums = ReadStep<F>::kSums;
#pragma unroll
  for (int i = 0; i < kSums; ++i) ops::step_hold(s.d[i]);
  if constexpr (kDen) {
#pragma unroll
    for (int i = 0; i < kDenAccumulators; ++i) ops::step_hold(s.den[i]);
  }
}

//: A READ TILE AS A READOUT THREAD HOLDS IT: its first reader's staged row in a slot and that row's turn; a level's byte of the lane's first leaf
//: (`2 t`) of the tile's first k-step (its stage, the tile's narrow shift folded in), two levels a word; a level's digit's place in a leaf's index
//: (4 bits), its digits' mask (8 bits, from bit 4) and whether it holds a leaf's bit 0 (bit 12), two levels a word as the bytes are, so the
//: readout's 80 registers hold a word a pair of levels; the k-steps; the two steps' descriptors at the tile's first k-step -- see
//: docs/specs/kernels/carry-readout.md
template <class F>
struct ReadTile {
  static constexpr int kPairs = (F::kDepth + 1) / 2;
  std::uint32_t row, turn;
  std::uint32_t base[kPairs];
  std::uint32_t shape[kPairs];
  int steps;
  std::uint64_t image, den;

  __device__ __forceinline__ std::uint32_t base_of(int l) const {
    return (l & 1) != 0 ? base[l / 2] >> 16 : base[l / 2] & 0xFFFFu;
  }

  __device__ __forceinline__ std::uint32_t shape_of(int l) const {
    return (l & 1) != 0 ? shape[l / 2] >> 16 : shape[l / 2] & 0xFFFFu;
  }
};

//: THE READ SIDE'S TILING AS THE READOUT HOLDS IT FOR THE CALL, a word a level: its stage in a staged row (9 bits), its tile's bits (4), its
//: digit's place in a tile's leaf (4), its tiles' bits in the box (4) and their place in a tile's index (4), and its box's first digit's low two
//: bits (2); the tile's leaf bits -- what a tile's facts are formed from, the place's rest released
template <class F>
struct ReadPlan {
  std::uint32_t level[F::kDepth];
  int leaf_bits;
};

template <class F>
__device__ __forceinline__ ReadPlan<F> read_plan_of(const Place& p) {
  ReadPlan<F> r{};
  constexpr int kDepth = F::kDepth;
#pragma unroll
  for (int l = 0; l < kDepth; ++l) {
    int grid_below = 0;
#pragma unroll
    for (int k = 0; k < kLevels; ++k) grid_below += k > l ? p.read.grid[k] : 0;
    r.level[l] = static_cast<std::uint32_t>(p.read.stage[l] | p.read.bits[l] << 9
                                            | below_of(p.read, l) << 13 | p.read.grid[l] << 17
                                            | grid_below << 21 | (p.first[l] & 3) << 25);
  }
  r.leaf_bits = p.read.leaf_bits;
  return r;
}

//: A K-STEP'S LEAVES (a lane's `2 t + e`, `e` 0, 1, 8 or 9 on the k-step's first) share no bit with `2 t` or with the k-step's, so a level's digit of
//: a leaf is the sum of its digits of the three parts; a level of under 4 digits is staged from the word that holds its tile's, its first digit's
//: byte in it
template <class F>
__device__ __forceinline__ ReadTile<F> read_tile_of(const ReadPlan<F>& plan, int tile,
                                                    const Tiles& t, int thread) {
  const int in_group = thread & (kGroup - 1), lane = in_group & 31;
  const int m = kWarpRows * (in_group / 32) + (lane >> 2), two_t = 2 * (lane & 3);
  ReadTile<F> f{};
  f.row = static_cast<std::uint32_t>(m * kStagedRow);
  f.turn = static_cast<std::uint32_t>(staged_turn(m));
  constexpr int kDepth = F::kDepth;
#pragma unroll
  for (int l = 0; l < kDepth; ++l) {
    const int w = static_cast<int>(plan.level[l]);
    const int stage = w & 511, bits = (w >> 9) & 15, below = (w >> 13) & 15, grid = (w >> 17) & 15,
              grid_below = (w >> 21) & 15, low = (w >> 25) & 3;
    const int mask = (1 << bits) - 1;
    const int origin = ((tile >> grid_below) & ((1 << grid) - 1)) << bits;
    const int staged = stage + (bits < 2 ? (low + origin) & 3 : 0);
    f.base[l / 2] |= static_cast<std::uint32_t>(staged + ((two_t >> below) & mask))
                     << (16 * (l & 1));
    f.shape[l / 2] |=
        static_cast<std::uint32_t>(below | mask << 4 | (below == 0 && mask != 0 ? 1 << 12 : 0))
        << (16 * (l & 1));
  }
  f.steps = 1 << (plan.leaf_bits - 4);
  const int first = tile << plan.leaf_bits;
  f.image = ops::step_operand_rows<F::kChannels>(
      image_of<F>(t) + static_cast<ops::SmemAddr>(first * F::kLineBytes));
  //: the den plane K-major: a k-step's 8-leaf cores 128 bytes (8 lines) apart, the one core along N
  f.den = ops::step_operand(den_of<F>(t) + static_cast<ops::SmemAddr>((first / kStepK) * kDenStep),
                            ops::StepLines{kDenCore / 16}, ops::StepLines{kDenStep / 16});
  return f;
}

//: A READER'S SLOT FACTS, a thread's two readers' (rows `g`, `g + 8`): its factor and its bias
struct ReadFacts {
  float s[2], bias[2];
};

//: FIXED by the read slot: a thread's second reader is 8 staged rows on
constexpr int kSecondReader = kHalfRows * kStagedRow;

//: a reader's factor is the digits' `unit` alone, its scales left out of the sums (docs/specs/kernels/carry-readout.md#scales); a reader at or past
//: the slot's `count` (a pad the supply lists) zero, so its sums are zero
template <class F>
__device__ __forceinline__ ReadFacts read_facts(const ReadTile<F>& f, float unit, int count) {
  ReadFacts r{};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    r.s[k] = f.row + static_cast<std::uint32_t>(k * kSecondReader)
                     < static_cast<std::uint32_t>(count * kStagedRow)
                 ? unit
                 : 0.0f;
    r.bias[k] = -kMagic * r.s[k];
  }
  return r;
}

//: A K-STEP'S REGISTER A, a readout thread's 8 coefficients: its two readers by its leaves `k16 + 2 t + e` (`e` 0, 1, 8, 9), a reader's bytes on
//: each level's digit of the leaf as `coefficient`'s, narrowed to bf16. A half's leaves `e` and `e + 1` read one 2-byte word a level and reader:
//: the level that holds a leaf's bit 0 has their two bytes in it, every other level the one byte both share -- see
//: docs/specs/kernels/carry-readout.md
template <class F>
__device__ __forceinline__ void read_expand(const ReadTile<F>& f, const ReadFacts& r,
                                            ops::SmemAddr slot, int k16, std::uint32_t (&a)[4]) {
  constexpr int kPairs = (F::kDepth + 1) / 2;
  float v[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    //: reader `k`'s pairs of bytes of the half's leaf `8 h + i`, a level multiplied in as it is read
    std::uint32_t pair[2][2][kPairs];
    constexpr int kDepth = F::kDepth;
#pragma unroll
    for (int l = 0; l < kDepth; ++l) {
      const std::uint32_t d = f.shape_of(l);
      const std::uint32_t o =
          f.base_of(l)
          + ((static_cast<std::uint32_t>(k16 | (8 * h)) >> (d & 0xFu)) & ((d >> 4) & 0xFFu));
      const ops::SmemAddr at = slot + f.row + ((o & ~1u) ^ f.turn);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const std::uint32_t w =
            ops::load_shared_u16(at + static_cast<ops::SmemAddr>(k * kSecondReader));
        const std::uint32_t first = (o & 1u) != 0 ? w >> 8 : w & 0xFFu;
        const std::uint32_t byte[2] = {first, (d >> 12) != 0 ? w >> 8 : first};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          pair[k][i][l / 2] = (l & 1) != 0 ? pair[k][i][l / 2] * byte[i] : byte[i];
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v[k][2 * h + i] = coefficient_of<F::kDepth>(pair[k][i], r.s[k], r.bias[k]);
      }
    }
  }
  a[0] = ops::pack_bf16x2(v[0][0], v[0][1]);
  a[1] = ops::pack_bf16x2(v[1][0], v[1][1]);
  a[2] = ops::pack_bf16x2(v[0][2], v[0][3]);
  a[3] = ops::pack_bf16x2(v[1][2], v[1][3]);
}

//: AN ISSUE of k-step `k16 / 16`: its fence, the step on the image's rows and, where the CTA's slice computes the den (`kDen`), the den step on its
//: plane, one commit group
template <class F, bool kDen>
__device__ __forceinline__ void read_issue(ReadSums<F>& s, const std::uint32_t (&a)[4],
                                           const ReadTile<F>& f, int k16, bool add) {
  ops::steps_fence();
  ReadStep<F>::step(s.d, a, f.image + static_cast<std::uint64_t>(k16 * (F::kLineBytes / 16)), add);
  if constexpr (kDen) {
    ops::step_ra_n8(s.den, a, f.den + static_cast<std::uint64_t>(k16 * (kDenStep / kStepK / 16)),
                    add);
  }
  ops::steps_commit();
}

//: THE ADDS (hopper-carry.md#output-adds, the fp32 line): a thread's two readers' sums from registers at their output lines (`num` fp32
//: `[B, T, H_r, d_v]`, `den` fp32 `[B, T, H_r]`), a vector add a row's 8-channel group of the CTA's slice (a group past the head's `d_v`, its pad
//: to the share, adds nothing) and, where the slice is the head's first (`kDen`), the den step's column a thread (column 0 the den, the others'
//: exact zeros), a warp's 8 rows none where all are at or past the slot's count; a row past it within a warp's 8 adds its zero sums at the place
//: the supply padded -- see docs/specs/kernels/carry-readout.md
template <class F, bool kDen>
__device__ __forceinline__ void read_adds(const ReadSums<F>& s, const ce::CarryArgs& a,
                                          const ce::Who& who, ops::SmemAddr slot, int window,
                                          int count) {
  const int in_group = who.thread & (kGroup - 1), lane = in_group & 31, t = lane & 3;
  //: a reader's row of the side's planes, the supply's (32 bits: the launch refuses a call of 2^32 rows or more), and the readout's lines by it
  const std::uint32_t row0 =
      static_cast<std::uint32_t>(who.batch) * static_cast<std::uint32_t>(a.tokens)
      + static_cast<std::uint32_t>(window) * F::kWindow;
  const std::uint32_t heads = static_cast<std::uint32_t>(a.read_heads),
                      head0 = static_cast<std::uint32_t>(who.head)
                              * static_cast<std::uint32_t>(a.group);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int first = kWarpRows * (in_group / 32) + kHalfRows * k, m = first + (lane >> 2);
    if (ops::lane_any(first < count)) {
      const std::uint32_t place = ops::load_shared_u16(
          slot + static_cast<ops::SmemAddr>(offsetof(ReadSlot, places) + 2 * m));
      const std::uint32_t reader =
          (row0 + (place & (F::kWindow - 1))) * heads + head0 + (place >> F::kPlaceHeadShift);

      //: THE HBM EDGE (docs/specs/interface/two-contracts.md): the slice's channels the head's true `d_v` covers, `live`, the lines at stride
      //: `d_v`; a row's 8-channel group is added where its first channel is live -- one CTA-uniform bound, a compare a group -- and a group past
      //: it (the tile's pad to the share, computed whole on chip) adds nothing. Live at compile time: a slice's first channel (a slice exists only
      //: where the head reaches it) and, on the head's first slice (`kDen`) at the 64-channel share, its first 32-channel group and one channel
      //: past it (that share is matched to a head of more than 32 channels, carry-carve.md#channel-share)
      const int first_channel = kDen ? 0 : who.slice * F::kChannels;
      const int live = a.d_v - first_channel;
      constexpr int kSure = kDen && F::kChannels > static_cast<int>(kChannelGroup)
                                ? static_cast<int>(kChannelGroup) + 1
                                : 1;
      float* const line = static_cast<float*>(ops::gather_wide(
                              a.num, reader, 4 * static_cast<std::uint32_t>(a.d_v)))
                          + first_channel + 2 * t;
      constexpr int kGroups = F::kChannels / 8;
#pragma unroll
      for (int q = 0; q < kGroups; ++q) {
        if (8 * q < kSure) {
          ops::red_global_add_v2_f32(line + 8 * q, s.d[4 * q + 2 * k], s.d[4 * q + 2 * k + 1]);
        } else {
          ops::red_global_add_v2_f32_if(line + 8 * q, s.d[4 * q + 2 * k], s.d[4 * q + 2 * k + 1],
                                        8 * q < live);
        }
      }

      if constexpr (kDen) {
        ops::red_global_add_f32(static_cast<float*>(ops::gather_wide(a.den, reader, 4)),
                                s.den[2 * k]);
      }
    }
  }
}

//: A READ SLOT'S STEPS: the tile's k-steps on its readers (A a ring of two: an issue's A written after the wait that retires the issue before it,
//: the loop rolled by pairs and a one-step tile apart), its sums whole at the first step; its adds (`read_adds`) after the last -- see
//: docs/specs/kernels/carry-readout.md
template <class F, bool kDen>
__device__ __forceinline__ void read_slot(ReadSums<F>& s, const ce::CarryArgs& a,
                                          const ReadTile<F>& f, ops::SmemAddr slot,
                                          const SlotWord& word) {
  const ReadFacts r = read_facts(f, a.unit, word.count);
  std::uint32_t x[2][4];
  read_expand(f, r, slot, 0, x[0]);
  if (f.steps == 1) {
    read_issue<F, kDen>(s, x[0], f, 0, false);
  } else {
    //: the last pair's next A is formed past the tile and unread (its bytes inside the slot)
#pragma unroll 1
    for (int k16 = 0; k16 < kStepK * f.steps; k16 += 2 * kStepK) {
      read_issue<F, kDen>(s, x[0], f, k16, k16 != 0);
      ops::steps_wait<1>();
      read_expand(f, r, slot, k16 + kStepK, x[1]);
      read_issue<F, kDen>(s, x[1], f, k16 + kStepK, true);
      ops::steps_wait<1>();
      read_expand(f, r, slot, k16 + 2 * kStepK, x[0]);
    }
  }
  ops::steps_wait<0>();
  hold<F, kDen>(s);
}

//: THE READOUT'S WARPGROUP: a window at a time, behind the folds' image, its slots in order; the image released after its last, but
//: the call's last (no fold publishes after it: every arrival meets the folds' sync), its line fp32 (ruled 2026-11-30); its regions and waits on
//: its probe (carry_stamps.cuh) -- see docs/specs/kernels/carry-readout.md
template <class F, int kSlots, bool kDen>
__device__ __forceinline__ void read_role(const ce::CarryArgs& a, const ce::Who& who,
                                          const Place& p, const Tiles& t) {
  [[maybe_unused]] sites::Probe probe{stamp_at<F>(t, who.thread)};
  const ReadPlan<F> plan = read_plan_of<F>(p);
  ReadSums<F> s{};
  hold<F, kDen>(s);

  int fill = 0;
#pragma unroll 1
  for (int w = 0; w < a.windows; ++w) {
    FSLA_CARRY_STAMP(probe.window(w, a.windows));
    FSLA_CARRY_STAMP(
        probe.at(sites::arrive(sites::kImageReady), sites::wait_begin(sites::kImageReady)));
    ops::rendezvous_group(kImageReadyId, kImageThreads);
    FSLA_CARRY_STAMP(probe.after_barrier());
    FSLA_CARRY_STAMP(probe.at(sites::wait_end(sites::kImageReady)));
    //: the window's slots as the supply closes them: the read tiles with a live reader, the slot's word naming its tile, the window's last
    //: saying so; a tile's facts formed at its first slot
    SlotWord word{};
    ReadTile<F> f{};
    bool fresh = true;
    do {
      const int slot = slot_of(fill, kSlots);
      const ops::SmemAddr at = slot_at<F>(t, kReadRole, slot);
      FSLA_CARRY_STAMP(
          probe.at(sites::wait_begin(sites::kFull + static_cast<std::uint32_t>(kReadRole))));
      ops::mbar_wait_suspended(full_of<F>(t, kReadRole, slot), parity_of(fill, kSlots));
      FSLA_CARRY_STAMP(
          probe.at(sites::wait_end(sites::kFull + static_cast<std::uint32_t>(kReadRole)),
                   sites::begin(sites::kSlot)));
      word = read_slot_word(at + word_in<F>(kReadRole));
      if (word.tile != kNoTile) {
        if (fresh) f = read_tile_of<F>(plan, word.tile, t, who.thread);
        if (word.count > 0) {
          read_slot<F, kDen>(s, a, f, at, word);
          FSLA_CARRY_STAMP(probe.at(sites::begin(sites::kAdds)));
          read_adds<F, kDen>(s, a, who, at, w, word.count);
          FSLA_CARRY_STAMP(probe.at(sites::end(sites::kAdds)));
        }
        fresh = word.last;
      }
      ops::mbar_arrive(empty_of<F>(t, kReadRole, slot));
      FSLA_CARRY_STAMP(
          probe.at(sites::arrive(sites::kEmpty + static_cast<std::uint32_t>(kReadRole)),
                   sites::end(sites::kSlot)));
      ++fill;
    } while (!word.end);
    if (w + 1 < a.windows) {
      ops::rendezvous_arrive(kImageReadId, kImageThreads);
      FSLA_CARRY_STAMP(probe.at(sites::arrive(sites::kImageRead)));
    }
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
