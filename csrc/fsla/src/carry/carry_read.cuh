// THE CARRY'S READOUT, its device code -- docs/internals/carry/carry_read.md
// The readout warpgroup (docs/architecture/hopper-carry.md#readout-form): a read slot's 64 readers' coefficients expanded from the staged bytes into
// register A and stepped on the image's rows (B) over the read tile's leaves and on its den plane, the sums added at the readers' output lines.
#pragma once

#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_supply.cuh"
#include "common/structure_switch.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/tensor.cuh"

namespace fsla {
namespace carry {
namespace detail {

//: THE READOUT'S STEP AT CHANNEL SHARE `kN`: its sums a thread and its step on the image's rows -- see docs/internals/carry/carry_read.md#share
template <int kN>
struct ReadStep {
  static_assert(
      kN == kChannels,
      "the image's rows form holds the arm's 64-channel row: other channel shares NOT BUILT");
  static constexpr int kSums = kStepM * kN / kGroup;

  __device__ __forceinline__ static void step(float (&d)[kSums], const std::uint32_t (&a)[4],
                                              std::uint64_t b, bool add) {
    ops::step_ra_rows(d, a, b, add);
  }
};

//: THE READOUT'S SUMS, a block of 64 readers' channels and their den step's columns
template <int kN>
struct ReadSums {
  float d[ReadStep<kN>::kSums];
  float den[kDenAccumulators];
};

template <int kN>
__device__ __forceinline__ void hold(ReadSums<kN>& s) {
  constexpr int kSums = ReadStep<kN>::kSums;
#pragma unroll
  for (int i = 0; i < kSums; ++i) ops::step_hold(s.d[i]);
#pragma unroll
  for (int i = 0; i < kDenAccumulators; ++i) ops::step_hold(s.den[i]);
}

//: A READ TILE AS A READOUT THREAD HOLDS IT: its first reader's staged row in a slot and that row's turn, the tile's inner level's place (the lane's
//: first leaf's byte apart: `t2`) and its outer level's (the tile's narrow levels' shift folded in), the inner level's tile bits, the k-steps, and the
//: two steps' descriptors at the tile's first k-step -- see docs/internals/carry/carry_read.md#tile
struct ReadTile {
  std::uint32_t row, turn, inner, outer, t2;
  int bits, steps;
  std::uint64_t image, den;
};

//: a level's staged place of tile `tile`: its stage, and a level of under 4 digits its first digit's byte in the word that holds it
__device__ __forceinline__ int staged_at(const Place& p, int tile, int l) {
  const int shift = p.read.bits[l] < 2 ? (p.first[l] + tile_origin(p.read, tile, l)) & 3 : 0;
  return p.read.stage[l] + shift;
}

//: INNER is the tile's last level of 2 digits or more, OUTER the other (a 1-digit outer level's digit is 0 at every leaf); depth 2
__device__ __forceinline__ ReadTile read_tile_of(const Place& p, int tile, ops::SmemAddr base) {
  const int thread = static_cast<int>(threadIdx.x) & (kGroup - 1), lane = thread & 31;
  const int m = kWarpRows * (thread / 32) + (lane >> 2), t = lane & 3;
  const bool last = p.read.bits[1] >= 1;
  ReadTile f{};
  f.row = static_cast<std::uint32_t>(m * kStagedRow);
  f.turn = static_cast<std::uint32_t>(staged_turn(m));
  f.bits = last ? p.read.bits[1] : p.read.bits[0];
  f.inner = static_cast<std::uint32_t>(last ? staged_at(p, tile, 1) : staged_at(p, tile, 0));
  f.outer = static_cast<std::uint32_t>(last ? staged_at(p, tile, 0) : staged_at(p, tile, 1));
  f.t2 = static_cast<std::uint32_t>((2 * t) & ((1 << f.bits) - 1));
  f.steps = 1 << (p.read.leaf_bits - 4);
  const int first = tile << p.read.leaf_bits;
  f.image =
      ops::step_operand_rows(base + kImageAt + static_cast<ops::SmemAddr>(first * kLineBytes));
  //: the den plane K-major: a k-step's 8-leaf cores 128 bytes (8 lines) apart, the one core along N
  f.den = ops::step_operand(base + kDenAt + static_cast<ops::SmemAddr>((first / kStepK) * kDenStep),
                            kDenCore / 16, kDenStep / 16);
  return f;
}

//: A READER'S SLOT FACTS, a thread's two readers' (rows `g`, `g + 8`, one turn): its scales' product, its bias, and in the narrow form its inner bytes
template <bool kWide>
struct ReadFacts {
  float s[2], bias[2];
  std::uint32_t inner[2][2];
};

//: FIXED by the read slot: a thread's second reader is 8 staged rows on
constexpr int kSecondReader = kHalfRows * kStagedRow;

template <bool kWide>
__device__ __forceinline__ ReadFacts<kWide> read_facts(const ReadTile& f, ops::SmemAddr slot) {
  ReadFacts<kWide> r{};
  const ops::SmemAddr row = slot + f.row;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint2 both = ops::load_shared_u64(row + (kStagedScalesAt ^ f.turn) + k * kSecondReader);
    r.s[k] = __uint_as_float(both.x) * __uint_as_float(both.y);
    r.bias[k] = -kMagic * r.s[k];
    if constexpr (!kWide) {
      const std::uint32_t u =
          ops::load_shared_u16(row + ((f.inner + f.t2) ^ f.turn) + k * kSecondReader);
      r.inner[k][0] = u & 0xFFu;
      r.inner[k][1] = u >> 8;
    }
  }
  return r;
}

//: A K-STEP'S REGISTER A, a readout thread's 8 coefficients: its two readers by its leaves `16 s + 2 t`, `+ 1`, `+ 8`, `+ 9` (`k16` is `16 s`), a
//: reader's inner and outer bytes multiplied as integers, times its scales' product in one rounding, narrowed to bf16 -- see
//: docs/internals/carry/carry_read.md#expand
template <bool kWide>
__device__ __forceinline__ void read_expand(const ReadTile& f, const ReadFacts<kWide>& r,
                                            ops::SmemAddr slot, int k16, std::uint32_t (&a)[4]) {
  const int t = static_cast<int>(threadIdx.x) & 3;
  float v[2][4];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    std::uint32_t in[4], out[2];
    if constexpr (kWide) {
      //: a k-step's 16 leaves along the inner level, one 16-byte piece of it: the lane's two pairs 8 bytes apart, one outer digit
      const ops::SmemAddr row = slot + f.row + k * kSecondReader;
      const ops::SmemAddr at =
          row + ((f.inner + static_cast<std::uint32_t>(k16 & ((1 << f.bits) - 1))) ^ f.turn) + f.t2;
      const std::uint32_t lo = ops::load_shared_u16(at), hi = ops::load_shared_u16(at + 8);
      in[0] = lo & 0xFFu, in[1] = lo >> 8, in[2] = hi & 0xFFu, in[3] = hi >> 8;
      out[0] = out[1] = ops::load_shared_u8(
          row + ((f.outer + static_cast<std::uint32_t>(k16 >> f.bits)) ^ f.turn));
    } else {
      //: the inner digits the slot's (the lane's pair at every k-step), two outer digits
      in[0] = in[2] = r.inner[k][0];
      in[1] = in[3] = r.inner[k][1];
      const ops::SmemAddr row = slot + f.row + k * kSecondReader;
      out[0] = ops::load_shared_u8(
          row + ((f.outer + static_cast<std::uint32_t>((k16 + 2 * t) >> f.bits)) ^ f.turn));
      out[1] = ops::load_shared_u8(
          row + ((f.outer + static_cast<std::uint32_t>((k16 + 2 * t + 8) >> f.bits)) ^ f.turn));
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      v[k][q] = fmaf(__uint_as_float(in[q] * out[q / 2] + kMagicBits), r.s[k], r.bias[k]);
    }
  }
  a[0] = ops::pack_bf16x2(v[0][0], v[0][1]);
  a[1] = ops::pack_bf16x2(v[1][0], v[1][1]);
  a[2] = ops::pack_bf16x2(v[0][2], v[0][3]);
  a[3] = ops::pack_bf16x2(v[1][2], v[1][3]);
}

//: AN ISSUE of k-step `k16 / 16`: its fence, the step on the image's rows and the den step on its plane, one commit group
template <int kN>
__device__ __forceinline__ void read_issue(ReadSums<kN>& s, const std::uint32_t (&a)[4],
                                           const ReadTile& f, int k16, bool add) {
  ops::steps_fence();
  ReadStep<kN>::step(s.d, a, f.image + static_cast<std::uint64_t>(k16 * (kLineBytes / 16)), add);
  ops::step_ra_n8(s.den, a, f.den + static_cast<std::uint64_t>(k16 * (kDenStep / kStepK / 16)),
                  add);
  ops::steps_commit();
}

//: THE ADDS (hopper-carry.md#output-adds, the fp32 line): a thread's two readers' sums from registers at their output lines (`num` fp32
//: `[B, T, H_r, d_v]`, `den` fp32 `[B, T, H_r]`), a vector add a row's 8-channel group and the den step's column a thread (column 0 the den, the
//: others' exact zeros), a warp's 8 rows none where all are at or past the slot's count; a row past it within a warp's 8 adds its zero sums at the
//: place the supply padded -- see docs/internals/carry/carry_read.md#adds
template <int kN>
__device__ __forceinline__ void read_adds(const ReadSums<kN>& s, const ce::CarryArgs& a,
                                          ops::SmemAddr slot, int window, int count) {
  const int thread = static_cast<int>(threadIdx.x) & (kGroup - 1), lane = thread & 31, t = lane & 3;
  //: a reader's row of the side's planes, the supply's (32 bits: the launch refuses a call of 2^32 rows or more), and the readout's lines by it
  const std::uint32_t row0 =
      static_cast<std::uint32_t>(blockIdx.z) * static_cast<std::uint32_t>(a.tokens)
      + static_cast<std::uint32_t>(window) * kWindowTokens;
  const std::uint32_t heads = static_cast<std::uint32_t>(a.read_heads),
                      head0 = blockIdx.y * static_cast<std::uint32_t>(a.group);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int first = kWarpRows * (thread / 32) + kHalfRows * k, m = first + (lane >> 2);
    if (__any_sync(0xFFFFFFFFu, first < count)) {
      const std::uint32_t place =
          ops::load_shared_u16(slot + static_cast<ops::SmemAddr>(kReadPlacesAt + 2 * m));
      const std::uint32_t reader =
          (row0 + (place & (kWindowTokens - 1))) * heads + head0 + (place >> kPlaceHeadShift);
      float* const line = static_cast<float*>(ops::gather_wide(
                              a.num, reader, 4 * static_cast<std::uint32_t>(a.d_v)))
                          + 2 * t;
      constexpr int kGroups = kN / 8;
#pragma unroll
      for (int q = 0; q < kGroups; ++q) {
        ops::red_global_add_v2_f32(line + 8 * q, s.d[4 * q + 2 * k], s.d[4 * q + 2 * k + 1]);
      }
      ops::red_global_add_f32(static_cast<float*>(ops::gather_wide(a.den, reader, 4)),
                              s.den[2 * k]);
    }
  }
}

//: A READ SLOT'S STEPS AND ADDS: the tile's k-steps on its readers (A a ring of two: an issue's A written after the wait that retires the issue
//: before it, the loop rolled by pairs and a one-step tile apart), its sums whole at the first step, added after the last -- see
//: docs/internals/carry/carry_read.md#steps
template <int kN, bool kWide>
__device__ __forceinline__ void read_slot(ReadSums<kN>& s, const ce::CarryArgs& a,
                                          const ReadTile& f, int window, ops::SmemAddr slot,
                                          const SlotWord& word) {
  if (word.count == 0) return;
  const ReadFacts<kWide> r = read_facts<kWide>(f, slot);
  std::uint32_t x[2][4];
  read_expand<kWide>(f, r, slot, 0, x[0]);
  if (f.steps == 1) {
    read_issue<kN>(s, x[0], f, 0, false);
  } else {
    //: the last pair's next A is formed past the tile and unread (its bytes inside the slot)
#pragma unroll 1
    for (int k16 = 0; k16 < kStepK * f.steps; k16 += 2 * kStepK) {
      read_issue<kN>(s, x[0], f, k16, k16 != 0);
      ops::steps_wait<1>();
      read_expand<kWide>(f, r, slot, k16 + kStepK, x[1]);
      read_issue<kN>(s, x[1], f, k16 + kStepK, true);
      ops::steps_wait<1>();
      read_expand<kWide>(f, r, slot, k16 + 2 * kStepK, x[0]);
    }
  }
  ops::steps_wait<0>();
  hold(s);
  read_adds<kN>(s, a, slot, window, word.count);
}

//: THE READOUT'S WARPGROUP in its compiled form: a window at a time, behind the folds' image, its read tiles' slots in order; the image released
//: after its last
template <int kN, bool kWide, class Tr>
__device__ __forceinline__ void read_windows(const ce::CarryArgs& a, const Place& p,
                                             ops::SmemAddr base, ops::SmemAddr bars, Tr& tr) {
  ReadSums<kN> s{};
  hold(s);
  const ops::SmemAddr ring = base + kReadRingAt;
  int fill = 0;
#pragma unroll 1
  for (int w = 0; w < a.windows; ++w) {
    ops::rendezvous_group(kImageReadyId, kImageThreads);
    tr.image(w, base + kImageAt);
#pragma unroll 1
    for (int tile = 0; tile < p.read.tiles; ++tile) {
      const ReadTile f = read_tile_of(p, tile, base);
      SlotWord word{};
      do {
        const int slot = slot_of(fill);
        const ops::SmemAddr at = ring + static_cast<ops::SmemAddr>(slot * kReadSlot);
        ops::mbar_wait(full_of(bars, kReadRole, slot), parity_of(fill));
        word = read_slot_word(at + kReadWordAt);
        tr.slot(kReadRole, fill, word, at);
        read_slot<kN, kWide>(s, a, f, w, at, word);
        ops::mbar_arrive(empty_of(bars, kReadRole, slot));
        ++fill;
      } while (!word.last);
    }
    ops::rendezvous_arrive(kImageReadId, kImageThreads);
  }
}

//: FIXED by the readout's compiled forms, no card's fact: the inner level's tile 16 digits or more (0), 2 to 8 (1); and its output lines: fp32
//: (0) and f16 (1, refused)
constexpr int kReadForms = 2, kReadLines = 2;

//: THE f16 OUTPUT LINE'S REFUSAL: the line is NOT BUILT (its bound, `max|S|` with the state and the producer's growth, is not), and the planning
//: launch chooses it on the device, so a call whose plan takes it is refused there, the launch failing -- see docs/internals/carry/carry_read.md#adds
__device__ __forceinline__ void refuse_f16_line_not_built() { __trap(); }

//: THE READOUT'S WARPGROUP: its form from the read tile, its line from the plan -- see docs/internals/carry/carry_read.md#role
template <int kN, int kDepth, class Tr>
__device__ __forceinline__ void read_role(const ce::CarryArgs& a, const Place& p, int f16,
                                          ops::SmemAddr base, ops::SmemAddr bars, Tr& tr) {
  static_assert(kDepth == 2,
                "the readout's inner and outer level: depth 2's (depth 1, 3 and 4 NOT BUILT)");
  const int inner = p.read.bits[1] >= 1 ? p.read.bits[1] : p.read.bits[0];
  uniform_switch<kReadLines>(f16 != 0 ? 1 : 0, [&](auto line) __attribute__((always_inline)) {
    if constexpr (decltype(line)::value == 1) {
      refuse_f16_line_not_built();
    } else {
      uniform_switch<kReadForms>(inner >= 4 ? 0 : 1, [&](auto k) __attribute__((always_inline)) {
        read_windows<kN, decltype(k)::value == 0>(a, p, base, bars, tr);
      });
    }
  });
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
