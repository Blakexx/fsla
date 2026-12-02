// THE CARRY'S STATE AT ENTRY AND EXIT -- docs/specs/kernels/carry.md, docs/specs/state/page.md
// A fold warpgroup's blocks of the box loaded from the state's plane before its first publish and stored back after its last fold: a leaf a row of its
// page, its channels the s24 mantissa at its 32-channel group's exponent, its mass the den.
#pragma once

#include <cstddef>
#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "common/atoms/warp.cuh"
#include "common/state_page.cuh"

namespace fsla {
namespace carry {
namespace detail {

//: the page's leaves and a channel group's channels, the state's (state_page.cuh)
constexpr std::uint32_t kPageLeaves = state_page::kLeaves,
                        kChannelGroup = state_page::kChannelGroup;

//: THE PAGE'S LAYOUT at the state's stored width `dv`, a width the call states: state_page.cuh's one accessor
__device__ __forceinline__ state_page::Geometry page_planes(int dv) {
  return state_page::Geometry{static_cast<std::uint32_t>(dv)};
}

//: a leaf's page in a write head's planes (`plane` its first page): 32-bit indices, the address one wide multiply-add
__device__ __forceinline__ const std::uint8_t* page_in(const void* plane, std::uint32_t leaf,
                                                       const state_page::Geometry& g) {
  return static_cast<const std::uint8_t*>(ops::gather_wide(plane, leaf / kPageLeaves, g.atom()));
}

__device__ __forceinline__ std::uint8_t* page_in(void* plane, std::uint32_t leaf,
                                                 const state_page::Geometry& g) {
  return static_cast<std::uint8_t*>(ops::gather_wide(plane, leaf / kPageLeaves, g.atom()));
}

//: A FOLD THREAD'S ROW `r` OF ITS BLOCK `b`, its leaf in the state's order: the block's first row's (the fold's facts) and the row's within the block
//: (its bits under 6 share none with the block's, so a level's digit and the leaf's index are their sums)
template <class F>
__device__ __forceinline__ std::uint32_t state_leaf(ops::SmemAddr facts, int b, int r, int thread) {
  const int in_group = thread & (kGroup - 1), lane = in_group & 31;
  const int m = kWarpRows * (in_group / 32) + (lane >> 2) + kHalfRows * r;
  return ops::load_shared_u32(
             facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, block_leaf) + 4 * b))
         + ops::load_shared_u32(
             facts + static_cast<ops::SmemAddr>(offsetof(FoldFacts<F>, row_leaf) + 4 * m));
}

//: THE BLOCKS FROM `kB` ON LOADED into a fold's state `s` (`FoldState`): a thread's two rows' channel pairs `8 j + 2 t` of the CTA's slice (its
//: share's channels from `slice` shares on; the head's first slice, `kDen`, whole) from the record's hi line and the lo plane at their group's
//: exponent (the record's tail), a group past the state's stored width zero, and, where the slice is the head's first (`kDen`), its rows' mass
//: into the first quad thread's den (the den is a sum over the row's four threads). Every block's accumulators are written, a block past the
//: fold's `blocks` zero by a select, so no branch stands around them -- a branch there makes the toolkit serialize the CTA's steps (C7515);
//: `plane` the write head's
template <class F, int kB, bool kDen, class State>
__device__ __forceinline__ void load_from(State& s, const ce::CarryArgs& a, const void* plane,
                                          ops::SmemAddr facts, int blocks, int slice, int thread) {
  //: a share's channel groups, and a group's 8-channel columns (`j`, a thread's pair of each)
  constexpr int kGroups = F::kChannels / static_cast<int>(kChannelGroup), kGroupColumns = 4;
  if constexpr (kB < F::kFoldBlocks) {
    constexpr int kAccumulators = F::kBlockAccumulators;
    const bool live = kB < blocks;
    const state_page::Geometry g = page_planes(a.state_dv);
    const auto t = static_cast<std::uint32_t>(thread & 3),
               dv = static_cast<std::uint32_t>(a.state_dv),
               first = kDen ? 0u : static_cast<std::uint32_t>(slice * F::kChannels);

#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const std::uint32_t leaf = state_leaf<F>(facts, kB, r, thread), row = leaf % kPageLeaves;
      const std::uint8_t* const page = page_in(plane, leaf, g);
      //: the row's three bases, the thread's first pair's: a column group's hi word, lo pair and channel group's exponent are compile-time
      //: offsets from them, so a row's loads take three addresses, not one a load
      const std::uint8_t* const hi_at = page + (g.hi(row) + 2 * (first + 2 * t));
      const std::uint8_t* const lo_at = page + (g.lo(row) + first + 2 * t);
      const std::uint8_t* const exp_at =
          page + (g.tail(row) + state_page::kExpAt + first / kChannelGroup);
#pragma unroll
      for (int group = 0; group < kGroups; ++group) {
        const bool in_group =
            live && (kDen || first + kChannelGroup * static_cast<std::uint32_t>(group) < dv);
        const int e = in_group ? static_cast<std::int8_t>(exp_at[group]) : 0;
        const float scale = state_page::pow2(e);
#pragma unroll
        for (int i = 0; i < kGroupColumns; ++i) {
          const int j = kGroupColumns * group + i;
          const std::uint32_t hi =
              in_group ? *reinterpret_cast<const std::uint32_t*>(hi_at + 16 * j) : 0u;
          const std::uint32_t lo =
              in_group ? *reinterpret_cast<const std::uint16_t*>(lo_at + 8 * j) : 0u;
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int mantissa = static_cast<std::int16_t>(hi >> (16 * k)) * 256
                                 + static_cast<int>((lo >> (8 * k)) & 0xFFu);
            s.d[kB][4 * j + 2 * r + k] = static_cast<float>(mantissa) * scale;
          }
        }
      }

      if constexpr (kDen) {
        const float mass = live && t == 0 ? __uint_as_float(*reinterpret_cast<const std::uint32_t*>(
                                                page + g.tail(row) + state_page::kMassAt))
                                          : 0.0f;
        s.den[kB][r] = mass;
      }
    }
    //: the block's values held before the next block's loads issue, so a block's loads are in flight at once and no more: the hold orders
    //: nothing below the compiler, so the next block's facts are read at an address formed from every value of the block (their
    //: largest, `ops::after`: a data dependency); ptxas otherwise issues every block's loads first, every block's values and addresses held at once past the
    //: fold's registers
#pragma unroll
    for (int i = 0; i < kAccumulators; ++i) ops::step_hold(s.d[kB][i]);
    float held = s.d[kB][0];
#pragma unroll
    for (int i = 1; i < kAccumulators; ++i) held = fmaxf(held, s.d[kB][i]);
    load_from<F, kB + 1, kDen>(s, a, plane, ops::after(facts, held), blocks, slice, thread);
  }
}

//: THE BLOCKS FROM `kB` ON STORED into the write head's planes `plane`, those under `blocks`, the CTA's slice's groups within the state's stored
//: width: a row's group's largest magnitude over its four threads, its exponent, each channel's s24 mantissa at it as the record's hi line's and
//: the lo plane's bytes; the exponent and, where the slice is the head's first (`kDen`), the row's den (summed over its four threads) by the
//: first quad thread
template <class F, int kB, bool kDen, class State>
__device__ __forceinline__ void store_from(const State& s, const ce::CarryArgs& a, void* plane,
                                           ops::SmemAddr facts, int blocks, int slice, int thread) {
  static_assert(F::kChannels % kChannelGroup == 0,
                "a share holds whole 32-channel groups of the state's page");
  //: a share's channel groups, and a group's 8-channel columns (`j`, a thread's pair of each)
  constexpr int kGroups = F::kChannels / static_cast<int>(kChannelGroup), kGroupColumns = 4;
  if constexpr (kB < F::kFoldBlocks) {
    if (kB >= blocks) return;
    //: the block's largest magnitude, which the next block's facts are read after (`ops::after`), so a block's stores are formed and issued
    //: in its turn, not every block's at once past the fold's registers
    float held = 0.0f;
    const state_page::Geometry g = page_planes(a.state_dv);
    const auto t = static_cast<std::uint32_t>(thread & 3),
               dv = static_cast<std::uint32_t>(a.state_dv),
               first = kDen ? 0u : static_cast<std::uint32_t>(slice * F::kChannels);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const std::uint32_t leaf = state_leaf<F>(facts, kB, r, thread), row = leaf % kPageLeaves;
      std::uint8_t* const page = page_in(plane, leaf, g);
      //: the row's three bases, as the load's
      std::uint8_t* const hi_at = page + (g.hi(row) + 2 * (first + 2 * t));
      std::uint8_t* const lo_at = page + (g.lo(row) + first + 2 * t);
      std::uint8_t* const exp_at =
          page + (g.tail(row) + state_page::kExpAt + first / kChannelGroup);
#pragma unroll
      for (int group = 0; group < kGroups; ++group) {
        if (!kDen && first + kChannelGroup * static_cast<std::uint32_t>(group) >= dv) break;
        float most = 0.0f;
#pragma unroll
        for (int i = 0; i < kGroupColumns; ++i) {
          const int j = kGroupColumns * group + i;
          most =
              fmaxf(most, fmaxf(fabsf(s.d[kB][4 * j + 2 * r]), fabsf(s.d[kB][4 * j + 2 * r + 1])));
        }
        most = fmaxf(most, ops::lane_xor(most, 1));
        most = fmaxf(most, ops::lane_xor(most, 2));
        held = fmaxf(held, most);
        const int e = state_page::group_exponent(most);
#pragma unroll
        for (int i = 0; i < kGroupColumns; ++i) {
          const int j = kGroupColumns * group + i;
          const int m0 = state_page::mantissa(s.d[kB][4 * j + 2 * r], e),
                    m1 = state_page::mantissa(s.d[kB][4 * j + 2 * r + 1], e);
          *reinterpret_cast<std::uint32_t*>(hi_at + 16 * j) =
              (static_cast<std::uint32_t>(m0 >> 8) & 0xFFFFu)
              | (static_cast<std::uint32_t>(m1 >> 8) << 16);
          *reinterpret_cast<std::uint16_t*>(lo_at + 8 * j) =
              static_cast<std::uint16_t>((m0 & 0xFF) | ((m1 & 0xFF) << 8));
        }
        if (t == 0) exp_at[group] = static_cast<std::uint8_t>(e);
      }

      if constexpr (kDen) {
        float den = s.den[kB][r];
        den += ops::lane_xor(den, 1);
        den += ops::lane_xor(den, 2);
        if (t == 0) {
          *reinterpret_cast<std::uint32_t*>(page + g.tail(row) + state_page::kMassAt) =
              __float_as_uint(den);
        }
      }
    }
    store_from<F, kB + 1, kDen>(s, a, plane, ops::after(facts, held), blocks, slice, thread);
  }
}

//: A WRITE HEAD'S PLANES: its first page in the state's plane `state` (a head's pages' bytes under 2^32, the host's check)
template <class T>
__device__ __forceinline__ T* head_planes(T* state, const ce::CarryArgs& a, int head) {
  const state_page::Geometry g = page_planes(a.state_dv);
  return static_cast<T*>(ops::gather_wide(state, static_cast<std::uint32_t>(head),
                                          static_cast<std::uint32_t>(a.state_pages) * g.atom()));
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
