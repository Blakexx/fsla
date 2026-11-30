// THE CARRY, its device code -- docs/internals/carry/carry_kernel.md
// The CTA of docs/architecture/hopper-carry.md#the-cta composed through the carry's entry (carry_entry.cuh): two fold warpgroups, the readout warpgroup and
// the light supply's four warps, each component at its real signature.
#pragma once

#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_supply.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/tensor.cuh"
#include "common/trace.cuh"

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

//: THE IMAGE: a fold warpgroup's blocks of the state as of the window's start, bf16, into the image's rows and den plane in the readout's order. STUB
//: (NOT BUILT): nothing written -- see docs/internals/carry/carry_form.md#image
__device__ __forceinline__ void publish(const FoldState& /*s*/, const Place& /*p*/,
                                        const FoldShare& /*share*/, ops::SmemAddr /*image*/) {}

//: A FOLD SLOT'S STEPS: the slot's listed tokens' coefficients expanded into register A and stepped on its value lines (B) into the fold's blocks of the
//: tile. STUB (NOT BUILT): no step -- see docs/internals/carry/carry_kernel.md#fold
__device__ __forceinline__ void fold_slot(FoldState& /*s*/, const Place& /*p*/,
                                          const FoldShare& /*share*/, int /*tile*/,
                                          ops::SmemAddr /*slot*/, const SlotWord& /*word*/) {}

//: A FOLD WARPGROUP: a window at a time, its image published behind the readout's read of the window before, then its tiles' slots in order -- see
//: docs/internals/carry/carry_kernel.md#fold
template <class Tr>
__device__ __forceinline__ void fold_role(const ce::CarryArgs& a, const Place& p, int fold,
                                          ops::SmemAddr base, ops::SmemAddr bars, Tr& tr) {
  FoldState s{};
  const FoldShare share = fold_share(p.fold, fold);
  const ops::SmemAddr ring =
      base + static_cast<ops::SmemAddr>(kFoldRingsAt + share.ring * kSlots * kFoldSlot);
  int fill = 0;
#pragma unroll 1
  for (int w = 0; w < a.windows; ++w) {
    if (w > 0) ops::rendezvous_group(kImageReadId, kImageThreads);
    publish(s, p, share, base + kImageAt);
    ops::publish_fence();
    ops::rendezvous_arrive(kImageReadyId, kImageThreads);
#pragma unroll 1
    for (int tile = share.first_tile; tile < p.fold.tiles; tile += share.tile_step) {
      SlotWord word{};
      do {
        const int slot = slot_of(fill);
        const ops::SmemAddr at = ring + static_cast<ops::SmemAddr>(slot * kFoldSlot);
        ops::mbar_wait(full_of(bars, share.ring, slot), parity_of(fill));
        word = read_slot_word(at + kFoldWordAt);
        tr.slot(fold, word, at);
        fold_slot(s, p, share, tile, at, word);
        ops::mbar_arrive(empty_of(bars, fold, slot));
        ++fill;
      } while (!word.last);
    }
    hold(s);
  }
  //: NOT BUILT: the box's state stored at exit (hopper-carry.md#entry-and-exit)
}

//: THE READOUT'S SUMS, a block of 64 readers' channels and their den
struct ReadSums {
  float d[kReadAccumulators];
  float den[kDenAccumulators];
};

//: A READ SLOT'S STEPS AND ADDS: its readers' coefficients expanded into register A, stepped on the image's rows (B) over the tile's leaves and on its den
//: plane, the sums added at the readers' output lines. STUB (NOT BUILT): no step, no add -- see docs/internals/carry/carry_kernel.md#readout
__device__ __forceinline__ void read_slot(ReadSums& /*sums*/, const ce::CarryArgs& /*a*/,
                                          const Place& /*p*/, int /*tile*/, int /*window*/,
                                          ops::SmemAddr /*slot*/, ops::SmemAddr /*image*/,
                                          const SlotWord& /*word*/) {}

//: THE READOUT'S WARPGROUP: a window at a time, behind the folds' image, its read tiles' slots in order; the image released after its last -- see
//: docs/internals/carry/carry_kernel.md#readout
template <class Tr>
__device__ __forceinline__ void read_role(const ce::CarryArgs& a, const Place& p,
                                          ops::SmemAddr base, ops::SmemAddr bars, Tr& tr) {
  ReadSums sums{};
  const ops::SmemAddr ring = base + kReadRingAt;
  int fill = 0;
#pragma unroll 1
  for (int w = 0; w < a.windows; ++w) {
    ops::rendezvous_group(kImageReadyId, kImageThreads);
#pragma unroll 1
    for (int tile = 0; tile < p.read.tiles; ++tile) {
      SlotWord word{};
      do {
        const int slot = slot_of(fill);
        const ops::SmemAddr at = ring + static_cast<ops::SmemAddr>(slot * kReadSlot);
        ops::mbar_wait(full_of(bars, kReadRole, slot), parity_of(fill));
        word = read_slot_word(at + kReadWordAt);
        tr.slot(kReadRole, word, at);
        read_slot(sums, a, p, tile, w, at, base + kImageAt, word);
        ops::mbar_arrive(empty_of(bars, kReadRole, slot));
        ++fill;
      } while (!word.last);
    }
    ops::rendezvous_arrive(kImageReadId, kImageThreads);
  }
}

//: THE FOLD RINGS' VALUE LINES ZEROED once, before the plan is read: a step's rows past its slot's count are read times a zero coefficient, so they
//: hold a finite value -- zero, or a line landed before -- never what the memory held at launch -- see docs/internals/carry/carry_kernel.md#the-cta
__device__ __forceinline__ void zero_values(ops::SmemAddr base) {
  constexpr int kRings = kFolds * kSlots, kQuanta = kFoldValues / 16;
  const uint4 zero{0u, 0u, 0u, 0u};
#pragma unroll 1
  for (int i = static_cast<int>(threadIdx.x); i < kRings * kQuanta; i += ce::kThreads) {
    const ops::SmemAddr at =
        base
        + static_cast<ops::SmemAddr>(kFoldRingsAt + (i / kQuanta) * kFoldSlot + 16 * (i % kQuanta));
    ops::store_shared_vec16(at, zero);
  }
}

//: THE CTA: the prologue, then each role's head (its registers, the wait for the plan's grid, the plan read) and its whole body, between each warp's
//: launch edges (the stamped variant's alone) -- see docs/internals/carry/carry_kernel.md#the-cta
template <class Bt, class Tr>
__device__ __forceinline__ void carry_cta(const ce::CarryArgs& a, Tr& tr) {
  trace::edge<warpline::kLaunchBegin>();
  std::uint64_t* const barriers = Smem<Bt>::template get<Barriers>();
  const ops::SmemAddr base = tenants<Bt>(), bars = ops::smem_addr(barriers);
  zero_values(base);
  ce::prologue(barriers);
  auto body = [&](const ce::Read& r, int role) {
    const Place p = place_of(a, r);
    if (role < kFolds) {
      fold_role(a, p, role, base, bars, tr);
    } else if (role == kReadRole) {
      read_role(a, p, base, bars, tr);
    } else {
      supply_role(a, p, base, bars);
    }
  };
  ce::roles(a, body);
  trace::edge<warpline::kLaunchEnd>();
}

namespace carry_proof {
static_assert(kBoxLeaves == 512 && kFoldBlocks == 4,
              "at 64 channels the box is 512 leaves, four blocks a fold");
static_assert(kStagedBytes == 288 && kStagedRow == 288,
              "a staged row: the widest level's 256 bytes, three words, the scales, to 16 bytes");
static_assert(kFoldSlot == 27 * 1024 && kReadSlot == 19 * 1024, "the slots' sizes");
static_assert(
    kTenants == 225 * 1024,
    "the tenants with the three rings' word blocks, 6 KB, and level tables, 960 bytes, in 225 KB");
}  // namespace carry_proof

}  // namespace detail
}  // namespace carry
}  // namespace fsla
