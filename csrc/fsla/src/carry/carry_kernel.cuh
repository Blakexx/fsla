// THE CARRY, its device code -- docs/internals/carry/carry_kernel.md
// The CTA of docs/architecture/hopper-carry.md#the-cta composed through the carry's entry (carry_entry.cuh): two fold warpgroups, the readout warpgroup and
// the light supply's four warps, each component at its real signature.
#pragma once

#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_fold.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_supply.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/tensor.cuh"
#include "common/trace.cuh"

namespace fsla {
namespace carry {
namespace detail {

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
    tr.image(w, base + kImageAt);
#pragma unroll 1
    for (int tile = 0; tile < p.read.tiles; ++tile) {
      SlotWord word{};
      do {
        const int slot = slot_of(fill);
        const ops::SmemAddr at = ring + static_cast<ops::SmemAddr>(slot * kReadSlot);
        ops::mbar_wait(full_of(bars, kReadRole, slot), parity_of(fill));
        word = read_slot_word(at + kReadWordAt);
        tr.slot(kReadRole, fill, word, at);
        read_slot(sums, a, p, tile, w, at, base + kImageAt, word);
        ops::mbar_arrive(empty_of(bars, kReadRole, slot));
        ++fill;
      } while (!word.last);
    }
    ops::rendezvous_arrive(kImageReadId, kImageThreads);
  }
}

//: THE FOLD RINGS' VALUE LINES AND THE DEN PLANE ZEROED once, before the plan is read: a step's rows past its slot's count are read times a zero
//: coefficient, so they hold a finite value -- zero, or a line landed before -- never what the memory held at launch; the den plane's columns past
//: the den's are its step's zeros, which no publish writes -- see docs/internals/carry/carry_kernel.md#the-cta
__device__ __forceinline__ void zero_values(ops::SmemAddr base) {
  constexpr int kRings = kFolds * kSlots, kQuanta = kFoldValues / 16, kDenQuanta = kDenPlane / 16;
  const uint4 zero{0u, 0u, 0u, 0u};
#pragma unroll 1
  for (int i = static_cast<int>(threadIdx.x); i < kRings * kQuanta; i += ce::kThreads) {
    const ops::SmemAddr at =
        base
        + static_cast<ops::SmemAddr>(kFoldRingsAt + (i / kQuanta) * kFoldSlot + 16 * (i % kQuanta));
    ops::store_shared_vec16(at, zero);
  }
#pragma unroll 1
  for (int i = static_cast<int>(threadIdx.x); i < kDenQuanta; i += ce::kThreads) {
    ops::store_shared_vec16(base + static_cast<ops::SmemAddr>(kDenAt + 16 * i), zero);
  }
}

//: THE CTA AT DEPTH `kDepth`: the prologue, then each role's head (its registers, the wait for the plan's grid, the plan read) and its whole body,
//: between each warp's launch edges (the stamped variant's alone) -- see docs/internals/carry/carry_kernel.md#the-cta
template <class Bt, int kDepth, class Tr>
__device__ __forceinline__ void carry_cta(const ce::CarryArgs& a, Tr& tr) {
  trace::edge<warpline::kLaunchBegin>();
  std::uint64_t* const barriers = Smem<Bt>::template get<Barriers>();
  const ops::SmemAddr base = tenants<Bt>(), bars = ops::smem_addr(barriers);
  zero_values(base);
  ce::prologue(barriers);
  auto body = [&](const ce::Read& r, int role) {
    const Place p = place_of(a, r);
    if (role < kFolds) {
      fold_role<kDepth>(a, p, role, base, bars, tr);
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
