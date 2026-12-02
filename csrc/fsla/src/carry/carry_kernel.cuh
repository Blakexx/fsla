// THE CARRY, its device code -- docs/specs/kernels/carry.md
// The CTA of docs/specs/kernels/carry.md composed through the carry's entry (carry_entry.cuh): two fold warpgroups, the readout warpgroup and
// the light supply's four warps, each component at its real signature.
#pragma once

#include <cstddef>
#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_fold.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_read.cuh"
#include "carry/carry_stamps.cuh"
#include "carry/carry_supply.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/tensor.cuh"
#include "common/structure_switch.cuh"

namespace fsla {
namespace carry {
namespace detail {

//: THE FOLD RINGS' VALUE LINES AND THE DEN PLANE ZEROED once, before the plan is read: a step's rows past its slot's count are read times a zero
//: coefficient, so they hold a finite value -- zero, or a line landed before -- never what the memory held at launch; the den plane's columns past
//: the den's are its step's zeros, which no publish writes -- see docs/specs/kernels/carry.md
template <class F, int kSlots>
__device__ __forceinline__ void zero_values(const Tiles& t, int thread) {
  constexpr int kRingSlots = kFolds * kSlots, kQuanta = kSlotTokens * F::kLineBytes / 16,
                kDenQuanta = static_cast<int>(sizeof(Image<F>::den)) / 16;
  const uint4 zero{0u, 0u, 0u, 0u};
#pragma unroll 1
  for (int i = thread; i < kRingSlots * kQuanta; i += ce::kThreads) {
    const int slot = i / kQuanta;
    ops::store_shared_vec16(
        slot_at<F>(t, slot % kFolds, slot / kFolds)
            + static_cast<ops::SmemAddr>(offsetof(FoldSlot<F>, values) + 16 * (i % kQuanta)),
        zero);
  }
#pragma unroll 1
  for (int i = thread; i < kDenQuanta; i += ce::kThreads) {
    ops::store_shared_vec16(den_of<F>(t) + static_cast<ops::SmemAddr>(16 * i), zero);
  }
}

//: THE PROLOGUE, what a carry CTA does before it reads anything the plan's grid writes: each slot's full barrier and its consumer's empty one -- see
//: docs/specs/kernels/carry.md
template <class F, int kSlots>
__device__ __forceinline__ void prologue(const Tiles& t, int thread) {
  if (thread < kRings * kSlots) {
    const int ring = thread / kSlots, slot = thread % kSlots;
    ops::mbar_init(full_of<F>(t, ring, slot), ce::kFullArrivals);
    ops::mbar_init(empty_of<F>(t, ring, slot), kGroup);
  }
  ops::async_fence();
  __syncthreads();
}

//: FIXED by the slices: the head's first slice computes and adds the den, every other slice none -- two forms of the CTA, a uniform switch on the
//: slice at the kernel's entry (carry_arm.cuh), before anything of a role is computed
constexpr int kDenForms = 2;

//: A WARP'S STAMPS in the shipped build: a cursor that stamps and parks nothing, so a phase's `stamps.stamp(...)`, its `park` and its `resume` are the one
//: text in both builds (the stamped variant's is warpline's cursor, `Stamps` of carry_arm.cuh)
struct Unstamped {
  using Parked = StampSlot;

  __device__ void stamp(std::uint32_t) const {}

  __device__ void park(Parked*) const {}

  __device__ void resume(const Parked*) const {}
};

//: A PHASE'S BEGINNING on the warp's row (carry_stamps.cuh's sites)
template <class S>
__device__ __forceinline__ void phase(S& stamps, sites::Site site) {
  stamps.stamp(warpline::id(warpline::kPhaseBegin, site));
}

//: A WARP'S SLOT for its parked cursor: a slot of the tables' slack (carry_form.cuh's `Tables`) in the stamped variant; the shipped build's cursor parks
//: nothing, so its tables hold none and its slot is no address
template <class F, class S>
__device__ __forceinline__ typename S::Parked* stamp_slot([[maybe_unused]] const Tiles& t,
                                                          [[maybe_unused]] int thread) {
#if FSLA_STAMPED
  static_assert(kStampSlotsFit<F>, "the stamp slots fit the tables' slack");
  static_assert(sizeof(typename S::Parked) == sizeof(StampSlot)
                    && alignof(typename S::Parked) == alignof(StampSlot),
                "warpline's parked cursor is the slot's 16 bytes");
  const auto at = tables_of<F>(t)
                  + static_cast<ops::SmemAddr>(offsetof(Tables<F>, stamp_slots)
                                               + sizeof(StampSlot) * (thread / 32));
  return reinterpret_cast<typename S::Parked*>(__cvta_shared_to_generic(at));
#else
  return nullptr;
#endif
}

//: THE CTA AT FORM `F`, its den the head's first slice's alone (`kDen`, ruled 2026-12-02: the kernel's entry switches on the slice): the
//: prologue, then each role's head (its registers, the wait for the plan's grid, the plan read), its phase's stamp and its whole body, the cursor
//: parked in the tables' slack across it (its registers are the role's) and resumed for the launch's edge (carry_arm.cuh's) -- see
//: docs/specs/kernels/carry.md
template <class Bt, class F, bool kDen, class S>
__device__ __forceinline__ void carry_cta(const ce::CarryArgs& a, const ce::Who& who, S& stamps) {
  constexpr int kSlots = Layout<Bt, F>::kSlots;
  const Tiles t = tiles_of<Bt, F>();
  zero_values<F, kSlots>(t, who.thread);
  prologue<F, kSlots>(t, who.thread);
  //: inlined at each role's call (`roles`): an outlined body is a call the steps' pipeline crosses (ptxas C7510)
  auto body = [&](const ce::Read& r, int role) __attribute__((always_inline)) {
    const Place p = place_of(a, who, r);
    phase(stamps, role < kFolds ? sites::kFold : role == kReadRole ? sites::kRead : sites::kSupply);
    auto* const slot = stamp_slot<F, S>(t, who.thread);
    stamps.park(slot);
    if (role < kFolds) {
      fold_role<F, kSlots, kDen>(a, p, role, who.slice, t, who.thread);
    } else if (role == kReadRole) {
      read_role<F, kSlots, kDen>(a, who, p, t);
    } else {
      supply_role<F, kSlots>(a, who, p, t);
    }
    stamps.resume(slot);
  };
  ce::roles(a, who, body);
}

static_assert(ce::kGroup / 32 == sites::kGroupWarps
                  && ce::kThreads / ce::kGroup == sites::kFoldGroups + 2,
              "the stamps' roles: two fold warpgroups, the readout's, the supply's");

namespace carry_proof {
//: the design's form, depth 2 at a 64-channel share and a window of 1,024
using Design = Form<2, 64, 1024, 0>;
static_assert(Design::kBoxLeaves == 512 && Design::kFoldBlocks == 4,
              "at 64 channels the box is 512 leaves, four blocks a fold");
//: the 32-channel share's: the same accumulators hold twice the leaves -- FIXED by the form's arithmetic at the step's M of 64 and the
//: folds' 2 x 128 x 128 accumulators: 1,024 leaves, a 64-byte row each, 16 bytes a leaf of den
using Narrow = Form<2, 32, 1024, 0>;
static_assert(
    Narrow::kBoxLeaves == 1024 && Narrow::kFoldBlocks == 8 && sizeof(Image<Narrow>) == 80 * 1024,
    "at 32 channels the box is 1,024 leaves, eight blocks a fold, its image 64 KB and its den plane 16 KB");
static_assert(kStagedBytes == 288 && kStagedRow == 288,
              "a staged row: the widest level's 256 bytes, three words, the scales, to 16 bytes");
static_assert(sizeof(FoldSlot<Design>) == 27 * 1024 && sizeof(ReadSlot) == 19 * 1024
                  && sizeof(Image<Design>) == 72 * 1024,
              "the slots' and the image's sizes");
}  // namespace carry_proof

}  // namespace detail
}  // namespace carry
}  // namespace fsla
