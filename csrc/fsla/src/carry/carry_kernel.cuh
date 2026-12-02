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
#include "carry/carry_supply.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/tensor.cuh"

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

//: THE CTA AT FORM `F`: the prologue, then each role's head (its registers, the wait for the plan's grid, the plan read) and its whole body, the
//: kernel's launch edges around it (carry.cu's) -- see docs/specs/kernels/carry.md
template <class Bt, class F>
__device__ __forceinline__ void carry_cta(const ce::CarryArgs& a, const ce::Who& who) {
  constexpr int kSlots = Layout<Bt, F>::kSlots;
  const Tiles t = tiles_of<Bt, F>();
  zero_values<F, kSlots>(t, who.thread);
  prologue<F, kSlots>(t, who.thread);
  auto body = [&](const ce::Read& r, int role) {
    const Place p = place_of(a, who, r);
    if (role < kFolds) {
      fold_role<F, kSlots>(a, p, role, t, who.thread);
    } else if (role == kReadRole) {
      read_role<F, kSlots>(a, who, p, t);
    } else {
      supply_role<F, kSlots>(a, who, p, t);
    }
  };
  ce::roles(a, who, body);
}

namespace carry_proof {
//: the design's form, depth 2 at a 64-channel share and a window of 1,024
using Design = Form<2, 64, 1024, 0>;
static_assert(Design::kBoxLeaves == 512 && Design::kFoldBlocks == 4,
              "at 64 channels the box is 512 leaves, four blocks a fold");
static_assert(kStagedBytes == 288 && kStagedRow == 288,
              "a staged row: the widest level's 256 bytes, three words, the scales, to 16 bytes");
static_assert(sizeof(FoldSlot<Design>) == 27 * 1024 && sizeof(ReadSlot) == 19 * 1024
                  && sizeof(Image<Design>) == 72 * 1024,
              "the slots' and the image's sizes");
}  // namespace carry_proof

}  // namespace detail
}  // namespace carry
}  // namespace fsla
