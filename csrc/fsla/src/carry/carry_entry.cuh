// THE CARRY'S ENTRY -- docs/specs/kernels/carry.md
// The carry as the planning launch's dependent: its arguments, its prologue as designed, each role's wait and plan read, its launch.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/tensor.cuh"
#include "plan/carry_plan.h"

namespace fsla {
namespace carry {
namespace entry {

namespace ops = ::fsla::ops;

//: THE CARRY'S ARGUMENTS, what a carry CTA reads and writes -- see docs/specs/kernels/carry.md
struct CarryArgs {
  const std::uint8_t* workspace;
  plan::CarryPlanLayout layout;
  const __nv_bfloat16* values;
  const std::uint8_t* rows[plan::kPlanSides][plan::kCarryMaxLevels];
  //: a write level's scales (the read side's never: the readout's sums leave the reader factor out, docs/specs/kernels/carry-readout.md#scales); a
  //: side's digits' unit, `kRowTop^-1` a level to the call's depth, each coefficient's (docs/specs/kernels/carry.md#expansion-form)
  const float* scales[plan::kCarryMaxLevels];
  float unit;
  //: the state's planes, `[B H_w, N / 16, page bytes]` (none where the call has none), its stored width and pages a write head, and each declared
  //: level's stride in its leaf order
  const std::uint8_t* state_in;
  std::uint8_t* state_out;
  int state_dv;
  std::int64_t state_pages;
  int leaf_stride[plan::kCarryMaxLevels];
  float* num;
  float* den;
  std::int64_t tokens;
  int windows;
  int write_heads, read_heads, group;
  //: the head's channels, the share's and its slices (docs/specs/kernels/carry-carve.md#channel-share)
  int d_v, dv, slices;
  int box_bits;
  int levels;
  int width_bits[plan::kCarryMaxLevels];
  int cta_leaves;
};

//: FIXED by the CTA's layout (docs/specs/kernels/carry.md): two fold warpgroups, the readout warpgroup, the supply's four warps
constexpr int kGroup = 128;
constexpr int kThreads = 4 * kGroup;

//: THE ROLES' REGISTERS a thread at a share's channels, set once at each role's head (docs/specs/kernels/carry.md#register-split)
template <int kChannels>
struct Split {
  static constexpr int kFold = kChannels == 32 ? 192 : 184, kRead = kChannels == 32 ? 64 : 80,
                       kSupply = 64;
  //: a CTA's, which the card's register file holds (carry_kernel.cuh's check)
  static constexpr int kCta = 2 * kGroup * kFold + kGroup * kRead + kGroup * kSupply;
};

//: FIXED by the slots' barriers: a full one counts its supply warp's lanes twice (each lane's copies landed, and its stores into the slot released),
//: an empty one its consumer warpgroup's threads
constexpr int kFullArrivals = 2 * 32;
constexpr int kLevels = plan::kCarryMaxLevels;

//: THE CTA'S INDICES, read once at the kernel's entry: its thread, its box and its slice of the head's channels (the grid's x, a slice's boxes
//: in a run), write head (y) and batch (z)
struct Who {
  int thread;
  int box, head, batch;
  int slice;
};

//: the indices from the entry's reads: the grid's x a slice's `2^box_bits` boxes, then the next slice's
__device__ __forceinline__ Who who_of(const CarryArgs& a, int thread, int x, int y, int z) {
  return {thread, x & ((1 << a.box_bits) - 1), y, z, x >> a.box_bits};
}

//: THE PLAN AS A ROLE READS IT, after the wait: the record's box and tiles, a 16-byte word at a time
struct Read {
  int box[plan::kCarryMaxLevels], fold_tile[plan::kCarryMaxLevels],
      read_tile[plan::kCarryMaxLevels];
};

__device__ __forceinline__ Read read_plan(const std::uint8_t* workspace) {
  const auto* const p = reinterpret_cast<const plan::CarryPlan*>(workspace);
  Read r{};
#pragma unroll
  for (int l = 0; l < kLevels; ++l) {
    r.box[l] = __ldcg(&p->box[l]);
    r.fold_tile[l] = __ldcg(&p->fold_tile[l]);
    r.read_tile[l] = __ldcg(&p->read_tile[l]);
  }
  return r;
}

//: A ROLE'S HEAD: its registers (`S`, the share's `Split`), the wait for the plan's grid (every thread: what it reads next the plan wrote), the plan read; `Body` is the
//: carry's CTA (`carry_cta`), taking the read plan and the role
template <class S, class Body>
__device__ __forceinline__ void roles(const CarryArgs& a, const Who& who, Body& body) {
  const int role = who.thread / kGroup;
  if (role < 2) {
    ops::registers_up<S::kFold>();
    ops::dependency_wait();
    body(read_plan(a.workspace), role);
  } else if (role == 2) {
    ops::registers_down<S::kRead>();
    ops::dependency_wait();
    body(read_plan(a.workspace), role);
  } else {
    ops::registers_down<S::kSupply>();
    ops::dependency_wait();
    body(read_plan(a.workspace), role);
  }
}

//: THE DEPENDENT LAUNCH of a carry kernel after the planning launch on `stream` -- see docs/specs/kernels/carry.md
template <class... Kernel, class... A>
cudaError_t launch_dependent(void (*kernel)(Kernel...), dim3 grid, std::size_t smem,
                             cudaStream_t stream, bool programmatic, A... args) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = programmatic ? 1 : 0;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

}  // namespace entry
}  // namespace carry
}  // namespace fsla
