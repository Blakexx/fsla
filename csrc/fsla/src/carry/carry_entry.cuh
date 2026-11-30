// THE CARRY'S ENTRY -- docs/internals/carry/carry_entry.md
// The carry as the planning launch's dependent: its arguments, its prologue as designed, each role's wait and plan read (the body a STUB), its launch.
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

namespace ops = ::denseref::ops;

//: THE CARRY'S ARGUMENTS, what a carry CTA reads and writes -- see docs/internals/carry/carry_entry.md#args
struct CarryArgs {
  const std::uint8_t* workspace;
  plan::CarryPlanLayout layout;
  const __nv_bfloat16* values;
  const std::uint8_t* rows[plan::kPlanSides][plan::kCarryMaxLevels];
  const float* scales[plan::kPlanSides][plan::kCarryMaxLevels];
  const __nv_bfloat16* state_in;
  __nv_bfloat16* state_out;
  float* bound;
  const float* growth;
  float* num;
  float* den;
  std::int64_t tokens;
  int windows;
  int write_heads, read_heads, group;
  int d_v, dv, slices;
  int levels;
  int width_bits[plan::kCarryMaxLevels];
  int cta_leaves;
};

//: FIXED by the CTA's layout (docs/architecture/hopper-carry.md#the-cta): two fold warpgroups, the readout warpgroup, the supply's four warps; each role's
//: registers a thread, set once at its head
constexpr int kGroup = 128;
constexpr int kThreads = 4 * kGroup;
constexpr int kFoldRegisters = 184, kReadRegisters = 80, kSupplyRegisters = 64;
static_assert(2 * kGroup * kFoldRegisters + kGroup * kReadRegisters + kGroup * kSupplyRegisters
                  <= 65536,
              "the roles' registers fit the multiprocessor's file");
//: THE SLOTS' BARRIERS (docs/lab/carry_roles.md's composed CTA; the rings' depths are NOT DESIGNED): a full barrier a (ring, slot) and an empty one a
//: (consumer, slot), the two folds' and the readout's, two slots each; a full one counts its supply warp's lanes twice (each lane's copies landed, and
//: its stores into the slot released), an empty one its consumer warpgroup's threads
constexpr int kConsumers = 3, kSlots = 2, kBarriers = 2 * kConsumers * kSlots;
constexpr int kFullArrivals = 2 * 32;
constexpr int kLevels = plan::kCarryMaxLevels;

//: a slot barrier's word: the full ones first, a consumer's slots together
__device__ __forceinline__ ops::SmemAddr barrier_at(ops::SmemAddr base, int kind, int consumer,
                                                    int slot) {
  return base + static_cast<ops::SmemAddr>(8 * ((kind * kConsumers + consumer) * kSlots + slot));
}

//: THE PROLOGUE, what a carry CTA does before it reads anything the plan's grid writes -- see docs/internals/carry/carry_entry.md#prologue
__device__ __forceinline__ void prologue(std::uint64_t* barriers) {
  const int tid = static_cast<int>(threadIdx.x);
  const ops::SmemAddr base = ops::smem_addr(barriers);
  if (tid < kConsumers * kSlots) {
    ops::mbar_init(barrier_at(base, 0, tid / kSlots, tid % kSlots), kFullArrivals);
    ops::mbar_init(barrier_at(base, 1, tid / kSlots, tid % kSlots), kGroup);
  }
  ops::async_fence();
  __syncthreads();
}

//: THE PLAN AS A ROLE READS IT, after the wait: the record's box and tiles, a 16-byte word at a time
struct Read {
  int box[plan::kCarryMaxLevels], fold_tile[plan::kCarryMaxLevels],
      read_tile[plan::kCarryMaxLevels];
  int f16;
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
  r.f16 = __ldcg(&p->f16);
  return r;
}

//: A ROLE'S HEAD: its registers, the wait for the plan's grid (every thread: what it reads next the plan wrote), the plan read; the role's body is the
//: carry's (NOT BUILT) -- here `Body` takes the read plan and the role
template <class Body>
__device__ __forceinline__ void roles(const CarryArgs& a, Body& body) {
  const int role = static_cast<int>(threadIdx.x) / kGroup;
  if (role < 2) {
    ops::registers_up<kFoldRegisters>();
    ops::dependency_wait();
    body(read_plan(a.workspace), role);
  } else if (role == 2) {
    ops::registers_down<kReadRegisters>();
    ops::dependency_wait();
    body(read_plan(a.workspace), role);
  } else {
    ops::registers_down<kSupplyRegisters>();
    ops::dependency_wait();
    body(read_plan(a.workspace), role);
  }
}

//: THE DEPENDENT LAUNCH of a carry kernel after the planning launch on `stream` -- see docs/internals/carry/carry_entry.md#launch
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
