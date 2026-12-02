// csrc/fsla/src/common/atoms/address.cuh -- THE ADDRESSES: shared addresses, gathered and pinned bases, the state
// plane's page translation and the facts' per-atom bits; a concern of the baseline operations (`common/ops.cuh`). see
// docs/guides/atoms.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/arch_caps.cuh"

namespace fsla {
namespace ops {

using SmemAddr = uint32_t;

//: A COUNT OF BYTES at an interface (a transfer's size, a barrier's expected bytes): its own type, so a byte count never stands where an
//: address, an index or a line count does -- see docs/guides/atoms.md
struct ByteCount {
  uint32_t value;
};

//: AN OFFSET IN 16-BYTE LINES, a step operand's leading and strided offsets (`step_operand`): its own type, so it never stands where a byte count does
struct StepLines {
  uint32_t value;
};

__device__ __forceinline__ SmemAddr smem_addr(const void* p) {
  return static_cast<SmemAddr>(__cvta_generic_to_shared(p));
}

//: A SHARED ADDRESS ORDERED AFTER A HELD VALUE, `at` formed from `held` (a data dependency) -- see docs/guides/atoms.md
__device__ __forceinline__ SmemAddr after(SmemAddr at, float held) {
  SmemAddr out;
  asm("{ .reg .f32 d; .reg .s32 z; sub.f32 d, %2, %2; cvt.rzi.s32.f32 z, d; add.u32 %0, %1, z; }"
      : "=r"(out)
      : "r"(at), "f"(held));
  return out;
}

//: A GATHERED ROW'S ADDRESS: a base formed once, displaced by a 32-bit BYTE -- see docs/guides/atoms.md
__device__ __forceinline__ const void* gather_ptr(const void* base, uint32_t off) {
  const void* p;
  asm("{ .reg .u64 t; cvt.u64.u32 t, %2; add.u64 %0, %1, t; }" : "=l"(p) : "l"(base), "r"(off));
  __builtin_assume(__isGlobal(p));
  return p;
}

//: A GATHERED ROW'S ADDRESS BY ITS INDEX: a 64-bit base plus a 32-bit index times a 32-bit stride, one widening multiply-add -- see
//: docs/guides/atoms.md
__device__ __forceinline__ const void* gather_wide(const void* base, uint32_t index,
                                                   uint32_t stride) {
  const void* p;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(p) : "r"(index), "r"(stride), "l"(base));
  __builtin_assume(__isGlobal(p));
  return p;
}

//: THE SAME OF A WRITTEN ROW (an add's or a store's target)
__device__ __forceinline__ void* gather_wide(void* base, uint32_t index, uint32_t stride) {
  void* p;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(p) : "r"(index), "r"(stride), "l"(base));
  __builtin_assume(__isGlobal(p));
  return p;
}

//: A BASE THE COMPILER MUST KEEP RATHER THAN RE-DERIVE.  The value is unchanged; -- see docs/guides/atoms.md
template <class T>
__device__ __forceinline__ T* pin_address(T* p) {
  asm("" : "+l"(p));
  return p;
}

__device__ __forceinline__ void* gather_ptr(void* base, uint32_t off) {
  void* p;
  asm("{ .reg .u64 t; cvt.u64.u32 t, %2; add.u64 %0, %1, t; }" : "=l"(p) : "l"(base), "r"(off));
  __builtin_assume(__isGlobal(p));
  return p;
}

}  // namespace ops
}  // namespace fsla
