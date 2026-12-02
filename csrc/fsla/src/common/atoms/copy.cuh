// csrc/fsla/src/common/atoms/copy.cuh -- THE STAGED COPIES: global to shared without the issuing thread, their groups
// and waits, and the 16-byte quantum moved synchronously; a concern of the baseline operations (`common/ops.cuh`). see
// docs/guides/atoms.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/arch_caps.cuh"

#include "common/atoms/address.cuh"

namespace fsla {
namespace ops {

//: FIXED by the instruction, on every card: a copy of `cp.async` moves at most 16 bytes a thread.
//: Bytes moved by one `stage_tile`.  A FACT OF THE OPERATION, not of the -- see docs/guides/atoms.md
constexpr int kStageBytes = 16;

__device__ __forceinline__ void stage_tile(SmemAddr dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

//: THE SAME COPY WITH ITS SOURCE RUN PREDICATED: a dead quantum zero-fills and reads
//: nothing. -- see docs/guides/atoms.md
__device__ __forceinline__ void stage_tile_if(SmemAddr dst, const void* src, bool live) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
               "r"(live ? kStageBytes : 0));
}

//: THE SAME COPY OF A RUN'S FIRST `bytes` (0 to 16), the rest zero-filled. -- see docs/guides/atoms.md
__device__ __forceinline__ void stage_tile_n(SmemAddr dst, const void* src, ByteCount bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
               "r"(bytes.value));
}

//: THE SAME COPY AT A NARROWER QUANTUM. -- see docs/guides/atoms.md
template <int Bytes>
__device__ __forceinline__ void stage_run(SmemAddr dst, const void* src) {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == kStageBytes,
                "an asynchronous run is 4, 8 or `kStageBytes` bytes");
  if constexpr (Bytes == kStageBytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(Bytes));
  }
}

//: THE SAME NARROWER COPY WITH ITS SOURCE RUN PREDICATED. -- see docs/guides/atoms.md
template <int Bytes>
__device__ __forceinline__ void stage_run_if(SmemAddr dst, const void* src, bool live) {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == kStageBytes,
                "an asynchronous run is 4, 8 or `kStageBytes` bytes");
  if constexpr (Bytes == kStageBytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(live ? Bytes : 0));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n" ::"r"(dst), "l"(src), "n"(Bytes),
                 "r"(live ? Bytes : 0));
  }
}

//: THE SAME COPY ISSUED BY THE LIVE LANES ALONE (the calibration rows' form). -- see
//: docs/guides/atoms.md
template <int Bytes>
__device__ __forceinline__ void stage_run_lanes(SmemAddr dst, const void* src, bool live) {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == kStageBytes,
                "an asynchronous run is 4, 8 or `kStageBytes` bytes");
  if constexpr (Bytes == kStageBytes) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p cp.async.cg.shared.global [%0], [%1], 16;\n}\n" ::
            "r"(dst),
        "l"(src), "r"((int)live));
  } else {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p cp.async.ca.shared.global [%0], [%1], %2;\n}\n" ::
            "r"(dst),
        "l"(src), "n"(Bytes), "r"((int)live));
  }
}

//: `stage_run_lanes` WITH AN L2 POLICY: the live lanes' copy carries `policy` (`l2_evict_first`, `l2_evict_last`, memory.cuh's) -- see
//: docs/guides/atoms.md
template <int Bytes>
__device__ __forceinline__ void stage_run_lanes(SmemAddr dst, const void* src, bool live,
                                                uint64_t policy) {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == kStageBytes,
                "an asynchronous run is 4, 8 or `kStageBytes` bytes");
  if constexpr (Bytes == kStageBytes) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n"
        "@p cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %3;\n}\n" ::"r"(dst),
        "l"(src), "r"((int)live), "l"(policy));
  } else {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n"
        "@p cp.async.ca.shared.global.L2::cache_hint [%0], [%1], %2, %4;\n}\n" ::"r"(dst),
        "l"(src), "n"(Bytes), "r"((int)live), "l"(policy));
  }
}

__device__ __forceinline__ void stage_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int KeepInFlight>
__device__ __forceinline__ void stage_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(KeepInFlight));
}

//: the 16-byte quantum into shared memory, addressed.  The segment's dead rows are -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_vec16(SmemAddr a, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

//: the 16-byte quantum back out, addressed: four words a lane.
__device__ __forceinline__ uint4 load_shared_vec16(SmemAddr a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a)
               : "memory");
  return v;
}

//: The 16-byte quantum, synchronously. -- see docs/guides/atoms.md
__device__ __forceinline__ uint4 load_vec16(const void* p) {
  return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void store_vec16(void* p, const uint4& v) {
  *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ void copy_shared_to_global_16b(void* dst, const void* src) {
  store_vec16(dst, load_vec16(src));
}

//: A RUN OF GLOBAL MEMORY PREFETCHED INTO L2 by one bulk instruction (`cp.async.bulk.prefetch.L2`, sm_90+): `bytes` a multiple of 16 from a 16-byte boundary,
//: nothing waited for -- see docs/guides/atoms.md
__device__ __forceinline__ void prefetch_l2(const void* p, ByteCount bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes.value) : "memory");
}

//: THE BULK COPY IN (`cp.async.bulk`, sm_90): `bytes` (a multiple of 16) of global memory from a 16-byte boundary into shared memory at `dst`, its
//: bytes completing the barrier `bar` (stated by `mbar_expect_bytes`); one thread issues it -- see docs/guides/atoms.md
__device__ __forceinline__ void stage_bulk(SmemAddr dst, const void* src, ByteCount bytes,
                                           SmemAddr bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(dst),
      "l"(src), "r"(bytes.value), "r"(bar)
      : "memory");
}

//: THE TENSOR COPY IN (`cp.async.bulk.tensor`, sm_90): the box at the coordinates of the 2-d (or 3-d) tensor `map`
//: describes, into shared memory at `dst`, its bytes completing the barrier `bar` (stated by `mbar_expect_bytes`);
//: `map` a kernel's `__grid_constant__` tensor map, one thread issues it -- see docs/guides/atoms.md
__device__ __forceinline__ void stage_box_2d(SmemAddr dst, const void* map, int c0, int c1,
                                             SmemAddr bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
      "l"(map), "r"(c0), "r"(c1), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void stage_box_3d(SmemAddr dst, const void* map, int c0, int c1, int c2,
                                             SmemAddr bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(dst),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar)
      : "memory");
}

}  // namespace ops
}  // namespace fsla
