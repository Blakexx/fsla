// csrc/fsla/src/common/atoms/tensor.cuh -- the hopper tensor step (`wgmma`) and a warpgroup's registers, one PTX instruction each.
// see docs/guides/atoms.md
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"

namespace fsla {
namespace ops {

//: A STEP'S SHARED-MEMORY OPERAND, unswizzled -- see docs/guides/atoms.md
__device__ __forceinline__ uint64_t step_operand_lines(uint32_t line, StepLines lbo,
                                                       StepLines sbo) {
  //: FIXED by the instruction's descriptor: 14 bits a field, the two offsets at bits 16 and 32
  constexpr uint32_t kField = 0x3fffu;
  return uint64_t(line & kField) | (uint64_t(lbo.value & kField) << 16)
         | (uint64_t(sbo.value & kField) << 32);
}

__device__ __forceinline__ uint64_t step_operand(SmemAddr a, StepLines lbo, StepLines sbo) {
  return step_operand_lines(a >> 4, lbo, sbo);
}

//: THE ROWS FORM's swizzle at a row of `Channels` bf16 (32 or 64): a row 64 or 128 bytes, its 16-byte pieces turned by the address's bits 7 on
//: (the 64- or 128-byte swizzle), its operand's 8-row groups 512 or 1,024 bytes -- see docs/guides/atoms.md
template <int Channels>
struct RowsForm {
  //: FIXED by the swizzles: the 64-byte one holds a row of 32 bf16, the 128-byte one a row of 64
  static_assert(Channels == 32 || Channels == 64, "the rows form holds a row of 32 or 64 channels");
  static constexpr uint32_t kRowBytes = 2 * Channels, kPieces = kRowBytes / 16;
  //: FIXED by the instruction's descriptor: layout type 1 at bit 62 is the 128-byte swizzle, 2 the 64-byte
  static constexpr uint64_t kSwizzle = uint64_t{Channels == 64 ? 1u : 2u} << 62;
  //: an 8-row group's 16-byte lines: the step's K 8-15 that many lines on
  static constexpr uint32_t kGroupLines = 8 * kRowBytes / 16;
};

//: A STEP'S OPERAND OF 16 ROWS, each one K entry's `Channels` values in a row of the rows form, read through its swizzle; `a` is on the swizzle's
//: 8-row boundary -- see docs/guides/atoms.md
template <int Channels>
__device__ __forceinline__ uint64_t step_operand_rows(SmemAddr a) {
  using R = RowsForm<Channels>;
  return step_operand(a, StepLines{R::kGroupLines}, StepLines{R::kGroupLines}) | R::kSwizzle;
}

//: A K-MAJOR STEP OPERAND THROUGH THE 128-BYTE SWIZZLE, a row 128 bytes -- see docs/guides/atoms.md
__device__ __forceinline__ uint64_t step_operand_k128(SmemAddr a) {
  constexpr uint32_t kAtomLines = 64;
  constexpr uint64_t kSwizzle128 = uint64_t{1} << 62;
  return step_operand(a, StepLines{1}, StepLines{kAtomLines}) | kSwizzle128;
}

//: WHERE A ROW'S PIECE LIES in the rows form: piece `piece` of the row at `row`, its place turned by the row address's bits 7 on -- see
//: docs/guides/atoms.md
template <int Channels>
__device__ __forceinline__ SmemAddr step_row_piece(SmemAddr row, uint32_t piece) {
  using R = RowsForm<Channels>;
  return row + ((piece ^ ((row >> 7) & (R::kPieces - 1))) << 4);
}

//: A PIECE'S PLACE IN ROW `m` OF A GROUP OF `kPieces` ROWS in the rows form, `at` the group's first row's piece (`step_row_piece` of a row on a
//: group's boundary): the turn is `m`'s alone, so a constant `m` is an XOR and a displacement -- see docs/guides/atoms.md
template <int Channels>
__device__ __forceinline__ SmemAddr step_group_piece(SmemAddr at, uint32_t m) {
  using R = RowsForm<Channels>;
  return (at ^ ((((m * R::kRowBytes) >> 7) & (R::kPieces - 1)) << 4)) + m * R::kRowBytes;
}

//: THE EDGES OF A GROUP OF STEPS -- see docs/guides/atoms.md
__device__ __forceinline__ void steps_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void steps_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

//: wait until at most `InFlight` committed groups are in flight
template <int InFlight>
__device__ __forceinline__ void steps_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" : : "n"(InFlight) : "memory");
}

//: A REGISTER A STEP WROTE, held behind the wait the compiler cannot see it depends on
__device__ __forceinline__ void step_hold(float& r) { asm volatile("" : "+f"(r) : : "memory"); }

#define FSLA_STEP_D8(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])

//: 64 BY 16 BY 16 with A M|N-major (rows, or bricks) and B K-major -- see docs/guides/atoms.md
__device__ __forceinline__ void step_n16_rows(float (&d)[8], uint64_t a, uint64_t b, bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, "
      "%8, %9, p, 1, 1, 1, 0; }"
      : FSLA_STEP_D8(d)
      : "l"(a), "l"(b), "r"(static_cast<int>(add)));
}

//: 64 BY 16 BY 16, bf16 into fp32, A K-major and B K-major: `d` += A [64 x 16] B [16 x 16], or `d` = A B -- see docs/guides/atoms.md
__device__ __forceinline__ void step_n16(float (&d)[8], uint64_t a, uint64_t b, bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, "
      "%8, %9, p, 1, 1, 0, 0; }"
      : FSLA_STEP_D8(d)
      : "l"(a), "l"(b), "r"(static_cast<int>(add)));
}

//: 64 BY 64 BY 16, both operands M|N-major, the accumulator four 16-column sets end to end -- see docs/guides/atoms.md
__device__ __forceinline__ void step_n64(float (&d0)[8], float (&d1)[8], float (&d2)[8],
                                         float (&d3)[8], uint64_t a, uint64_t b, bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, "
      "%20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 1, 1; }"
      : FSLA_STEP_D8(d0), FSLA_STEP_D8(d1), FSLA_STEP_D8(d2), FSLA_STEP_D8(d3)
      : "l"(a), "l"(b), "r"(static_cast<int>(add)));
}

#define FSLA_STEP_D8_AT(d, o)                                                                     \
  "+f"(d[o + 0]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), \
      "+f"(d[o + 6]), "+f"(d[o + 7])

//: 64 BY N BY 16, bf16 into fp32, both operands K-major (`N` 16, 32 or 64: no step is wider, docs/specs/kernels/carry-execution-tile.md): `d` +=
//: A [64 x 16] B [16 x N], or `d` = A B -- see docs/guides/atoms.md
template <int N>
__device__ __forceinline__ void step_k(float (&d)[N / 2], uint64_t a, uint64_t b, bool add);

template <>
__device__ __forceinline__ void step_k<16>(float (&d)[8], uint64_t a, uint64_t b, bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7"
      "}, %8, %9, p, 1, 1, 0, 0; }"
      : FSLA_STEP_D8_AT(d, 0)
      : "l"(a), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_k<32>(float (&d)[16], uint64_t a, uint64_t b, bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
      "}, %16, %17, p, 1, 1, 0, 0; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8)
      : "l"(a), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_k<64>(float (&d)[32], uint64_t a, uint64_t b, bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, %32, %33, p, 1, 1, 0, 0; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8), FSLA_STEP_D8_AT(d, 16), FSLA_STEP_D8_AT(d, 24)
      : "l"(a), "l"(b), "r"(static_cast<int>(add)));
}

//: 64 BY N BY 16 WITH A FROM THE WARPGROUP'S REGISTERS and B M|N-major rows (`step_operand_rows<N>`), `N` 32 or 64: a thread's 8 bf16 of A as 4
//: words in an accumulator's layout (word 0 row g columns 2t, 2t + 1; word 1 row g + 8; words 2, 3 the same at columns 8 on); `d` += A B, or
//: `d` = A B -- see docs/guides/atoms.md
template <int N>
__device__ __forceinline__ void step_ra_rows(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t b,
                                             bool add);

template <>
__device__ __forceinline__ void step_ra_rows<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t b,
                                                 bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
      "}, {%16, %17, %18, %19}, %20, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_ra_rows<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t b,
                                                 bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8), FSLA_STEP_D8_AT(d, 16), FSLA_STEP_D8_AT(d, 24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

//: 64 BY 8 BY 16 WITH A FROM THE WARPGROUP'S REGISTERS and B K-major (`step_operand`): A as `step_ra_rows`'; `d` += A B, or `d` = A B -- see
//: docs/guides/atoms.md
__device__ __forceinline__ void step_ra_n8(float (&d)[4], const uint32_t (&a)[4], uint64_t b,
                                           bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, %8, p, 1, 1, 0; }"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

#define FSLA_STEP_D4_AT(d, o) "+f"(d[o + 0]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3])

//: 64 BY N BY 16 WITH A FROM THE WARPGROUP'S REGISTERS and B M|N-major unswizzled (`step_operand`: a line one K's 8 columns, K 8-15 `lbo` lines
//: on, the next 8 columns `sbo` lines on), `N` 8 to 64 in eights (no step is wider, docs/specs/kernels/carry-execution-tile.md): A as
//: `step_ra_rows`'; `d` += A B, or `d` = A B -- see docs/guides/atoms.md
template <int N>
__device__ __forceinline__ void step_ra_mn(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t b,
                                           bool add);

template <>
__device__ __forceinline__ void step_ra_mn<8>(float (&d)[4], const uint32_t (&a)[4], uint64_t b,
                                              bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3"
      "}, {%4, %5, %6, %7}, %8, p, 1, 1, 1; }"
      : FSLA_STEP_D4_AT(d, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_ra_mn<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t b,
                                               bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7"
      "}, {%8, %9, %10, %11}, %12, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_ra_mn<24>(float (&d)[12], const uint32_t (&a)[4], uint64_t b,
                                               bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11"
      "}, {%12, %13, %14, %15}, %16, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D4_AT(d, 8)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_ra_mn<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t b,
                                               bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
      "}, {%16, %17, %18, %19}, %20, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_ra_mn<40>(float (&d)[20], const uint32_t (&a)[4], uint64_t b,
                                               bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %25, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19"
      "}, {%20, %21, %22, %23}, %24, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8), FSLA_STEP_D4_AT(d, 16)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_ra_mn<48>(float (&d)[24], const uint32_t (&a)[4], uint64_t b,
                                               bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23"
      "}, {%24, %25, %26, %27}, %28, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8), FSLA_STEP_D8_AT(d, 16)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_ra_mn<56>(float (&d)[28], const uint32_t (&a)[4], uint64_t b,
                                               bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %33, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27"
      "}, {%28, %29, %30, %31}, %32, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8), FSLA_STEP_D8_AT(d, 16), FSLA_STEP_D4_AT(d, 24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

template <>
__device__ __forceinline__ void step_ra_mn<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t b,
                                               bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 1; }"
      : FSLA_STEP_D8_AT(d, 0), FSLA_STEP_D8_AT(d, 8), FSLA_STEP_D8_AT(d, 16), FSLA_STEP_D8_AT(d, 24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(static_cast<int>(add)));
}

#define FSLA_STEP_I8_AT(d, o)                                                                     \
  "+r"(d[o + 0]), "+r"(d[o + 1]), "+r"(d[o + 2]), "+r"(d[o + 3]), "+r"(d[o + 4]), "+r"(d[o + 5]), \
      "+r"(d[o + 6]), "+r"(d[o + 7])

//: 64 BY 64 BY 32, u8 by u8 into s32 (the integer step), both operands K-major unswizzled (`step_operand`: a line a row's or a column's 16
//: digits, the next 16 digits `lbo` lines on, the next 8 rows `sbo` lines on): `d` += A [64 x 32] B [32 x 64], or `d` = A B, exact --
//: see docs/guides/atoms.md
__device__ __forceinline__ void step_u8_n64(int (&d)[32], uint64_t a, uint64_t b, bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.u8 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, %32, %33, p; }"
      : FSLA_STEP_I8_AT(d, 0), FSLA_STEP_I8_AT(d, 8), FSLA_STEP_I8_AT(d, 16), FSLA_STEP_I8_AT(d, 24)
      : "l"(a), "l"(b), "r"(static_cast<int>(add)));
}

//: AN INTEGER REGISTER A STEP WROTE, held behind the wait as `step_hold` holds an fp32 one
__device__ __forceinline__ void step_hold_int(int& r) { asm volatile("" : "+r"(r) : : "memory"); }

#undef FSLA_STEP_I8_AT
#undef FSLA_STEP_D4_AT
#undef FSLA_STEP_D8_AT
#undef FSLA_STEP_D8

//: A WARPGROUP'S REGISTERS A THREAD, lowered or raised -- see docs/guides/atoms.md
template <int Count>
__device__ __forceinline__ void registers_down() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" : : "n"(Count));
}

template <int Count>
__device__ __forceinline__ void registers_up() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" : : "n"(Count));
}

}  // namespace ops
}  // namespace fsla
