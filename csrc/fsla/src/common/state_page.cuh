#pragma once

// THE STATE PAGE: an atom of 16 leaves as the MIRRORED RECORD, 16 records then the atom's lo plane, and its one accessor.
// The geometry is one text for the host and the device (the carry's work function prices a page's bytes by it, plan/carry_work.h);
// the lane's reads and writes are the device's. See docs/specs/state/page.md, docs/specs/state/format.md#value-layout

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>

#include "common/ops.cuh"

#define FSLA_PAGE_FN __host__ __device__
#else
#define FSLA_PAGE_FN
#endif

namespace fsla::state_page {

//: FIXED by the format, not the card: an atom's leaves, a group's channels, a tail's bytes, its mass's and exponents' places, a chunk
constexpr uint32_t kLeaves = 16, kChannelGroup = 32, kTail = 8, kMassAt = 0, kExpAt = 4,
                   kChunk = 16;

//: THE VALUE LAYOUT at the stored width `dv` (32 to 128), the mirrored record: the one place a page offset is computed -- see
//: docs/specs/state/format.md#value-layout
struct Geometry {
  uint32_t dv;

  //: a record's bytes, the 16 records' (the lo plane's offset) and the atom's
  FSLA_PAGE_FN constexpr uint32_t record() const { return 2u * dv + kTail; }

  FSLA_PAGE_FN constexpr uint32_t records() const { return kLeaves * record(); }

  FSLA_PAGE_FN constexpr uint32_t atom() const { return records() + kLeaves * dv; }

  //: leaf `r`'s hi line, its tail and its lo line, from the atom's first byte
  FSLA_PAGE_FN constexpr uint32_t hi(uint32_t r) const {
    return r * record() + 8u * (r & 1u);
  }

  FSLA_PAGE_FN constexpr uint32_t tail(uint32_t r) const {
    return r * record() + ((r & 1u) ? 0u : 2u * dv);
  }

  FSLA_PAGE_FN constexpr uint32_t lo(uint32_t r) const { return records() + r * dv; }

  //: leaf `r`'s read window: its first byte, its bytes, and its hi and tail inside it
  FSLA_PAGE_FN constexpr uint32_t window(uint32_t r) const {
    return r * record() - 8u * (r & 1u);
  }

  FSLA_PAGE_FN constexpr uint32_t window_bytes() const { return 2u * dv + 2u * kTail; }

  FSLA_PAGE_FN constexpr uint32_t window_hi(uint32_t r) const {
    return 2u * kTail * (r & 1u);
  }

  FSLA_PAGE_FN constexpr uint32_t window_tail(uint32_t r) const {
    return (r & 1u) ? kTail : 2u * dv;
  }

  //: a pair's chunks (`[hi even][tails][hi odd]`), and the leaves whose records chunk `c` touches, as bits of the atom's 16
  FSLA_PAGE_FN constexpr uint32_t pair_chunks() const { return 2u * record() / kChunk; }

  FSLA_PAGE_FN constexpr uint32_t chunk_leaves(uint32_t c) const {
    const uint32_t pair = c / pair_chunks(), q = c - pair * pair_chunks(), tails = 2u * dv / kChunk;
    return (q < tails ? 1u : q == tails ? 3u : 2u) << (2u * pair);
  }
};

//: THE LAYOUT at a compile-time width: the geometry's constants, and its offsets a leaf at a time
template <int DV>
struct Layout {
  static_assert(
      DV % 32 == 0 && DV >= 32 && DV <= 128,
      "a channel group is 32 channels, and a tail holds the mass and at most four exponents");

  //: the geometry at this width, made where it is used (a class-typed static is no device constant)
  FSLA_PAGE_FN static constexpr Geometry at() { return Geometry{static_cast<uint32_t>(DV)}; }

  static constexpr uint32_t kRecord = at().record(), kRecords = at().records(), kAtom = at().atom(),
                            kWindowBytes = at().window_bytes();
  //: an atom's chunks, its records' (a whole read atom's), a window's and a lo line's
  static constexpr int kAtomChunks = static_cast<int>(kAtom / kChunk),
                       kReadChunks = static_cast<int>(kRecords / kChunk),
                       kWindowChunks = static_cast<int>(kWindowBytes / kChunk),
                       kLoChunks = DV / static_cast<int>(kChunk);
  static_assert(kRecord % kChunk == 8 && kRecords % kChunk == 0 && kAtom % 64 == 0,
                "records are 8 past a chunk, an atom whole 64-byte blocks");

  FSLA_PAGE_FN static constexpr uint32_t hi(int r) {
    return at().hi(static_cast<uint32_t>(r));
  }

  FSLA_PAGE_FN static constexpr uint32_t tail(int r) {
    return at().tail(static_cast<uint32_t>(r));
  }

  FSLA_PAGE_FN static constexpr uint32_t lo(int r) {
    return at().lo(static_cast<uint32_t>(r));
  }

  FSLA_PAGE_FN static constexpr uint32_t window(int r) {
    return at().window(static_cast<uint32_t>(r));
  }

  FSLA_PAGE_FN static constexpr uint32_t window_hi(int r) {
    return at().window_hi(static_cast<uint32_t>(r));
  }

  FSLA_PAGE_FN static constexpr uint32_t window_tail(int r) {
    return at().window_tail(static_cast<uint32_t>(r));
  }

  FSLA_PAGE_FN static constexpr uint32_t chunk_leaves(int c) {
    return at().chunk_leaves(static_cast<uint32_t>(c));
  }
};

#if defined(__CUDACC__)
//: A TAIL AS A LANE READS IT: the leaf's mass, and the exponent of its group `g`
struct Tail {
  float mass;
  int e;
};

//: a tail's 8-byte word: the mass its first word, exponent `g` byte `g` of the second, sign-extended by one byte permute
__device__ __forceinline__ Tail tail_of(const uint2& word, int g) {
  const uint32_t b = static_cast<uint32_t>(g) & 3u, s = 8u | b;
  Tail t;
  t.mass = __uint_as_float(word.x);
  t.e = static_cast<int>(fsla::ops::prmt(word.y, 0u, b | (s << 4) | (s << 8) | (s << 12)));
  return t;
}

//: a tail from shared memory at `at`: one 8-byte load
__device__ __forceinline__ Tail load_tail(fsla::ops::SmemAddr at, int g) {
  return tail_of(fsla::ops::load_shared_u64(at), g);
}

//: The s24 mantissa's bound and the smallest group exponent. -- see docs/specs/state/page.md
constexpr int kMantissaMax = (1 << 23) - 1;
constexpr int kExpMin = -126;

//: `2^e` for `kExpMin <= e <= 127`, as the float's exponent field.
__device__ __forceinline__ float pow2(int e) { return __int_as_float((e + 127) << 23); }

//: The exponent a group stores at, from its largest magnitude: `frexp`'s exponent less 23, from the float's field. -- see docs/specs/state/page.md
__device__ __forceinline__ int group_exponent(float amax) {
  return amax == 0.0f ? 0 : max((__float_as_int(amax) >> 23) - 149, kExpMin);
}

//: `v`'s s24 mantissa at exponent `e`: one rounding, held inside s24.
__device__ __forceinline__ int mantissa(float v, int e) {
  const int m = __float2int_rn(v * pow2(-e));
  return min(max(m, -kMantissaMax), kMantissaMax);
}

//: A lane's word `i` of its eight channels' planes. -- see docs/specs/state/page.md
__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

__device__ __forceinline__ uint32_t word(const uint2& v, int i) { return i == 0 ? v.x : v.y; }

//: Channel `c`'s s24 mantissa `hi << 8 | lo`, sign-extended by the permute's sign replication.
__device__ __forceinline__ int mantissa8(const uint4& hi, const uint2& lo, int c) {
  const uint32_t hb = 4u + 2u * static_cast<uint32_t>(c & 1);
  const uint32_t sel =
      static_cast<uint32_t>(c & 3) | (hb << 4) | ((hb + 1u) << 8) | ((8u | (hb + 1u)) << 12);
  return static_cast<int>(fsla::ops::prmt(word(lo, c >> 2), word(hi, c >> 1), sel));
}

//: Channel `c`'s s16 from the hi plane alone.
__device__ __forceinline__ int hi8(const uint4& hi, int c) {
  const int h = static_cast<int>(word(hi, c >> 1));
  return (c & 1) ? (h >> 16) : ((h << 16) >> 16);
}

//: Eight mantissas as their stored hi words: bytes 1-2 of each, two a word.
__device__ __forceinline__ uint4 pack_hi8(const int (&m)[8]) {
  using fsla::ops::prmt;
  return make_uint4(prmt(m[0], m[1], 0x6521u), prmt(m[2], m[3], 0x6521u), prmt(m[4], m[5], 0x6521u),
                    prmt(m[6], m[7], 0x6521u));
}

//: Eight mantissas as their stored lo bytes: byte 0 of each, four a word.
__device__ __forceinline__ uint2 pack_lo8(const int (&m)[8]) {
  using fsla::ops::pack_byte4;
  return make_uint2(pack_byte4(m[0], m[1], m[2], m[3], 0x0040u),
                    pack_byte4(m[4], m[5], m[6], m[7], 0x0040u));
}

#endif  // __CUDACC__

}  // namespace fsla::state_page
