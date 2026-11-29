#pragma once

// THE T=1 DECODE STEP'S DEVICE CODE: a CTA's visits, each a write head's prologue (the stage, the lists, the terms), its
// warps' walks and its finish, each component a method of one job -- see docs/internals/decode/decode_kernel.md#components

#include <cuda_bf16.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"
#include "common/smem_layout.cuh"
#include "common/state_page.cuh"
#include "decode.cuh"
#include "plan/cta_carve.h"

namespace fsla {
namespace decode {
namespace detail {

namespace ops = ::denseref::ops;
namespace sp = ::fsla::state_page;

//: a list's kind, the digits a term walks on a level: the write side's mask `W`, the read union's `U`, or their products
enum Kind { kW = 0, kUW = 1, kUnW = 2, kU = 3, kKinds = 4 };

//: a visit's parts, as a tracer marks them
enum Phase { kPhasePrologue = 0, kPhaseWalk = 1, kPhaseFinish = 2 };

//: THE KERNEL'S TRACER: it marks nothing
struct NoPhases {
  __device__ __forceinline__ void phase(int) const {}
};

//: a slot's kind word: a unit present, written, whole
enum : uint32_t { kPresent = 1u, kWritten = 2u, kWhole = 4u };

//: A UNIT'S ENTRY in a slot's header: its page, its leaf's row (a whole atom: the inner level's first row), its write
//: weight and its G read weights (a whole atom: the outer levels' products)
template <int GROUP>
struct Entry {
  uint8_t* page;
  int row;
  float w;
  float r[GROUP];
};

//: A TERM of the touched set: on each storage level its list (offset into the lists), its length and the length's
//: inverse `ceil(2^32 / n)` as a low word and a high bit; its units, positions and first position, and whether its
//: atoms are whole
template <int LEVELS>
struct Term {
  int list[LEVELS];
  int n[LEVELS];
  uint32_t mlo[LEVELS];
  uint32_t mhi[LEVELS];
  int units;
  int positions;
  int first;
  int whole;
};

//: THE VISIT'S CONTROL: the call's level geometry (once a kernel), the visit's ticket, the lists' lengths and fullness
//: and the head's positions
template <int LEVELS>
struct Control {
  int word_off[LEVELS];
  int atom_stride[LEVELS];
  int chunk_level[LEVELS * 8];
  int chunk_digit[LEVELS * 8];
  int ticket;
  int length[kKinds][LEVELS];
  int full[kKinds];
  int positions;
};

//: A UNIT RESOLVED: its page, its live leaves (its term's 16-bit kind mask on its run), its inner level's first row, and
//: the outer levels' amplitude products (the write side's, each read head's)
template <int GROUP>
struct Unit {
  uint8_t* page;
  uint32_t live;
  int base;
  float w;
  float r[GROUP];
};

//: THE ACCUMULATORS a lane: its eight channels of each head, and each head's mass
template <int GROUP>
struct Acc {
  float ch[GROUP][8];
  float m[GROUP];
};

//: A LEAF AS A LANE HOLDS IT: its eight channels' hi and lo words, its group's exponent, its mass
struct Leaf {
  uint4 hi;
  uint2 lo;
  int e;
  float mass;
};

struct Amps;
struct Masks;
struct Lists;
struct Value;
struct Terms;
struct Ctl;
struct Ring;

//: THE STEP at an arm `(DV, LEVELS, GROUP)` on the build `Bt`: its shape, its shared memory and its components --
//: see docs/internals/decode/decode_kernel.md#components
template <class Bt, int DV, int LEVELS, int GROUP>
struct Step {
  using Page = sp::Blocks<DV>;
  static constexpr int kThreads = DecodePlan<Bt::build>::kThreads, kWarps = kThreads / 32;
  //: a leaf's lanes (eight channels a lane), and the leaves a warp holds at once, a lane group each
  static constexpr int kLanes = plan::decode_leaf_lanes(DV), kGroups = plan::decode_lane_groups(DV);
  //: the write side and the G read heads
  static constexpr int kSides = 1 + GROUP;
  //: a level's widest: the one bound both contracts hold (`plan::kCarveMaxWidthBits`, one admission law)
  static constexpr int kWidth = 1 << plan::kCarveMaxWidthBits;
  //: a side's digits and mask words at the widest call
  static constexpr int kRows = LEVELS * kWidth, kWords = LEVELS * kWidth / 32;
  static constexpr int kTerms = LEVELS + 1, kCols = DV + 1;
  //: a leaf's hi line and lo line, its exponents
  static constexpr uint32_t kHiLine = 2 * DV, kLoLine = DV, kExpLeaf = DV / 32;
  //: A SCATTERED LEAF'S PIECE of a slot: its hi line, its lo line (written), its exponents' and its mass's 16-byte
  //: chunks, strided 64 past a multiple of 128 so two lane groups' lines share no bank (decode_ring's PIECES rows)
  static constexpr uint32_t kPieceBytes = 3 * DV + 32;
  static constexpr uint32_t kPiece = (kPieceBytes + 63) / 128 * 128 + 64;
  //: a written atom's chunks (its page) and a read atom's (its hi plane, then its tail of exponents and masses)
  static constexpr int kPageChunks = static_cast<int>(Page::kBytes / 16);
  static constexpr int kHiChunks = static_cast<int>(16 * kHiLine / 16);
  static constexpr int kTailChunks = static_cast<int>((Page::kBytes - Page::kExp) / 16);
  static constexpr uint32_t kData = Page::kBytes > kGroups* kPiece ? Page::kBytes : kGroups* kPiece;
  //: a lane's copies of a written atom and of a read atom, and the terms before the last
  static constexpr int kPageTrips = (kPageChunks + 31) / 32,
                       kReadTrips = (kHiChunks + kTailChunks + 31) / 32;
  static constexpr int kEarlierTerms = kTerms - 1;
  static_assert(Page::kBytes % 16 == 0 && Page::kExp % 16 == 0 && Page::kMass % 16 == 0,
                "a page moves in 16-byte chunks");
  static_assert(kKinds * LEVELS <= kWarps, "a list a warp");
  static_assert(kTerms <= 32, "a term a lane");

  //: THE SHARED MEMORY: the call's tables, then the rings in what the budget leaves -- see docs/internals/decode/decode_kernel.md#smem
  using Smem =
      SmemLayout<Bt, 1, Fixed<Amps, float, kSides * kRows>, Fixed<Masks, uint32_t, kSides * kWords>,
                 Fixed<Lists, uint8_t, kKinds * kRows>, Fixed<Value, float, DV>,
                 Fixed<Terms, Term<LEVELS>, kTerms>, One<Ctl, Control<LEVELS>>, Rest<Ring, uint4>>;

  //: A RING a warp: a slot is a unit's bytes and its header; its depth is what the budget leaves, at most 8
  static constexpr uint32_t kHeader = (16 + kGroups * sizeof(Entry<GROUP>) + 15) / 16 * 16;
  static constexpr uint32_t kSlot = (kData + kHeader + 127) / 128 * 128;
  static constexpr int64_t kRingBytes = Smem::template count<Ring> * 16;
  static constexpr int kFit = static_cast<int>(kRingBytes / (kWarps * kSlot));
  //: FIXED by the walk's measured form: at most 8 slots a ring (docs/lab/decode_ring.md)
  static constexpr int K = kFit < 8 ? kFit : 8;
  static_assert(K >= 2, "a ring holds two slots at least");
  static_assert(kWarps * GROUP * kCols * 4 <= kRingBytes, "the fold's rows fit the rings' bytes");

  const DecodeParams& p;
  float* amps;
  uint32_t* masks;
  uint8_t* lists;
  float* value;
  Term<LEVELS>* terms;
  Control<LEVELS>* ctl;
  uint8_t* rings;
  int warp, lane, k, j;

  __device__ __forceinline__ explicit Step(const DecodeParams& params)
      : p(params),
        amps(Smem::template get<Amps>()),
        masks(Smem::template get<Masks>()),
        lists(Smem::template get<Lists>()),
        value(Smem::template get<Value>()),
        terms(Smem::template get<Terms>()),
        ctl(Smem::template get<Ctl>()),
        rings(reinterpret_cast<uint8_t*>(Smem::template get<Ring>())),
        warp(static_cast<int>(threadIdx.x) >> 5),
        lane(static_cast<int>(threadIdx.x) & 31),
        k(lane / kLanes),
        j(lane % kLanes) {}

  //: the stage's chunks of 32 digits, from the call's widths (kernel arguments, so the stage's loop is uniform)
  __device__ __forceinline__ int chunks() const {
    int n = 0;
#pragma unroll
    for (int l = 0; l < LEVELS; ++l) n += (p.widths[l] + 31) / 32;
    return n;
  }

  //: THE CALL'S LEVEL GEOMETRY, once a kernel by thread 0: each level's first mask word, each storage level's atom
  //: stride and the stage's chunks (a level's 32 digits each) -- see docs/internals/decode/decode_kernel.md#geometry
  __device__ __forceinline__ void geometry() const {
    if (threadIdx.x != 0) return;
    int words = 0, chunk = 0;
#pragma unroll
    for (int l = 0; l < LEVELS; ++l) {
      ctl->word_off[l] = words;
      const int n = (p.widths[l] + 31) / 32;
#pragma unroll 1
      for (int i = 0; i < n; ++i) {
        ctl->chunk_level[chunk + i] = l;
        ctl->chunk_digit[chunk + i] = 32 * i;
      }
      words += n;
      chunk += n;
    }
    int stride = 1;
#pragma unroll
    for (int s = LEVELS - 1; s >= 0; --s) {
      ctl->atom_stride[s] = s == LEVELS - 1 ? 1 : stride / 16;
      stride *= p.widths[p.stored[s]];
    }
  }

  //: a `[B, 1, heads, w]` operand's element `(b, h, x)`
  template <class T>
  __device__ __forceinline__ static const T* at(const Span& s, int b, int h, int x) {
    return static_cast<const T*>(s.base) + b * s.sb + h * s.sh + x * s.sw;
  }

  //: THE STAGE: every digit of the write head's and its G read heads' rows as an fp32 amplitude, `digit / 255 x scale`,
  //: each 32 digits' ballot of `digit != 0` a mask word, and the token's value as fp32 (zero past `d_v`); a warp a
  //: chunk of 32 digits -- see docs/internals/decode/decode_kernel.md#stage
  __device__ __forceinline__ void stage(int b, int hw) const {
    const int per_side = chunks();
#pragma unroll 1
    for (int side = 0; side < kSides; ++side) {
      const bool write = side == 0;
      const int h = write ? hw : hw * GROUP + side - 1;
#pragma unroll 1
      for (int chunk = warp; chunk < per_side; chunk += kWarps) {
        const int l = ctl->chunk_level[chunk], first = ctl->chunk_digit[chunk], d = first + lane;
        const int width = p.widths[l];
        const Span& rows = write ? p.write[l] : p.read[l];
        const Span& scales = write ? p.write_scale[l] : p.read_scale[l];
        //: both loads issued before either is used: the row's scale, and an unconditional load of a digit inside the row
        //: (past a 16-wide level's digits, its last), dropped past the row
        const bool live = d < width;
        const float raw = *at<float>(scales, b, h, 0);
        const uint32_t byte = *at<uint8_t>(rows, b, h, live ? d : width - 1);
        const uint32_t digit = live ? byte : 0u;
        const float scale = raw * (1.0f / 255.0f);
        //: the byte as fp32 on the float pipe: the integer in a float's low bits, less 2^23
        const float amp = (__uint_as_float(0x4B000000u | digit) - 8388608.0f) * scale;
        ops::store_shared_f32_if(ops::smem_addr(amps + side * kRows + p.row_offsets[l] + d), amp,
                                 live);
        const uint32_t word = __ballot_sync(0xffffffffu, digit != 0u);
        ops::store_shared_u32_if(
            ops::smem_addr(masks + side * kWords + ctl->word_off[l] + first / 32), word, lane == 0);
      }
    }
    if (threadIdx.x < static_cast<unsigned>(DV)) {
      const int ch = static_cast<int>(threadIdx.x);
      value[ch] = ch < p.d_v ? __bfloat162float(*at<__nv_bfloat16>(p.v, b, hw, ch)) : 0.0f;
    }
  }

  //: mask word `word` of a kind: the write side's, the read union's, or their products
  __device__ __forceinline__ uint32_t kind_word(int kind, int word) const {
    const uint32_t w = masks[word];
    uint32_t u = 0;
#pragma unroll
    for (int g = 1; g < kSides; ++g) u |= masks[g * kWords + word];
    return kind == kW ? w : kind == kUW ? (u & w) : kind == kUnW ? (u & ~w) : u;
  }

  //: THE LISTS: a warp a list, a kind on a storage level -- an outer level's digits of the kind in order; the
  //: innermost level's 16-digit runs whose kind mask is not empty, and whether every such run is full -- see
  //: docs/internals/decode/decode_kernel.md#lists
  __device__ __forceinline__ void make_lists() const {
    if (warp >= kKinds * LEVELS) return;
    const int kind = warp / LEVELS, s = warp - kind * LEVELS;
    const int l = p.stored[s], width = p.widths[l], first = ctl->word_off[l];
    uint8_t* const out = lists + (kind * LEVELS + s) * kWidth;
    int n = 0;
    if (s < LEVELS - 1) {
#pragma unroll 1
      for (int i = 0; i < (width + 31) / 32; ++i) {
        const bool bit = (kind_word(kind, first + i) >> lane) & 1u;
        const uint32_t set = __ballot_sync(0xffffffffu, bit);
        if (bit) out[n + __popc(set & ((1u << lane) - 1u))] = static_cast<uint8_t>(32 * i + lane);
        n += __popc(set);
      }
    } else {
      const int runs = width / 16;
      const int word = first + (lane < runs ? lane / 2 : 0);
      const uint32_t m16 =
          lane < runs ? (kind_word(kind, word) >> (16 * (lane & 1))) & 0xffffu : 0u;
      const uint32_t set = __ballot_sync(0xffffffffu, m16 != 0u);
      if (m16 != 0u) out[__popc(set & ((1u << lane) - 1u))] = static_cast<uint8_t>(lane);
      n = __popc(set);
      const bool full = __all_sync(0xffffffffu, m16 == 0u || m16 == 0xffffu);
      if (lane == 0) ctl->full[kind] = full ? 1 : 0;
    }
    if (lane == 0) ctl->length[kind][s] = n;
  }

  //: a term's list kind on storage level `s`: the write term (0) walks W everywhere; read term `t` walks U & W outside
  //: level `t - 1`, U & ~W on it and U inside it
  __device__ __forceinline__ static int kind_of(int t, int s) {
    return t == 0 ? kW : s < t - 1 ? kUW : s == t - 1 ? kUnW : kU;
  }

  //: THE TERMS: the touched set as LEVELS + 1 disjoint products of the lists, a lane a term -- its lists, their
  //: lengths' inverses, its units, its positions (a whole atom each, or a lane group's atom each) and its first
  //: position -- and the head's positions -- see docs/internals/decode/decode_kernel.md#terms
  __device__ __forceinline__ void make_terms() const {
    if (warp != 0) return;
    const int t = lane;
    const bool real = t < kTerms;
    Term<LEVELS> term{};
    int units = real ? 1 : 0;
#pragma unroll
    for (int s = 0; s < LEVELS; ++s) {
      const int kind = kind_of(t, s);
      const int n = real ? ctl->length[kind][s] : 0;
      term.list[s] = (kind * LEVELS + s) * kWidth;
      term.n[s] = n;
      //: `ceil(2^32 / n)`: `(2^32 - 1) / n + 1`, under 2^32 for n >= 2; n = 1's is the high bit alone
      term.mlo[s] = n >= 2 ? 0xffffffffu / static_cast<uint32_t>(n) + 1u : 0u;
      term.mhi[s] = n == 1 ? 1u : 0u;
      units *= n;
    }
    const int whole = real ? ctl->full[kind_of(t, LEVELS - 1)] : 0;
    const int positions = whole ? units : (units + kGroups - 1) / kGroups;
    int first = positions;
#pragma unroll
    for (int x = 1; x < 32; x <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, first, x);
      if (lane >= x) first += up;
    }
    term.units = units;
    term.positions = positions;
    term.first = first - positions;
    term.whole = whole;
    if (real) terms[t] = term;
    if (t == kTerms - 1) ctl->positions = first;
  }

  //: unit `u` of term `t` RESOLVED, by exact mixed radix over the storage levels, the innermost fastest -- see
  //: docs/internals/decode/decode_kernel.md#resolve
  __device__ __forceinline__ Unit<GROUP> resolve(int t, uint32_t u, int head) const {
    const Term<LEVELS>& term = terms[t];
    Unit<GROUP> out;
    out.w = 1.0f;
#pragma unroll
    for (int g = 0; g < GROUP; ++g) out.r[g] = 1.0f;
    int atom = 0, run = 0;
    uint32_t q = u;
#pragma unroll
    for (int s = LEVELS - 1; s >= 0; --s) {
      //: `q / n` exact: the high word of `q x ceil(2^32 / n)` (docs/internals/decode/decode_kernel.md#exact)
      const uint32_t quo = __umulhi(q, term.mlo[s]) + q * term.mhi[s];
      const int i = static_cast<int>(q - quo * static_cast<uint32_t>(term.n[s]));
      q = quo;
      const int e = lists[term.list[s] + i];
      if (s == LEVELS - 1) {
        run = e;
      } else {
        const int row = p.row_offsets[p.stored[s]] + e;
        atom += e * ctl->atom_stride[s];
        out.w *= amps[row];
#pragma unroll
        for (int g = 0; g < GROUP; ++g) out.r[g] *= amps[(1 + g) * kRows + row];
      }
    }
    atom += run;
    const int inner = p.stored[LEVELS - 1];
    out.base = p.row_offsets[inner] + 16 * run;
    const int word = ctl->word_off[inner] + run / 2, shift = 16 * (run & 1);
    const uint32_t w16 = (masks[word] >> shift) & 0xffffu;
    uint32_t u16 = 0;
#pragma unroll
    for (int g = 1; g < kSides; ++g) u16 |= (masks[g * kWords + word] >> shift) & 0xffffu;
    out.live = t == 0 ? w16 : t < LEVELS ? u16 : (u16 & ~w16);
    out.page = p.state + (static_cast<int64_t>(head) * p.atoms + atom) * Page::kBytes;
    return out;
  }

  //: A POSITION CLAIMED from the head's word by the warp's first lane, a position ahead of its use
  __device__ __forceinline__ int claim(int* word) const {
    int got = 0;
    if (lane == 0) got = atomicAdd(word, 1);
    return __shfl_sync(0xffffffffu, got, 0);
  }

  //: THE WARP'S CURSOR: the position it issues from, its term, whether its atoms are whole and written, and this lane
  //: group's unit of it (a whole atom: every lane's the same)
  struct Cursor {
    bool valid, whole, written;
    Unit<GROUP> unit;
  };

  //: position `pos` opened: its term (the terms before it counted), its unit for this lane group
  __device__ __forceinline__ void open(Cursor& c, int pos, int head) const {
    c.valid = __any_sync(0xffffffffu, pos < ctl->positions);
    if (!c.valid) return;
    int t = 0;
#pragma unroll
    for (int x = 0; x < kEarlierTerms; ++x) t += pos >= terms[x].first + terms[x].positions;
    const Term<LEVELS>& term = terms[t];
    c.whole = __any_sync(0xffffffffu, term.whole != 0);
    c.written = t == 0;
    const int q = pos - term.first;
    const uint32_t u = static_cast<uint32_t>(c.whole ? q : q * kGroups + k);
    const bool held = u < static_cast<uint32_t>(term.units);
    c.unit = resolve(t, held ? u : 0u, head);
    if (!held) c.unit.live = 0u;
  }

  //: A UNIT'S COPIES ISSUED into a slot: a whole atom by every lane (a written page whole; a read atom's hi plane and
  //: tail), or each lane group's next live leaf's pieces; and the slot's header -- see docs/internals/decode/decode_kernel.md#issue
  __device__ __forceinline__ void issue(Cursor& c, uint8_t* slot) const {
    const uint32_t at = ops::smem_addr(slot);
    Entry<GROUP>* const head = reinterpret_cast<Entry<GROUP>*>(slot + kData + 16);
    if (c.whole) {
      const uint8_t* const page = c.unit.page;
      if (c.written) {
#pragma unroll
        for (int i = 0; i < kPageTrips; ++i) {
          const int ch = 32 * i + lane;
          ops::stage_tile_when(at + 16 * ch, page + 16 * ch, ch < kPageChunks, true);
        }
      } else {
#pragma unroll
        for (int i = 0; i < kReadTrips; ++i) {
          const int ch = 32 * i + lane;
          const uint8_t* const src =
              page + (ch < kHiChunks ? 16 * ch : Page::kExp + 16 * (ch - kHiChunks));
          ops::stage_tile_when(at + 16 * ch, src, ch < kHiChunks + kTailChunks, true);
        }
      }
      if (lane == 0) {
        head[0].page = c.unit.page;
        head[0].row = c.unit.base;
        head[0].w = c.unit.w;
#pragma unroll
        for (int g = 0; g < GROUP; ++g) head[0].r[g] = c.unit.r[g];
        *reinterpret_cast<uint32_t*>(slot + kData) =
            kPresent | kWhole | (c.written ? kWritten : 0u);
      }
      return;
    }

    const bool live = c.unit.live != 0u;
    const int row = live ? __ffs(static_cast<int>(c.unit.live)) - 1 : 0;
    c.unit.live &= c.unit.live - 1u;
    const uint8_t* const page = c.unit.page;
    const uint32_t piece = at + k * kPiece;
    ops::stage_tile_when(piece + 16 * j, page + Page::kHi + row * kHiLine + 16 * j, live, true);

    const uint8_t* const ex = page + Page::kExp + ((row * kExpLeaf) & ~15u);
    const uint8_t* const ms = page + Page::kMass + ((4 * row) & ~15);
    if (c.written) {
      ops::stage_tile_when(piece + kHiLine + 16 * j, page + Page::kLo + row * kLoLine + 16 * j,
                           live && j < kLanes / 2, true);
      ops::stage_tile_when(piece + 3 * DV, ex, live && j == kLanes / 2, true);
      ops::stage_tile_when(piece + 3 * DV + 16, ms, live && j == kLanes / 2 + 1, true);
    } else {
      ops::stage_tile_when(piece + kHiLine, ex, live && j == 0, true);
      ops::stage_tile_when(piece + kHiLine + 16, ms, live && j == 1, true);
    }
    if (j == 0) {
      head[k].page = c.unit.page;
      head[k].row = live ? row : -1;
      head[k].w = live && c.written ? c.unit.w * amps[c.unit.base + row] : 0.0f;
#pragma unroll
      for (int g = 0; g < GROUP; ++g)
        head[k].r[g] = live ? c.unit.r[g] * amps[(1 + g) * kRows + c.unit.base + row] : 0.0f;
    }
    if (lane == 0)
      *reinterpret_cast<uint32_t*>(slot + kData) = kPresent | (c.written ? kWritten : 0u);
  }

  //: an empty slot: no unit, its header says so
  __device__ __forceinline__ void issue_none(uint8_t* slot) const {
    if (lane == 0) *reinterpret_cast<uint32_t*>(slot + kData) = 0u;
  }

  //: A LEAF READ by every head: the hi plane at `2^(e + 8)`, the mass by the lane group's first lane
  __device__ __forceinline__ static void read_leaf(const Leaf& s, const float (&r)[GROUP],
                                                   bool lead, Acc<GROUP>& acc) {
    float f[8];
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) f[ch] = static_cast<float>(sp::hi8(s.hi, ch));
    const float scale = sp::pow2(s.e + 8);
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const float ws = r[g] * scale;
#pragma unroll
      for (int ch = 0; ch < 8; ++ch) acc.ch[g][ch] = fmaf(f[ch], ws, acc.ch[g][ch]);
      acc.m[g] = fmaf(lead ? r[g] : 0.0f, s.mass, acc.m[g]);
    }
  }

  //: A LEAF WRITTEN, THEN READ: the deposit `S + w [v, 1]` re-rounded to its group's exponent (four lanes a group),
  //: stored from registers into its page where `live`, then read by every head from the stored value (update first,
  //: then read) -- see docs/internals/decode/decode.md#update-then-read
  __device__ __forceinline__ void write_leaf(const Leaf& s, uint8_t* page, int row, bool live,
                                             float w, const float (&r)[GROUP],
                                             Acc<GROUP>& acc) const {
    const float kept = sp::pow2(s.e);
    float sv[8];
    float amax = 0.0f;
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) {
      sv[ch] = fmaf(static_cast<float>(sp::mantissa8(s.hi, s.lo, ch)), kept, w * value[8 * j + ch]);
      amax = fmaxf(amax, fabsf(sv[ch]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const int en = sp::group_exponent(amax);
    int m[8];
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) m[ch] = sp::mantissa(sv[ch], en);
    const float mnew = s.mass + w;
    if (live) {
      *reinterpret_cast<uint4*>(page + Page::kHi + row * kHiLine + 16 * j) = sp::pack_hi8(m);
      *reinterpret_cast<uint2*>(page + Page::kLo + row * kLoLine + 8 * j) = sp::pack_lo8(m);
      if ((j & 3) == 0)
        page[Page::kExp + row * kExpLeaf + (j >> 2)] =
            static_cast<uint8_t>(static_cast<int8_t>(en));
      if (j == 0)
        *reinterpret_cast<uint32_t*>(page + Page::kMass + 4 * row) = __float_as_uint(mnew);
    }
    const float scale = sp::pow2(en);
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const float ws = r[g] * scale;
#pragma unroll
      for (int ch = 0; ch < 8; ++ch)
        acc.ch[g][ch] = fmaf(static_cast<float>(m[ch]), ws, acc.ch[g][ch]);
      acc.m[g] = fmaf(j == 0 ? r[g] : 0.0f, mnew, acc.m[g]);
    }
  }

  //: a leaf from a slot: its hi (and, written, lo) words, its group's exponent, its mass
  __device__ __forceinline__ static Leaf leaf_at(uint32_t hi, uint32_t lo, uint32_t ex,
                                                 uint32_t mass, bool written) {
    Leaf s;
    s.hi = ops::load_shared_u128(hi);
    s.lo = written ? ops::load_shared_u64(lo) : make_uint2(0u, 0u);
    s.e = static_cast<int>(static_cast<int8_t>(ops::load_shared_u8(ex)));
    s.mass = ops::load_shared_f32(mass);
    return s;
  }

  //: AN ITEM COMPUTED from its slot: a whole atom's sixteen leaves a lane group a trip, or each lane group's leaf --
  //: see docs/internals/decode/decode_kernel.md#consume
  __device__ __forceinline__ void consume(uint8_t* slot, Acc<GROUP>& acc) const {
    const uint32_t word = *reinterpret_cast<const uint32_t*>(slot + kData);
    if (!__any_sync(0xffffffffu, (word & kPresent) != 0u)) return;
    const bool whole = __any_sync(0xffffffffu, (word & kWhole) != 0u);
    const bool written = __any_sync(0xffffffffu, (word & kWritten) != 0u);
    const uint32_t at = ops::smem_addr(slot);
    const Entry<GROUP>* const head = reinterpret_cast<const Entry<GROUP>*>(slot + kData + 16);
    if (whole) {
      const Entry<GROUP>& e = head[0];
#pragma unroll 1
      for (int tr = 0; tr < 16 / kGroups; ++tr) {
        const int row = tr * kGroups + k;
        float r[GROUP];
#pragma unroll
        for (int g = 0; g < GROUP; ++g) r[g] = e.r[g] * amps[(1 + g) * kRows + e.row + row];
        if (written) {
          const Leaf s = leaf_at(
              at + Page::kHi + row * kHiLine + 16 * j, at + Page::kLo + row * kLoLine + 8 * j,
              at + Page::kExp + row * kExpLeaf + (j >> 2), at + Page::kMass + 4 * row, true);
          write_leaf(s, e.page, row, true, e.w * amps[e.row + row], r, acc);
        } else {
          const uint32_t tail = at + 16 * kHiLine;
          const Leaf s = leaf_at(at + row * kHiLine + 16 * j, 0u, tail + row * kExpLeaf + (j >> 2),
                                 tail + (Page::kMass - Page::kExp) + 4 * row, false);
          read_leaf(s, r, j == 0, acc);
        }
      }
      return;
    }

    const Entry<GROUP>& e = head[k];
    const bool live = e.row >= 0;
    const int row = live ? e.row : 0;
    const uint32_t piece = at + k * kPiece;
    float r[GROUP];
#pragma unroll
    for (int g = 0; g < GROUP; ++g) r[g] = e.r[g];

    //: a lane group with no leaf this item holds none: its exponent and mass made zero, its weights zero
    if (written) {
      Leaf s = leaf_at(piece + 16 * j, piece + kHiLine + 8 * j,
                       piece + 3 * DV + ((row * kExpLeaf) & 15u) + (j >> 2),
                       piece + 3 * DV + 16 + ((4 * row) & 15), true);
      s.e = live ? s.e : 0;
      s.mass = live ? s.mass : 0.0f;
      write_leaf(s, e.page, row, live, e.w, r, acc);
    } else {
      Leaf s = leaf_at(piece + 16 * j, 0u, piece + kHiLine + ((row * kExpLeaf) & 15u) + (j >> 2),
                       piece + kHiLine + 16 + ((4 * row) & 15), false);
      s.e = live ? s.e : 0;
      s.mass = live ? s.mass : 0.0f;
      read_leaf(s, r, j == 0, acc);
    }
  }

  //: THE WALK, a warp's own pipeline: claim positions a position ahead, issue each item's copies into the warp's ring
  //: K - 1 items ahead of its compute, compute an item from shared memory, release its slot by the warp's own sync --
  //: no CTA barrier inside it -- see docs/internals/decode/decode_kernel.md#walk
  //: @barrier-free
  __device__ __forceinline__ void walk(int head, int* claimed, Acc<GROUP>& acc) const {
    uint8_t* const ring = rings + static_cast<uint32_t>(warp * K) * kSlot;
    Cursor c;
    open(c, claim(claimed), head);
    int ahead = c.valid ? claim(claimed) : 0;
    int si = 0, n = 0, idle = 0;
#pragma unroll 1
    for (;;) {
      const int ci = si == K - 1 ? 0 : si + 1;
      uint8_t* const slot = ring + si * kSlot;
      if (c.valid) {
        issue(c, slot);
        //: the next item: this position's next leaves, or the next position (and its successor's claim)
        const bool more = !c.whole && __any_sync(0xffffffffu, c.unit.live != 0u);
        if (!more) {
          open(c, ahead, head);
          ahead = c.valid ? claim(claimed) : ahead;
        }
      } else {
        issue_none(slot);
        ++idle;
      }
      ops::stage_commit();
      if (n >= K - 1) {
        ops::stage_wait<K - 1>();
        __syncwarp();
        consume(ring + ci * kSlot, acc);
        __syncwarp();
      }
      si = si == K - 1 ? 0 : si + 1;
      ++n;
      if (__all_sync(0xffffffffu, idle >= K - 1)) break;
    }
  }

  //: @barrier-free-end

  //: THE FINISH: the warp's sums over its lane groups, a fold row a warp in the rings' bytes, the CTA's G (DV + 1)
  //: sums added into the head's `yacc` once a visit; the visit that completes the head writes its G outputs, zeroes
  //: their sums and resets the head's words -- see docs/internals/decode/decode.md#queue-finish
  __device__ __forceinline__ void finish(int head, int b, int hw, Acc<GROUP>& acc) const {
#pragma unroll
    for (int x = kLanes; x < 32; x <<= 1) {
#pragma unroll
      for (int g = 0; g < GROUP; ++g) {
#pragma unroll
        for (int ch = 0; ch < 8; ++ch)
          acc.ch[g][ch] += __shfl_xor_sync(0xffffffffu, acc.ch[g][ch], x);
        acc.m[g] += __shfl_xor_sync(0xffffffffu, acc.m[g], x);
      }
    }

    //: every warp's walk is done: the rings' bytes are the fold's (the issue edge of its tenancy)
    __syncthreads();
    float* const fold = reinterpret_cast<float*>(rings);
    if (lane < kLanes) {
#pragma unroll
      for (int g = 0; g < GROUP; ++g) {
        float* const row = fold + (warp * GROUP + g) * kCols;
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) row[8 * lane + ch] = acc.ch[g][ch];
        if (lane == 0) row[DV] = acc.m[g];
      }
    }
    __syncthreads();

    const int q0 = b * p.heads + hw * GROUP;
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < GROUP * kCols; i += kThreads) {
      const int g = i / kCols, col = i - g * kCols;
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) sum += fold[(w * GROUP + g) * kCols + col];
      ops::red_global_add_f32(p.yacc + static_cast<int64_t>(q0 + g) * kCols + col, sum);
    }

    //: THE HEAD'S JOIN: every thread's adds fenced, the CTA met, then thread 0 counts the visit done
    __threadfence();
    __syncthreads();
    int done = 0;
    if (threadIdx.x == 0) done = atomicAdd(p.queue + p.bh_w + head, 1);
    if (!__syncthreads_or(threadIdx.x == 0 && done == p.visits - 1)) return;
    __threadfence();
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < GROUP * kCols; i += kThreads) {
      const int g = i / kCols, col = i - g * kCols;
      const float* const sums = p.yacc + static_cast<int64_t>(q0 + g) * kCols;
      const float y = __ldcg(sums + col) / (__ldcg(sums + DV) + p.eps);
      if (col < p.d_v) p.y[static_cast<int64_t>(q0 + g) * p.d_v + col] = __float2bfloat16(y);
    }
    __syncthreads();
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < GROUP * kCols; i += kThreads)
      p.yacc[static_cast<int64_t>(q0 + i / kCols) * kCols + i % kCols] = 0.0f;
    if (threadIdx.x == 0) {
      p.queue[head] = 0;
      p.queue[p.bh_w + head] = 0;
      p.queue[2 * p.bh_w + head] = ctl->positions;
    }
  }

  //: THE STEP'S VISITS, the kernel's body: the CTA takes visits by the queue's cursor until none is left -- each a
  //: write head's prologue (a CTA barrier after each of its parts), its warps' walks and its finish -- and the last
  //: CTA out resets the queue; `tracer.phase(site)` marks each part of a visit (the kernel's tracer marks nothing, the
  //: lab's stamps a timeline) -- see docs/internals/decode/decode.md#queue
  template <class Tracer>
  __device__ __forceinline__ void run(const Tracer& tracer) const {
    int32_t* const cursor = p.queue + 3 * p.bh_w;
    geometry();
#pragma unroll 1
    for (;;) {
      if (threadIdx.x == 0) ctl->ticket = atomicAdd(cursor, 1);
      __syncthreads();
      const int ticket = ctl->ticket;
      if (ticket >= p.bh_w * p.visits) break;
      const int w = ticket % p.bh_w, b = w / p.write_heads, hw = w % p.write_heads;

      tracer.phase(kPhasePrologue);
      stage(b, hw);
      __syncthreads();
      make_lists();
      __syncthreads();
      make_terms();
      __syncthreads();

      //: the walk at G > 1 is a stub that walks nothing (the host refuses such a call: decode.md#build-order)
      tracer.phase(kPhaseWalk);
      Acc<GROUP> acc;
#pragma unroll
      for (int g = 0; g < GROUP; ++g) {
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) acc.ch[g][ch] = 0.0f;
        acc.m[g] = 0.0f;
      }
      if constexpr (GROUP == 1) walk(w, p.queue + w, acc);
      tracer.phase(kPhaseFinish);
      finish(w, b, hw, acc);
    }

    //: THE EXIT: every thread fences its own writes, the CTA meets, then thread 0 takes the exit count
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(cursor + 1, 1) == p.ctas - 1) {
      cursor[0] = 0;
      cursor[1] = 0;
    }
  }
};

}  // namespace detail
}  // namespace decode
}  // namespace fsla
