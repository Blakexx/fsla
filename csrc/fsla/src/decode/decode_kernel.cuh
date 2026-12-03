#pragma once

// THE T=1 DECODE STEP'S DEVICE CODE: a CTA's visits, each a write head's prologue (the stage, the lists, the terms), its
// warps' walks and its finish, each component a method of one job -- see docs/specs/kernels/decode.md

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/warp.cuh"
#include "common/smem_layout.cuh"
#include "common/state_page.cuh"
#include "decode.cuh"
#include "plan/carry_work.h"

namespace fsla {
namespace decode {
namespace detail {

namespace ops = ::fsla::ops;
namespace sp = ::fsla::state_page;

//: a list's kind, the digits a term walks on a level: the write side's mask `W`, the read union's `U`, or their products
enum Kind { kW = 0, kUW = 1, kUnW = 2, kU = 3, kKinds = 4 };

//: a visit's parts, as a tracer marks them (the prologue's three, the walk, the finish's three)
enum Phase {
  kPhaseStage = 0,
  kPhaseWalk = 1,
  kPhaseFold = 2,
  kPhaseLists = 3,
  kPhaseTerms = 4,
  kPhaseJoin = 5,
  kPhaseOutputs = 6
};

//: WHAT A TRACER STAMPS INSIDE A VISIT'S PARTS, a site each past the parts' three: the CTA's barriers (every warp waits);
//: the walk's ring wait and the copies that release it; the take's read and an item computed; the geometry and the exit's
//: fence, each a span (named in decode_stamps.cuh)
enum Site {
  kSiteStaged = 3,
  kSiteListed = 4,
  kSiteTermed = 5,
  kSiteWalked = 6,
  kSiteFolded = 7,
  kSiteJoined = 8,
  kSiteCounted = 9,
  kSiteWritten = 10,
  kSiteTicket = 11,
  kSiteExit = 12,
  kSiteCopy = 13,
  kSiteRing = 14,
  kSiteTake = 15,
  kSiteTaken = 16,
  kSiteConsumed = 17,
  kSiteGeometry = 18,
  kSiteFence = 19
};

//: THE KERNEL'S TRACER: it marks nothing (a part's begin `phase`; a wait's begin `wait`, its end after a CTA barrier
//: `met`, after any other `waited`; an issue `issued`; a point `mark`; a span's two edges `open` and `close`)
struct NoPhases {
  __device__ __forceinline__ void phase(int) const {}

  __device__ __forceinline__ void wait(int) const {}

  __device__ __forceinline__ void met(int) const {}

  __device__ __forceinline__ void waited(int) const {}

  __device__ __forceinline__ void issued(int) const {}

  __device__ __forceinline__ void mark(int) const {}

  __device__ __forceinline__ void open(int) const {}

  __device__ __forceinline__ void close(int) const {}
};

//: a slot's kind word: a unit present, written, whole
enum : uint32_t { kPresent = 1u, kWritten = 2u, kWhole = 4u };

//: A UNIT'S ENTRY in a slot's header: its page's number, its row (-1 for none), its write weight, its G read weights
template <int GROUP>
struct Entry {
  uint32_t page;
  int32_t row;
  float w;
  float r[GROUP];
};

//: A RING'S SLOT, one unit's: its data (a whole atom's page, or each lane group's piece at its stride), its kind word,
//: and a lane group's entry each (a whole atom's the first) -- see docs/specs/kernels/decode.md
template <uint32_t DATA, int GROUPS, int GROUP>
struct Slot {
  uint8_t data[DATA];
  alignas(16) uint32_t kind;
  alignas(16) Entry<GROUP> entries[GROUPS];
};

//: A SLOT ON THE RING'S STRIDE: `Body` and the bytes that end it on a 128-byte line, so every slot starts at one bank phase
template <class Body, uint32_t PAD = (128 - sizeof(Body) % 128) % 128>
struct Lined : Body {
  uint8_t pad[PAD];
};

template <class Body>
struct Lined<Body, 0> : Body {};

//: A TERM of the touched set: on each storage level its list (offset into the lists), on each split level (`s > 0`,
//: at `s - 1`; D 1 has none and keeps one slot) its length and the length's inverse `ceil(2^32 / n)` as a low word and
//: a high bit; its units, its first position, whether its atoms are whole
template <int LEVELS>
struct alignas(16) Term {
  static constexpr int kSplits = LEVELS > 1 ? LEVELS - 1 : 1;
  int list[LEVELS];
  int n[kSplits];
  uint32_t mlo[kSplits];
  uint32_t mhi[kSplits];
  int units;
  int first;
  int whole;
};

//: THE VISIT'S CONTROL: each term's end side by side (the last's the head's positions), the call's level geometry
//: (once a kernel), the visit's ticket, a take's positions and the takes that claim that many (the rest one each),
//: the lists' lengths and fullness
template <int LEVELS>
struct Control {
  alignas(16) int end[LEVELS + 1];
  int word_off[LEVELS];
  int atom_stride[LEVELS];
  int ticket;
  int block, blocks;
  int length[kKinds][LEVELS];
  int full[kKinds];
};

//: A UNIT RESOLVED: its page's number, its live leaves, its inner level's first row, its outer amplitude products
template <int GROUP>
struct Unit {
  uint32_t page;
  uint32_t live;
  int base;
  float w;
  float r[GROUP];
};

//: THE ACCUMULATORS a lane: its eight channels of each head, and the masses its place in its group holds
template <int GROUP, int MASSES>
struct Acc {
  float ch[GROUP][8];
  float m[MASSES];
};

//: A LEAF AS A LANE HOLDS IT: its eight channels' hi and lo words, its group's exponent, its mass (its tail's)
struct Leaf {
  uint4 hi;
  uint2 lo;
  int e;
  float mass;
};

//: THE LIST LENGTHS' INVERSES, `ceil(2^32 / n)`'s low word for every length a list holds (`2 <= n <= 256`; 0 below),
//: made at compile time and read once a visit a term's level: the exact mixed radix's (docs/specs/kernels/decode.md)
struct Inverses {
  uint32_t m[(1 << plan::kCarryMaxWidthBits) + 1];
};

constexpr Inverses make_inverses() {
  Inverses t{};
  for (int n = 2; n <= (1 << plan::kCarryMaxWidthBits); ++n)
    t.m[n] = 0xffffffffu / static_cast<uint32_t>(n) + 1u;
  return t;
}

__constant__ constexpr Inverses kInverses = make_inverses();

//: `n / d` by the host's divisor (`Divisor`, decode.cuh): a multiply-high, a shift and a multiply-add, exact below 2^31
__device__ __forceinline__ uint32_t divide(int n, const Divisor& d) {
  const uint32_t u = static_cast<uint32_t>(n);
  return (__umulhi(u, d.m) >> d.s) + u * d.one;
}

struct Amps;
struct Masks;
struct Lists;
struct Value;
struct Terms;
struct Ctl;
struct Cursors;
struct Ring;

//: THE STEP at an arm `(DV, LEVELS, GROUP)` on the build `Bt`: its shape, its shared memory and its components --
//: see docs/specs/kernels/decode.md
template <class Bt, int DV, int LEVELS, int GROUP>
struct Step {
  //: the state page's layout, the one accessor of its offsets (state_page.cuh)
  using Page = sp::Layout<DV>;
  static constexpr int kThreads = DecodePlan<Bt::build, GROUP>::kThreads, kWarps = kThreads / 32;
  //: a leaf's lanes (eight channels a lane), and the leaves a warp holds at once, a lane group each
  static constexpr int kLanes = plan::decode_leaf_lanes(DV), kGroups = plan::decode_lane_groups(DV);
  //: the write side and the G read heads
  static constexpr int kSides = 1 + GROUP;
  //: a level's widest: the one bound both contracts hold (`plan::kCarryMaxWidthBits`, one admission law)
  static constexpr int kWidth = 1 << plan::kCarryMaxWidthBits;
  //: a side's digits and mask words at the widest call
  static constexpr int kRows = LEVELS * kWidth, kWords = LEVELS * kWidth / 32;
  static constexpr int kTerms = LEVELS + 1, kCols = DV + 1;
  //: a lane's mass accumulators: head `g`'s mass is lane `g mod kLanes`'s of the group, at slot `g / kLanes`
  static constexpr int kMasses = (GROUP + kLanes - 1) / kLanes;
  using Sums = Acc<GROUP, kMasses>;
  //: a lane group's unit row (decode_kernel.md#registers), strided so a warp's groups reach distinct banks
  static constexpr int kCursor = GROUP + 3;
  //: A SCATTERED LEAF'S PIECE of a slot: its read window, then its lo line (written), strided 64 past a multiple of 128
  //: so two lane groups' lines share no bank (the walk's scattered pieces)
  static constexpr uint32_t kWindowBytes = Page::kWindowBytes;
  static constexpr uint32_t kPieceBytes = kWindowBytes + DV;
  static constexpr uint32_t kPiece = (kPieceBytes + 63) / 128 * 128 + 64;
  //: a written atom's chunks (its page whole) and a read atom's (its 16 records)
  static constexpr int kPageChunks = Page::kAtomChunks, kRecordChunks = Page::kReadChunks;
  static_assert(
      Page::kWindowChunks == kLanes + 1 && Page::kLoChunks == kLanes / 2,
      "a piece is a lane's window chunk, one more, and a written leaf's lo chunks: two copies a lane");
  static constexpr uint32_t kData = Page::kAtom > kGroups* kPiece ? Page::kAtom : kGroups* kPiece;
  //: A RING'S SLOT at this arm, and where its kind word, its entries and an entry's fields sit
  using SlotBody = Slot<kData, kGroups, GROUP>;
  using RingSlot = Lined<SlotBody>;
  //: where the slot struct's own fields sit in a slot: its kind word and its entries
  static constexpr uint32_t kKindField = offsetof(SlotBody, kind),
                            kEntriesField = offsetof(SlotBody, entries);
  static constexpr uint32_t kEntry = sizeof(Entry<GROUP>);
  static constexpr uint32_t kEntryPage = offsetof(Entry<GROUP>, page),
                            kEntryRow = offsetof(Entry<GROUP>, row),
                            kEntryW = offsetof(Entry<GROUP>, w),
                            kEntryR = offsetof(Entry<GROUP>, r);
  static constexpr uint32_t kSlot = sizeof(RingSlot);
  static_assert(kSlot % 128 == 0 && offsetof(SlotBody, data) == 0,
                "a slot is whole lines, its data first");
  //: a lane's copies of a written atom and of a read atom, and the terms before the last
  static constexpr int kPageTrips = (kPageChunks + 31) / 32, kReadTrips = (kRecordChunks + 31) / 32;
  static_assert(kReadTrips * 32 * 16 <= static_cast<int>(kData)
                    && 32 * kLanes <= static_cast<int>(kPiece),
                "a read atom's and a piece's zero-filled copies land inside their slot's bytes");
  static constexpr int kEarlierTerms = kTerms - 1;
  //: the finish's sums, `G (DV + 1)`, and a thread's trips over them; a lone visit's outputs, `G DV`, and its trips
  static constexpr int kSums = GROUP * kCols, kSumTrips = (kSums + kThreads - 1) / kThreads;
  static constexpr int kOuts = GROUP * DV, kOutTrips = (kOuts + kThreads - 1) / kThreads;
  //: the lists, a kind on a storage level each, and a warp's turns over them (two at 8 warps from D 3)
  static constexpr int kLists = kKinds * LEVELS, kListTurns = (kLists + kWarps - 1) / kWarps;
  static_assert(kTerms <= 32, "a term a lane");

  //: THE SHARED MEMORY: the call's tables, then the rings in what the budget leaves -- see docs/specs/kernels/decode.md
  using Smem =
      SmemLayout<Bt, 1, Fixed<Amps, float, kSides * kRows>, Fixed<Masks, uint32_t, kSides * kWords>,
                 Fixed<Lists, uint8_t, kKinds * kRows>, Fixed<Value, float, DV>,
                 Fixed<Terms, Term<LEVELS>, kTerms>, One<Ctl, Control<LEVELS>>,
                 Fixed<Cursors, float, kWarps * kGroups * kCursor>, Rest<Ring, RingSlot>>;

  //: A RING a warp of the slots the budget leaves: its depth is their share, whatever the card's shared memory leaves after the
  //: tables (ruling 2026-12-02, "Ring depth is not fixed": the depth scales by card from the descriptor and the args)
  static constexpr int64_t kRingBytes = Smem::template kCount<Ring> * kSlot;
  static constexpr int kFit = static_cast<int>(Smem::template kCount<Ring> / kWarps);
  static constexpr int kRingDepth = kFit;
  static_assert(kRingDepth >= 2, "a ring holds two slots at least");
  //: THE RING TILE'S TWO TENANTS, in turn over its one allocation (`Ring`: what the descriptor's budget leaves after the tables,
  //: fixed at compile time; ruling 2026-12-02, docs/rules/kernels/memory-layout.md#allocation-not-use). The walk's ring slots, a
  //: warp's `kRingDepth`, hold it from the visit's first copy to every warp's walk done; the finish's fold rows, `kWarps G kCols` floats,
  //: hold it from there until the visit's last read of them. Their handoffs: the slots to the rows, the finish's first
  //: `__syncthreads` (every warp's walk done); the rows written to read, its second; the rows to the next visit's slots, the
  //: CTA's next barrier (the join's, or the ticket's) before any next-visit copy
  static constexpr int64_t kWalkBytes = static_cast<int64_t>(kWarps) * kRingDepth * kSlot;
  static constexpr int64_t kFoldBytes = static_cast<int64_t>(kWarps) * GROUP * kCols * 4;
  static_assert(kWalkBytes <= kRingBytes, "the walk's slots fit the ring tile");
  static_assert(kFoldBytes <= kRingBytes, "the fold's rows fit the ring tile");

  const DecodeParams& p;
  float* amps;
  uint32_t* masks;
  uint8_t* lists;
  float* value;
  Term<LEVELS>* terms;
  Control<LEVELS>* ctl;
  float* cursors;
  RingSlot* rings;

  //: the ring tile's address as the walk's slots (the first tenant) and as the finish's fold rows (the second)
  __device__ __forceinline__ uint32_t walk_tenant() const { return ops::smem_addr(rings); }

  __device__ __forceinline__ uint32_t fold_tenant() const { return ops::smem_addr(rings); }

  //: the thread's index in its CTA and the CTA's in the grid, both read at the kernel's entry
  int thread, cta;
  int warp, lane, k, j;

  __device__ __forceinline__ Step(const DecodeParams& params, int thread_index, int cta_index)
      : p(params),
        amps(Smem::template get<Amps>()),
        masks(Smem::template get<Masks>()),
        lists(Smem::template get<Lists>()),
        value(Smem::template get<Value>()),
        terms(Smem::template get<Terms>()),
        ctl(Smem::template get<Ctl>()),
        cursors(Smem::template get<Cursors>()),
        rings(Smem::template get<Ring>()),
        thread(thread_index),
        cta(cta_index),
        warp(ops::uniform_warp<kWarps>()),
        lane(thread_index & 31),
        k(lane / kLanes),
        j(lane % kLanes) {}

  //: THE CALL'S LEVEL GEOMETRY, once a kernel: each level's first mask word and each storage level's atom stride,
  //: computed and stored by every thread (the same words), so no thread's work is a branch -- see
  //: docs/specs/kernels/decode.md
  __device__ __forceinline__ void geometry() const {
    int words = 0;
#pragma unroll
    for (int l = 0; l < LEVELS; ++l) {
      ctl->word_off[l] = words;
      words += (p.widths[l] + 31) / 32;
    }
    int stride = 1;
#pragma unroll
    for (int s = LEVELS - 1; s >= 0; --s) {
      ctl->atom_stride[s] = s == LEVELS - 1 ? 1 : stride / 16;
      stride *= p.widths[p.stored[s]];
    }
  }

  //: a `[B, 1, heads, w]` operand's element `(b, h, x)` (the value, a scale): its offset in 32 bits (the entry's bound),
  //: widened once
  template <class T>
  __device__ __forceinline__ static const T* at(const Span& s, int b, int h, int x) {
    return static_cast<const T*>(s.base) + (b * s.sb + h * s.sh + x * s.sw);
  }

  //: a level's tile-major rows' digit `x` of `(b, h)`: its block `kRowBlock` bytes on, the token tile 0's line 0
  __device__ __forceinline__ static const uint8_t* row_at(const Span& s, int b, int h, int x) {
    return static_cast<const uint8_t*>(s.base)
           + (b * s.sb + h * s.sh + (x >> 4) * kRowBlock + (x & 15));
  }

  //: a level's chunks at most, the sides a round stages and the rounds over the S sides
  static constexpr int kLevelChunks = kWidth / 32, kRound = kWarps / kLevelChunks;
  static constexpr int kRounds = (kSides + kRound - 1) / kRound;
  static_assert(kRound >= 1 && kWarps % kLevelChunks == 0,
                "a side's chunks of a level fit the CTA's warps");

  //: THE STAGE: the S sides' digits as fp32 amplitudes, a ballot of 32 a mask word, the value as fp32; warp `w` a chunk
  //: of each level of side `kRound r + w / 8`, unrolled, its loads all first -- see docs/specs/kernels/decode.md
  __device__ __forceinline__ void stage(int b, int hw) const {
    const int c = warp % kLevelChunks, d = 32 * c + lane;
    //: every load first, each inside its row (past it, the row's last): one round trip
    float raw[kRounds][LEVELS];
    uint32_t byte[kRounds][LEVELS];
#pragma unroll
    for (int r = 0; r < kRounds; ++r) {
      const int at_side = kRound * r + warp / kLevelChunks;
      const int side = at_side < kSides ? at_side : kSides - 1;
      const bool write = side == 0;
      const int h = write ? hw : hw * GROUP + side - 1;
#pragma unroll
      for (int l = 0; l < LEVELS; ++l) {
        const int width = p.widths[l];
        //: by reference: the selected view's fields loaded, not both views'
        const Span& rows = write ? p.write[l] : p.read[l];
        const Span& scales = write ? p.write_scale[l] : p.read_scale[l];
        raw[r][l] = *at<float>(scales, b, h, 0);
        byte[r][l] = *row_at(rows, b, h, d < width ? d : width - 1);
      }
    }
    const int ch = thread % DV;
    const float x = __bfloat162float(*at<__nv_bfloat16>(p.v, b, hw, ch < p.d_v ? ch : p.d_v - 1));

#pragma unroll
    for (int r = 0; r < kRounds; ++r) {
      const int at_side = kRound * r + warp / kLevelChunks;
      const bool here = at_side < kSides;
      const int side = here ? at_side : kSides - 1;
      int words = 0;
#pragma unroll
      for (int l = 0; l < LEVELS; ++l) {
        const int width = p.widths[l], n = (width + 31) / 32;
        const bool mine = here && c < n, live = mine && d < width;
        const uint32_t digit = live ? byte[r][l] : 0u;
        //: the byte as fp32 on the float pipe: the integer in a float's low bits, less 2^23
        const float amp =
            (__uint_as_float(0x4B000000u | digit) - 8388608.0f) * (raw[r][l] * (1.0f / 255.0f));
        ops::store_shared_f32_if(ops::smem_addr(amps + side * kRows + p.row_offsets[l] + d), amp,
                                 live);
        const uint32_t word = ops::lane_ballot(digit != 0u);
        ops::store_shared_u32_if(ops::smem_addr(masks + side * kWords + words + c), word,
                                 mine && lane == 0);
        words += n;
      }
    }
    //: the value: the first DV threads store it, zero past `d_v`
    ops::store_shared_f32_if(ops::smem_addr(value + ch), ch < p.d_v ? x : 0.0f, thread < DV);
  }

  //: A KIND AS TWO LOGIC OPERATIONS: its word is `(U | any_u) & ((W ^ flip_w) | any_w)` -- `W` ignores the union, `U`
  //: the write side, `U & ~W` flips it
  struct KindMask {
    uint32_t any_u, flip_w, any_w;
  };

  __device__ __forceinline__ static KindMask kind_mask(int kind) {
    return KindMask{kind == kW ? ~0u : 0u, kind == kUnW ? ~0u : 0u, kind == kU ? ~0u : 0u};
  }

  //: mask word `word` of a kind: the write side's, the read union's, or their products
  __device__ __forceinline__ uint32_t kind_word(const KindMask& km, int word) const {
    const uint32_t w = masks[word];
    uint32_t u = 0;
#pragma unroll
    for (int g = 1; g < kSides; ++g) u |= masks[g * kWords + word];
    return (u | km.any_u) & ((w ^ km.flip_w) | km.any_w);
  }

  //: THE LISTS: a warp a list a turn, list `warp + turn kWarps` (a warp-uniform branch past the last list)
  __device__ __forceinline__ void make_lists() const {
#pragma unroll
    for (int turn = 0; turn < kListTurns; ++turn) {
      const int list = warp + turn * kWarps;
      if (list < kLists) make_list(list);
    }
  }

  //: A LIST, a kind on a storage level: an outer level's digits of the kind in order; the innermost level's 16-digit
  //: runs whose kind mask is not empty, a word each (the run's number above its 16-bit kind mask), and whether every such
  //: run is full -- see docs/specs/kernels/decode.md
  __device__ __forceinline__ void make_list(int list) const {
    const int kind = list / LEVELS, s = list - kind * LEVELS;
    const int l = p.stored[s], width = p.widths[l], first = ctl->word_off[l];
    const KindMask km = kind_mask(kind);
    const uint32_t out = ops::smem_addr(lists + (kind * LEVELS + s) * kWidth);
    const uint32_t below = ops::lanes_below();
    int n = 0;
    if (s < LEVELS - 1) {
      //: every lane's word (no vote), a set bit's place its prefix count; the 8 chunks unrolled, one past the level's
      //: dropped
      const int chunks = (width + 31) / 32;
#pragma unroll
      for (int i = 0; i < kLevelChunks; ++i) {
        const uint32_t word = kind_word(km, first + (i < chunks ? i : 0));
        const uint32_t set = i < chunks ? word : 0u;
        ops::store_shared_u8_if(out + n + __popc(set & below), 32 * i + lane, (set >> lane) & 1u);
        n += __popc(set);
      }
    } else {
      //: a lane a run: its word loaded inside the level (past its runs, the first), its mask dropped there
      const int runs = width / 16;
      const bool run = lane < runs;
      const uint32_t word = kind_word(km, first + (run ? lane / 2 : 0));
      const uint32_t m16 = run ? (word >> (16 * (lane & 1))) & 0xffffu : 0u;
      const uint32_t set = ops::lane_ballot(m16 != 0u);
      ops::store_shared_u32_if(out + 4 * __popc(set & below),
                               static_cast<uint32_t>(lane) << 16 | m16, m16 != 0u);
      n = __popc(set);
      const bool full = ops::lane_all(m16 == 0u || m16 == 0xffffu);
      ctl->full[kind] = full ? 1 : 0;
    }
    //: every lane holds the length (and the fullness): every lane stores the word
    ctl->length[kind][s] = n;
  }

  //: a term's list kind on storage level `s`: the write term (0) walks W everywhere; read term `t` walks U & W outside
  //: level `t - 1`, U & ~W on it and U inside it
  __device__ __forceinline__ static int kind_of(int t, int s) {
    return t == 0 ? kW : s < t - 1 ? kUW : s == t - 1 ? kUnW : kU;
  }

  //: THE TERMS: the touched set as LEVELS + 1 disjoint products of the lists, a lane a term -- its lists, their
  //: lengths' inverses, its units, its first position and whether it is whole; its end, from its positions, into the
  //: control words -- see docs/specs/kernels/decode.md
  __device__ __forceinline__ void make_terms() const {
    if (warp != 0) return;
    //: a lane past the terms computes and stores the last term's words, and counts nothing in the scan
    const bool real = lane < kTerms;
    const int t = real ? lane : kTerms - 1;
    Term<LEVELS> term{};
    int units = 1;
#pragma unroll
    for (int s = 0; s < LEVELS; ++s) {
      const int kind = kind_of(t, s);
      const int n = ctl->length[kind][s];
      term.list[s] = (kind * LEVELS + s) * kWidth;
      if (s > 0) {
        term.n[s - 1] = n;
        //: `ceil(2^32 / n)` from the table (its low word; n = 1's is the high bit alone)
        term.mlo[s - 1] = kInverses.m[n];
        term.mhi[s - 1] = n == 1 ? 1u : 0u;
      }
      units *= n;
    }
    const int whole = ctl->full[kind_of(t, LEVELS - 1)];
    const int positions =
        whole ? units : static_cast<int>((static_cast<uint32_t>(units) + kGroups - 1) / kGroups);
    int first = real ? positions : 0;
#pragma unroll
    for (int x = 1; x < 32; x <<= 1) {
      const int up = ops::lane_up(first, x);
      first += lane >= x ? up : 0;
    }
    term.units = units;
    term.first = first - positions;
    term.whole = whole;
    terms[t] = term;
    //: the term's end, its inclusive count (the lanes past the terms the last's, the head's positions)
    ctl->end[t] = first;

    //: A TAKE'S BLOCK: 4 positions where the head's warps take 8 blocks each or more, 2 where 8 of 2, else 1; the
    //: head's last two positions a warp are taken one at a time, so its warps end within a trip or two (#claim)
    const int total = ops::lane_broadcast(first, kTerms - 1), warps = p.visits * kWarps;
    const int shift = total >= 32 * warps ? 2 : total >= 16 * warps ? 1 : 0;
    ctl->block = 1 << shift;
    ctl->blocks = total > 2 * warps ? (total - 2 * warps) >> shift : 0;
  }

  //: unit `u` of term `t` RESOLVED, by exact mixed radix over the storage levels, the innermost fastest -- see
  //: docs/specs/kernels/decode.md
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
      //: `q / n` exact, the high word of `q x ceil(2^32 / n)`; the outermost digit the quotient left (#exact)
      int i = static_cast<int>(q);
      if (s > 0) {
        const uint32_t quo = __umulhi(q, term.mlo[s - 1]) + q * term.mhi[s - 1];
        i = static_cast<int>(q - quo * static_cast<uint32_t>(term.n[s - 1]));
        q = quo;
      }
      if (s == LEVELS - 1) {
        const uint32_t word = *reinterpret_cast<const uint32_t*>(lists + term.list[s] + 4 * i);
        run = static_cast<int>(word >> 16);
        out.live = word & 0xffffu;
      } else {
        const int e = lists[term.list[s] + i];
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
    if constexpr (GROUP > 1) {
      //: a read term's live leaves: the OR of the live heads' own bits under the kind mask (#resolve)
      const uint32_t* const word = masks + ctl->word_off[inner] + run / 2;
      const int half = 16 * (run & 1);
      uint32_t heads = 0;
#pragma unroll
      for (int g = 0; g < GROUP; ++g)
        heads |= out.r[g] != 0.0f ? word[(1 + g) * kWords] >> half : 0u;
      out.live = t == 0 ? out.live : out.live & heads;
    }
    //: the page's number in 32 bits (the entry's bound); its address is `page_at`'s, at each use
    out.page = static_cast<uint32_t>(head * p.atoms + atom);
    return out;
  }

  //: A BLOCK OF POSITIONS TAKEN from the head's word by the warp's first lane, its number in that lane's register and
  //: read a block later: the increment's limit keeps the assembler from aggregating it, whose broadcast would wait on
  //: the round trip at once -- see docs/specs/kernels/decode.md
  __device__ __forceinline__ int take(int* word, int held, bool live) const {
    return ops::atom_global_inc_if(word, 0x7fffffff, live && lane == 0, held);
  }

  //: THE WARP'S CURSOR: its position's modes and this lane group's unit's live leaves; the rest is the unit row
  struct Cursor {
    bool valid, whole, written;
    uint32_t live;
  };

  //: the lane group's unit row: its write and G read products, its inner row, its page's number
  __device__ __forceinline__ float* unit_row() const {
    return cursors + (warp * kGroups + k) * kCursor;
  }

  //: a page's bytes by its number: one 32-by-32 wide multiply
  __device__ __forceinline__ uint8_t* page_at(uint32_t number) const {
    return p.state + number * uint64_t{Page::kAtom};
  }

  //: position `pos` opened: its term (the terms before it counted), its unit for this lane group
  __device__ __forceinline__ void open(Cursor& c, int pos, int head) const {
    c.valid = ops::lane_any(pos < ctl->end[kTerms - 1]);
    if (!c.valid) return;
    int t = 0;
#pragma unroll
    for (int x = 0; x < kEarlierTerms; ++x) t += pos >= ctl->end[x];
    const Term<LEVELS>& term = terms[t];
    c.whole = ops::lane_any(term.whole != 0);
    c.written = ops::lane_any(t == 0);
    const int q = pos - term.first;
    const uint32_t u = static_cast<uint32_t>(c.whole ? q : q * kGroups + k);
    const bool held = u < static_cast<uint32_t>(term.units);
    const Unit<GROUP> unit = resolve(t, held ? u : 0u, head);
    c.live = held ? unit.live : 0u;
    //: every lane of the group stores the same words, and reads its own
    float* const cw = unit_row();
    cw[0] = unit.w;
#pragma unroll
    for (int g = 0; g < GROUP; ++g) cw[1 + g] = unit.r[g];
    reinterpret_cast<int*>(cw)[GROUP + 1] = unit.base;
    reinterpret_cast<uint32_t*>(cw)[GROUP + 2] = unit.page;
  }

  //: A UNIT'S COPIES ISSUED into a slot: a whole atom by every lane (a written page whole; a read atom's records), or
  //: each lane group's next live leaf's pieces; and the slot's header -- see docs/specs/kernels/decode.md
  __device__ __forceinline__ void issue(Cursor& c, uint32_t at) const {
    //: the modes as votes (the warp's branches); every lane of a unit stores its header entry, the same words
    if (ops::lane_any(c.whole)) {
      const float* const cw = unit_row();
      uint8_t* const page = page_at(reinterpret_cast<const uint32_t*>(cw)[GROUP + 2]);
      const bool written = ops::lane_any(c.written);
      if (written) {
        //: unpredicated: past the page a lane copies its last chunk again (the same bytes to the same place)
#pragma unroll
        for (int i = 0; i < kPageTrips; ++i) {
          const int ch = 32 * i + lane < kPageChunks ? 32 * i + lane : kPageChunks - 1;
          ops::stage_tile(at + 16 * ch, page + 16 * ch);
        }
      } else {
        //: unpredicated: a copy past the records, or of a chunk whose leaves no head reads, or of a dead atom
        //: zero-fills
#pragma unroll
        for (int i = 0; i < kReadTrips; ++i) {
          const int ch = 32 * i + lane;
          const bool inside = ch < kRecordChunks;
          bool real = inside;
          if constexpr (GROUP > 1) real = inside && (c.live & Page::chunk_leaves(ch)) != 0u;
          ops::stage_tile_if(at + 16 * ch, page + (inside ? 16 * ch : 0), real);
        }
      }
      const uint32_t entry = at + kEntriesField;
      ops::store_shared_u32(entry + kEntryPage, reinterpret_cast<const uint32_t*>(cw)[GROUP + 2]);
      ops::store_shared_u32(entry + kEntryRow, reinterpret_cast<const uint32_t*>(cw)[GROUP + 1]);
      ops::store_shared_f32(entry + kEntryW, cw[0]);
#pragma unroll
      for (int g = 0; g < GROUP; ++g) ops::store_shared_f32(entry + kEntryR + 4 * g, cw[1 + g]);
      //: a dead atom's slot holds no unit; a read atom's live leaves ride above the kind bits
      const bool present = GROUP == 1 || written || c.live != 0u;
      ops::store_shared_u32(at + kKindField,
                            present ? kPresent | kWhole | (written ? kWritten : c.live << 16) : 0u);
      return;
    }

    const bool written = ops::lane_any(c.written);
    const bool live = c.live != 0u;
    const int row = live ? __ffs(static_cast<int>(c.live)) - 1 : 0;
    c.live &= c.live - 1u;
    const float* const cw = unit_row();
    const int base = reinterpret_cast<const int*>(cw)[GROUP + 1];
    const uint32_t number = reinterpret_cast<const uint32_t*>(cw)[GROUP + 2];
    const uint8_t* const page = page_at(number);
    const uint32_t piece = at + k * kPiece;
    //: THE PIECE'S CHUNKS, unpredicated: lane `j` copies chunk `j` of the window and chunk `kLanes + j` of the piece --
    //: the window's last (lane 0), or a written leaf's lo chunk `j - 1` -- a dead copy zero-filling its chunk of the
    //: piece from an address inside the page -- see docs/specs/kernels/decode.md
    const uint8_t* const window = page + Page::window(row);
    ops::stage_tile_if(piece + 16 * j, window + 16 * j, live);
    const int lo = written ? kLanes / 2 : 0;
    const uint8_t* const second =
        j == 0 || j > lo ? window + 16 * kLanes : page + Page::lo(row) + 16 * (j - 1);
    ops::stage_tile_if(piece + 16 * (kLanes + j), second, live && j <= lo);
    const uint32_t entry = at + kEntriesField + k * kEntry;
    ops::store_shared_u32(entry + kEntryPage, number);
    ops::store_shared_u32(entry + kEntryRow, static_cast<uint32_t>(live ? row : -1));
    ops::store_shared_f32(entry + kEntryW, live && written ? cw[0] * amps[base + row] : 0.0f);
#pragma unroll
    for (int g = 0; g < GROUP; ++g)
      ops::store_shared_f32(entry + kEntryR + 4 * g,
                            live ? cw[1 + g] * amps[(1 + g) * kRows + base + row] : 0.0f);
    ops::store_shared_u32(at + kKindField, kPresent | (written ? kWritten : 0u));
  }

  //: an empty slot: no unit, its header says so (every lane stores the word)
  __device__ __forceinline__ void issue_none(uint32_t at) const {
    ops::store_shared_u32(at + kKindField, 0u);
  }

  //: A LEAF READ by every head: the hi plane at `2^(e + 8)`; head `g`'s weight `r(g)` formed at its use
  template <class Weight>
  __device__ __forceinline__ void read_leaf(const Leaf& s, const Weight& r, Sums& acc) const {
    float f[8];
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) f[ch] = static_cast<float>(sp::hi8(s.hi, ch));
    const float scale = sp::pow2(s.e + 8);
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const float rg = r(g), ws = rg * scale;
#pragma unroll
      for (int ch = 0; ch < 8; ++ch) acc.ch[g][ch] = fmaf(f[ch], ws, acc.ch[g][ch]);
      acc.m[g / kLanes] = fmaf(j == g % kLanes ? rg : 0.0f, s.mass, acc.m[g / kLanes]);
    }
  }

  //: A LEAF WRITTEN, THEN READ: the deposit `S + w [v, 1]` re-rounded to its group's exponent (four lanes a group),
  //: stored from registers into its page where `live`, then read by every head from the stored value (update first,
  //: then read) -- see docs/specs/kernels/decode.md
  template <class Weight>
  __device__ __forceinline__ void write_leaf(const Leaf& s, uint8_t* page, int row, bool live,
                                             float w, const Weight& r, Sums& acc) const {
    const float kept = sp::pow2(s.e);
    float sv[8];
    float amax = 0.0f;
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) {
      sv[ch] = fmaf(static_cast<float>(sp::mantissa8(s.hi, s.lo, ch)), kept, w * value[8 * j + ch]);
      amax = fmaxf(amax, fabsf(sv[ch]));
    }
    amax = fmaxf(amax, ops::lane_xor(amax, 1));
    amax = fmaxf(amax, ops::lane_xor(amax, 2));
    const int en = sp::group_exponent(amax);
    int m[8];
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) m[ch] = sp::mantissa(sv[ch], en);
    const float mnew = s.mass + w;
    //: the stores predicated in the instruction, never a branch around them
    ops::store_global_u128_if(page + Page::hi(row) + 16 * j, sp::pack_hi8(m), live);
    ops::store_global_u64_if(page + Page::lo(row) + 8 * j, sp::pack_lo8(m), live);
    ops::store_global_u8_if(page + Page::tail(row) + sp::kExpAt + (j >> 2),
                            static_cast<uint8_t>(static_cast<int8_t>(en)), live && (j & 3) == 0);
    ops::store_global_u32_if(page + Page::tail(row) + sp::kMassAt, __float_as_uint(mnew),
                             live && j == 0);
    const float scale = sp::pow2(en);
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const float rg = r(g), ws = rg * scale;
#pragma unroll
      for (int ch = 0; ch < 8; ++ch)
        acc.ch[g][ch] = fmaf(static_cast<float>(m[ch]), ws, acc.ch[g][ch]);
      acc.m[g / kLanes] = fmaf(j == g % kLanes ? rg : 0.0f, mnew, acc.m[g / kLanes]);
    }
  }

  //: a leaf from a slot: its hi (and, written, lo) words, and its tail's mass and lane `j`'s group's exponent, one load
  __device__ __forceinline__ Leaf leaf_at(uint32_t hi, uint32_t lo, uint32_t tail,
                                          bool written) const {
    Leaf s;
    s.hi = ops::load_shared_u128(hi);
    s.lo = written ? ops::load_shared_u64(lo) : make_uint2(0u, 0u);
    const sp::Tail t = sp::load_tail(tail, j >> 2);
    s.e = t.e;
    s.mass = t.mass;
    return s;
  }

  //: AN ITEM COMPUTED from its slot: a whole atom's sixteen leaves a lane group a trip, or each lane group's leaf --
  //: see docs/specs/kernels/decode.md
  __device__ __forceinline__ void consume(uint32_t at, Sums& acc) const {
    const uint32_t word = ops::load_shared_u32(at + kKindField);
    if (!ops::lane_any((word & kPresent) != 0u)) return;
    const bool written = ops::lane_any((word & kWritten) != 0u);
    //: a whole atom, a lane group a leaf a trip: a written atom's loop and a read atom's (no trip branches)
    const uint32_t atom = at + kEntriesField;
    if (ops::lane_any((word & kWhole) != 0u && (word & kWritten) != 0u)) {
      uint8_t* const page = page_at(ops::load_shared_u32(atom + kEntryPage));
      const int first = static_cast<int>(ops::load_shared_u32(atom + kEntryRow));
#pragma unroll 1
      for (int tr = 0; tr < 16 / kGroups; ++tr) {
        const int row = tr * kGroups + k;
        const auto r = [&](int g) {
          return ops::load_shared_f32(atom + kEntryR + 4 * g) * amps[(1 + g) * kRows + first + row];
        };
        const Leaf s = leaf_at(at + Page::hi(row) + 16 * j, at + Page::lo(row) + 8 * j,
                               at + Page::tail(row), true);
        write_leaf(s, page, row, true, ops::load_shared_f32(atom + kEntryW) * amps[first + row], r,
                   acc);
      }
      return;
    }
    if (ops::lane_any((word & kWhole) != 0u)) {
      const int first = static_cast<int>(ops::load_shared_u32(atom + kEntryRow));
#pragma unroll 1
      for (int tr = 0; tr < 16 / kGroups; ++tr) {
        //: a trip of no live leaf skipped
        if constexpr (GROUP > 1)
          if (!ops::lane_any(((word >> (16 + tr * kGroups)) & ((1u << kGroups) - 1u)) != 0u))
            continue;
        const int row = tr * kGroups + k;
        const auto r = [&](int g) {
          return ops::load_shared_f32(atom + kEntryR + 4 * g) * amps[(1 + g) * kRows + first + row];
        };
        const Leaf s = leaf_at(at + Page::hi(row) + 16 * j, 0u, at + Page::tail(row), false);
        read_leaf(s, r, acc);
      }
      return;
    }

    const uint32_t e = at + kEntriesField + k * kEntry;
    const int held = static_cast<int>(ops::load_shared_u32(e + kEntryRow));
    const bool live = held >= 0;
    const int row = live ? held : 0;
    const uint32_t piece = at + k * kPiece;
    const auto r = [&](int g) { return ops::load_shared_f32(e + kEntryR + 4 * g); };

    //: a lane group with no leaf this item holds none: its exponent and mass made zero, its weights zero
    if (written) {
      Leaf s = leaf_at(piece + Page::window_hi(row) + 16 * j, piece + kWindowBytes + 8 * j,
                       piece + Page::window_tail(row), true);
      s.e = live ? s.e : 0;
      s.mass = live ? s.mass : 0.0f;
      write_leaf(s, page_at(ops::load_shared_u32(e + kEntryPage)), row, live,
                 ops::load_shared_f32(e + kEntryW), r, acc);
    } else {
      Leaf s =
          leaf_at(piece + Page::window_hi(row) + 16 * j, 0u, piece + Page::window_tail(row), false);
      s.e = live ? s.e : 0;
      s.mass = live ? s.mass : 0.0f;
      read_leaf(s, r, acc);
    }
  }

  //: THE WALK, a warp's own pipeline: take blocks of positions a block ahead, issue each item's copies into the warp's
  //: ring kRingDepth - 1 items ahead of its compute, compute an item from shared memory, release its slot by the warp's own
  //: sync -- no CTA barrier inside it -- see docs/specs/kernels/decode.md
  //: @barrier-free
#if FSLA_STAMPED
  template <class Tracer>
  __device__ __forceinline__ void walk(int head, int taken, Sums& acc, const Tracer& tracer) const
#else
  __device__ __forceinline__ void walk(int head, int taken, Sums& acc) const
#endif
  {
#if !FSLA_STAMPED
    //: the shipped walk takes no tracer (a parameter moves its SASS): its stamps are the kernel's no-ops
    constexpr NoPhases tracer{};
#endif
    const uint32_t ring = walk_tenant() + static_cast<uint32_t>(warp * kRingDepth) * kSlot;

    //: every branch on a vote; a block's first trip reads the take made a block before and takes the next while one
    //: may hold a position, so every take is read before the walk ends (the head's reset follows them all)
    Cursor c;
    int pos = 0, left = 0;
    bool next = true;
    int si = 0, n = 0, idle = 0;
#pragma unroll 1
    for (;;) {
      const int ci = si == kRingDepth - 1 ? 0 : si + 1;
      const uint32_t slot = ring + si * kSlot;
      if (ops::lane_any(next)) {
        if (ops::lane_any(left == 0)) {
          const int block = ctl->block, blocks = ctl->blocks, end = ctl->end[kTerms - 1];
          tracer.mark(kSiteTake);
          const int t = ops::lane_broadcast(taken, 0);
          tracer.mark(kSiteTaken);
          const bool whole_block = t < blocks;
          pos = whole_block ? t * block : blocks * (block - 1) + t;
          left = whole_block ? block : 1;
          //: a head of no more positions than its warps: their first takes are its every take (#claim)
          const bool more = end > p.visits * kWarps && ops::lane_any(pos + left < end);
          taken = take(p.queue + head, more ? taken : end, more);
        }
        open(c, pos, head);
        ++pos;
        --left;
      }
      if (ops::lane_any(c.valid)) {
        issue(c, slot);
        tracer.issued(kSiteCopy);
        //: the next item: this position's next leaves, or the next position
        next = !ops::lane_any(!c.whole && c.live != 0u);
      } else {
        //: the claims ran out: no later claim is a position
        issue_none(slot);
        next = false;
        ++idle;
      }
      ops::stage_commit();
      if (ops::lane_any(n >= kRingDepth - 1)) {
        tracer.wait(kSiteRing);
        ops::stage_wait<kRingDepth - 1>();
        __syncwarp();
        tracer.waited(kSiteRing);
        consume(ring + ci * kSlot, acc);
        __syncwarp();
        tracer.mark(kSiteConsumed);
      }
      si = si == kRingDepth - 1 ? 0 : si + 1;
      ++n;
      if (ops::lane_all(idle >= kRingDepth - 1)) break;
    }
  }

  //: @barrier-free-end

  //: THE FINISH: the warp's sums over its lane groups, a fold row a warp in the rings' bytes, the CTA's G (DV + 1)
  //: sums added into the head's `yacc` once a visit; the visit that completes the head writes its G outputs, zeroes
  //: their sums and resets the head's words -- see docs/specs/kernels/decode.md
  template <class Tracer>
  __device__ __forceinline__ void finish(int head, Sums& acc, const Tracer& tracer) const {
#pragma unroll
    for (int x = kLanes; x < 32; x <<= 1) {
#pragma unroll
      for (int g = 0; g < GROUP; ++g) {
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) acc.ch[g][ch] += ops::lane_xor(acc.ch[g][ch], x);
      }
#pragma unroll
      for (int m = 0; m < kMasses; ++m) acc.m[m] += ops::lane_xor(acc.m[m], x);
    }

    //: every warp's walk is done: the ring tile passes from its slots to the fold rows (the handoff barrier)
    tracer.wait(kSiteWalked);
    __syncthreads();
    tracer.met(kSiteWalked);
    //: the fold row: every lane of a channel's lanes stores its sums (the same words), a mass its holder
    const uint32_t fold = fold_tenant();
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const uint32_t row = fold + 4 * (warp * GROUP + g) * kCols;
#pragma unroll
      for (int ch = 0; ch < 8; ++ch) ops::store_shared_f32(row + 4 * (8 * j + ch), acc.ch[g][ch]);
    }
#pragma unroll
    for (int m = 0; m < kMasses; ++m) {
      const int g = m * kLanes + j;
      ops::store_shared_f32_if(fold + 4 * ((warp * GROUP + g) * kCols + DV), acc.m[m], g < GROUP);
    }
    tracer.wait(kSiteFolded);
    __syncthreads();
    tracer.met(kSiteFolded);

    //: the head's first query head, `b H + hw G` (`H = H_w G`)
    const int q0 = head * GROUP;
    //: A HEAD OF ONE VISIT: the CTA's sums are the head's, so its outputs come from the fold's rows -- no sums in L2,
    //: no join -- and only its claimed word is reset (docs/specs/kernels/decode.md)
    if (p.visits == 1) {
      tracer.phase(kPhaseOutputs);
#pragma unroll
      for (int r = 0; r < kOutTrips; ++r) {
        const int i = thread + r * kThreads;
        const int at = i < kOuts ? i : 0, g = at / DV, col = at - g * DV;
        float sum = 0.0f, mass = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          sum += ops::load_shared_f32(fold + 4 * ((w * GROUP + g) * kCols + col));
          mass += ops::load_shared_f32(fold + 4 * ((w * GROUP + g) * kCols + DV));
        }
        const float y = __fdividef(sum, mass + p.eps);
        ops::store_global_u16_if(p.y + ((q0 + g) * p.d_v + col),
                                 __bfloat16_as_ushort(__float2bfloat16(y)),
                                 i < kOuts && col < p.d_v);
      }
      const bool first = thread == 0;
      ops::store_global_u32_if(p.queue + head, 0u, first);
      ops::store_global_u32_if(p.queue + 2 * p.bh_w + head,
                               static_cast<uint32_t>(ctl->end[kTerms - 1]), first);
      return;
    }

    //: the CTA's sums, a thread a (head, column), the trips unrolled and predicated past the sums
#pragma unroll
    for (int r = 0; r < kSumTrips; ++r) {
      const int i = thread + r * kThreads;
      const bool live = i < kSums;
      const int at = live ? i : kSums - 1, g = at / kCols, col = at - g * kCols;
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w)
        sum += ops::load_shared_f32(fold + 4 * ((w * GROUP + g) * kCols + col));
      ops::red_global_add_f32_if(p.yacc + ((q0 + g) * kCols + col), sum, live);
    }

    //: THE HEAD'S JOIN: the CTA met (its adds ordered before the count), then thread 0 counts the visit done by one
    //: acquire-release add -- the CTA's adds released, every earlier visit's acquired -- and the CTA's vote hands the
    //: acquire on to every thread: no thread fences
    tracer.phase(kPhaseJoin);
    tracer.wait(kSiteJoined);
    __syncthreads();
    tracer.met(kSiteJoined);
    //: thread 0's add, predicated in the instruction (a branch on the warp is the CTA's)
    int done = 0;
    if (warp == 0) done = ops::atom_global_add_acq_rel_if(p.queue + p.bh_w + head, 1, lane == 0, 0);
    tracer.wait(kSiteCounted);
    const bool last = __syncthreads_or(thread == 0 && done == p.visits - 1);
    tracer.met(kSiteCounted);
    if (!last) return;
    tracer.phase(kPhaseOutputs);
    //: a warp a trip of the sums, its loads the trip's own: read after the join, one round trip a head
#pragma unroll 1
    for (int base = 32 * warp; base < kSums; base += kThreads) {
      const int i = base + lane;
      const int at = i < kSums ? i : kSums - 1, g = at / kCols, col = at - g * kCols;
      const float* const sums = p.yacc + (q0 + g) * kCols;
      //: the output's division at 2 ulp (`__fdividef`), far inside its bf16 rounding
      const float y = __fdividef(__ldcg(sums + col), __ldcg(sums + DV) + p.eps);
      ops::store_global_u16_if(p.y + ((q0 + g) * p.d_v + col),
                               __bfloat16_as_ushort(__float2bfloat16(y)), i < kSums && col < p.d_v);
    }
    tracer.wait(kSiteWritten);
    __syncthreads();
    tracer.met(kSiteWritten);
#pragma unroll
    for (int r = 0; r < kSumTrips; ++r) {
      const int i = thread + r * kThreads;
      ops::store_global_u32_if(p.yacc + (q0 * kCols + (i < kSums ? i : 0)), 0u, i < kSums);
    }
    const bool first = thread == 0;
    ops::store_global_u32_if(p.queue + head, 0u, first);
    ops::store_global_u32_if(p.queue + p.bh_w + head, 0u, first);
    ops::store_global_u32_if(p.queue + 2 * p.bh_w + head,
                             static_cast<uint32_t>(ctl->end[kTerms - 1]), first);
  }

  //: THE STEP'S VISITS, the kernel's body, `tracer` marking each part of a visit -- see
  //: docs/specs/kernels/decode.md
  template <class Tracer>
  __device__ __forceinline__ void run(const Tracer& tracer) const {
    int32_t* const cursor = p.queue + 3 * p.bh_w;
    //: a CTA's first visit is its own index; past one wave of visits the later ones are the cursor's (#queue)
    const int visits = p.bh_w * p.visits;
    const bool queued = p.ctas < visits;
    tracer.open(kSiteGeometry);
    geometry();
    tracer.close(kSiteGeometry);
    if (cta >= visits) return;
    int ticket = cta;
#pragma unroll 1
    for (;;) {
      //: the ticket's write head, sequence and head by the host's divisors: no device division
      const int w = ticket - static_cast<int>(divide(ticket, p.by_bh_w)) * p.bh_w;
      const int b = static_cast<int>(divide(w, p.by_write_heads)), hw = w - b * p.write_heads;
      //: each warp's first take, its round trip under the prologue
      const int taken = take(p.queue + w, 0, true);

      tracer.phase(kPhaseStage);
      stage(b, hw);
      tracer.wait(kSiteStaged);
      __syncthreads();
      tracer.met(kSiteStaged);
      tracer.phase(kPhaseLists);
      make_lists();
      tracer.wait(kSiteListed);
      __syncthreads();
      tracer.met(kSiteListed);
      tracer.phase(kPhaseTerms);
      make_terms();
      tracer.wait(kSiteTermed);
      __syncthreads();
      tracer.met(kSiteTermed);

      tracer.phase(kPhaseWalk);
      Sums acc;
#pragma unroll
      for (int g = 0; g < GROUP; ++g) {
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) acc.ch[g][ch] = 0.0f;
      }
#pragma unroll
      for (int m = 0; m < kMasses; ++m) acc.m[m] = 0.0f;
#if FSLA_STAMPED
      walk(w, taken, acc, tracer);
#else
      walk(w, taken, acc);
#endif
      tracer.phase(kPhaseFold);
      finish(w, acc, tracer);
      if (!queued) break;
      if (warp == 0)
        ops::store_shared_u32_if(
            ops::smem_addr(&ctl->ticket),
            static_cast<uint32_t>(p.ctas + ops::atom_global_add_lead(cursor, 1, lane == 0)),
            lane == 0);
      tracer.wait(kSiteTicket);
      __syncthreads();
      tracer.met(kSiteTicket);
      //: every thread reads the one ticket: the exit is a vote, so the visit loop's branch is the warp's
      ticket = ctl->ticket;
      if (ops::lane_all(ticket >= visits)) break;
    }
    if (!queued) return;

    //: THE EXIT: every thread fences its own writes, the CTA meets, then thread 0 takes the exit count
    tracer.open(kSiteFence);
    ops::device_fence();
    tracer.close(kSiteFence);
    tracer.wait(kSiteExit);
    __syncthreads();
    tracer.met(kSiteExit);
    if (thread == 0 && atomicAdd(cursor + 1, 1) == p.ctas - 1) {
      cursor[0] = 0;
      cursor[1] = 0;
    }
  }
};

}  // namespace detail
}  // namespace decode
}  // namespace fsla
