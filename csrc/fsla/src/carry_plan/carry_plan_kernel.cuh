// THE PLANNING LAUNCH, its device code -- docs/specs/kernels/planning-launch.md
// One launch a call, before the carry: CTA 0 builds the call's cell from the density and runs the carve's search (the work function's, one CTA of 512 threads,
// the table in shared memory), writes the plan's record and releases its flag; every other CTA, a writer, stages its masks' rows while the search runs, then
// ORs them into the range words at the plan's tiles. Every CTA first lets the carry launch (programmatic dependent launch).
#pragma once

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/smem_layout.cuh"
#include "common/stamp_rows.cuh"
#include "plan/carry_plan.h"
#include "plan/carry_work.h"

namespace fsla {
namespace carry_plan {
namespace detail {

using namespace ::fsla::plan;
namespace ops = ::denseref::ops;

//: FIXED by the search's form (docs/specs/kernels/carry-carve.md): a CTA of 512 threads, the most a CTA of an SM's whole register file holds at its 128 a thread
constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
//: FIXED by the card's warp: 32 lanes, a vote's mask all of them
constexpr unsigned kFull = 0xffffffffu;
//: a grow's lattice a warp: its nodes in slots of 32 lanes, `kCarryNodes` at most
constexpr int kSlots = (kCarryNodes + 31) / 32;
//: FIXED by the tile rule (carry_solver_grown): a solve's grows in pairs, a readout's and a fold's, six grows at most
constexpr int kPairs = 3;
//: the factor tables: a side's, an extent a level; the second side's starts 41 doubles on (9 past a 16-double line), so a level's 18 stores of both sides
//: by one warp's first 18 lanes fall on distinct banks in each half-warp
constexpr int kSideFactors = kCarryMaxLevels * kCarryFactors;
constexpr int kFactorSide = kSideFactors + 5;
//: FIXED by the binomial's span (carry_e_ceil_span) at 8 read heads of a 1,024-token window: a key's chunks are fewer than 64, so a batch holds a key
constexpr int kKeyChunksMost = 64;
//: FIXED by the writers' item: 32 token words of a level-side's batch-head, a row of the masks' a word
constexpr int kItemWords = 32;
//: FIXED by the banks: the spare line is 32 doubles, two 128-byte lines, so every bank has a double of it
constexpr int kSpareWords = 32;

//: THE SHARED PART'S LAYOUT -- the spare line, the factors, the table, the items', keys', boxes' and lattices' arrays, then the chunks' room -- see
//: docs/specs/kernels/planning-launch.md
enum Array : int {
  kSpare,
  kFactors,
  kRows,
  kKeyRatio,
  kKeyE,
  kBoxCycles,
  kNodeB,
  kKeyHi,
  kKeyBase,
  kKeyChunks,
  kKeyFirst,
  kKeySlot,
  kKeyItem,
  kSlotFirst,
  kBoxCode,
  kBoxTiles,
  kBoxStream,
  kNodeNext,
  kChunkW,
  kChunkR,
  kChunkC,
  kArrays
};

//: A CALL'S SIZES, from its shape alone (no density): codes, the passes over both sides' codes and over one side's, the boxes; each array's byte offset, the
//: chunks' room (chunks a batch) and the whole part's bytes
struct Sizes {
  int codes, passes, side_passes, boxes, room;
  int at[kArrays];
  int bytes;
};

//: the shared part of `codes` codes and `boxes` boxes in `bytes` of shared memory: the fixed arrays, then the chunks' room; 0 bytes where the room holds no key
inline Sizes sizes_of(int codes, int boxes, int bytes) {
  Sizes z{
      codes, (2 * codes + kThreads - 1) / kThreads, (codes + kThreads - 1) / kThreads, boxes, 0, {},
      0};
  const int items = 2 * codes, nodes = kWarps * kSlots * 32;
  const int doubles[] = {kSpareWords, 2 * kFactorSide, 2 * kCarryEntry * codes, items, items, boxes,
                         nodes};
  const int ints[] = {
      items, items, items, items, items, items, items, boxes, 2 * kCarryMaxLevels * boxes,
      boxes, nodes};
  int at = 0, a = 0;
  for (int n : doubles) z.at[a++] = at, at += n * static_cast<int>(sizeof(double));
  for (int n : ints) z.at[a++] = at, at += n * static_cast<int>(sizeof(int));
  at = (at + 7) / 8 * 8;
  z.room = (bytes - at) / (3 * static_cast<int>(sizeof(double))) - 1;
  if (z.room < kKeyChunksMost) return Sizes{};
  for (int k = 0; k < 3; ++k) z.at[a++] = at, at += (z.room + 1) * static_cast<int>(sizeof(double));
  z.bytes = at;
  return z;
}

struct Layout {
  double* spare;
  double* factors;
  double* rows;
  double* key_ratio;
  double* key_e;
  double* box_cycles;
  double* node_b;
  int* key_hi;
  int* key_base;
  int* key_chunks;
  int* key_first;
  int* key_slot;
  int* key_item;
  int* slot_first;
  int* box_code;
  int* box_tiles;
  int* box_stream;
  int* node_next;
  double* chunk_w;
  double* chunk_r;
  double* chunk_c;
};

//: the first three arrays' offsets are constants
__device__ inline Layout layout_of(unsigned char* base, const Sizes& z) {
  const auto d = [&](int a) { return reinterpret_cast<double*>(base + z.at[a]); };
  const auto i = [&](int a) { return reinterpret_cast<int*>(base + z.at[a]); };
  auto* spare = reinterpret_cast<double*>(base);
  return Layout{spare,
                spare + kSpareWords,
                spare + kSpareWords + 2 * kFactorSide,
                d(kKeyRatio),
                d(kKeyE),
                d(kBoxCycles),
                d(kNodeB),
                i(kKeyHi),
                i(kKeyBase),
                i(kKeyChunks),
                i(kKeyFirst),
                i(kKeySlot),
                i(kKeyItem),
                i(kSlotFirst),
                i(kBoxCode),
                i(kBoxTiles),
                i(kBoxStream),
                i(kNodeNext),
                d(kChunkW),
                d(kChunkR),
                d(kChunkC)};
}

//: A STORE'S ADDRESS where its lane's store is not real: the spare line's word in the real address's bank, so a store whose real lanes are conflict-free
//: stays so with its other lanes (no reader) -- see docs/specs/kernels/planning-launch.md
template <class T>
__device__ inline T* or_spare(bool p, T* real, const Layout& s) {
  auto* const line = reinterpret_cast<unsigned char*>(s.spare);
  const auto at = reinterpret_cast<unsigned char*>(real) - line;
  return p ? real : reinterpret_cast<T*>(line + (at & (kSpareWords * sizeof(double) - 1)));
}

//: A STORE ONE LANE OR A CLAIM'S LANES MAKE, predicated: the other lanes store nothing
__device__ inline void store_if(double* p, double v, bool live) {
  const unsigned long long bits = __double_as_longlong(v);
  ops::store_shared_u64_if(ops::smem_addr(p), static_cast<std::uint32_t>(bits),
                           static_cast<std::uint32_t>(bits >> 32), live);
}

__device__ inline void store_if(unsigned long long* p, unsigned long long v, bool live) {
  ops::store_shared_u64_if(ops::smem_addr(p), static_cast<std::uint32_t>(v),
                           static_cast<std::uint32_t>(v >> 32), live);
}

__device__ inline void store_if(int* p, int v, bool live) {
  ops::store_shared_u32_if(ops::smem_addr(p), static_cast<std::uint32_t>(v), live);
}

using Claim = unsigned long long;

//: THE CTA'S EXCLUSIVE PREFIX of `v` in thread order and its total: a warp's inclusive scan by shuffles, each warp's last lane's sum into `sums` (a word a
//: warp; the other lanes' stores go to their own words), every warp's scan of the warps' sums by shuffles, two barriers -- a claim no thread branches around
__device__ inline Claim scan_cta(Claim v, Claim* sums, Claim* total, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  Claim x = v;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const Claim y = __shfl_up_sync(kFull, x, d);
    x += lane >= d ? y : 0ull;
  }
  store_if(&sums[warp], x, lane == 31);
  __syncthreads();
  const Claim mine = lane < kWarps ? sums[lane & (kWarps - 1)] : 0ull;
  Claim w = mine;
#pragma unroll
  for (int d = 1; d < kWarps; d *= 2) {
    const Claim y = __shfl_up_sync(kFull, w, d);
    w += lane >= d ? y : 0ull;
  }
  const Claim base = __shfl_sync(kFull, w - mine, warp), all = __shfl_sync(kFull, w, kWarps - 1);
  __syncthreads();
  *total = all;
  return base + x - v;
}

//: FIXED by the layout: a pass's claims are three 20-bit counts -- its chunks (a pass claims at most 512 x 47), its keys with a sum and its boxes (512 each)
constexpr int kKeyShift = 20, kBoxShift = 40;
constexpr Claim kCount = (1ull << kKeyShift) - 1;

//: THE KEYS, and the boxes: a thread an item (a side's code, the fold's first), its key's share (from its side's factors) and span stored at the item,
//: its chunks, its slot among the keys with a sum (the slot's item and first chunk written) and its box claimed in order by one scan a pass
__device__ inline void keys_of(const CarryCell& cell, const CarryForm& form,
                               const CarryCodes& codes, const CarryRates& rates, const Sizes& z,
                               const Layout& s, Claim* sums, int* claimed, int tid) {
  Claim chunks = 0, keys = 0, boxes = 0;
#pragma unroll 1
  for (int pass = 0; pass < z.passes; ++pass) {
    const int at = pass * kThreads + tid;
    const bool in = at < 2 * z.codes;
    const int side = at >= z.codes ? kCarryRead : kCarryFold, code = in ? at - side * z.codes : 0;

    //: a warp with no item skips the item's work (a vote: the warp's branch, no join)
    CarryKeySum k{0, 0, 0.0, 0};
    bool sum = false, boxed = false;
    if (__any_sync(kFull, in)) {
      const CarryItem it =
          carry_item(cell, form, codes, s.factors + side * kFactorSide, side, code);
      const std::int64_t n = carry_side_n(cell, rates, side);
      k = carry_key_sum(n, it.p);
      const bool key = in & it.priced & (it.key == code);
      sum = key & (k.chunks > 0);
      *or_spare(in & it.priced, &s.rows[carry_table_at(z.codes, side, code, kCarryRowP)], s) = it.p;
      *or_spare(key, &s.rows[carry_table_at(z.codes, side, code, kCarryRowE)], s) =
          carry_e_ceil_whole(n, carry_side_k_bits(side));
      int box[kCarryMaxLevels];
      boxed = in & (side == kCarryFold) & carry_box_at(cell, codes, code, box);
    }
    const Claim mine = (sum ? static_cast<Claim>(k.chunks) | 1ull << kKeyShift : 0ull)
                       | (boxed ? 1ull << kBoxShift : 0ull);
    Claim total = 0;
    const Claim before = scan_cta(mine, sums, &total, tid);
    const int first = static_cast<int>(chunks + (before & kCount));
    const int slot = static_cast<int>(keys + (before >> kKeyShift & kCount));
    *or_spare(sum, &s.key_ratio[at], s) = k.ratio;
    *or_spare(sum, &s.key_hi[at], s) = static_cast<int>(k.hi);
    *or_spare(sum, &s.key_base[at], s) = static_cast<int>(k.lo / kCarryChunk);
    *or_spare(in, &s.key_chunks[at], s) = sum ? k.chunks : 0;
    *or_spare(sum, &s.key_first[at], s) = first;
    *or_spare(in, &s.key_slot[at], s) = sum ? slot : -1;
    //: THE CLAIMS, predicated: the claiming lanes' places are consecutive, the others store nothing
    store_if(&s.key_item[slot], at, sum);
    store_if(&s.slot_first[slot], first, sum);
    store_if(&s.box_code[boxes + (before >> kBoxShift)], code, boxed);
    chunks += total & kCount;
    keys += total >> kKeyShift & kCount;
    boxes += total >> kBoxShift;
  }
  claimed[0] = static_cast<int>(chunks);
  claimed[1] = static_cast<int>(keys);
  claimed[2] = static_cast<int>(boxes);
}

//: A SLOT'S FIRST CHUNK, the claimed chunks at the slot past the last (a value every thread reads alike)
__device__ inline int slot_chunk(const Layout& s, int slot, int keyed, int chunks) {
  return slot < keyed ? s.slot_first[slot < keyed ? slot : 0] : chunks;
}

//: THE CHUNKS AND THE JOINS OF ONE BATCH, the keys `k0 .. k1` whose chunks `c0 .. c1` fit the room: a thread a chunk (its key the last slot whose first chunk
//: is at or below it: a search of the call's bits of slots, the same steps in every lane), stored at its place in the batch; then a thread a key with a sum,
//: its chunks from the top, four a trip (read together, joined in order; the neutral chunk past a key's)
__device__ inline void batch_of(const CarryCell& cell, const CarryRates& rates, const Sizes& z,
                                const Layout& s, int keyed, int top_step, int k0, int k1, int c0,
                                int c1, int tid) {
#pragma unroll 1
  for (int base = c0; __any_sync(kFull, base < c1); base += kThreads) {
    const int c = base + tid;
    const bool in = c < c1;
    if (!__any_sync(kFull, in)) continue;
    int slot = 0;
#pragma unroll 1
    for (int step = top_step; __any_sync(kFull, step >= 0); --step) {
      const int probe = slot + (1 << step);
      const bool past = probe >= keyed;
      slot = !past & (s.slot_first[past ? 0 : probe] <= c) ? probe : slot;
    }
    const int q = s.key_item[slot];
    const std::int64_t n = q >= z.codes ? carry_side_n(cell, rates, kCarryRead)
                                        : carry_side_n(cell, rates, kCarryFold);
    const std::int64_t x0 = std::int64_t{kCarryChunk} * (s.key_base[q] + c - s.key_first[q]);
    const CarryChunkSum sum = carry_chunk(n, s.key_ratio[q], s.key_hi[q], x0);
    const int kbits = q >= z.codes ? carry_side_k_bits(kCarryRead) : carry_side_k_bits(kCarryFold);
    *or_spare(in, &s.chunk_w[c - c0], s) = sum.w;
    *or_spare(in, &s.chunk_r[c - c0], s) = sum.r;
    *or_spare(in, &s.chunk_c[c - c0], s) = carry_chunk_value(sum, x0, kbits);
  }
  __syncthreads();

#pragma unroll 1
  for (int base = k0; __any_sync(kFull, base < k1); base += kThreads) {
    const int j = base + tid;
    const bool in = j < k1;
    if (!__any_sync(kFull, in)) continue;
    const int q = s.key_item[in ? j : 0], m = s.key_chunks[q] & -static_cast<int>(in);
    const int top = s.key_first[q] + m - 1 - c0;
    CarryJoin join{0.0, 0.0};
#pragma unroll 1
    for (int i = 0; __any_sync(kFull, i < m); i += 4) {
      double w[4], r[4], v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c = i + u < m ? top - i - u : z.room;
        w[u] = s.chunk_w[c];
        r[u] = s.chunk_r[c];
        v[u] = s.chunk_c[c];
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) carry_join(&join, CarryChunkSum{w[u], r[u]}, v[u]);
    }
    //: a key's binomial at its slot: the joining lanes' slots are consecutive
    *or_spare(m > 0, &s.key_e[j], s) = join.c * carry_rcp(m > 0 ? join.w : 1.0);
  }
  __syncthreads();
}

//: THE ENTRIES of a side: a thread a code, priced at its key's share and binomial
template <int SIDE>
__device__ inline void entries_of(const CarryCell& cell, const CarryForm& form,
                                  const CarryCodes& codes, const CarryRates& rates, const Sizes& z,
                                  const Layout& s, int tid) {
#pragma unroll 1
  for (int pass = 0; pass < z.side_passes; ++pass) {
    const int at = pass * kThreads + tid;
    const bool in = at < z.codes;
    const int code = in ? at : 0;
    if (!__any_sync(kFull, in)) continue;
    const CarryItem it = carry_item(cell, form, codes, s.factors + SIDE * kFactorSide, SIDE, code);
    const double P = s.rows[carry_table_at(z.codes, SIDE, it.key, kCarryRowP)];
    //: a key with a sum has its binomial at its slot, a whole key in its entry
    const int slot = s.key_slot[SIDE * z.codes + it.key];
    const double joined = s.key_e[slot >= 0 ? slot : 0];
    const double whole = s.rows[carry_table_at(z.codes, SIDE, it.key, kCarryRowE)];
    const double E = slot >= 0 ? joined : whole;
    const CarryWork w = SIDE == kCarryFold ? carry_fold_at(cell, rates, form, it.t, P, E)
                                           : carry_read_at(cell, rates, it.t, P, E);
    const bool priced = in & it.priced;
#pragma unroll
    for (int k = 0; k < kCarryStreams; ++k) {
      *or_spare(priced, &s.rows[carry_table_at(z.codes, SIDE, code, k)], s) = w.cost[k];
    }
  }
}

//: A GROW OF SIDE `SIDE` by the box's warp: its lattice's nodes a lane (a slot of 32 while the lattice holds more), each node's binding into the warp's
//: words `b`, its next into `next`, three jumps (each read, then written, a warp's barrier between); node 0's end is the grow's tile, priced from the table
template <int SIDE>
__device__ inline void warp_grow(CarrySolver* sv, const CarryCell& cell, const CarryCodes& codes,
                                 const CarryTable& table, double* b, int* next, int lane) {
  const CarryLattice& g = SIDE == kCarryFold ? sv->fold_lattice : sv->read_lattice;
  int mine[kSlots];
#pragma unroll
  for (int k = 0; k < kSlots; ++k) {
    const int i = k * 32 + lane;
    if (__any_sync(kFull, k * 32 < g.nodes))
      b[i] = carry_node_binding(g, codes, table, SIDE, i < g.nodes ? i : 0, sv->other, sv->scales);
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < kSlots; ++k) {
    const int i = k * 32 + lane;
    mine[k] = i;
    if (__any_sync(kFull, k * 32 < g.nodes)) {
      const int n = carry_node_next(g, codes, cell.levels, i < g.nodes ? i : 0, b);
      mine[k] = i < g.nodes ? n : i;
      next[i] = mine[k];
    }
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < kCarryJumps; ++j) {
#pragma unroll
    for (int k = 0; k < kSlots; ++k) {
      if (__any_sync(kFull, k * 32 < g.nodes)) mine[k] = next[mine[k]];
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < kSlots; ++k) {
      if (__any_sync(kFull, k * 32 < g.nodes)) next[k * 32 + lane] = mine[k];
    }
    __syncwarp();
  }
  int o[kCarryMaxLevels], t[kCarryMaxLevels], bits = 0;
  const int code = carry_node(g, codes, next[0], o, &bits);
  carry_node_tile(g, o, t);
  const CarryWork now = table(SIDE, t, code);
  carry_solver_grown<SIDE>(sv, t, now.cost);
  __syncwarp();
}

//: FIXED by the stamps, no card's fact: the entries a warp's row holds beyond warpline's head -- the launch's two marks (two entries each) and a stamp a
//: phase, at most the search's six (a writer stamps three); the host sizes each launch's rows from it (docs/specs/measurement/stamps.md)
inline constexpr std::uint32_t kStampCap = 4 + (kSiteLeast - kSiteCell + 1);

//: A WARP'S STAMPS: warpline's cursor over its row in the stamped variant; in the shipped build a cursor that stamps nothing, so a phase's
//: `stamps.stamp(...)` is the one text in both
struct Unstamped {
  __device__ void stamp(std::uint32_t) const {}
};
#if FSLA_STAMPED
using Stamps = warpline::Cursor<kStampCap>;
#else
using Stamps = Unstamped;
#endif

//: A PHASE'S BEGINNING on the warp's row (`CarryPlanSite`)
__device__ inline void phase(Stamps& stamps, CarryPlanSite site) {
  stamps.stamp(warpline::id(warpline::kPhaseBegin, site));
}

//: THE WRITERS' ROWS in shared memory: an item's 32 rows at stride `width + 1`, the widest level's (`staged_at`); then a warp's partial ORs, a word a lane
constexpr int kRowWords = kItemWords * ((1 << kCarryMaxWidthBits) + 1);
constexpr int kPartialWords = kWarps * 32;

//: A WRITER'S STAGE: its item's rows, staged (`staged_at`), and its warps' partial ORs of a range wider than a warp's share (`combine_item`)
struct Staged {
  std::uint32_t rows[kRowWords];
  std::uint32_t partial[kPartialWords];
};

//: THE CTA'S SHARED MEMORY, A LAYOUT A ROLE -- see docs/specs/kernels/planning-launch.md. Each role lays out its own tiles over what the card's budget leaves:
//: THE SEARCH (CTA 0) the scan's sums (a word a warp), the least's winner, the call's densities and its TABLE, its arrays laid out at run time over the table's
//: bytes by the call's sizes (`Sizes`, `Layout`: the codes and the boxes are the call's); A WRITER its STAGE. The search's own tiles are shared objects every
//: CTA of the kernel holds, so the writers' layout counts them too, and both roles' parts start at the same byte of what the launch reserves
struct Sums;
struct Winner;
struct Densities;
struct Table;
struct Stage;
template <class Bt, class Part>
using RoleSmem = SmemLayout<Bt, 1, Fixed<Sums, Claim, kWarps>, One<Winner, int>,
                            One<Densities, CarryDensities>, Part>;
template <class Bt>
using SearchSmem = RoleSmem<Bt, Rest<Table, unsigned char>>;
template <class Bt>
using WriterSmem = RoleSmem<Bt, Rest<Stage, Staged>>;

//: THE LAUNCH'S FACTS, the call's shape's alone -- see docs/specs/kernels/planning-launch.md
struct Args {
  //: a (row, level)'s mask, over the write batch-heads (rows: read head `g`, the write side at `read_heads`), null where absent
  const std::uint32_t* mask[kPlanRows][kCarryMaxLevels];
  //: each side's masked levels (a read level any read head masks), and each row's
  int masked[kPlanSides];
  int rows_masked[kPlanRows];
  std::int64_t heads[kPlanSides];
  int width_bits[kCarryMaxLevels];
  int levels, inner, read_heads, dv, budget;
  std::int64_t tokens;
  int mask_words;
  CarryPlanLayout layout;
  CarryForm form;
  CarryCodes codes;
  Sizes sizes;
  int writers;
  int first[kPlanLevelSides + 1];
  int blocks;
  int region_words;
};

//: THE SEARCH, CTA 0's: the cell from the density, the table, every box solved over it and the least taken, the plan's record written and its flag released.
//: LEVELS the call's levels, a compile-time count, so a loop over levels holds the call's alone -- see docs/specs/kernels/planning-launch.md
template <class Bt, int LEVELS>
__device__ inline void search_cta(const Args& a, const std::uint8_t* density,
                                  std::uint8_t* workspace, int tid, Stamps& stamps) {
  using Smem = SearchSmem<Bt>;
  Claim* const sums = Smem::template get<Sums>();
  int& winner = *Smem::template get<Winner>();
  CarryDensities* const densities = Smem::template get<Densities>();
  const int lane = tid & 31, warp = tid >> 5;

  //: THE CELL: its densities once a CTA (docs/rules/kernels/instruction-budget.md), warp 0's from the density's rows, every lane storing the same words
  //: and the CTA's barrier publishing them; then every thread's cell, the launch's shape (the widths, the order and the arm) and those densities
  const CarryRates rates = carry_card_rates();
  const Sizes& z = a.sizes;
  const CarryForm& form = a.form;
  const CarryCodes& codes = a.codes;
  const Layout s = layout_of(Smem::template get<Table>(), z);
  phase(stamps, kSiteCell);
  if (warp == 0) {
    *densities = carry_plan_densities(LEVELS, a.rows_masked, density, a.read_heads);
    store_if(&s.chunk_w[z.room], 0.0, lane == 0);
    store_if(&s.chunk_r[z.room], 1.0, lane == 0);
    store_if(&s.chunk_c[z.room], 0.0, lane == 0);
  }
  __syncthreads();
  const CarryCell cell = carry_plan_cell(LEVELS, a.width_bits, a.inner, *densities,
                                         a.read_heads, a.tokens, a.dv, a.budget);

  //: THE FACTORS: a thread a side's extent, its levels' live shares
  if (__any_sync(kFull, tid < 2 * kCarryFactors)) {
    const bool in = tid < 2 * kCarryFactors;
    const int side = tid / kCarryFactors & 1, b = tid % kCarryFactors;
#pragma unroll
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      store_if(&s.factors[side * kFactorSide + l * kCarryFactors + b],
               carry_side_factor(cell, side, l, b), in);
    }
  }
  __syncthreads();

  //: THE KEYS, and the boxes
  phase(stamps, kSiteKeys);
  int claimed[3];
  keys_of(cell, form, codes, rates, z, s, sums, claimed, tid);
  __syncthreads();
  const int chunks = claimed[0], keyed = claimed[1], boxes = claimed[2];

  //: THE CHUNKS AND THE JOINS, a batch of keys at a time: from the first key not yet joined, the most keys whose chunks fit the room (one batch where they
  //: all do: the design's cells), found by the same search in every thread
  phase(stamps, kSiteChunks);
  const int top_step = 31 - __clz(keyed | 1);
  int k0 = 0;
#pragma unroll 1
  while (__any_sync(kFull, k0 < keyed)) {
    const int c0 = slot_chunk(s, k0, keyed, chunks);
    int k1 = k0 + 1;
#pragma unroll 1
    for (int step = top_step; __any_sync(kFull, step >= 0); --step) {
      const int probe = k1 + (1 << step);
      k1 = (probe <= keyed) & (slot_chunk(s, probe, keyed, chunks) - c0 <= z.room) ? probe : k1;
    }
    batch_of(cell, rates, z, s, keyed, top_step, k0, k1, c0, slot_chunk(s, k1, keyed, chunks), tid);
    k0 = k1;
  }

  //: THE ENTRIES
  phase(stamps, kSiteEntries);
  entries_of<kCarryFold>(cell, form, codes, rates, z, s, tid);
  entries_of<kCarryRead>(cell, form, codes, rates, z, s, tid);
  __syncthreads();

  //: THE BOXES: a warp a box -- its free tiles (the readout's prefixes tested a lane each), then its grows over its lattices until its solve ends
  phase(stamps, kSiteBoxes);
  const CarryTable table{s.rows, z.codes};
  double* b = s.node_b + warp * kSlots * 32;
  int* next = s.node_next + warp * kSlots * 32;
#pragma unroll 1
  for (int base = 0; __any_sync(kFull, base + warp < boxes); base += kWarps) {
    const int x = base + warp;
    const bool in = x < boxes;
    if (!__any_sync(kFull, in)) continue;
    int box[kCarryMaxLevels], extent[kCarryMaxLevels], rank[kCarryMaxLevels], bb[kCarryMaxLevels];
    int fold_free[kCarryMaxLevels], read_free[kCarryMaxLevels];
    carry_shape_of(codes, s.box_code[in ? x : 0], box);

    //: the free tiles (carry_free_tile): the fold's from its room alone, the readout's from its prefixes' tests, a lane a prefix and a ballot
    int most = carry_side_box(cell, form, kCarryFold, box, extent, rank, bb);
    carry_free_tile(cell, kCarryFold, bb, rank, most, 0u, fold_free);
    most = carry_side_box(cell, form, kCarryRead, box, extent, rank, bb);
    const unsigned tests =
        __ballot_sync(kFull, carry_read_free_at(cell, rates, codes, table, bb, rank, lane));
    carry_free_tile(cell, kCarryRead, bb, rank, most, tests, read_free);
    CarrySolver sv;
    carry_solver_start(&sv, cell, rates, form, codes, box, fold_free, read_free);
    sv.done = !in;

    //: a readout's grow and a fold's a trip, three trips (six grows) at most, each grow skipped by a vote once the solve has ended (unrolled: the solve's
    //: state stays in registers)
#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
      if (__any_sync(kFull, !sv.done))
        warp_grow<kCarryRead>(&sv, cell, codes, table, b, next, lane);
      if (__any_sync(kFull, !sv.done))
        warp_grow<kCarryFold>(&sv, cell, codes, table, b, next, lane);
    }
    const CarrySolve got = carry_solver_end(sv, cell, rates, codes, table);
    const bool first = in & (lane == 0);
    store_if(&s.box_cycles[x], got.cycles, first);
    store_if(&s.box_stream[x], got.stream, first);
#pragma unroll
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      store_if(&s.box_tiles[(2 * x) * kCarryMaxLevels + l], got.fold_tile[l], first);
      store_if(&s.box_tiles[(2 * x + 1) * kCarryMaxLevels + l], got.read_tile[l], first);
    }
  }
  __syncthreads();

  //: THE LEAST: one warp over the boxes, the least cycles and on a tie the lower code
  phase(stamps, kSiteLeast);
  if (__any_sync(kFull, tid < 32)) {
    double best = 0.0;
    int best_code = -1, best_slot = -1;
#pragma unroll 1
    for (int i = tid; __any_sync(kFull, i < boxes); i += 32) {
      const bool in = i < boxes;
      const double v = s.box_cycles[in ? i : 0];
      const int code = s.box_code[in ? i : 0];
      const bool better = in & ((best_slot < 0) | (v < best) | ((v == best) & (code < best_code)));
      best = better ? v : best;
      best_code = better ? code : best_code;
      best_slot = better ? i : best_slot;
    }
    for (int lane_bit = 16; lane_bit > 0; lane_bit /= 2) {
      const double v = __shfl_xor_sync(kFull, best, lane_bit);
      const int code = __shfl_xor_sync(kFull, best_code, lane_bit),
                slot = __shfl_xor_sync(kFull, best_slot, lane_bit);
      const bool better =
          (slot >= 0) & ((best_slot < 0) | (v < best) | ((v == best) & (code < best_code)));
      best = better ? v : best;
      best_code = better ? code : best_code;
      best_slot = better ? slot : best_slot;
    }
    if (tid == 0) winner = best_slot;
  }
  __syncthreads();

  //: THE PLAN'S RECORD, by one thread, then its flag released where the launch has writers
  if (tid == 0) {
    auto* plan = reinterpret_cast<CarryPlan*>(workspace);
    int box[kCarryMaxLevels], half[kCarryMaxLevels];
    carry_shape_of(codes, s.box_code[winner], box);
    carry_fold_box(cell, box, half);
#pragma unroll
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      plan->box[l] = box[l];
      plan->fold_box[l] = half[l];
      plan->fold_tile[l] = s.box_tiles[(2 * winner) * kCarryMaxLevels + l];
      plan->read_tile[l] = s.box_tiles[(2 * winner + 1) * kCarryMaxLevels + l];
    }
    plan->cycles = s.box_cycles[winner];
    plan->stream = s.box_stream[winner];
    plan->levels = LEVELS;
    plan->read_heads = a.read_heads;
    if (a.writers > 0)
      ops::flag_release(reinterpret_cast<std::uint32_t*>(workspace + kPlanReadyAt), 1u);
  }
}

//: FIXED by the CTA's warps: an item's digits split over 16 warps, a warp `width / 16` of them (one below 16 digits)
constexpr int kWarpBits = 4;
static_assert((1 << kWarpBits) == kWarps, "a warp's share of a level's digits is a shift");
//: FIXED by the widest level: an item's 32 rows are 8,192 words, 16 a thread
constexpr int kStageTrips = kItemWords * (1 << kCarryMaxWidthBits) / kThreads;

//: A WRITER'S ITEMS IN ORDER: writer `w` of `W` takes the items `w, w + W, ...` of the level-sides' (batch-head, 32-word block)s in slot order; its walk is held
//: as the level-side, the batch-head and the block, an item on `W` blocks, wrapped into the next batch-heads and level-sides as their blocks run out (no
//: division: a trip a batch-head passed) -- see docs/specs/kernels/planning-launch.md
struct Walk {
  int slot, head, block;
  bool live;
  //: the batch-head as a read head `group` of write batch-head `row` (`head = row G + group`), carried with it: no division
  int group, row;
};

//: the first level-side at or after `slot` that has range words, past the last `kPlanLevelSides`
__device__ inline int slot_from(const Args& a, int slot) {
  int at = kPlanLevelSides;
#pragma unroll
  for (int s = kPlanLevelSides - 1; s >= 0; --s)
    at = (s >= slot) & (a.layout.region[s] >= 0) ? s : at;
  return at;
}

//: the walk's block brought within its batch-head: a batch-head on for each `blocks` it is past, the next level-side's first past its last batch-head
__device__ inline Walk walk_held(const Args& a, Walk k) {
#pragma unroll 1
  while (k.live & (k.block >= a.blocks)) {
    k.block -= a.blocks;
    ++k.head;
    const bool wrap = ++k.group == a.read_heads;
    k.group = wrap ? 0 : k.group;
    k.row += wrap ? 1 : 0;
    const bool past = k.head == static_cast<int>(a.heads[k.slot / kCarryMaxLevels]);
    k.slot = past ? slot_from(a, k.slot + 1) : k.slot;
    k.head = past ? 0 : k.head;
    k.group = past ? 0 : k.group;
    k.row = past ? 0 : k.row;
    k.live = k.slot < kPlanLevelSides;
  }
  return k;
}

//: writer `w`'s first item, and the item `W` after one
__device__ inline Walk walk_first(const Args& a, int w) {
  const int slot = slot_from(a, 0);
  return walk_held(a, Walk{slot, 0, w, slot < kPlanLevelSides, 0, 0});
}

__device__ inline Walk walk_on(const Args& a, Walk k) {
  k.block += a.writers;
  return walk_held(a, k);
}

//: AN ITEM'S MASK ROWS: rows `block * 32 ..` of its batch-head's mask (a row a token word, its level's digits), 32-bit word offsets (the op checks a mask holds
//: fewer than 2^31 words); a read batch-head `(b H_w + w) G + g` is read head `g`'s mask's row `b H_w + w`; `dense` where that (head, level) has none
__device__ inline const std::uint32_t* item_rows(const Args& a, const Walk& k, int bits,
                                                 bool& dense) {
  const bool read = k.slot / kCarryMaxLevels == kPlanRead;
  const int row = read ? k.group : a.read_heads;
  const int head = read ? k.row : k.head;
  const std::uint32_t* const mask = a.mask[row][k.slot % kCarryMaxLevels];
  dense = mask == nullptr;
  //: a dense item's address is never read (its loads predicated off): the write side's mask stands for its base
  return (dense ? a.mask[a.read_heads][0] : mask)
         + ((head * a.mask_words + k.block * kItemWords) << bits);
}

//: AN ITEM'S ROWS STAGED in two halves (the next item's loads in flight under this item's ORs), the loads a warp's contiguous words -- see
//: docs/specs/kernels/planning-launch.md
//: A ROW'S WORD in the staged rows: at 32 digits or more at row stride `width + 1`; below, at stride `width`, the digit rotated by the row's place among the
//: rows that share its banks, so both the stores and the ORs' reads fall on 32 banks
__device__ inline int staged_at(int row, int digit, int bits) {
  const int width = 1 << bits;
  return bits >= 5 ? row * (width + 1) + digit
                   : row * width + ((digit + (row >> (5 - bits))) & (width - 1));
}

//: a trip's words are the thread's word `kThreads` on, so its load is the item's base plus an immediate; the words the mask holds are its rows up to its last
//: (a predicated-off load reads nothing)
//: an absent (dense) read head's words are every token live, but past `tokens` (the item's own, a vote: its row is warp-uniform)
__device__ inline void load_item(const Args& a, const Walk& k, std::uint32_t* v, int tid) {
  const int bits = a.width_bits[k.slot % kCarryMaxLevels];
  bool dense = false;
  const std::uint32_t* const from = item_rows(a, k, bits, dense) + tid;
  const int left = a.mask_words - k.block * kItemWords;
  const int held = (left < 0 ? 0 : left < kItemWords ? left : kItemWords) << bits;
  const int tail = static_cast<int>(a.tokens % 32);
  //: selects, no branch: a dense item's loads are predicated off and its words formed
#pragma unroll
  for (int t = 0; t < kStageTrips; ++t) {
    const int at = t * kThreads + tid;
    const bool last = k.block * kItemWords + (at >> bits) == a.mask_words - 1;
    const std::uint32_t all = last && tail != 0 ? (1u << tail) - 1u : ~0u;
    v[t] = ops::load_global_u32_if(from + t * kThreads, !dense && at < held, 0u)
           | (dense && at < held ? all : 0u);
  }
}

//: a trip's staged place is the thread's first plus a stride: a trip is whole rows, so its digit and rotation are the first trip's, and at 32 digits or
//: more it passes a pad word a row (`staged_at`)
__device__ inline void store_item(const Args& a, const Walk& k, const std::uint32_t* v,
                                  std::uint32_t* rows, int tid) {
  const int bits = a.width_bits[k.slot % kCarryMaxLevels], words = kItemWords << bits;
  const int first = staged_at(tid >> bits, tid & ((1 << bits) - 1), bits);
  const int stride = bits >= 5 ? kThreads + (kThreads >> bits) : kThreads;
#pragma unroll
  for (int t = 0; t < kStageTrips; ++t) {
    ops::store_shared_u32_if(ops::smem_addr(rows + first + t * stride), v[t],
                             t * kThreads + tid < words);
  }
}

//: THE OR OF `run` DIGITS of the lane's row from digit `d` (`run` a power of two), four a trip from one base: a trip's other three are past the run only where
//: the run is under four, and there predicated off
__device__ inline std::uint32_t or_run(const std::uint32_t* row, int d, int run, int rot,
                                       int mask) {
  std::uint32_t w = 0;
#pragma unroll 1
  for (int j = 0; __any_sync(kFull, j < run); j += 4) {
    const ops::SmemAddr at = ops::smem_addr(row + ((d + j + rot) & mask));
#pragma unroll
    for (int u = 0; u < 4; ++u) w |= ops::load_shared_u32_if(at + 4 * u, j + u < run);
  }
  return w;
}

//: AN ITEM'S RANGES, once an item: a lane a token word, the item's digits `share` a warp from `from`; a range within a share (`direct`) stored by its
//: warp, a wider one ORed into its warps' partials -- see docs/specs/kernels/planning-launch.md
struct Ranges {
  std::uint32_t* out;
  int ranges, extent_bits, share_bits, run, from, at;
  bool busy, direct;
};

__device__ inline Ranges ranges_of(const Args& a, const Walk& k, int extent,
                                   std::uint8_t* workspace, int tid) {
  Ranges g;
  const int bits = a.width_bits[k.slot % kCarryMaxLevels];
  g.extent_bits = carry_bits(extent);
  g.ranges = (1 << bits) >> g.extent_bits;
  g.share_bits = bits > kWarpBits ? bits - kWarpBits : 0;
  g.direct = g.extent_bits <= g.share_bits;
  g.run = 1 << (g.direct ? g.extent_bits : g.share_bits);
  g.from = (tid >> 5) << g.share_bits;
  g.busy = g.from < (1 << bits);
  g.out = reinterpret_cast<std::uint32_t*>(workspace + a.layout.region[k.slot])
          + k.head * g.ranges * a.region_words + k.block * kItemWords + (tid & 31);
  g.at = a.region_words;
  return g;
}

//: THE ORS OF A WARP'S SHARE WHERE A RANGE IS ONE OR TWO DIGITS, in a share of four digits or more (a level of 64 or more, its rows unrotated, every
//: warp a share of it, so every lane runs every trip): four digits a trip from one base, as `or_run`, and the trip's `4 >> extent_bits` ranges stored in
//: it -- see docs/specs/kernels/planning-launch.md
__device__ inline void or_narrow(const Ranges& g, const std::uint32_t* row) {
  const int share = 1 << g.share_bits;
  std::uint32_t* out = g.out + (g.from >> g.extent_bits) * g.at;
  const int step = (4 >> g.extent_bits) * g.at;
#pragma unroll 1
  for (int d = 0; d < share; d += 4) {
    const ops::SmemAddr at = ops::smem_addr(row + g.from + d);
    std::uint32_t w = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      w |= ops::load_shared_u32(at + 4 * u);
      //: a range's last digit: its OR stored, the next range's begun
      if (((u + 1) & ((1 << g.extent_bits) - 1)) == 0) {
        out[(u >> g.extent_bits) * g.at] = w;
        w = 0;
      }
    }
    out += step;
  }
}

//: THE ORS OF A WARP'S SHARE: each run's OR stored where it is a range, else the share's partial
__device__ inline void or_item(const Args& a, const Walk& k, const Ranges& g,
                               const std::uint32_t* rows, std::uint32_t* partial, int tid) {
  const int bits = a.width_bits[k.slot % kCarryMaxLevels], width = 1 << bits, lane = tid & 31;
  //: the lane's row, once an item: its base, its rotation and the digits' mask (no rotation and every digit at 32 digits or more), as `staged_at`
  const bool narrow = bits < 5;
  const std::uint32_t* const row = rows + lane * (narrow ? width : width + 1);
  if (g.direct & (g.extent_bits < 2) & (g.share_bits >= 2)) {
    or_narrow(g, row);
    return;
  }
  const int rot = narrow ? lane >> (5 - bits) : 0, mask = narrow ? width - 1 : -1;
  //: a direct run is a range, the next run the next range: its words `at` on
  std::uint32_t* out = g.out + (g.from >> g.extent_bits) * g.at;
#pragma unroll 1
  for (int d = 0; __any_sync(kFull, g.busy & (d < (1 << g.share_bits))); d += g.run) {
    const std::uint32_t w = or_run(row, g.from + d, g.run, rot, mask);
    if (g.direct) {
      *out = w;
    } else {
      partial[tid] = w;
    }
    out += g.at;
  }
}

//: THE PARTIALS OF A WIDE RANGE ORed by its warp, `extent / share` of them (every warp runs the loop, a warp with no range no trip, so its votes stay
//: convergent); nothing where every range is within a share
__device__ inline void combine_item(const Ranges& g, const std::uint32_t* partial, int tid) {
  const int warp = tid >> 5, parts_bits = g.extent_bits - g.share_bits;
  const bool combines = !g.direct & (warp < g.ranges);
  const int parts = combines ? 1 << parts_bits : 0;
  const std::uint32_t* const mine =
      partial + ((combines ? warp : 0) << (combines ? parts_bits : 0)) * 32 + (tid & 31);
  std::uint32_t o = 0;
#pragma unroll 1
  for (int p = 0; __any_sync(kFull, p < parts); p += 4) {
#pragma unroll
    for (int u = 0; u < 4; ++u)
      o |= ops::load_shared_u32_if(ops::smem_addr(mine + (p + u) * 32), p + u < parts);
  }
  if (combines) g.out[warp * g.at] = o;
}

//: A WRITER, CTA `1 + w`: its items' rows prefetched into L2 (one thread walks them, a bulk run an item) and its first item staged while the search runs, then
//: the flag and the plan's tiles, then its items in turn -- the next item's loads issued, this item's range words at the plan's tile, the next item's stores --
//: the last writer to end clears the flag words -- see docs/specs/kernels/planning-launch.md
template <class Bt>
__device__ inline void writer_cta(const Args& a, std::uint8_t* workspace, int w, int tid,
                                  Stamps& stamps) {
  Staged& stage = *WriterSmem<Bt>::template get<Stage>();
  std::uint32_t* const rows = stage.rows;
  auto* const ready = reinterpret_cast<std::uint32_t*>(workspace + kPlanReadyAt);
  auto* const done = reinterpret_cast<std::uint32_t*>(workspace + kPlanDoneAt);
  Walk k = walk_first(a, w);
  phase(stamps, kSiteStage);
  if (tid == 0) {
#pragma unroll 1
    for (Walk p = k; p.live; p = walk_on(a, p)) {
      const int bits = a.width_bits[p.slot % kCarryMaxLevels];
      const int left = a.mask_words - p.block * kItemWords,
                rows_here = left < kItemWords ? left : kItemWords;
      bool dense = false;
      const auto from = reinterpret_cast<std::uintptr_t>(item_rows(a, p, bits, dense));
      const std::uintptr_t lo = (from + 15) & ~std::uintptr_t{15};
      const std::uintptr_t hi =
          (from + (static_cast<std::uintptr_t>(rows_here > 0 ? rows_here : 0) << (bits + 2)))
          & ~std::uintptr_t{15};
      if (hi > lo && !dense)
        ops::prefetch_l2(reinterpret_cast<const void*>(lo), static_cast<std::uint32_t>(hi - lo));
    }
  }
  std::uint32_t v[kStageTrips];
  if (k.live) {
    load_item(a, k, v, tid);
    store_item(a, k, v, rows, tid);
  }

  //: THE FLAG: one thread spins on the acquire, the CTA's barrier hands it on; then the plan's tiles, once
  phase(stamps, kSiteWait);
  if (tid == 0) {
    while (ops::flag_acquire(ready) == 0u) __nanosleep(64);
  }
  __syncthreads();
  phase(stamps, kSiteWrite);
  const auto* const plan = reinterpret_cast<const CarryPlan*>(workspace);
  int tile[kPlanSides][kCarryMaxLevels];
#pragma unroll
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    tile[kPlanRead][l] = plan->read_tile[l];
    tile[kPlanWrite][l] = plan->fold_tile[l];
  }
#pragma unroll 1
  while (k.live) {
    const Walk n = walk_on(a, k);
    if (n.live) load_item(a, n, v, tid);
    int extent = 1;
#pragma unroll
    for (int s = 0; s < kPlanLevelSides; ++s)
      extent = k.slot == s ? tile[s / kCarryMaxLevels][s % kCarryMaxLevels] : extent;
    const Ranges g = ranges_of(a, k, extent, workspace, tid);
    or_item(a, k, g, rows, stage.partial, tid);
    __syncthreads();
    combine_item(g, stage.partial, tid);
    if (n.live) {
      store_item(a, n, v, rows, tid);
      __syncthreads();
    }
    k = n;
  }
  if (tid == 0 && atomicAdd(done, 1u) + 1u == static_cast<std::uint32_t>(a.writers)) {
    *done = 0u;
    *ready = 0u;
  }
}

//: ONE GRID A CALL: CTA 0 the search, CTAs 1 .. writers the range words; every CTA lets the carry launch first
template <class Bt, int LEVELS>
__global__ __launch_bounds__(kThreads, 1) void carry_plan_kernel(const __grid_constant__ Args a,
                                                                 const std::uint8_t* density,
                                                                 std::uint8_t* workspace) {
  static_assert(WriterSmem<Bt>::template count<Stage> >= 1, "a writer's stage fits its part");
#if FSLA_STAMPED
  Stamps stamps = stamp_rows::warp_cursor<kStampCap>();
  stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
#else
  Stamps stamps;
#endif
  ops::dependents_launch();
  const int tid = static_cast<int>(threadIdx.x), cta = static_cast<int>(blockIdx.x);
  if (cta == 0) {
    search_cta<Bt, LEVELS>(a, density, workspace, tid, stamps);
  } else {
    writer_cta<Bt>(a, workspace, cta - 1, tid, stamps);
  }
#if FSLA_STAMPED
  stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
  stamps.close();
#endif
}

}  // namespace detail
}  // namespace carry_plan
}  // namespace fsla

namespace fsla {
namespace carry_plan {
namespace detail {

//: THE LAUNCH'S FACTS of a call from its shape alone (the host reads no density): the levels' widths as log2, the state's storage-innermost level, each
//: row's masked levels, each side's batch-heads and the masks (a row's a level, null where none), the read heads a write head, the tokens a head, the arm's channel share,
//: the card's window, the writers and the search's shared bytes -- see docs/specs/kernels/planning-launch.md
inline Args args_of(int levels, const int* width_bits, int inner, const int* rows_masked,
                    const std::int64_t* heads, int read_heads, std::int64_t tokens, int dv,
                    int window, int writers, int smem_bytes,
                    const std::uint32_t* const (*mask)[kCarryMaxLevels]) {
  Args a{};
  a.levels = levels;
  a.inner = inner;
  a.read_heads = read_heads;
  a.dv = dv;
  a.budget = carry_leaf_budget(dv);
  a.tokens = tokens;
  a.mask_words = static_cast<int>((tokens + 31) / 32);
  for (int l = 0; l < kCarryMaxLevels; ++l) a.width_bits[l] = l < levels ? width_bits[l] : 0;
  for (int side = 0; side < kPlanSides; ++side) a.heads[side] = heads[side];
  for (int row = 0; row <= read_heads; ++row) {
    a.rows_masked[row] = rows_masked[row];
    a.masked[row < read_heads ? kPlanRead : kPlanWrite] |= rows_masked[row];
    for (int l = 0; l < kCarryMaxLevels; ++l) a.mask[row][l] = mask[row][l];
  }
  a.layout = carry_plan_layout(levels, a.width_bits, a.masked, a.heads, tokens, window);
  a.blocks = static_cast<int>(a.layout.words / kItemWords);
  a.region_words = static_cast<int>(a.layout.words);
  int at = 0;
  for (int s = 0; s < kPlanLevelSides; ++s) {
    a.first[s] = at;
    at += a.layout.region[s] >= 0 ? static_cast<int>(a.heads[s / kCarryMaxLevels]) * a.blocks : 0;
  }
  a.first[kPlanLevelSides] = at;
  a.writers = at > 0 ? writers : 0;

  //: the codes and the boxes are the widths', the order's and the arm's: a cell of whole densities states them
  std::uint8_t whole[kPlanRows * kCarryMaxLevels];
  int none[kPlanRows] = {};
  for (std::uint8_t& byte : whole) byte = 255;
  const CarryCell shape =
      carry_plan_cell(levels, a.width_bits, inner, carry_plan_densities(levels, none, whole, read_heads),
                      read_heads, tokens, dv, a.budget);
  a.codes = carry_codes_of(shape);
  a.form = carry_ruled_form(shape.budget);
  int boxes = 0;
  for (int code = 0; code < a.codes.count; ++code) {
    int box[kCarryMaxLevels];
    boxes += carry_box_at(shape, a.codes, code, box) ? 1 : 0;
  }
  a.sizes = sizes_of(a.codes.count, boxes, smem_bytes);
  return a;
}

//: THE WRITERS a call takes by default on a card of `sms` multiprocessors, from its items: the fewest items a writer the card allows beside the search's CTA
//: (`ceil(items / (sms - 1))`), and the fewest writers that hold it (`ceil(items / that)`), so the SMs no writer needs are the carry's to enter on --
//: see docs/specs/kernels/planning-launch.md
inline int default_writers(int sms, int items) {
  if (items <= 0 || sms < 2) return 0;
  const int most = (items + sms - 2) / (sms - 1);
  return (items + most - 1) / most;
}

}  // namespace detail
}  // namespace carry_plan
}  // namespace fsla
