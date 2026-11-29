// measure/lab/experiments/carry_carve.cu -- QUESTION: what does the carry's carve cost on the device, once a call: the work function's search
// (csrc/fsla/src/common/plan/carry_work.h) over every budget-filling box of a cell, in cycles of one CTA of 512 threads? METHOD: the table built in shared
// memory -- each side's factor table, its keys (a density product, its binomial's span in 16-term chunks), a thread a chunk, a thread a key's join, a
// thread an entry -- then a warp a box: its free tiles a prefix a lane, each grow over its tile lattice a node a lane (every node's binding, its next, three
// jumps), the least taken; timed as the CTA's span, and the table alone; each cell's answer checked against the same header's search on the host.
// TIMELINE: eight phases behind barriers. The factors: a thread a side's extent, its levels' live shares by squaring. The keys: a thread a side's code,
// its key's share from the factors and its span, the chunks, the keys with a sum and the boxes claimed in thread order by one 64-bit scan of the CTA (two
// barriers a pass). The chunks: a thread a chunk, its key found by a search of the slots' first chunks, its words read, 16 unrolled terms, three doubles
// stored. The joins: a
// thread a key with a sum, its chunks read four at a time from the top. The entries: a thread a side's code, its key's share and binomial read, five
// streams stored. The boxes: a warp a box (a second pass past 16 boxes): the readout's free prefixes tested a lane each and a ballot, then each grow's
// nodes priced from the table a lane each, their next and three jumps through the warp's own shared words. The least: one warp's shuffles. A store no
// thread owns goes to the thread's own word, its address a select; no two threads write one word. see docs/lab/carry_carve.md
#include <cstdint>

#include "lab.cuh"
#include "plan/carry_work.h"

namespace carry_carve {

using namespace fsla::plan;

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr unsigned kFull = 0xffffffffu;
//: a grow's lattice a warp: its nodes in slots of 32 lanes, `kCarryNodes` at most
constexpr int kSlots = (kCarryNodes + 31) / 32;
//: a solve's grows in pairs, a readout's and a fold's: six grows at most
constexpr int kPairs = 3;
//: the factor tables: a side's, an extent a level
constexpr int kSideFactors = kCarryMaxLevels * kCarryFactors;
//: the lab's mask form (OPEN): the per-level pass's range words, compiled into the entries
constexpr int kMask = static_cast<int>(CarryMask::kLevelPass);

//: the carve a search writes: the box's code, both tiles, the binding cycles and stream
struct Carve {
  int code;
  int fold_tile[kCarryMaxLevels];
  int read_tile[kCarryMaxLevels];
  double cycles;
  int stream;
};

//: THE SHARED PART'S LAYOUT, every array exactly its count: a word a thread (where a store no thread owns goes: its address a select, never a
//: branch, so no word is written by two threads; the scan's lanes but each warp's last too), the factor tables, the table's rows, the items' ratios (a key's
//: at its item, an item a side's code), the chunks' sums and the neutral chunk after them, the boxes' cycles, a warp's lattice bindings; then the items',
//: the keys' with a sum (a slot's item and first chunk), the boxes' words (a box's tiles and stream) and a warp's lattice next nodes
enum Array : int {
  kOwn,
  kFactors,
  kRows,
  kKeyRatio,
  kChunkW,
  kChunkR,
  kChunkC,
  kBoxCycles,
  kNodeB,
  kKeyHi,
  kKeyBase,
  kKeyChunks,
  kKeyFirst,
  kKeyItem,
  kSlotFirst,
  kBoxCode,
  kBoxTiles,
  kBoxStream,
  kNodeNext,
  kArrays
};

//: a call's sizes, the host's count of what the table's phases claim: codes, the passes over both sides' codes and over one side's, the keys' chunks,
//: the boxes; and each array's byte offset in the shared part, laid out on the host (a pointer a parameter's offset from the base, no arithmetic on the
//: device), the whole part's bytes
struct Sizes {
  int codes, passes, side_passes, chunks, boxes;
  int at[kArrays];
  int bytes;
};

//: the neutral chunk (no weight, ratio 1) a join reads past a key's chunks, the slot after the chunks
__host__ __device__ inline int neutral_chunk(const Sizes& z) { return z.chunks; }

void lay_out(Sizes* z) {
  const int items = 2 * z->codes, nodes = kWarps * kSlots * 32;
  const int doubles[] = {kThreads,      2 * kSideFactors, 2 * kCarryEntry * z->codes,
                         items,         z->chunks + 1,    z->chunks + 1,
                         z->chunks + 1, z->boxes,         nodes};
  const int ints[] = {items,    items, items,    items,
                      items,    items, z->boxes, 2 * kCarryMaxLevels * z->boxes,
                      z->boxes, nodes};
  int at = 0, a = 0;
  for (int n : doubles) z->at[a++] = at, at += n * static_cast<int>(sizeof(double));
  for (int n : ints) z->at[a++] = at, at += n * static_cast<int>(sizeof(int));
  z->bytes = at;
}

struct Layout {
  double* own;
  double* factors;
  double* rows;
  double* key_ratio;
  double* chunk_w;
  double* chunk_r;
  double* chunk_c;
  double* box_cycles;
  double* node_b;
  int* key_hi;
  int* key_base;
  int* key_chunks;
  int* key_first;
  int* key_item;
  int* slot_first;
  int* box_code;
  int* box_tiles;
  int* box_stream;
  int* node_next;
};

//: the first three arrays' offsets are constants, so the table's 64-byte entries are known 16-byte aligned (two 16-byte loads and one 8-byte an entry)
__device__ inline Layout layout_of(unsigned char* base, const Sizes& z) {
  const auto d = [&](int a) { return reinterpret_cast<double*>(base + z.at[a]); };
  const auto i = [&](int a) { return reinterpret_cast<int*>(base + z.at[a]); };
  auto* own = reinterpret_cast<double*>(base);
  return Layout{own,          own + kThreads, own + kThreads + 2 * kSideFactors,
                d(kKeyRatio), d(kChunkW),     d(kChunkR),
                d(kChunkC),   d(kBoxCycles),  d(kNodeB),
                i(kKeyHi),    i(kKeyBase),    i(kKeyChunks),
                i(kKeyFirst), i(kKeyItem),    i(kSlotFirst),
                i(kBoxCode),  i(kBoxTiles),   i(kBoxStream),
                i(kNodeNext)};
}

//: a store's address: `real` where `p` holds, else the thread's own word
template <class T>
__device__ inline T* or_own(bool p, T* real, const Layout& s, int tid) {
  return p ? real : reinterpret_cast<T*>(s.own + tid);
}

using Claim = unsigned long long;

//: THE CTA'S EXCLUSIVE PREFIX of `v` in thread order and its total: a warp's inclusive scan by shuffles, each warp's last lane's sum into `sums` (a word a
//: warp; the other lanes' stores go to their own words), every warp's scan of the warps' sums by shuffles, two barriers -- a claim no thread branches around
__device__ inline Claim scan_cta(Claim v, Claim* sums, Claim* total, const Layout& s, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  Claim x = v;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const Claim y = __shfl_up_sync(kFull, x, d);
    x += lane >= d ? y : 0ull;
  }
  *or_own(lane == 31, &sums[warp], s, tid) = x;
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
  for (int pass = 0; pass < z.passes; ++pass) {
    const int at = pass * kThreads + tid;
    const bool in = at < 2 * z.codes;
    const int side = at >= z.codes ? kCarryRead : kCarryFold, code = in ? at - side * z.codes : 0;
    //: a warp with no item skips the item's work (a vote: the warp's branch, no join)
    CarryKeySum k{0, 0, 0.0, 0};
    bool sum = false, boxed = false;
    if (__any_sync(kFull, in)) {
      const CarryItem it =
          carry_item(cell, form, codes, s.factors + side * kSideFactors, side, code);
      const std::int64_t n = carry_side_n(cell, rates, side);
      k = carry_key_sum(n, it.p);
      const bool key = in & it.priced & (it.key == code);
      sum = key & (k.chunks > 0);
      *or_own(in & it.priced, &s.rows[carry_table_at(z.codes, side, code, kCarryRowP)], s, tid) =
          it.p;
      *or_own(key, &s.rows[carry_table_at(z.codes, side, code, kCarryRowE)], s, tid) =
          carry_e_ceil_whole(n, carry_side_k_bits(side));
      int box[kCarryMaxLevels];
      boxed = in & (side == kCarryFold) & carry_box_at(cell, codes, code, box);
    }
    const Claim mine = (sum ? static_cast<Claim>(k.chunks) | 1ull << kKeyShift : 0ull)
                       | (boxed ? 1ull << kBoxShift : 0ull);
    Claim total = 0;
    const Claim before = scan_cta(mine, sums, &total, s, tid);
    const int first = static_cast<int>(chunks + (before & kCount));
    *or_own(sum, &s.key_ratio[at], s, tid) = k.ratio;
    *or_own(sum, &s.key_hi[at], s, tid) = static_cast<int>(k.hi);
    *or_own(sum, &s.key_base[at], s, tid) = static_cast<int>(k.lo / kCarryChunk);
    *or_own(in, &s.key_chunks[at], s, tid) = sum ? k.chunks : 0;
    *or_own(sum, &s.key_first[at], s, tid) = first;
    const int slot = static_cast<int>(keys + (before >> kKeyShift & kCount));
    *or_own(sum, &s.key_item[slot], s, tid) = at;
    *or_own(sum, &s.slot_first[slot], s, tid) = first;
    *or_own(boxed, &s.box_code[boxes + (before >> kBoxShift)], s, tid) = code;
    chunks += total & kCount;
    keys += total >> kKeyShift & kCount;
    boxes += total >> kBoxShift;
  }
  claimed[0] = static_cast<int>(chunks);
  claimed[1] = static_cast<int>(keys);
  claimed[2] = static_cast<int>(boxes);
}

//: THE ENTRIES of a side: a thread a code, priced at its key's share and binomial
template <int SIDE>
__device__ inline void entries_of(const CarryCell& cell, const CarryForm& form,
                                  const CarryCodes& codes, const CarryRates& rates, const Sizes& z,
                                  const Layout& s, int tid) {
  for (int pass = 0; pass < z.side_passes; ++pass) {
    const int at = pass * kThreads + tid;
    const bool in = at < z.codes;
    const int code = in ? at : 0;
    if (!__any_sync(kFull, in)) continue;
    const CarryItem it = carry_item(cell, form, codes, s.factors + SIDE * kSideFactors, SIDE, code);
    const double P = s.rows[carry_table_at(z.codes, SIDE, it.key, kCarryRowP)];
    const double E = s.rows[carry_table_at(z.codes, SIDE, it.key, kCarryRowE)];
    const CarryWork w = SIDE == kCarryFold
                            ? carry_fold_at<true, kMask>(cell, rates, form, it.t, P, E)
                            : carry_read_at<true, kMask>(cell, rates, form, it.t, P, E);
    const bool priced = in & it.priced;
#pragma unroll
    for (int k = 0; k < kCarryStreams; ++k) {
      *or_own(priced, &s.rows[carry_table_at(z.codes, SIDE, code, k)], s, tid) = w.cost[k];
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

//: PHASES 1: the table alone; 2: the table, then every box solved over it and the least taken. LEVELS the call's levels, a compile-time count, so a
//: loop over levels holds the call's alone (a kernel's arm names its levels)
template <int PHASES, int LEVELS>
__global__ void __launch_bounds__(kThreads, 1) search(const __grid_constant__ CarryCell call,
                                                      const __grid_constant__ CarryForm form,
                                                      const __grid_constant__ CarryCodes codes,
                                                      const __grid_constant__ Sizes z, Carve* out,
                                                      long long* t) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ Claim sums[kWarps];
  __shared__ int winner;
  lab::WarpSpan span;
  span.start();
  const CarryRates rates = carry_card_rates();
  CarryCell cell = call;
  cell.levels = LEVELS;
  const Layout s = layout_of(smem, z);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    s.chunk_w[neutral_chunk(z)] = 0.0;
    s.chunk_r[neutral_chunk(z)] = 1.0;
    s.chunk_c[neutral_chunk(z)] = 0.0;
  }
  //: THE FACTORS: a thread a side's extent, its levels' live shares
  if (__any_sync(kFull, tid < 2 * kCarryFactors)) {
    const bool in = tid < 2 * kCarryFactors;
    const int side = tid / kCarryFactors & 1, b = tid % kCarryFactors;
#pragma unroll
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      *or_own(in, &s.factors[side * kSideFactors + l * kCarryFactors + b], s, tid) =
          carry_side_factor(cell, side, l, b);
    }
  }
  __syncthreads();
  //: THE KEYS, and the boxes
  int claimed[3];
  keys_of(cell, form, codes, rates, z, s, sums, claimed, tid);
  __syncthreads();
  const int chunks = claimed[0], keyed = claimed[1], boxes = claimed[2];
  //: THE CHUNKS: a thread a chunk of its key's span, its key the last slot whose first chunk is at or below it (the slots' first chunks ascend: a
  //: search of the call's bits of slots, the same steps in every lane)
  const int top_step = 31 - __clz(keyed | 1);
  for (int base = 0; __any_sync(kFull, base < chunks); base += kThreads) {
    const int c = base + tid;
    const bool in = c < chunks;
    if (!__any_sync(kFull, in)) continue;
    int slot = 0;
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
    *or_own(in, &s.chunk_w[c], s, tid) = sum.w;
    *or_own(in, &s.chunk_r[c], s, tid) = sum.r;
    *or_own(in, &s.chunk_c[c], s, tid) = carry_chunk_value(sum, x0, kbits);
  }
  __syncthreads();
  //: THE JOINS: a thread a key with a sum, its chunks from the top, four a trip (read together, joined in order; the neutral chunk past a key's)
  for (int base = 0; __any_sync(kFull, base < keyed); base += kThreads) {
    const int j = base + tid;
    const bool in = j < keyed;
    if (!__any_sync(kFull, in)) continue;
    const int q = s.key_item[in ? j : 0], m = s.key_chunks[q] & -static_cast<int>(in);
    const int top = s.key_first[q] + m - 1;
    CarryJoin join{0.0, 0.0};
    for (int i = 0; __any_sync(kFull, i < m); i += 4) {
      double w[4], r[4], v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c = i + u < m ? top - i - u : neutral_chunk(z);
        w[u] = s.chunk_w[c];
        r[u] = s.chunk_r[c];
        v[u] = s.chunk_c[c];
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) carry_join(&join, CarryChunkSum{w[u], r[u]}, v[u]);
    }
    const double e = join.c * carry_rcp(m > 0 ? join.w : 1.0);
    const int side = q >= z.codes ? kCarryRead : kCarryFold;
    *or_own(m > 0, &s.rows[carry_table_at(z.codes, side, q - side * z.codes, kCarryRowE)], s, tid) =
        e;
  }
  __syncthreads();
  //: THE ENTRIES
  entries_of<kCarryFold>(cell, form, codes, rates, z, s, tid);
  entries_of<kCarryRead>(cell, form, codes, rates, z, s, tid);
  __syncthreads();
  if (PHASES == 2) {
    //: THE BOXES: a warp a box -- its free tiles (the readout's prefixes tested a lane each), then its grows over its lattices until its solve ends
    const CarryTable table{s.rows, z.codes};
    double* b = s.node_b + warp * kSlots * 32;
    int* next = s.node_next + warp * kSlots * 32;
    for (int base = 0; __any_sync(kFull, base + warp < boxes); base += kWarps) {
      const int x = base + warp;
      const bool in = x < boxes;
      if (!__any_sync(kFull, in)) continue;
      int box[kCarryMaxLevels], fold_box[kCarryMaxLevels], extent[kCarryMaxLevels],
          rank[kCarryMaxLevels], bb[kCarryMaxLevels], bits[kCarryMaxLevels];
      int fold_free[kCarryMaxLevels], read_free[kCarryMaxLevels];
      double p[kCarryMaxLevels];
      carry_shape_of(codes, s.box_code[in ? x : 0], box);
      carry_fold_box(cell, box, fold_box);
      //: the fold's free tile: its first 6 doublings within its room
      carry_side_p(cell, kCarryFold, p);
      carry_density_ranks(p, cell.levels, rank);
      const int fold_most = carry_side_room(cell, form, kCarryFold, fold_box, bb);
      carry_prefix(bb, rank, cell.levels,
                   fold_most < kCarryFoldFreeBits ? fold_most : kCarryFoldFreeBits, bits);
#pragma unroll
      for (int l = 0; l < kCarryMaxLevels; ++l) fold_free[l] = 1 << bits[l];
      //: the readout's: its prefixes free from the first, a lane a prefix, a ballot
      carry_side_p(cell, kCarryRead, p);
      carry_density_ranks(p, cell.levels, rank);
#pragma unroll
      for (int l = 0; l < kCarryMaxLevels; ++l) extent[l] = l < cell.levels ? box[l] : 1;
      const int read_most = carry_side_room(cell, form, kCarryRead, extent, bb);
      const bool free =
          (lane < read_most) & carry_read_free_at(cell, rates, codes, table, bb, rank, lane);
      const int prefixes = __ffs(~__ballot_sync(kFull, free)) - 1;
      carry_prefix(bb, rank, cell.levels, prefixes, bits);
#pragma unroll
      for (int l = 0; l < kCarryMaxLevels; ++l) read_free[l] = 1 << bits[l];
      CarrySolver sv;
      carry_solver_start(&sv, cell, rates, form, codes, box, fold_free, read_free);
      sv.done = !in;
      //: a readout's grow and a fold's a trip, three trips (six grows) at most, each grow skipped by a vote once the solve has ended (unrolled: the
      //: solve's state stays in registers)
#pragma unroll
      for (int pair = 0; pair < kPairs; ++pair) {
        if (__any_sync(kFull, !sv.done))
          warp_grow<kCarryRead>(&sv, cell, codes, table, b, next, lane);
        if (__any_sync(kFull, !sv.done))
          warp_grow<kCarryFold>(&sv, cell, codes, table, b, next, lane);
      }
      const CarrySolve got = carry_solver_end(sv, cell, rates, codes, table);
      const bool first = in & (lane == 0);
      *or_own(first, &s.box_cycles[x], s, tid) = got.cycles;
      *or_own(first, &s.box_stream[x], s, tid) = got.stream;
#pragma unroll
      for (int l = 0; l < kCarryMaxLevels; ++l) {
        *or_own(first, &s.box_tiles[(2 * x) * kCarryMaxLevels + l], s, tid) = got.fold_tile[l];
        *or_own(first, &s.box_tiles[(2 * x + 1) * kCarryMaxLevels + l], s, tid) = got.read_tile[l];
      }
    }
    __syncthreads();
    //: THE LEAST: one warp over the boxes, the least cycles and on a tie the lower code
    if (__any_sync(kFull, tid < 32)) {
      double best = 0.0;
      int best_code = -1, best_slot = -1;
      for (int i = tid; __any_sync(kFull, i < boxes); i += 32) {
        const bool in = i < boxes;
        const double v = s.box_cycles[in ? i : 0];
        const int code = s.box_code[in ? i : 0];
        const bool better =
            in & ((best_slot < 0) | (v < best) | ((v == best) & (code < best_code)));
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
    if (tid == 0) {
      out->code = s.box_code[winner];
      for (int l = 0; l < kCarryMaxLevels; ++l) {
        out->fold_tile[l] = s.box_tiles[(2 * winner) * kCarryMaxLevels + l];
        out->read_tile[l] = s.box_tiles[(2 * winner + 1) * kCarryMaxLevels + l];
      }
      out->cycles = s.box_cycles[winner];
      out->stream = s.box_stream[winner];
    }
  }
  span.stop(t);
}

//: a cell of the desk model's (measure/floors/carry_model/desk.py's `cells()`): a sparse level-side 4 live digits of its width; `inner` the state's
//: storage-innermost level, the level the most parties read dense, a tie the later (desk.storage_inner)
struct Named {
  const char* name;
  CarryCell cell;
};

CarryCell cell_of(std::initializer_list<int> widths, const char* write, const char* read, int heads,
                  std::int64_t tokens, int dv) {
  CarryCell c{};
  c.levels = static_cast<int>(widths.size());
  int l = 0, most = -1;
  for (int w : widths) {
    c.width[l] = w;
    c.write_p[l] = write[l] == 's' ? 4.0 / w : 1.0;
    c.read_p[l] = read[l] == 's' ? 4.0 / w : 1.0;
    const int dense = (write[l] == 'd' ? 1 : 0) + heads * (read[l] == 'd' ? 1 : 0);
    if (dense >= most) most = dense, c.inner = l;
    ++l;
  }
  c.heads = heads;
  c.tokens = tokens;
  c.dv = dv;
  c.budget = carry_leaf_budget(dv);
  return c;
}

//: a call's sizes, counted on the host by the items the device's phases claim
Sizes sizes_of(const CarryCell& c, const CarryForm& f, const CarryCodes& codes) {
  const CarryRates r = carry_card_rates();
  Sizes z{codes.count, 0, 0, 0, 0, {}, 0};
  double factors[2][kSideFactors];
  for (int side = kCarryFold; side <= kCarryRead; ++side) {
    for (int b = 0; b < kCarryFactors; ++b) carry_side_factors(c, side, b, factors[side]);
  }
  z.passes = (2 * z.codes + kThreads - 1) / kThreads;
  z.side_passes = (z.codes + kThreads - 1) / kThreads;
  for (int side = kCarryFold; side <= kCarryRead; ++side) {
    for (int code = 0; code < z.codes; ++code) {
      const CarryItem it = carry_item(c, f, codes, factors[side], side, code);
      if (!it.priced || it.key != code) continue;
      const double P = it.p;
      const CarryKeySum k = carry_key_sum(carry_side_n(c, r, side), P);
      z.chunks += k.chunks;
    }
  }
  for (int code = 0; code < z.codes; ++code) {
    int box[kCarryMaxLevels];
    z.boxes += carry_box_at(c, codes, code, box) ? 1 : 0;
  }
  lay_out(&z);
  return z;
}

//: the kernels a cell's levels launch: two, three and four levels (desk.py's cells)
constexpr int kLeastLevels = 2;

template <int PHASES, int LEVELS>
lab::Samples launch(const lab::Bench& b, const Named& n, const CarryForm& form,
                    const CarryCodes& codes, const Sizes& z, Carve* out) {
  const std::size_t bytes = static_cast<std::size_t>(z.bytes);
  LAB_CHECK(cudaFuncSetAttribute(search<PHASES, LEVELS>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(bytes)));
  return b.variant(
      [&] { search<PHASES, LEVELS><<<1, kThreads, bytes>>>(n.cell, form, codes, z, out, b.times); },
      [&] { return b.span(kWarps, 1); });
}

template <int PHASES>
void run(const lab::Bench& b, const Named& n, Carve* out) {
  for (int levels = kLeastLevels; levels <= kCarryMaxLevels && b.expect_only; ++levels) {
    const std::string name = lab::kernel("search", {PHASES, levels});
    //: the chunks' terms: a double multiply-add a term
    b.expect(name, "DFMA", ">=", 1);
    //: REGISTER-SHAPED: every loop over levels, terms and doublings unrolled into selects, every loop whose trips are data tested on a warp vote
    b.expect(name, "LOOP_CONVERGENCE", "<=", 0);
    //: and no array indexed at run time: no stack frame
    b.expect(name, "LOCAL_MEMORY_USED", "<=", 0);
  }
  if (b.expect_only) return;
  //: the ruled form: the device's table prices the refined supply alone (`carry_fold_at<true, kMask>`), here with the per-level pass's range words (the
  //: mask's form OPEN), compiled in
  const CarryForm form = carry_ruled_form(n.cell.budget, static_cast<CarryMask>(kMask));
  const CarryCodes codes = carry_codes_of(n.cell);
  const Sizes z = sizes_of(n.cell, form, codes);
  const lab::Samples s = n.cell.levels == 2   ? launch<PHASES, 2>(b, n, form, codes, z, out)
                         : n.cell.levels == 3 ? launch<PHASES, 3>(b, n, form, codes, z, out)
                                              : launch<PHASES, 4>(b, n, form, codes, z, out);
  const std::string variant =
      std::string(n.name) + (PHASES == 1 ? ", the table alone" : ", the whole search");
  if (PHASES == 1) {
    b.unchecked(variant, "the table is the whole search's input, checked by its variant");
  } else {
    Carve got{};
    LAB_CHECK(cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost));
    const CarryRates rates = carry_card_rates();
    const CarryDirect direct{&n.cell, &rates, &form};
    const CarrySolve want = carry_search(n.cell, rates, form, direct, nullptr, nullptr, nullptr);
    bool ok = got.code == carry_code_of(codes, want.box) && got.stream == want.stream
              && std::abs(got.cycles - want.cycles) <= 1e-9 * want.cycles;
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      ok = ok && got.fold_tile[l] == want.fold_tile[l] && got.read_tile[l] == want.read_tile[l];
    }
    b.check(
        variant, ok,
        "the box, both tiles and the binding stream the host's search's, its cycles within 1e-9");
  }
  b.record(variant, "cycles a call's carve", s);
}

}  // namespace carry_carve

int main(int argc, char** argv) {
  using namespace carry_carve;
  lab::Bench b(argc, argv);
  //: desk.py's cells() and refine.py's d_v 32 cell
  const Named cells[] = {
      {"design: (256,256) alt 64K, 1 read head", cell_of({256, 256}, "sd", "ds", 1, 65536, 64)},
      {"(256,256) alt 64K, 8 read heads", cell_of({256, 256}, "sd", "ds", 8, 65536, 64)},
      {"(256,256) sparse 64K, 1 read head", cell_of({256, 256}, "ss", "ss", 1, 65536, 64)},
      {"(256,256) sparse 64K, 8 read heads", cell_of({256, 256}, "ss", "ss", 8, 65536, 64)},
      {"(256,256) dense 64K, 1 read head", cell_of({256, 256}, "dd", "dd", 1, 65536, 64)},
      {"(64,64,16) alt 64K, 1 read head", cell_of({64, 64, 16}, "sdd", "dsd", 1, 65536, 64)},
      {"(64,64,16) sparse 64K, 1 read head", cell_of({64, 64, 16}, "sss", "sss", 1, 65536, 64)},
      {"(16,16,16,16) alt 64K, 1 read head",
       cell_of({16, 16, 16, 16}, "sddd", "dsdd", 1, 65536, 64)},
      {"(16,16,16,16) sparse 64K, 1 read head",
       cell_of({16, 16, 16, 16}, "ssss", "ssss", 1, 65536, 64)},
      {"design at 16K", cell_of({256, 256}, "sd", "ds", 1, 16384, 64)},
      {"design at 256K", cell_of({256, 256}, "sd", "ds", 1, 262144, 64)},
      {"design at d_v 32", cell_of({256, 256}, "sd", "ds", 1, 65536, 32)},
  };
  Carve* out = nullptr;
  if (!b.expect_only) LAB_CHECK(cudaMalloc(&out, sizeof(Carve)));
  for (const Named& n : cells) {
    run<1>(b, n, out);
    run<2>(b, n, out);
    if (b.expect_only) break;
  }
}
