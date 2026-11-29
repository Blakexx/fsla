// measure/lab/experiments/carry_carve.cu -- QUESTION: what does the carry's carve cost on the device, once a call: the work function's search
// (csrc/fsla/src/common/plan/carry_work.h) over every budget-filling box of a cell, in cycles of one CTA of 512 threads? METHOD: the table built in shared
// memory -- each side's keys (a density product, its binomial's span in 16-term chunks), a thread a chunk, a thread a key's join, a thread an entry --
// then a lane a box solving its tile rule a round at a time, the least taken; timed as the CTA's span, and the table alone; each cell's answer checked
// against the same header's search on the host.
// TIMELINE: seven phases behind barriers. The keys: a thread a side's code, its key's share by squaring and its span, the chunks and the boxes
// claimed in thread order by one scan of the CTA (two barriers a pass), a key's chunks' owner written. The chunks: a thread a chunk, its key's words
// read, 16 unrolled terms, three doubles stored. The joins: a thread a key, its chunks read from the top. The entries: a thread a side's code, its key's
// share and binomial read, five streams stored. The free tiles: a thread a box's side, its doublings' shares read from the table. The boxes: a lane a
// box (one warp up to 32 boxes), each round's tiles' streams read from the table and compared at once. The least: one warp's shuffles. A store no
// thread owns is a predicated store; no two threads write one word. see docs/lab/carry_carve.md
#include <cstdint>

#include "lab.cuh"
#include "plan/carry_work.h"

namespace carry_carve {

using namespace fsla::plan;

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr unsigned kFull = 0xffffffffu;

//: the carve a search writes: the box's code, both tiles, the binding cycles and stream
struct Carve {
  int code;
  int fold_tile[kCarryMaxLevels];
  int read_tile[kCarryMaxLevels];
  double cycles;
  int stream;
};

//: a call's sizes, the host's count of what the table's phases claim: codes, the passes over both sides' codes and over one side's, the keys' chunks,
//: the boxes
struct Sizes {
  int codes, passes, side_passes, chunks, boxes;
};

//: THE SHARED PART'S LAYOUT: the table's rows, the items' ratios (a key's at its item), the chunks' sums and the boxes' cycles, then the items',
//: chunks' and boxes' words and the boxes' free tiles, and a word a thread its stores go to where they are no one's (a store's address a select, never
//: a branch, and no word two threads write)
struct Layout {
  double* rows;
  double* key_ratio;
  double* chunk_w;
  double* chunk_r;
  double* chunk_c;
  double* box_cycles;
  int* key_hi;
  int* key_base;
  int* key_chunks;
  int* key_first;
  int* chunk_key;
  int* box_code;
  int* box_free;
  double* own;
};

//: the chunks' extra slot: the neutral chunk (no weight, ratio 1) a join reads past a key's chunks
__host__ __device__ inline int neutral_chunk(const Sizes& z) { return z.chunks + 1; }

__host__ __device__ inline std::size_t layout_bytes(const Sizes& z) {
  const std::size_t items = std::size_t{2} * z.codes + 1;
  return sizeof(double) * (std::size_t{2} * kCarryEntry * z.codes + 1 + items + 3 * (z.chunks + 2) + (z.boxes + 1))
         + sizeof(double) * kThreads + sizeof(int) * (std::size_t{4} * items + (z.chunks + 2) + (z.boxes + 1) + std::size_t{2} * kCarryMaxLevels * (z.boxes + 1));
}

__device__ inline Layout layout_of(unsigned char* base, const Sizes& z) {
  Layout s{};
  s.rows = reinterpret_cast<double*>(base);
  const int items = 2 * z.codes + 1;
  s.key_ratio = s.rows + 2 * kCarryEntry * z.codes + 1;
  s.chunk_w = s.key_ratio + items;
  s.chunk_r = s.chunk_w + z.chunks + 2;
  s.chunk_c = s.chunk_r + z.chunks + 2;
  s.box_cycles = s.chunk_c + z.chunks + 2;
  s.key_hi = reinterpret_cast<int*>(s.box_cycles + z.boxes + 1);
  s.key_base = s.key_hi + items;
  s.key_chunks = s.key_base + items;
  s.key_first = s.key_chunks + items;
  s.chunk_key = s.key_first + items;
  s.box_code = s.chunk_key + z.chunks + 2;
  s.box_free = s.box_code + z.boxes + 1;
  s.own = reinterpret_cast<double*>(s.box_free + std::size_t{2} * kCarryMaxLevels * (z.boxes + 1) + 1);
  s.own = reinterpret_cast<double*>((reinterpret_cast<std::uintptr_t>(s.own) + 7) & ~std::uintptr_t{7});
  return s;
}

//: a store's address: `real` where `p` holds, else the thread's own word
template <class T>
__device__ inline T* or_own(bool p, T* real, const Layout& s, int tid) {
  return p ? real : reinterpret_cast<T*>(s.own + tid);
}

//: THE CTA'S EXCLUSIVE PREFIX of `v` in thread order and its total: a warp's inclusive scan by shuffles, the warps' sums through shared memory
//: (`sums` a word a warp, then a word a thread the other lanes' stores go to), two barriers -- a claim no thread branches around
__device__ inline unsigned scan_cta(unsigned v, unsigned* sums, unsigned* total, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  unsigned x = v;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const unsigned y = __shfl_up_sync(kFull, x, d);
    x += lane >= d ? y : 0u;
  }
  sums[lane == 31 ? warp : kWarps + 1 + tid] = x;
  __syncthreads();
  unsigned base = 0, all = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    const unsigned s = sums[w];
    base += w < warp ? s : 0u;
    all += s;
  }
  __syncthreads();
  *total = all;
  return base + x - v;
}

//: FIXED by the layout: a pass's boxes ride in the claims' high bits, its chunks in the low 20 (a pass claims at most 512 x 47 chunks)
constexpr int kBoxShift = 20;

//: THE KEYS, and the boxes: a thread an item (a side's code, the fold's first), its key's share and span stored at the item, its chunks and its
//: box claimed in order by one scan a pass, its chunks' owner written
__device__ inline void keys_of(const CarryCell& cell, const CarryForm& form, const CarryRates& rates, const Sizes& z, const Layout& s,
                               unsigned* sums, unsigned* claimed, int tid) {
  unsigned chunks = 0, boxes = 0;
  for (int pass = 0; pass < z.passes; ++pass) {
    const int at = pass * kThreads + tid;
    const bool in = at < 2 * z.codes;
    const int side = at >= z.codes ? kCarryRead : kCarryFold, code = in ? at - side * z.codes : 0;
    //: a warp with no item skips the item's work (a vote: the warp's branch, no join)
    CarryKeySum k{0, 0, 0.0, 0};
    bool sum = false, boxed = false;
    if (__any_sync(kFull, in)) {
      const CarryItem it = carry_item(cell, form, side, code);
      const std::int64_t n = carry_side_n(cell, rates, side);
      k = carry_key_sum(n, it.p);
      const bool key = in & it.priced & (it.key == code);
      sum = key & (k.chunks > 0);
      *or_own(in & it.priced, &s.rows[carry_table_at(z.codes, side, code, kCarryRowP)], s, tid) = it.p;
      *or_own(key, &s.rows[carry_table_at(z.codes, side, code, kCarryRowE)], s, tid) = carry_e_ceil_whole(n, carry_side_k_bits(side));
      int box[kCarryMaxLevels];
      boxed = in & (side == kCarryFold) & carry_box_at(cell, code, box);
    }
    const unsigned mine = (sum ? static_cast<unsigned>(k.chunks) : 0u) | (boxed ? 1u << kBoxShift : 0u);
    unsigned total = 0;
    const unsigned before = scan_cta(mine, sums, &total, tid);
    const int first = static_cast<int>(chunks + (before & ((1u << kBoxShift) - 1)));
    *or_own(sum, &s.key_ratio[at], s, tid) = k.ratio;
    *or_own(sum, &s.key_hi[at], s, tid) = static_cast<int>(k.hi);
    *or_own(sum, &s.key_base[at], s, tid) = static_cast<int>(k.lo / kCarryChunk);
    *or_own(in, &s.key_chunks[at], s, tid) = sum ? k.chunks : 0;
    *or_own(sum, &s.key_first[at], s, tid) = first;
    for (int i = 0; __any_sync(kFull, sum & (i < k.chunks)); ++i) {
      *or_own(sum & (i < k.chunks), &s.chunk_key[first + i], s, tid) = at;
    }
    *or_own(boxed, &s.box_code[boxes + (before >> kBoxShift)], s, tid) = code;
    chunks += total & ((1u << kBoxShift) - 1);
    boxes += total >> kBoxShift;
  }
  claimed[0] = chunks;
  claimed[1] = boxes;
}

//: THE ENTRIES of a side: a thread a code, priced at its key's share and binomial
template <int SIDE>
__device__ inline void entries_of(const CarryCell& cell, const CarryForm& form, const CarryRates& rates, const Sizes& z, const Layout& s,
                                  int tid) {
  for (int pass = 0; pass < z.side_passes; ++pass) {
    const int at = pass * kThreads + tid;
    const bool in = at < z.codes;
    const int code = in ? at : 0;
    if (!__any_sync(kFull, in)) continue;
    const CarryItem it = carry_item(cell, form, SIDE, code);
    const double P = s.rows[carry_table_at(z.codes, SIDE, it.key, kCarryRowP)];
    const double E = s.rows[carry_table_at(z.codes, SIDE, it.key, kCarryRowE)];
    const CarryWork w = SIDE == kCarryFold ? carry_fold_at<true>(cell, rates, form, it.t, P, E)
                                           : carry_read_at<true>(cell, rates, form, it.t, P, E);
    const bool priced = in & it.priced;
#pragma unroll
    for (int k = 0; k < kCarryStreams; ++k) {
      *or_own(priced, &s.rows[carry_table_at(z.codes, SIDE, code, k)], s, tid) = w.cost[k];
    }
  }
}

//: PHASES 1: the table alone; 2: the table, then every box solved over it and the least taken. LEVELS the call's levels, a compile-time count, so a
//: loop over levels holds the call's alone (a kernel's arm names its levels)
template <int PHASES, int LEVELS>
__global__ void __launch_bounds__(kThreads, 1) search(const __grid_constant__ CarryCell call, const __grid_constant__ CarryForm form,
                                                      const __grid_constant__ Sizes z, Carve* out, long long* t) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ unsigned sums[kWarps + 1 + kThreads];
  __shared__ int winner;
  lab::WarpSpan span;
  span.start();
  const CarryRates rates = carry_card_rates();
  CarryCell cell = call;
  cell.levels = LEVELS;
  const Layout s = layout_of(smem, z);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    s.chunk_w[neutral_chunk(z)] = 0.0;
    s.chunk_r[neutral_chunk(z)] = 1.0;
    s.chunk_c[neutral_chunk(z)] = 0.0;
  }
  //: THE KEYS, and the boxes
  unsigned claimed[2];
  keys_of(cell, form, rates, z, s, sums, claimed, tid);
  __syncthreads();
  const int chunks = static_cast<int>(claimed[0]), boxes = static_cast<int>(claimed[1]), items = 2 * z.codes;
  //: THE CHUNKS: a thread a chunk of its key's span
  for (int base = 0; __any_sync(kFull, base < chunks); base += kThreads) {
    const int c = base + tid;
    const bool in = c < chunks;
    if (!__any_sync(kFull, in)) continue;
    const int q = s.chunk_key[in ? c : 0];
    const std::int64_t n = q >= z.codes ? carry_side_n(cell, rates, kCarryRead) : carry_side_n(cell, rates, kCarryFold);
    const std::int64_t x0 = std::int64_t{kCarryChunk} * (s.key_base[q] + c - s.key_first[q]);
    const CarryChunkSum sum = carry_chunk(n, s.key_ratio[q], s.key_hi[q], x0);
    const int kbits = q >= z.codes ? carry_side_k_bits(kCarryRead) : carry_side_k_bits(kCarryFold);
    *or_own(in, &s.chunk_w[c], s, tid) = sum.w;
    *or_own(in, &s.chunk_r[c], s, tid) = sum.r;
    *or_own(in, &s.chunk_c[c], s, tid) = carry_chunk_value(sum, x0, kbits);
  }
  __syncthreads();
  //: THE JOINS: a thread an item, a key's chunks from the top (none but a key's)
  for (int base = 0; __any_sync(kFull, base < items); base += kThreads) {
    const int at = base + tid;
    const bool in = at < items;
    const int q = in ? at : 0, m = s.key_chunks[q] & -static_cast<int>(in);
    if (!__any_sync(kFull, m > 0)) continue;
    const int top = s.key_first[q] + m - 1;
    CarryJoin j{0.0, 0.0};
    for (int i = 0; __any_sync(kFull, i < m); ++i) {
      const int c = i < m ? top - i : neutral_chunk(z);
      carry_join(&j, CarryChunkSum{s.chunk_w[c], s.chunk_r[c]}, s.chunk_c[c]);
    }
    const double e = j.c * carry_rcp(m > 0 ? j.w : 1.0);
    const int side = at >= z.codes ? kCarryRead : kCarryFold;
    *or_own(m > 0, &s.rows[carry_table_at(z.codes, side, at - side * z.codes, kCarryRowE)], s, tid) = e;
  }
  __syncthreads();
  //: THE ENTRIES
  entries_of<kCarryFold>(cell, form, rates, z, s, tid);
  entries_of<kCarryRead>(cell, form, rates, z, s, tid);
  __syncthreads();
  if (PHASES == 2) {
    //: THE FREE TILES: a thread a box's side, the readout's in the even warps, the fold's in the odd (a pair on two schedulers)
    const CarryTable table{s.rows, z.codes};
    const bool reads = ((tid >> 5) & 1) == 0;
    for (int base = 0; __any_sync(kFull, base < boxes); base += kThreads / 2) {
      const int b = base + (tid >> 6) * 32 + (tid & 31);
      const bool in = b < boxes;
      if (!__any_sync(kFull, in)) continue;
      int box[kCarryMaxLevels], free[kCarryMaxLevels];
      carry_shape_of(cell, s.box_code[in ? b : 0], box);
      if (__any_sync(kFull, reads)) {
        carry_box_free_tile(cell, rates, form, table, kCarryRead, box, free);
      } else {
        carry_box_free_tile(cell, rates, form, table, kCarryFold, box, free);
      }
#pragma unroll
      for (int l = 0; l < kCarryMaxLevels; ++l) {
        *or_own(in, &s.box_free[(b * 2 + (reads ? 1 : 0)) * kCarryMaxLevels + l], s, tid) = free[l];
      }
    }
    __syncthreads();
    //: THE BOXES: a lane a box, a round at a time until every lane's solve has ended
    const bool mine = tid < boxes;
    CarrySolve got{};
    if (__any_sync(kFull, mine)) {
      int box[kCarryMaxLevels], fold_free[kCarryMaxLevels], read_free[kCarryMaxLevels];
      const int b = mine ? tid : 0;
      carry_shape_of(cell, s.box_code[b], box);
#pragma unroll
      for (int l = 0; l < kCarryMaxLevels; ++l) {
        fold_free[l] = s.box_free[(b * 2) * kCarryMaxLevels + l];
        read_free[l] = s.box_free[(b * 2 + 1) * kCarryMaxLevels + l];
      }
      CarrySolver solver;
      carry_solver_start(&solver, cell, rates, box, fold_free, read_free);
      solver.done = !mine;
      do {
        carry_solver_round(&solver, cell, form, table);
      } while (__any_sync(kFull, !solver.done));
      got = carry_solver_end(solver, cell, rates, table);
    }
    *or_own(mine, &s.box_cycles[tid], s, tid) = got.cycles;
    __syncthreads();
    //: THE LEAST: one warp over the boxes, the least cycles and on a tie the lower code
    if (__any_sync(kFull, tid < 32)) {
      double best = 0.0;
      int best_code = -1, best_slot = -1;
      for (int i = tid; __any_sync(kFull, i < boxes); i += 32) {
        const bool in = i < boxes;
        const double v = s.box_cycles[in ? i : 0];
        const int code = s.box_code[in ? i : 0];
        const bool better = in & ((best_slot < 0) | (v < best) | ((v == best) & (code < best_code)));
        best = better ? v : best;
        best_code = better ? code : best_code;
        best_slot = better ? i : best_slot;
      }
      for (int lane = 16; lane > 0; lane /= 2) {
        const double v = __shfl_xor_sync(kFull, best, lane);
        const int code = __shfl_xor_sync(kFull, best_code, lane), slot = __shfl_xor_sync(kFull, best_slot, lane);
        const bool better = (slot >= 0) & ((best_slot < 0) | (v < best) | ((v == best) & (code < best_code)));
        best = better ? v : best;
        best_code = better ? code : best_code;
        best_slot = better ? slot : best_slot;
      }
      if (tid == 0) winner = best_slot;
    }
    __syncthreads();
    if (mine && tid == winner) {
      out->code = s.box_code[tid];
      for (int l = 0; l < kCarryMaxLevels; ++l) {
        out->fold_tile[l] = got.fold_tile[l];
        out->read_tile[l] = got.read_tile[l];
      }
      out->cycles = got.cycles;
      out->stream = got.stream;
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
Sizes sizes_of(const CarryCell& c, const CarryForm& f) {
  const CarryRates r = carry_card_rates();
  Sizes z{carry_codes(c), 0, 0, 0, 0};
  z.passes = (2 * z.codes + kThreads - 1) / kThreads;
  z.side_passes = (z.codes + kThreads - 1) / kThreads;
  for (int side = kCarryFold; side <= kCarryRead; ++side) {
    for (int code = 0; code < z.codes; ++code) {
      const CarryItem it = carry_item(c, f, side, code);
      if (!it.priced || it.key != code) continue;
      const double P = it.p;
      const CarryKeySum k = carry_key_sum(carry_side_n(c, r, side), P);
      z.chunks += k.chunks;
    }
  }
  for (int code = 0; code < z.codes; ++code) {
    int box[kCarryMaxLevels];
    z.boxes += carry_box_at(c, code, box) ? 1 : 0;
  }
  return z;
}

//: the kernels a cell's levels launch: two, three and four levels (desk.py's cells)
constexpr int kLeastLevels = 2;

template <int PHASES, int LEVELS>
lab::Samples launch(const lab::Bench& b, const Named& n, const CarryForm& form, const Sizes& z, Carve* out) {
  const std::size_t bytes = layout_bytes(z);
  LAB_CHECK(cudaFuncSetAttribute(search<PHASES, LEVELS>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
  return b.variant([&] { search<PHASES, LEVELS><<<1, kThreads, bytes>>>(n.cell, form, z, out, b.times); },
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
  //: the ruled form: the device's table prices the refined supply alone (`carry_fold_at<true>`)
  const CarryForm form = carry_ruled_form(n.cell.budget);
  const Sizes z = sizes_of(n.cell, form);
  const lab::Samples s = n.cell.levels == 2   ? launch<PHASES, 2>(b, n, form, z, out)
                         : n.cell.levels == 3 ? launch<PHASES, 3>(b, n, form, z, out)
                                              : launch<PHASES, 4>(b, n, form, z, out);
  const std::string variant = std::string(n.name) + (PHASES == 1 ? ", the table alone" : ", the whole search");
  if (PHASES == 1) {
    b.unchecked(variant, "the table is the whole search's input, checked by its variant");
  } else {
    Carve got{};
    LAB_CHECK(cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost));
    const CarryRates rates = carry_card_rates();
    const CarryDirect direct{&n.cell, &rates, &form};
    const CarrySolve want = carry_search(n.cell, rates, form, direct, nullptr, nullptr);
    bool ok = got.code == carry_code_of(n.cell, want.box) && got.stream == want.stream
              && std::abs(got.cycles - want.cycles) <= 1e-9 * want.cycles;
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      ok = ok && got.fold_tile[l] == want.fold_tile[l] && got.read_tile[l] == want.read_tile[l];
    }
    b.check(variant, ok, "the box, both tiles and the binding stream the host's search's, its cycles within 1e-9");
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
      {"(16,16,16,16) alt 64K, 1 read head", cell_of({16, 16, 16, 16}, "sddd", "dsdd", 1, 65536, 64)},
      {"(16,16,16,16) sparse 64K, 1 read head", cell_of({16, 16, 16, 16}, "ssss", "ssss", 1, 65536, 64)},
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
