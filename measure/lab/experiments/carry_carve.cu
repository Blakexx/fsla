// measure/lab/experiments/carry_carve.cu -- QUESTION: what does the carry's carve cost on the device, once a call: the work function's search
// (csrc/fsla/src/common/plan/carry_work.h) over every budget-filling box of a cell, in cycles of one CTA of 512 threads? METHOD: the tables (each
// side's every tile priced, an entry a thread), then every box solved over them (a box a thread) and the least taken, timed as the CTA's span,
// and the tables alone; each cell's answer checked against the same header's search on the host.
// TIMELINE: two phases behind one barrier. The tables: a thread prices an entry, its loads the cell's parameters (kernel arguments), its
// stores an entry's five streams to global memory, nothing waited on. The boxes: a thread solves a box, its loads the tables' entries
// (global, written before the barrier, L1 and L2 hits), each used at once by the tile rule's comparison; the least taken by a tree in
// shared memory. see docs/lab/carry_carve.md
#include "lab.cuh"
#include "plan/carry_work.h"

namespace carry_carve {

using namespace fsla::plan;

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;

//: the carve a search writes: the box's code, both tiles, the binding cycles and stream
struct Carve {
  int code;
  int fold_tile[kCarryMaxLevels];
  int read_tile[kCarryMaxLevels];
  double cycles;
  int stream;
};

//: PHASES 1: the tables alone; 2: the tables, then every box solved over them and the least taken
template <int PHASES>
__global__ void __launch_bounds__(kThreads, 1) search(CarryCell cell, CarryForm form, CarryPrice* fold,
                                                      CarryPrice* read, Carve* out, long long* t) {
  lab::WarpSpan span;
  span.start();
  const CarryRates rates = carry_card_rates();
  const int codes = carry_codes(cell);
  //: THE TABLES
  for (int at = static_cast<int>(threadIdx.x); at < 2 * codes; at += kThreads) {
    const int side = at & 1, code = at >> 1;
    carry_price_entry(cell, rates, form, side, code, (side == kCarryFold ? fold : read) + code);
  }
  __syncthreads();
  if (PHASES == 2) {
    //: THE BOXES, a thread a box, the least cycles and on a tie the lower code
    __shared__ double least[kThreads];
    __shared__ int least_code[kThreads];
    const CarryTable table{&cell, fold, read};
    double mine = -1;
    int mine_code = -1;
    CarrySolve best{};
    for (int code = static_cast<int>(threadIdx.x); code < codes; code += kThreads) {
      int box[kCarryMaxLevels];
      if (!carry_box_at(cell, code, box)) continue;
      const CarrySolve s = carry_solve(cell, rates, form, table, box);
      if (mine < 0 || s.cycles < mine) mine = s.cycles, mine_code = code, best = s;
    }
    least[threadIdx.x] = mine;
    least_code[threadIdx.x] = mine_code;
    __syncthreads();
    for (int half = kThreads / 2; half > 0; half /= 2) {
      if (static_cast<int>(threadIdx.x) < half) {
        const double a = least[threadIdx.x], b = least[threadIdx.x + half];
        const int ca = least_code[threadIdx.x], cb = least_code[threadIdx.x + half];
        const bool other = cb >= 0 && (ca < 0 || b < a || (b == a && cb < ca));
        least[threadIdx.x] = other ? b : a;
        least_code[threadIdx.x] = other ? cb : ca;
      }
      __syncthreads();
    }
    if (mine_code >= 0 && mine_code == least_code[0]) {
      out->code = mine_code;
      for (int l = 0; l < kCarryMaxLevels; ++l) {
        out->fold_tile[l] = best.fold_tile[l];
        out->read_tile[l] = best.read_tile[l];
      }
      out->cycles = best.cycles;
      out->stream = best.stream;
    }
  }
  span.stop(t);
}

//: a cell of the desk model's (measure/floors/carry_model/desk.py's `cells()`): a sparse level-side 4 live digits of its width
struct Named {
  const char* name;
  CarryCell cell;
};

CarryCell cell_of(int levels, int width, const char* write, const char* read, int heads, int dv, int inner) {
  CarryCell c{};
  c.levels = levels;
  c.inner = inner;
  for (int l = 0; l < levels; ++l) {
    c.width[l] = width;
    c.write_p[l] = write[l] == 's' ? 4.0 / width : 1.0;
    c.read_p[l] = read[l] == 's' ? 4.0 / width : 1.0;
  }
  c.heads = heads;
  c.tokens = 65536;
  c.dv = dv;
  c.budget = carry_leaf_budget(dv);
  return c;
}

template <int PHASES>
void run(const lab::Bench& b, const Named& n, CarryPrice* fold, CarryPrice* read, Carve* out) {
  const std::string name = lab::kernel("search", {PHASES});
  //: the binomial's sums: a double division and its products a term
  b.expect(name, "DFMA", ">=", 1);
  //: THE SEARCH IS A THREAD'S: a tile's binomial sum and a box's tile rule run in one thread, their trips its own, so its loops hold the toolkit's joins
  b.expect(name, "LOOP_CONVERGENCE", "<=", PHASES == 1 ? 236 : 432);
  //: its shapes are indexed by a level's place in a side's density order, a run-time value, so they keep a frame in local memory
  b.expect(name, "LOCAL_MEMORY_USED", "<=", 1);
  if (b.expect_only) return;
  const CarryForm form = carry_ruled_form(n.cell.budget);
  const lab::Samples s = b.variant([&] { search<PHASES><<<1, kThreads>>>(n.cell, form, fold, read, out, b.times); },
                                   [&] { return b.span(kWarps, 1); });
  const std::string variant = std::string(n.name) + (PHASES == 1 ? ", the tables alone" : ", the whole search");
  if (PHASES == 1) {
    b.unchecked(variant, "the tables' entries are the whole search's input, checked by its variant");
  } else {
    Carve got{};
    LAB_CHECK(cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost));
    const CarryRates rates = carry_card_rates();
    const CarryDirect direct{&n.cell, &rates, &form};
    const CarrySolve want = carry_search(n.cell, rates, form, direct, nullptr);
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
  const Named cells[] = {
      {"design: (256,256) alt 64K, 1 read head", cell_of(2, 256, "sd", "ds", 1, 64, 1)},
      {"(256,256) alt 64K, 8 read heads", cell_of(2, 256, "sd", "ds", 8, 64, 0)},
      {"(16,16,16,16) alt 64K, 1 read head", cell_of(4, 16, "sddd", "dsdd", 1, 64, 3)},
      {"design at d_v 32", cell_of(2, 256, "sd", "ds", 1, 32, 1)},
  };
  CarryPrice *fold = nullptr, *read = nullptr;
  Carve* out = nullptr;
  if (!b.expect_only) {
    LAB_CHECK(cudaMalloc(&fold, sizeof(CarryPrice) * 6561));
    LAB_CHECK(cudaMalloc(&read, sizeof(CarryPrice) * 6561));
    LAB_CHECK(cudaMalloc(&out, sizeof(Carve)));
  }
  for (const Named& n : cells) {
    run<1>(b, n, fold, read, out);
    run<2>(b, n, fold, read, out);
    if (b.expect_only) break;
  }
}
