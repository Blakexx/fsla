// measure/lab/experiments/carry_carve.cu -- QUESTION: what does the carry's carve cost on the device, once a call: the planning launch's search
// (csrc/fsla/src/carry_plan/carry_plan_kernel.cuh's `search_cta`, the work function's search of csrc/fsla/src/common/plan/carry_work.h) over every
// budget-filling box of a cell, in cycles of its one CTA of 512 threads? METHOD: the production body itself -- the cell from the density's bytes, the
// table in shared memory (each side's factor table, its keys, a thread a chunk a batch, a thread a key's join, a thread an entry), then a warp a box (its
// free tiles a prefix a lane, each grow over its tile lattice a node a lane), the least taken and the plan's record written -- in a lab kernel that times it
// as the CTA's span; each cell's record checked against the same header's search on the host.
// TIMELINE: the cell (a lane a density byte, a barrier), then eight phases behind barriers. The factors: a thread a side's extent. The keys: a thread a
// side's code, its key's share and span, the chunks, the keys with a sum and the boxes claimed in thread order by one 64-bit scan of the CTA (two barriers a
// pass). The chunks and the joins, a batch of keys whose chunks fit the shared part's room (one batch at every cell here): a thread a chunk, then a thread a
// key with a sum, four chunks a trip. The entries: a thread a side's code. The boxes: a warp a box. The least: one warp's shuffles. The record: one thread.
// see docs/lab/carry_carve.md
#include <cmath>
#include <cstdint>
#include <random>

#include "carry_plan/carry_plan_kernel.cuh"
#include "carry_plan/carry_plan_launch.cuh"
#include "lab.cuh"

namespace carry_carve {

using namespace fsla::plan;
namespace cp = fsla::carry_plan::detail;
using Bt = ::denseref::arch::BuildTag<::denseref::arch::Build{900}>;

//: THE SEARCH ALONE, the planning launch's CTA 0 with no writers, timed as the CTA's span
template <int LEVELS>
__global__ __launch_bounds__(cp::kThreads, 1) void search(const __grid_constant__ cp::Args a, const std::uint8_t* density,
                                                          std::uint8_t* workspace, long long* t) {
  lab::WarpSpan span;
  span.start();
  cp::search_cta<Bt, LEVELS>(a, density, workspace);
  span.stop(t);
}

//: a cell of the desk model's (measure/floors/carry_model/desk.py's `cells()`): a sparse level-side has a mask and 4 live digits of its width (the density
//: byte 1024 / w - 1), a dense one none (255); `inner` the state's storage-innermost level, the level the most parties read dense, a tie the later
//: (desk.storage_inner)
struct Named {
  const char* name;
  int levels;
  int width_bits[kCarryMaxLevels];
  int inner;
  int masked[kPlanSides];
  std::uint8_t density[kPlanSides * kCarryMaxLevels];
  int heads;
  std::int64_t tokens;
  int dv;
};

Named cell_of(const char* name, std::initializer_list<int> widths, const char* write, const char* read, int heads,
              std::int64_t tokens, int dv) {
  Named n{name, static_cast<int>(widths.size()), {}, 0, {0, 0}, {}, heads, tokens, dv};
  int l = 0, most = -1;
  for (int w : widths) {
    n.width_bits[l] = carry_bits(w);
    const bool ws = write[l] == 's', rs = read[l] == 's';
    n.masked[kPlanWrite] |= ws ? 1 << l : 0;
    n.masked[kPlanRead] |= rs ? 1 << l : 0;
    const int dense = (ws ? 0 : 1) + heads * (rs ? 0 : 1);
    if (dense >= most) most = dense, n.inner = l;
    ++l;
  }
  for (int k = 0; k < n.levels; ++k) {
    const int w = 1 << n.width_bits[k];
    n.density[kPlanWrite * n.levels + k] = static_cast<std::uint8_t>((n.masked[kPlanWrite] >> k & 1) != 0 ? 1024 / w - 1 : 255);
    n.density[kPlanRead * n.levels + k] = static_cast<std::uint8_t>((n.masked[kPlanRead] >> k & 1) != 0 ? 1024 / w - 1 : 255);
  }
  return n;
}

//: the desk's cells() and refine.py's d_v 32 cell
std::vector<Named> cells() {
  return {
      cell_of("design: (256,256) alt 64K, 1 read head", {256, 256}, "sd", "ds", 1, 65536, 64),
      cell_of("(256,256) alt 64K, 8 read heads", {256, 256}, "sd", "ds", 8, 65536, 64),
      cell_of("(256,256) sparse 64K, 1 read head", {256, 256}, "ss", "ss", 1, 65536, 64),
      cell_of("(256,256) sparse 64K, 8 read heads", {256, 256}, "ss", "ss", 8, 65536, 64),
      cell_of("(256,256) dense 64K, 1 read head", {256, 256}, "dd", "dd", 1, 65536, 64),
      cell_of("(64,64,16) alt 64K, 1 read head", {64, 64, 16}, "sdd", "dsd", 1, 65536, 64),
      cell_of("(64,64,16) sparse 64K, 1 read head", {64, 64, 16}, "sss", "sss", 1, 65536, 64),
      cell_of("(16,16,16,16) alt 64K, 1 read head", {16, 16, 16, 16}, "sddd", "dsdd", 1, 65536, 64),
      cell_of("(16,16,16,16) sparse 64K, 1 read head", {16, 16, 16, 16}, "ssss", "ssss", 1, 65536, 64),
      cell_of("design at 16K", {256, 256}, "sd", "ds", 1, 16384, 64),
      cell_of("design at 256K", {256, 256}, "sd", "ds", 1, 262144, 64),
      cell_of("design at d_v 32", {256, 256}, "sd", "ds", 1, 65536, 32),
  };
}

//: the host's search of a cell: the same header's, on the same cell the device builds from the same bytes
CarrySolve host_search(const Named& n) {
  const CarryCell c = carry_plan_cell(n.levels, n.width_bits, n.inner, n.masked, n.density, n.heads, n.tokens, n.dv,
                                      carry_leaf_budget(n.dv));
  const CarryRates rates = carry_card_rates();
  const CarryForm form = carry_ruled_form(c.budget, CarryMask::kLevelPass);
  const CarryDirect direct{&c, &rates, &form};
  return carry_search(c, rates, form, direct, nullptr, nullptr, nullptr);
}

//: the record against the host's search: the box, the folds' half, both tiles and the binding stream exactly, its cycles within 1e-9
bool record_is(const CarryPlan& got, const CarrySolve& want) {
  bool ok = got.stream == want.stream && std::abs(got.cycles - want.cycles) <= 1e-9 * want.cycles
            && (got.f16 != 0) == want.read.f16;
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    ok = ok && got.box[l] == want.box[l] && got.fold_box[l] == want.fold_box[l] && got.fold_tile[l] == want.fold_tile[l]
         && got.read_tile[l] == want.read_tile[l];
  }
  return ok;
}

template <int LEVELS>
lab::Samples launch(const lab::Bench& b, const cp::Args& a, const std::uint8_t* density, std::uint8_t* workspace) {
  const int bytes = static_cast<int>(cp::Smem<Bt>::bytes);
  LAB_CHECK(cudaFuncSetAttribute(search<LEVELS>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  return b.variant([&] { search<LEVELS><<<1, cp::kThreads, bytes>>>(a, density, workspace, b.times); },
                   [&] { return b.span(cp::kThreads / 32, 1); });
}

}  // namespace carry_carve

int main(int argc, char** argv) {
  using namespace carry_carve;
  lab::Bench b(argc, argv);
  for (int levels = 2; levels <= kCarryMaxLevels && b.expect_only; ++levels) {
    const std::string name = lab::kernel("search", {levels});
    //: the chunks' terms: a double multiply-add a term
    b.expect(name, "DFMA", ">=", 1);
    //: REGISTER-SHAPED: every loop over levels, terms and doublings unrolled into selects, every loop whose trips are data tested on a warp vote
    b.expect(name, "LOOP_CONVERGENCE", "<=", 0);
    //: and no array indexed at run time: no stack frame
    b.expect(name, "LOCAL_MEMORY_USED", "<=", 0);
  }
  if (b.expect_only) return 0;
  //: the search's part, as the planning launch lays it out on this build
  const int smem = cp::part_bytes<Bt>();
  std::uint8_t *density = nullptr, *workspace = nullptr;
  LAB_CHECK(cudaMalloc(&density, kPlanSides * kCarryMaxLevels));
  LAB_CHECK(cudaMalloc(&workspace, kPlanHeadBytes));
  const std::uint32_t* none[kPlanLevelSides] = {};
  for (const Named& n : cells()) {
    const std::int64_t heads[kPlanSides] = {n.heads, 1};
    const cp::Args a = cp::args_of(n.levels, n.width_bits, n.inner, n.masked, heads, n.heads, n.tokens, n.dv, kCarryCardWindow, 0,
                                   smem, none);
    LAB_CHECK(cudaMemcpy(density, n.density, sizeof n.density, cudaMemcpyHostToDevice));
    LAB_CHECK(cudaMemset(workspace, 0, kPlanHeadBytes));
    const lab::Samples s = n.levels == 2   ? launch<2>(b, a, density, workspace)
                           : n.levels == 3 ? launch<3>(b, a, density, workspace)
                                           : launch<4>(b, a, density, workspace);
    const std::string variant = std::string(n.name) + ", the whole search";
    CarryPlan got{};
    LAB_CHECK(cudaMemcpy(&got, workspace, sizeof got, cudaMemcpyDeviceToHost));
    b.check(variant, record_is(got, host_search(n)),
            "the record's box, folds' half, both tiles, stream and output line the host's search's, its cycles within 1e-9");
    b.record(variant, "cycles a call's carve", s);
  }
  return 0;
}
