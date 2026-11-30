// measure/lab/experiments/carry_skeleton.cu -- QUESTION: does the LIBRARY's carry skeleton -- the ruled CTA's four roles at their registers (two fold
// warpgroups, the readout's, the light supply's four warps), their rings' full and empty barriers, the image's two edges and their order of work -- run a
// call's windows to the end on every multiprocessor at both of the folds' shares of the tiles, and what does a window of nothing but its slots and edges
// cost? The call has no tokens: the supply (built) lists none, so a (tile, window) is one slot of no token, which the folds and the readout (built) step
// over.
// METHOD: this file compiles the library's device code (`carry/carry_kernel.cuh`) and puts a clock around `carry_cta`, a CTA an SM of 512 threads, its
// plan's record written by the host into the workspace (the dependency wait returns at once: nothing launches before it); a call is 256 windows. The
// kernel's tracer counts each consumer thread's slots and every warp adds its count to its CTA's word: a CTA that hangs, leaves early or takes a slot more
// or less than its tiles a window fails the check. ROWS: the design cell's plan (two levels of 256 digits, the box 32 x 16, the fold tile 4 x 16 -- one
// block, the folds alternate the tiles, each its own ring -- and the read tile 32 x 4), and the same with a fold tile of 16 x 16 (four blocks, split two
// a fold, one ring both folds read), and the first's stamped twin (every warp's launch entry and exit), read by `lab trace`.
// TIMELINE: no MMA and no copy. A window: the folds' image edge behind the readout's release of the window before, then each ring's slots (a supply warp's
// wait for the slot's release, its word, 33 arrivals; a consumer's wait, its word's read, its release); the readout's slots behind the image edge. Live: a
// fold thread's 136 accumulators (held), a readout thread's 36.
// see docs/internals/tools/lab.md#carry-skeleton
#include "carry_harness.cuh"

namespace carry_skeleton {

namespace carry = fsla::carry::detail;
namespace ce = fsla::carry::entry;
using Bt = ::denseref::arch::BuildTag<::denseref::arch::Build{900}>;

//: the CTAs' words, a device symbol so no role holds its address across its loop
__device__ int* g_done;

//: THE TRACER: a consumer thread's slots, each added to its CTA's word by its warp's lane 0 as it is taken (a warp's lanes take alike), so the
//: tracer holds no register across a role's loop (a count held there spills the fold's 184)
struct Count {
  __device__ __forceinline__ void slot(int, int, const carry::SlotWord&, uint32_t) {
    if ((threadIdx.x & 31) == 0) atomicAdd(g_done + blockIdx.x, 1);
  }
  __device__ __forceinline__ void image(int, uint32_t) {}
};

//: THE CTA through the carry's stamped harness (`carry_harness.cuh`): `TRACE` marks every warp's launch entry and exit
template <bool TRACE>
__global__ void __launch_bounds__(ce::kThreads, 1) timed(const __grid_constant__ ce::CarryArgs a, long long* times) {
  Count tr;
  carry_harness::cta<Bt, TRACE>(a, tr, times);
}

}  // namespace carry_skeleton

//: a row: the plan `plan` over the grid, its slots counted against the host's
template <bool TRACE>
void run(lab::Bench& b, const fsla::plan::CarryPlan& plan, int* done, std::uint8_t* workspace, const unsigned long long* rows,
         const std::string& name) {
  using namespace carry_skeleton;
  constexpr int kWindows = 256, kWarps = ce::kThreads / 32;
  LAB_CHECK(cudaMemcpy(workspace, &plan, sizeof(plan), cudaMemcpyHostToDevice));
  ce::CarryArgs a{};
  a.workspace = workspace;
  a.windows = kWindows;
  a.levels = 2;
  a.width_bits[0] = a.width_bits[1] = 8;
  a.write_heads = a.read_heads = a.group = 1;
  //: a call of no tokens and no mask
  for (std::int64_t& region : a.layout.region) region = -1;
  const int bytes = static_cast<int>(carry::Smem<Bt>::bytes);
  LAB_CHECK(cudaFuncSetAttribute(timed<TRACE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  //: a CTA a box of the one head; the grid's x its box
  const int grid = std::min(b.sms, (256 / plan.box[0]) * (256 / plan.box[1]));
  LAB_CHECK(cudaMemset(done, 0, static_cast<size_t>(b.sms) * sizeof(int)));
  timed<TRACE><<<grid, ce::kThreads, bytes>>>(a, b.times);
  LAB_CHECK(cudaDeviceSynchronize());
  //: a fold warp takes its fold's tiles' slots, a readout warp the read tiles'; the supply's warps count nothing
  const int fold_tiles = (plan.box[0] / plan.fold_tile[0]) * (plan.box[1] / plan.fold_tile[1]);
  const int read_tiles = (plan.box[0] / plan.read_tile[0]) * (plan.box[1] / plan.read_tile[1]);
  const bool shared = plan.fold_tile[0] * plan.fold_tile[1] >= 128;
  const int a_fold = shared ? fold_tiles : fold_tiles / 2;
  const int want = kWindows * (8 * a_fold + 4 * read_tiles);
  std::vector<int> got(grid);
  LAB_CHECK(cudaMemcpy(got.data(), done, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (int v : got) wrong += v != want;
  b.check(name, wrong == 0, std::to_string(wrong) + " of " + std::to_string(b.sms) + " CTAs took other than " + std::to_string(want) + " slots");
  const lab::Samples cycles = b.variant([&] { timed<TRACE><<<grid, ce::kThreads, bytes>>>(a, b.times); },
                                        [&] { return b.span(kWarps, grid) / kWindows; });
  b.record(name, "cycles a window a CTA", cycles);
  if constexpr (TRACE) carry_harness::trace(b, name, rows, grid);
}

int main(int argc, char** argv) {
  using namespace carry_skeleton;
  lab::Bench b(argc, argv);
  for (const char* k : {"carry_skeleton::timed<\\(bool\\)0>\\(", "carry_skeleton::timed<\\(bool\\)1>\\("}) {
  //: THE FORM: the folds' steps built (a call of no token steps none); no stack frame. Inside the role loops: the slots' waits (spins), the
  //: supply's loops on its data -- a lay's trips, a level's 16-byte copies, a (tile, window)'s slots -- the folds' slot loops (a slot's issues'
  //: count exits and the block's switch: carry_fold.md#steps) and the readout's (its row groups' votes: carry_read.md#adds), each wrapped in a
  //: convergence region
  b.expect(k, "HGMMA", ">=", 1);
  b.expect(k, "LOOP_CONVERGENCE", "<=", 190);
  //: the tracer's count, a slot's add by a warp's lane 0 inside the fold's loop
  b.expect(k, "STEP_GLOBAL", "<=", 6);
  //: the folds' issue switches and exits, the readout's form and line switches and its row groups' votes, the tracer's lane-0 adds
  b.expect(k, "BSSY", "<=", 108);
  b.expect(k, "LOCAL_MEMORY_USED", "<=", 0);
  b.exempt(k, "the carry's skeleton: the supply, the folds and the readout built; their budgets are their pages'");
  }
  //: its traced row runs under `warpline run --stamps`
  b.traces();
  if (b.expect_only) return 0;
  const unsigned long long* const trace_rows = carry_harness::rows(b);
  int* done = nullptr;
  std::uint8_t* workspace = nullptr;
  LAB_CHECK(cudaMalloc(&done, static_cast<size_t>(b.sms) * sizeof(int)));
  LAB_CHECK(cudaMemcpyToSymbol(carry_skeleton::g_done, &done, sizeof(done)));
  LAB_CHECK(cudaMalloc(&workspace, fsla::plan::kPlanHeadBytes));
  LAB_CHECK(cudaMemset(workspace, 0, fsla::plan::kPlanHeadBytes));
  fsla::plan::CarryPlan plan{};
  plan.levels = 2;
  plan.read_heads = 1;
  for (int l = 2; l < fsla::plan::kCarryMaxLevels; ++l) plan.box[l] = plan.fold_box[l] = plan.fold_tile[l] = plan.read_tile[l] = 1;
  plan.box[0] = 32, plan.box[1] = 16, plan.fold_box[0] = 16, plan.fold_box[1] = 16;
  plan.fold_tile[0] = 4, plan.fold_tile[1] = 16, plan.read_tile[0] = 32, plan.read_tile[1] = 4;
  run<false>(b, plan, done, workspace, trace_rows, "the design cell's plan, a window its slots and edges: a fold tile of one block");
  run<true>(b, plan, done, workspace, trace_rows,
            "the design cell's plan, a window its slots and edges: a fold tile of one block, the launch's two edges stamped");
  plan.fold_tile[0] = 16;
  run<false>(b, plan, done, workspace, trace_rows, "the same with a fold tile of four blocks, two a fold");
  return 0;
}
