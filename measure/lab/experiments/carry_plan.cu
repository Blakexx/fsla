// measure/lab/experiments/carry_plan.cu -- QUESTION: what does the planning launch cost a call -- the carve's search in CTA 0, the range words in its
// writers, one cooperative grid -- alone, and how much of it does the carry see when the carry is launched dependent on it (programmatic dependent
// launch: its CTAs enter and run their prologue before the plan's grid ends, each thread's wait holding its first read of the plan), eager and in a CUDA
// graph, against the same pair launched plainly? METHOD: the production launch (csrc/fsla/src/carry_plan/carry_plan_launch.cuh) on the desk's cells, its
// masks random at the cells' densities: alone, its device span a timed row, at the default writers (the fewest items a writer) and at a quarter of the SMs,
// each beside the same grid launched the same way doing nothing (the launch's own cost from an idle card); then a chain of eight (plan, carry) pairs on
// one stream, the carry the carry's entry (csrc/fsla/src/carry/carry_entry.cuh: the carry's arguments, its prologue as designed, the roles' registers,
// the wait, the plan's read) with a stub body, at the carry's grid, four ways (eager or a graph; the carry's programmatic attribute off or on), and the
// carry's chain alone. Read: a pair's device span, a timed row over the chain, the chain of carries alone, their difference (the plan's visible cost), and
// from the carry's stamps (%globaltimer at its entry, its prologue's end and its wait's return) its prologue and its wait beyond the prologue, each the
// median over the chain's last seven pairs of the median over its CTAs. Checked: the record against the host's search (the same header's), every range
// word against the host's OR of the masks at the record's tiles, every carry thread's read of the box.
// TIMELINE: the plan: CTA 0 the search (the carve's phases, the record, the flag); a writer its items' L2 prefetch and first item staged, the flag, its
// items (the next one's loads issued, this one's ORs and stores). The carry: its entry's stamp, the prologue (the slots' barriers, a fence, a barrier), its
// stamp, each role's registers and wait, the wait's stamp, the plan's read and its check.
// see docs/lab/carry_plan.md
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "carry/carry_entry.cuh"
#include "carry_plan/carry_plan_launch.cuh"
#include "lab.cuh"

namespace carry_plan_lab {

using namespace fsla::plan;
namespace cp = fsla::carry_plan::detail;
namespace ce = fsla::carry::entry;
using Bt = ::denseref::arch::BuildTag<::denseref::arch::Build{900}>;

//: the pairs a chain launches back to back, as a model's layers call the carry
constexpr int kPairs = 8;
//: a carry CTA's stamps: its entry, its prologue's end, its wait's return
constexpr int kStamps = 3;
//: the most carry CTAs a chain's stamps hold a pair
constexpr int kMostCtas = 4096;

__device__ __forceinline__ unsigned long long now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

//: THE LAB'S SIDE CHANNEL, so the carry keeps the carry's signature: each pair's workspace (a carry finds its pair by it), the stamps, the box every thread
//: must read and the count of threads that read another
__device__ const std::uint8_t* g_workspaces[kPairs];
__device__ unsigned long long* g_marks;
__device__ int g_want[kCarryMaxLevels];
__device__ int g_bad;

//: THE CARRY: its entry as designed, its body a stub (each thread checks the box it read)
__global__ __launch_bounds__(ce::kThreads, 1) void carry(const __grid_constant__ ce::CarryArgs a) {
  __shared__ std::uint64_t barriers[ce::kBarriers];
  const unsigned long long entry = now_ns();
  ce::prologue(barriers);
  const unsigned long long prologued = now_ns();
  int pair = 0;
#pragma unroll
  for (int k = 0; k < kPairs; ++k) pair = g_workspaces[k] == a.workspace ? k : pair;
  auto body = [&](const ce::Read& r, int role) {
    const unsigned long long ready = now_ns();
    bool same = true;
#pragma unroll
    for (int l = 0; l < kCarryMaxLevels; ++l) same = same & (r.box[l] == g_want[l]);
    if (!same) atomicAdd(&g_bad, 1);
    if (threadIdx.x == 0 && role == 0) {
      unsigned long long* const m = g_marks + (static_cast<std::size_t>(pair) * kMostCtas + blockIdx.x) * kStamps;
      m[0] = entry;
      m[1] = prologued;
      m[2] = ready;
    }
  };
  ce::roles(a, body);
}

//: THE LAUNCH'S OWN COST: a kernel of the planning launch's grid, threads and shared bytes that does nothing, launched as the planning launch is (its
//: attribute set, cooperative)
__global__ __launch_bounds__(cp::kThreads, 1) void idle() {}

cudaError_t launch_idle(int ctas, cudaStream_t stream) {
  const int bytes = static_cast<int>(cp::Smem<Bt>::bytes);
  const cudaError_t set = cudaFuncSetAttribute(idle, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (set != cudaSuccess) return set;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(ctas));
  config.blockDim = dim3(cp::kThreads);
  config.dynamicSmemBytes = static_cast<std::size_t>(bytes);
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, idle);
}

//: a cell of the desk model's (as carry_carve's): a sparse level-side a mask with 4 live digits of its width a token on average (the density byte
//: 1024 / w - 1), a dense one none (255); `inner` the level the most parties read dense, a tie the later
struct Named {
  const char* name;
  int levels;
  int width_bits[kCarryMaxLevels];
  int inner;
  int masked[kPlanSides];
  //: each row's masked levels and its density bytes: read head `g`'s row `g`, the write side's `heads`
  int rows_masked[kPlanRows];
  std::uint8_t density[kPlanRows * kCarryMaxLevels];
  int heads;
  std::int64_t tokens;
  int dv;
};

Named cell_of(const char* name, std::initializer_list<int> widths, const char* write, const char* read, int heads,
              std::int64_t tokens, int dv) {
  Named n{name, static_cast<int>(widths.size()), {}, 0, {0, 0}, {}, {}, heads, tokens, dv};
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
  for (int row = 0; row <= heads; ++row) {
    const int side = row < heads ? kPlanRead : kPlanWrite;
    n.rows_masked[row] = n.masked[side];
    for (int k = 0; k < n.levels; ++k) {
      const int w = 1 << n.width_bits[k];
      n.density[row * n.levels + k] = static_cast<std::uint8_t>((n.masked[side] >> k & 1) != 0 ? 1024 / w - 1 : 255);
    }
  }
  return n;
}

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

//: THE CALL'S MASKS on the host and the card: each masked (row, level)'s int32 [1, 1, ceil(T / 32), width] (one write head), a bit a (token, digit) live
//: at the density's share, at `row * 4 + level`
struct Masks {
  std::vector<std::vector<std::uint32_t>> host;
  std::vector<std::uint32_t*> device;
  const std::uint32_t* rows[kPlanRows][kCarryMaxLevels] = {};
};

Masks masks_of(const Named& n) {
  Masks m;
  std::mt19937 rng(0x5eedu);
  const std::int64_t words = (n.tokens + 31) / 32;
  m.host.resize(kPlanRows * kCarryMaxLevels);
  m.device.assign(kPlanRows * kCarryMaxLevels, nullptr);
  for (int s = 0; s < (n.heads + 1) * kCarryMaxLevels; ++s) {
    const int row = s / kCarryMaxLevels, level = s % kCarryMaxLevels;
    if (level >= n.levels || (n.rows_masked[row] >> level & 1) == 0) continue;
    const int width = 1 << n.width_bits[level];
    const double p = (n.density[row * n.levels + level] + 1) / 256.0;
    std::bernoulli_distribution live(p);
    std::vector<std::uint32_t>& h = m.host[static_cast<std::size_t>(s)];
    h.assign(static_cast<std::size_t>(words * width), 0u);
    for (std::size_t i = 0; i < h.size(); ++i) {
      for (int b = 0; b < 32; ++b) h[i] |= live(rng) ? 1u << b : 0u;
    }
    LAB_CHECK(cudaMalloc(&m.device[static_cast<std::size_t>(s)], h.size() * 4));
    LAB_CHECK(cudaMemcpy(m.device[static_cast<std::size_t>(s)], h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    m.rows[row][level] = m.device[static_cast<std::size_t>(s)];
  }
  return m;
}

//: the host's search of a cell: the same header's, on the cell the device builds from the same bytes
CarrySolve host_search(const Named& n) {
  const CarryCell c = carry_plan_cell(n.levels, n.width_bits, n.inner, n.rows_masked, n.density, n.heads, n.tokens, n.dv,
                                      carry_leaf_budget(n.dv));
  const CarryRates rates = carry_card_rates();
  const CarryForm form = carry_ruled_form(c.budget, CarryMask::kLevelPass);
  const CarryDirect direct{&c, &rates, &form};
  return carry_search(c, rates, form, direct, nullptr, nullptr, nullptr);
}

//: every range word of the workspace against the host's OR of the masks at the record's tiles, a read batch-head its read head's mask's (one write head);
//: the words past the masks' token words zero
long long range_misses(const Named& n, const Masks& m, const cp::Args& a, const std::vector<std::uint8_t>& ws, const CarryPlan& plan) {
  long long bad = 0;
  const std::int64_t words = (n.tokens + 31) / 32, heads[kPlanSides] = {n.heads, 1};
  for (int s = 0; s < kPlanLevelSides; ++s) {
    if (a.layout.region[s] < 0) continue;
    const int side = s / kCarryMaxLevels, level = s % kCarryMaxLevels, width = 1 << n.width_bits[level];
    const int extent = side == kPlanRead ? plan.read_tile[level] : plan.fold_tile[level], ranges = width / extent;
    const auto* const out = reinterpret_cast<const std::uint32_t*>(ws.data() + a.layout.region[s]);
    for (std::int64_t head = 0; head < heads[side]; ++head) {
      const int row = side == kPlanRead ? static_cast<int>(head) : n.heads;
      const std::vector<std::uint32_t>& h = m.host[static_cast<std::size_t>(row * kCarryMaxLevels + level)];
      for (int r = 0; r < ranges; ++r) {
        for (std::int64_t w = 0; w < a.layout.words; ++w) {
          std::uint32_t want = 0;
          for (int d = r * extent; w < words && d < (r + 1) * extent; ++d) want |= h[static_cast<std::size_t>(w * width + d)];
          bad += out[carry_range_word(a.layout.words, ranges, head, r, w)] != want;
        }
      }
    }
  }
  return bad;
}

//: THE CARRY'S GRID of a cell: the box's CTAs a write head (the state's leaves over the leaf budget's) times the value slices (one: d_v is the channel share)
int carry_ctas(const Named& n) {
  std::int64_t leaves = 1;
  for (int l = 0; l < n.levels; ++l) leaves <<= n.width_bits[l];
  const std::int64_t box = std::min<std::int64_t>(leaves, carry_leaf_budget(n.dv));
  return static_cast<int>(std::min<std::int64_t>(leaves / box, kMostCtas));
}

double median(std::vector<double> v) { return lab::Samples{std::move(v)}.median(); }

}  // namespace carry_plan_lab

int main(int argc, char** argv) {
  using namespace carry_plan_lab;
  lab::Bench b(argc, argv);
  const std::string plan = "carry_plan_kernel<", stub = "carry_plan_lab::carry\\(";
  //: every CTA of the plan lets the carry launch once, the carry's every role waits once
  b.expect(plan, "PREEXIT", ">=", 1);
  b.expect(stub, "ACQBULK", ">=", 1);
  //: the writers' spin on the search's flag: the load is the wait
  b.expect(plan, "LOAD_IN_TRIP", "<=", 1);
  b.expect(plan, "LOCAL_MEMORY_USED", "<=", 0);
  b.expect(stub, "HGMMA", "==", 0);
  b.exempt(plan, "the planning launch: a search and the range words, no step");
  b.exempt(stub, "the carry's entry with a stub body: no step yet");
  b.exempt("carry_plan_lab::idle\\(", "the launch's own cost: a kernel that does nothing");
  if (b.expect_only) return 0;
  const int smem = cp::part_bytes<Bt>();
  cudaStream_t stream;
  LAB_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  unsigned long long* marks = nullptr;
  LAB_CHECK(cudaMalloc(&marks, sizeof(unsigned long long) * kPairs * kMostCtas * kStamps));
  LAB_CHECK(cudaMemcpyToSymbol(g_marks, &marks, sizeof marks));
  const std::vector<Named> all = cells();
  for (std::size_t c = 0; c < all.size(); ++c) {
    const Named& n = all[c];
    //: the cell's masks, densities and workspaces are its own and kept: its timed rows are called by the timing session's
    //: server once `main` reaches `serve`
    Masks m = masks_of(n);
    std::uint8_t* density = nullptr;
    LAB_CHECK(cudaMalloc(&density, kPlanRows * kCarryMaxLevels));
    LAB_CHECK(cudaMemcpy(density, n.density, sizeof n.density, cudaMemcpyHostToDevice));
    const std::int64_t heads[kPlanSides] = {n.heads, 1};
    const CarrySolve want = host_search(n);
    const CarryPlanLayout layout = carry_plan_layout(n.levels, n.width_bits, n.masked, heads, n.tokens, kCarryCardWindow);
    std::vector<std::uint8_t*> ws(kPairs, nullptr);
    for (auto& w : ws) {
      LAB_CHECK(cudaMalloc(&w, static_cast<std::size_t>(layout.bytes)));
      LAB_CHECK(cudaMemset(w, 0, static_cast<std::size_t>(layout.bytes)));
    }
    LAB_CHECK(cudaMemcpyToSymbol(g_workspaces, ws.data(), sizeof(const std::uint8_t*) * kPairs));
    LAB_CHECK(cudaMemcpyToSymbol(g_want, want.box, sizeof(int) * kCarryMaxLevels));
    std::array<int, kCarryMaxLevels> box{};
    std::copy_n(want.box, kCarryMaxLevels, box.begin());
    const int defaults = cp::default_writers(b.sms, static_cast<int>(layout.items));
    //: THE PLANNING LAUNCH ALONE, at the default writers (the fewest items a writer, from the items) and at a quarter of the SMs (the tail's second
    //: point: more items a writer)
    for (const int writers : {defaults, std::min<int>(std::max(1, b.sms / 4), static_cast<int>(layout.items))}) {
      const cp::Args a = cp::args_of(n.levels, n.width_bits, n.inner, n.rows_masked, heads, n.heads, n.tokens, n.dv, kCarryCardWindow,
                                     writers, smem, m.rows);
      std::uint8_t* const first = ws[0];
      const auto planning = [a, density, first, stream] { LAB_CHECK(cp::launch<Bt>(a, density, first, stream)); };
      planning();
      LAB_CHECK(cudaStreamSynchronize(stream));
      std::vector<std::uint8_t> host(static_cast<std::size_t>(layout.bytes));
      LAB_CHECK(cudaMemcpy(host.data(), ws[0], host.size(), cudaMemcpyDeviceToHost));
      CarryPlan got{};
      std::copy_n(host.data(), sizeof got, reinterpret_cast<std::uint8_t*>(&got));
      const std::uint32_t* const flags = reinterpret_cast<const std::uint32_t*>(host.data() + kPlanReadyAt);
      const long long misses = range_misses(n, m, a, host, got);
      const std::string name = std::string(n.name) + ", the planning launch alone, " + std::to_string(a.writers) + " writers";
      b.check(name, carry_plan_is(got, want) && misses == 0 && flags[0] == 0 && flags[1] == 0,
              "the record the host's search's (its cycles within 1e-9), " + std::to_string(misses)
                  + " range words not the host's OR of the masks at its tiles, the flag words cleared");
      b.timed(name + ": its device span", "microseconds", planning, lab::Timing{.stream = stream});
      //: the same grid doing nothing: the launch's own share of the span
      const std::string idle = std::string(n.name) + ", the planning launch's grid idle, " + std::to_string(a.writers) + " writers";
      b.unchecked(idle, "the launch's own cost: its kernel does nothing, so there is nothing to check");
      b.timed(idle + ": its device span", "microseconds",
              [ctas = 1 + a.writers, stream] { LAB_CHECK(launch_idle(ctas, stream)); }, lab::Timing{.stream = stream});
    }
    //: THE PAIR, at the default writers, at the design cell and the longest search's (four levels of 16, sparse)
    if (c != 0 && c != 8) continue;
    const cp::Args a = cp::args_of(n.levels, n.width_bits, n.inner, n.rows_masked, heads, n.heads, n.tokens, n.dv, kCarryCardWindow,
                                   defaults, smem, m.rows);
    const int ctas = carry_ctas(n);
    std::vector<ce::CarryArgs> args(kPairs);
    for (int k = 0; k < kPairs; ++k) {
      args[k] = ce::CarryArgs{};
      args[k].workspace = ws[static_cast<std::size_t>(k)];
      args[k].layout = layout;
      args[k].tokens = n.tokens;
      args[k].levels = n.levels;
      args[k].dv = args[k].d_v = n.dv;
      args[k].slices = 1;
      args[k].write_heads = 1;
      args[k].read_heads = n.heads;
      args[k].cta_leaves = carry_leaf_budget(n.dv);
    }
    for (const bool alone : {false, true}) {
      for (const bool graphed : {false, true}) {
        for (const bool programmatic : {false, true}) {
          if (alone && programmatic) continue;
          const auto chain = [alone, programmatic, a, density, ws, args, ctas, stream] {
            for (int k = 0; k < kPairs; ++k) {
              if (!alone) LAB_CHECK(cp::launch<Bt>(a, density, ws[static_cast<std::size_t>(k)], stream));
              LAB_CHECK(ce::launch_dependent(carry, dim3(static_cast<unsigned>(ctas)), 0, stream, programmatic && !alone,
                                             args[static_cast<std::size_t>(k)]));
            }
          };
          cudaGraphExec_t exec = nullptr;
          if (graphed) {
            cudaGraph_t graph;
            LAB_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            chain();
            LAB_CHECK(cudaStreamEndCapture(stream, &graph));
            LAB_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            LAB_CHECK(cudaGraphDestroy(graph));
          }
          //: the chain, eager or its graph (kept for the timing session's server); before it, untimed, the cell's symbols the
          //: carry's check reads (another cell's rows set them) and its marks and count cleared
          const auto launch = [graphed, exec, chain, stream] {
            if (graphed) LAB_CHECK(cudaGraphLaunch(exec, stream));
            else chain();
          };
          const std::size_t mark_words = static_cast<std::size_t>(kPairs) * kMostCtas * kStamps;
          const auto reset = [ws, box, marks, mark_words] {
            LAB_CHECK(cudaMemcpyToSymbol(g_workspaces, ws.data(), sizeof(const std::uint8_t*) * kPairs));
            LAB_CHECK(cudaMemcpyToSymbol(g_want, box.data(), sizeof(int) * kCarryMaxLevels));
            const int zero = 0;
            LAB_CHECK(cudaMemcpyToSymbol(g_bad, &zero, sizeof zero));
            LAB_CHECK(cudaMemset(marks, 0, mark_words * sizeof(unsigned long long)));
          };
          lab::Samples prologue, wait;
          int bad = 0;
          std::vector<unsigned long long> got(mark_words);
          for (int r = -1; r < b.reps; ++r) {
            reset();
            LAB_CHECK(cudaStreamSynchronize(stream));
            launch();
            LAB_CHECK(cudaStreamSynchronize(stream));
            int seen = 0;
            LAB_CHECK(cudaMemcpyFromSymbol(&seen, g_bad, sizeof seen));
            bad += seen;
            LAB_CHECK(cudaMemcpy(got.data(), marks, got.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (r < 0) continue;
            std::vector<double> pro, wt;
            for (int k = 1; k < kPairs; ++k) {
              std::vector<double> p, w;
              for (int i = 0; i < ctas; ++i) {
                const unsigned long long* const s = got.data() + (static_cast<std::size_t>(k) * kMostCtas + i) * kStamps;
                bad += s[0] == 0 || s[1] == 0 || s[2] == 0;
                p.push_back(static_cast<double>(s[1] - s[0]));
                w.push_back(static_cast<double>(s[2] - s[1]));
              }
              pro.push_back(median(p));
              wt.push_back(median(w));
            }
            prologue.v.push_back(median(pro));
            wait.v.push_back(median(wt));
          }
          const std::string name = std::string(n.name) + (alone ? ", the carry alone, " : ", the pair, ")
                                   + (graphed ? "a graph" : "eager") + (programmatic ? ", programmatic" : ", plain");
          b.check(name, bad == 0, std::to_string(bad) + " carry threads that read another box than the host's search's, or stamps unwritten");
          b.timed(name + ": a pair's device span", "microseconds", launch, reset,
                  lab::Timing{.per = kPairs, .stream = stream});
          b.record(name + ": the carry's prologue", "nanoseconds", prologue);
          b.record(name + ": the carry's wait past its prologue", "nanoseconds", wait);
        }
      }
    }
  }
  return b.serve();
}
