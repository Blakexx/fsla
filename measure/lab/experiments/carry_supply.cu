// measure/lab/experiments/carry_supply.cu -- QUESTION: does the LIBRARY's light supply (carry/carry_supply.cuh) hand each consumer, in its order, every
// (tile, window)'s live tokens from the range words -- 64 a slot, each read head's in turn on the read side -- with their value lines in the rows form and
// their staged rows (the tile's bytes a level, the levels' scales) exactly, and what does a window cost a CTA with the other components built (the folds and the readout)?
// METHOD: the composed kernel (`carry_cta`) on the design cell's plan, written by the host: two levels of 256 digits, the box 32 x 16, the fold tile
// 4 x 16 (one block: the folds alternate the tiles), the read tile 32 x 4; one batch, one write head read by two read heads; the write side masked on
// level 0 and the read side on level 1, 4 live digits of 256 a token on average, the range words ORed on the host at the plan's tiles into the
// workspace at the plan's layout (no planning launch: the dependency wait returns at once). The kernel's tracer, on each consumer warpgroup's first
// thread, copies every slot it takes -- its word, its places, its staged rows and its value rows -- into a log for the first CTAs; the host walks the
// same schedule from the masks and the operands and compares every byte. ROWS: the checked call (4 windows, the log on), and the same call timed with
// the log off (256 windows), and its stamped twin (every warp's launch entry and exit), read by `lab trace`.
// TIMELINE: a supply warp a ring: a (tile, window)'s range words (a load a lane a masked level), the listing's scan, the places laid, then a slot's
// copies (8 lanes a value line, a lane a token's staged row), its word, 64 arrivals; the consumers wait, read the word, release.
// see docs/lab/carry_supply.md
#include <cstring>
#include <random>

#include "carry_harness.cuh"

namespace carry_supply {

namespace carry = fsla::carry::detail;
namespace ce = fsla::carry::entry;
namespace plan = fsla::plan;
using Bt = ::denseref::arch::BuildTag<::denseref::arch::Build{900}>;

constexpr int kLogged = 4, kMostSlots = 256;
constexpr int kEntry = 16 + 128 + carry::kSlotTokens * carry::kStagedRow + carry::kFoldValues;

//: THE TRACER: a consumer warpgroup's first thread copies each slot it takes into its log, for the first CTAs
//: the log, a device symbol so no role holds its address in a register
__device__ uint8_t* g_log;

template <bool LOG>
struct Log {
  //: stateless: a slot's entry is the consumer's count of slots it took before it, so the tracer holds no register across a role's loop
  __device__ __forceinline__ void slot(int role, int taken, const carry::SlotWord& word, uint32_t at) {
    if (!LOG || blockIdx.x >= kLogged || (threadIdx.x & 127) != 0 || taken >= kMostSlots) return;
    uint8_t* const out = g_log + ((static_cast<size_t>(blockIdx.x) * 3 + role) * kMostSlots + taken) * kEntry;
    reinterpret_cast<int*>(out)[0] = word.count;
    reinterpret_cast<int*>(out)[1] = word.last;
    //: a fold slot's list alone (its staged rows and value lines are what the fold's steps read: carry_fold's harness checks them through the image;
    //: a copy of their 27 KB in the fold's loop spills the fold's 184 registers), a read slot's places and staged rows
    if (role < carry::kFolds) {
      copy(out + 16, at + carry::kFoldListAt, 128);
    } else {
      copy(out + 16, at + carry::kReadPlacesAt, 128);
      copy(out + 144, at, carry::kSlotTokens * carry::kStagedRow);
    }
  }
  __device__ __forceinline__ void image(int, uint32_t) {}
  //: a span of shared memory to the log, a word at a time
  __device__ __forceinline__ static void copy(uint8_t* out, uint32_t from, int bytes) {
#pragma unroll 1
    for (int i = 0; i < bytes; i += 4) *reinterpret_cast<uint32_t*>(out + i) = ::denseref::ops::load_shared_u32(from + i);
  }
};

//: THE CTA through the carry's stamped harness (`carry_harness.cuh`): `LOG` copies the slots, `TRACE` marks every warp's launch entry and exit
template <bool LOG, bool TRACE>
__global__ void __launch_bounds__(ce::kThreads, 1) timed(const __grid_constant__ ce::CarryArgs a, long long* times) {
  Log<LOG> tr;
  carry_harness::cta<Bt, TRACE>(a, tr, times);
}

}  // namespace carry_supply

int main(int argc, char** argv) {
  using namespace carry_supply;
  lab::Bench b(argc, argv);
  for (const char* k : {"carry_supply::timed<\\(bool\\)0, \\(bool\\)0>\\(", "carry_supply::timed<\\(bool\\)1, \\(bool\\)0>\\(",
                        "carry_supply::timed<\\(bool\\)0, \\(bool\\)1>\\("}) {
    b.exempt(k, "the supply's part harness: the composed kernel, its consumers' steps the folds' (carry_fold's harness prices them)");
  }
  for (const char* k : {"carry_supply::timed<\\(bool\\)0, \\(bool\\)0>\\(", "carry_supply::timed<\\(bool\\)0, \\(bool\\)1>\\("}) {
    b.expect(k, "LOCAL_MEMORY_USED", "<=", 0);
    b.expect(k, "BSSY", "<=", 104);
    b.expect(k, "LOOP_CONVERGENCE", "<=", 182);
  }
  //: THE LOG: the checked row's tracer's copies inside the fold's loop spill the fold's registers there, so the checked row records no time; the
  //: timed row's build holds none
  b.expect("carry_supply::timed<\\(bool\\)1, \\(bool\\)0>\\(", "LOCAL_MEMORY_USED", "<=", 64);
  //: the folds' steps (built): a slot's issues under its count's exits and the block's switch
  b.expect("carry_supply::timed<\\(bool\\)1, \\(bool\\)0>\\(", "BSSY", "<=", 114);
  //: the log's writes to global memory from a fold thread's loop
  b.expect("carry_supply::timed<\\(bool\\)1, \\(bool\\)0>\\(", "STEP_GLOBAL", "<=", 3);
  //: the supply's loops on its data and the slots' waits, as the skeleton's (docs/lab/carry_skeleton.md), and the folds' slot loops (a slot's
  //: issues' count exits and the block's switch: carry_fold.md#steps)
  b.expect("carry_supply::timed<\\(bool\\)1, \\(bool\\)0>\\(", "LOOP_CONVERGENCE", "<=", 202);
  //: its traced row runs under `warpline run --stamps`
  b.traces();
  if (b.expect_only) return 0;
  unsigned long long* const trace_rows = carry_harness::rows(b);
  constexpr int kWidth = 256, kG = 2, kLevels = 2, kBits = 8;
  const int box[2] = {32, 16}, fold_tile[2] = {4, 16}, read_tile[2] = {32, 4};
  const int ctas = (kWidth / box[0]) * (kWidth / box[1]);
  //: a side's mask: the write side's on level 0, the read side's on level 1, each digit live with probability 4 / 256
  auto run_call = [&](int windows, bool logged, bool traced, const std::string& name) {
    const int tokens = windows * 1024, words = tokens / 32;
    std::mt19937 rng(20261129);
    std::vector<uint32_t> wmask(static_cast<size_t>(words) * kWidth, 0), rmask(static_cast<size_t>(kG) * words * kWidth, 0);
    for (int t = 0; t < tokens; ++t) {
      for (int d = 0; d < kWidth; ++d) {
        if (rng() % 64 == 0) wmask[static_cast<size_t>(t / 32) * kWidth + d] |= 1u << (t % 32);
        for (int g = 0; g < kG; ++g)
          if (rng() % 64 == 0) rmask[(static_cast<size_t>(g) * words + t / 32) * kWidth + d] |= 1u << (t % 32);
      }
    }
    //: the operands: random bytes a level-side row, random scales, random value lines
    std::vector<uint8_t> rows[2][2];
    std::vector<float> scales[2][2];
    const int heads[2] = {kG, 1};
    for (int s = 0; s < 2; ++s)
      for (int l = 0; l < kLevels; ++l) {
        rows[s][l].resize(static_cast<size_t>(tokens) * heads[s] * kWidth);
        for (auto& v : rows[s][l]) v = static_cast<uint8_t>(rng());
        scales[s][l].resize(static_cast<size_t>(tokens) * heads[s]);
        for (auto& v : scales[s][l]) v = static_cast<float>(rng() % 1000) / 7.0f;
      }
    std::vector<uint8_t> values(static_cast<size_t>(tokens) * 128);
    for (auto& v : values) v = static_cast<uint8_t>(rng());
    //: the workspace: the record and the range words at the plan's tiles
    int width_bits[4] = {kBits, kBits, 0, 0};
    const int masked[2] = {0b10, 0b01};
    const std::int64_t hs[2] = {kG, 1};
    const plan::CarryPlanLayout layout = plan::carry_plan_layout(kLevels, width_bits, masked, hs, tokens, 1024);
    std::vector<uint8_t> ws(static_cast<size_t>(layout.bytes), 0);
    plan::CarryPlan rec{};
    rec.levels = kLevels;
    rec.read_heads = kG;
    for (int l = 0; l < 4; ++l) rec.box[l] = rec.fold_box[l] = rec.fold_tile[l] = rec.read_tile[l] = 1;
    for (int l = 0; l < 2; ++l) rec.box[l] = box[l], rec.fold_tile[l] = fold_tile[l], rec.read_tile[l] = read_tile[l];
    std::memcpy(ws.data(), &rec, sizeof(rec));
    auto range_word = [&](int side, int head, int extent, int range, int word) {
      uint32_t w = 0;
      for (int d = range * extent; d < (range + 1) * extent; ++d)
        w |= side == 1 ? wmask[static_cast<size_t>(word) * kWidth + d] : rmask[(static_cast<size_t>(head) * words + word) * kWidth + d];
      return w;
    };
    for (int side = 0; side < 2; ++side) {
      const int level = side == 1 ? 0 : 1, extent = side == 1 ? fold_tile[0] : read_tile[1];
      auto* const out = reinterpret_cast<uint32_t*>(ws.data() + layout.region[side * 4 + level]);
      for (int h = 0; h < heads[side]; ++h)
        for (int r = 0; r < kWidth / extent; ++r)
          for (int w = 0; w < layout.words; ++w)
            out[plan::carry_range_word(layout.words, kWidth / extent, h, r, w)] = w < words ? range_word(side, h, extent, r, w) : 0;
    }
    void *dws, *dvalues, *dlog = nullptr;
    void* drows[2][2];
    void* dscales[2][2];
    LAB_CHECK(cudaMalloc(&dws, ws.size()));
    LAB_CHECK(cudaMemcpy(dws, ws.data(), ws.size(), cudaMemcpyHostToDevice));
    LAB_CHECK(cudaMalloc(&dvalues, values.size()));
    LAB_CHECK(cudaMemcpy(dvalues, values.data(), values.size(), cudaMemcpyHostToDevice));
    ce::CarryArgs a{};
    for (int s = 0; s < 2; ++s)
      for (int l = 0; l < kLevels; ++l) {
        //: the bundle's rows tile-major, as the supply reads them
        const std::vector<uint8_t> tiled = carry_harness::tile_major(rows[s][l], tokens, heads[s], kWidth);
        LAB_CHECK(cudaMalloc(&drows[s][l], tiled.size()));
        LAB_CHECK(cudaMemcpy(drows[s][l], tiled.data(), tiled.size(), cudaMemcpyHostToDevice));
        LAB_CHECK(cudaMalloc(&dscales[s][l], scales[s][l].size() * 4));
        //: the bundle's scales head-major, as the supply reads them
        const std::vector<float> held = carry_harness::head_major(scales[s][l], tokens, heads[s]);
        LAB_CHECK(cudaMemcpy(dscales[s][l], held.data(), held.size() * 4, cudaMemcpyHostToDevice));
        a.rows[s][l] = static_cast<const uint8_t*>(drows[s][l]);
        a.scales[s][l] = static_cast<const float*>(dscales[s][l]);
      }
    a.workspace = static_cast<const uint8_t*>(dws);
    a.layout = layout;
    a.values = static_cast<const __nv_bfloat16*>(dvalues);
    a.tokens = tokens;
    a.windows = windows;
    a.write_heads = 1, a.read_heads = kG, a.group = kG;
    a.d_v = a.dv = 64, a.slices = 1;
    a.levels = kLevels;
    a.width_bits[0] = a.width_bits[1] = kBits;
    //: the readout's output lines (its adds land there; this row reads none of them)
    void *dnum, *dden;
    LAB_CHECK(cudaMalloc(&dnum, static_cast<size_t>(tokens) * kG * 64 * 4));
    LAB_CHECK(cudaMalloc(&dden, static_cast<size_t>(tokens) * kG * 4));
    a.num = static_cast<float*>(dnum);
    a.den = static_cast<float*>(dden);
    const size_t log_bytes = static_cast<size_t>(kLogged) * 3 * kMostSlots * kEntry;
    LAB_CHECK(cudaMalloc(&dlog, logged ? log_bytes : 16));
    const int bytes = static_cast<int>(carry::Smem<Bt>::bytes);
    auto k = logged ? timed<true, false> : traced ? timed<false, true> : timed<false, false>;
    LAB_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const dim3 grid(static_cast<unsigned>(std::min(ctas, b.sms)));
    LAB_CHECK(cudaMemcpyToSymbol(g_log, &dlog, sizeof(dlog)));
    k<<<grid, ce::kThreads, bytes>>>(a, b.times);
    LAB_CHECK(cudaDeviceSynchronize());
    if (logged) {
      std::vector<uint8_t> log(log_bytes);
      LAB_CHECK(cudaMemcpy(log.data(), dlog, log_bytes, cudaMemcpyDeviceToHost));
      long long wrong = 0, slots = 0;
      //: THE HOST'S SCHEDULE: a CTA's box from its index, a role's tiles a window, a tile's live tokens of each read head in turn, 64 a slot
      for (int cta = 0; cta < kLogged; ++cta) {
        const int first[2] = {(cta / (kWidth / box[1])) * box[0], (cta % (kWidth / box[1])) * box[1]};
        for (int role = 0; role < 3; ++role) {
          const bool fold = role < 2;
          const int* t = fold ? fold_tile : read_tile;
          const int grid1 = box[1] / t[1], tiles = (box[0] / t[0]) * grid1;
          int taken = 0;
          for (int w = 0; w < windows; ++w)
            for (int tile = fold ? role : 0; tile < tiles; tile += fold ? 2 : 1) {
              const int o0 = first[0] + (tile / grid1) * t[0], o1 = first[1] + (tile % grid1) * t[1];
              std::vector<int> list;
              for (int g = 0; g < (fold ? 1 : kG); ++g)
                for (int tok = 0; tok < 1024; ++tok) {
                  const int word = w * 32 + tok / 32;
                  const uint32_t live = fold ? range_word(1, 0, t[0], o0 / t[0], word) : range_word(0, g, t[1], o1 / t[1], word);
                  if (live >> (tok % 32) & 1) list.push_back(tok | g << 10);
                }
              const int n = static_cast<int>(list.size());
              for (int at = 0; at == 0 || at < n; at += 64, ++taken) {
                if (taken >= kMostSlots) continue;
                const uint8_t* e = log.data() + ((static_cast<size_t>(cta) * 3 + role) * kMostSlots + taken) * kEntry;
                const int count = std::min(64, n - at);
                const bool last = at + 64 >= n;
                wrong += reinterpret_cast<const int*>(e)[0] != count || (reinterpret_cast<const int*>(e)[1] != 0) != last;
                ++slots;
                //: a read slot's pad places' scales zero: past the count to the next 32
                for (int p = count; !fold && p < (count + 31) / 32 * 32; ++p) {
                  const uint8_t* srow = e + 144 + static_cast<size_t>(p) * carry::kStagedRow;
                  for (int l = 0; l < 2; ++l) wrong += reinterpret_cast<const uint32_t*>(srow + carry::kStagedScalesAt)[l] != 0;
                }
                for (int p = 0; p < count; ++p) {
                  const int place = list[at + p], tok = place & 1023, g = place >> 10;
                  wrong += reinterpret_cast<const uint16_t*>(e + 16)[p] != place;
                  if (fold) continue;
                  const size_t token = static_cast<size_t>(w) * 1024 + tok;
                  const size_t row = token * heads[0] + g;
                  //: the staged row: the read tile 32 x 4 (level 0's 32 bytes at 0, level 1's word at 32)
                  const uint8_t* srow = e + 144 + static_cast<size_t>(p) * carry::kStagedRow;
                  for (int d = 0; d < t[0]; ++d) wrong += srow[d] != rows[0][0][row * kWidth + o0 + d];
                  for (int d = 0; d < t[1]; ++d) wrong += srow[32 + d] != rows[0][1][row * kWidth + o1 + d];
                  for (int l = 0; l < 2; ++l) wrong += std::memcmp(srow + carry::kStagedScalesAt + 4 * l, &scales[0][l][row], 4) != 0;
                }
              }
            }
          wrong += taken > kMostSlots;
        }
      }
      b.check(name, wrong == 0, std::to_string(wrong) + " mismatches over " + std::to_string(slots) + " slots of the first " + std::to_string(kLogged) + " CTAs");
    } else {
      b.unchecked(name, "the checked row's call at 256 windows with the log off: its slots are the checked schedule's");
    }
    //: a time only of the log-off build (the logged one holds a frame: KERNEL_STANDARDS section 26.2)
    if (logged) return;
    const lab::Samples cycles = b.variant([&] { k<<<grid, ce::kThreads, bytes>>>(a, b.times); },
                                          [&] { return b.span(ce::kThreads / 32, static_cast<int>(grid.x)) / windows; });
    b.record(name, "cycles a window a CTA", cycles);
    if (traced) carry_harness::trace(b, name, trace_rows, static_cast<int>(grid.x));
  };
  run_call(4, true, false, "the design cell, two read heads, the slots logged and checked");
  run_call(256, false, false, "the same call, the log off");
  run_call(256, false, true, "the same call, the log off, the launch's two edges stamped");
  return 0;
}
