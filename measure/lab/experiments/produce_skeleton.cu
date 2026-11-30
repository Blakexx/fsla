// measure/lab/experiments/produce_skeleton.cu -- QUESTION: does the LIBRARY's producer -- its grid, roles, ring, job
// table, projection, solve, format, masks, gain, values and tickets -- write every output right for every routing of
// the test matrix, and where does a launch's time go at the design's cell?
// METHOD: this file compiles the library's device code (`produce/produce.cuh`, `produce/solve.cuh`) into one kernel a
// (lo plane, CTAs an SM, trace) variant: the library holds the CTA, the lab its launch, over hashed inputs (x, route_W
// with the gain's column, route_bias, gain_bias, v_W) read by the plan's tensor maps. THE CHECK: every output and a
// guard past each filled with a sentinel, then the launch, twice (the tickets and their sums must leave themselves
// zero), against the host's double logits and exact sorted solve: every scale within 1e-3 (write level 0's carrying
// the gain), each digit within one of rint(255 level / max), the lo byte's rebuilt level within 1e-3, each mask bit its
// digit's nonzero, the pad tokens and digits zero, the values within a bf16 step, the gain plane, the growth within
// 5e-3, each density byte from its mask's bits, every guard the sentinel -- for the five routings of
// `tests/integration/test_production_levels.py` at both alphas, at two shapes (3 sequences of 40 tokens, 2 write heads,
// hidden 96; 2 of 300, 3 write heads, hidden 64), every token; and at the cell every 61st token. ROWS at the cell
// (`layer-alt-entmax1.5-256x256-T65536-h4`: B 1, T 65,536, H_w 4, G 1, hidden 256, d_v 64): the launch; the launch at
// hidden 0 (no ring stage); each beside its twin with every warp's phases stamped (two CTAs' timelines); the launch
// with the lo plane. One CTA an SM: at two, its 384 threads' share of the register file leaves a math thread under the
// solve's registers.
// TIMELINE: the loader's trip a stage: its slot's EMPTY edge, the stated bytes and the stage's tensor copies (write
// level 0's with the gain's box); a math warpgroup's trip a stage: the FULL edge, the fence, each k16 slice's
// 64-column steps, the commit, write level 0's gain part on the CUDA cores, the previous stage's wait and every
// thread's EMPTY arrival; a level job's bias, pads, solve, then its format and mask (digits by FFMA, a quad's line
// words by two shuffles, the ballots), write level 0's gain, and its scales; the value job's values and growth; the
// CTA's end its tickets.
// Live: the ring's parities, the steps' two descriptors, a share's addresses, the solve's accumulators and its working
// set, a job's line words.
// see docs/internals/tools/lab.md#produce-skeleton
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "lab.cuh"
#include "produce/produce.cuh"

namespace produce_skeleton {

namespace pk = fsla::produce::detail;
using Bt = ::denseref::arch::BuildTag<::denseref::arch::Build{900}>;
constexpr int kWarps = pk::kThreads / 32;
//: a phase's site in a warp's timeline: above every barrier's
constexpr uint32_t kPhases = 0xc000u;

//: THE KERNEL'S TRACER AS WARPLINE'S STAMPS: a ring barrier's site is its number, a phase's `kPhases` on
template <bool ON>
struct Stamps {
  lab::Trace<ON> row;

  __device__ __forceinline__ void wait_begin(int id) {
    row.stamp(warpline::kWaitBegin, static_cast<uint32_t>(id));
  }

  __device__ __forceinline__ void wait_end(int id) {
    row.stamp(warpline::kWaitEnd, static_cast<uint32_t>(id));
  }

  __device__ __forceinline__ void arrive(int id) {
    row.stamp(warpline::kArrive, static_cast<uint32_t>(id));
  }

  __device__ __forceinline__ void phase(int site) {
    row.mark(warpline::kPhaseBegin, kPhases + static_cast<uint32_t>(site));
  }
};

//: the bytes a launch reserves: the ring's stages on the card and the swizzle atom's slack
template <int CTAS>
constexpr int kReserved = pk::kReserved<Bt, CTAS>;

//: THE KERNEL: the library's CTA, `CTAS` an SM, through warpline's stamps where `TRACE` (the library holds the CTA, the
//: lab its launch, until the op launches it)
template <int LO, int CTAS, int TRACE>
__global__ void __launch_bounds__(pk::kThreads, CTAS) skeleton(const __grid_constant__ pk::Plan p,
                                                               unsigned long long* rows) {
  Stamps<TRACE != 0> tr;
  tr.row.bind(rows);
  pk::produce_cta<Bt, CTAS, LO != 0>(p, tr);
  tr.row.close(0);
}

//: a read entry: tied to the write side's level, or its own activation
constexpr int kTied = -1;

//: A ROUTING: the levels' widths, the write side's activations, each read head's entries
struct Routing {
  const char* name;
  std::vector<int> widths, write;
  std::vector<std::vector<int>> read;
};

//: `_routings(alpha)` of tests/integration/test_production_levels.py, `e` the alpha's entmax
std::vector<Routing> routings(int e) {
  const int s = pk::kSoftmax;
  return {
      {"tied", {4, 5}, {e, s}, {{kTied, s}}},
      {"mixed_per_level", {3, 5}, {s, e}, {{e, s}}},
      {"dense_only", {4}, {s}, {{s}}},
      {"both_sparse", {4, 5}, {e, s}, {{e, s}}},
      {"grouped", {4, 5}, {e, s}, {{kTied, e}, {s, s}, {e, kTied}}},
  };
}

//: A SHAPE: sequences, tokens, write heads, hidden, value channels
struct Shape {
  int batch, tokens, write_heads, hidden, d_v;
};

//: THE CELL: `layer-alt-entmax1.5-256x256-T65536-h4` (@fsla_cells), d_v its hidden over its heads
const Routing kCell{
    "the cell", {256, 256}, {pk::kEntmax15, pk::kSoftmax}, {{pk::kSoftmax, pk::kEntmax15}}};
constexpr Shape kCellShape{1, 65536, 4, 256, 64};

//: THE INPUTS of a plan: `x` [B, T, hidden], `route_W` [H_w, C + 1, hidden] (the routing columns, then the gain's),
//: `route_bias` [H_w, C] (the routing columns'), `gain_bias` [H_w] and `v_W` [H_w d_v, hidden], bf16 operands drawn
//: so a level row's logits spread over a few units; each element a hash of its index
struct Inputs {
  std::vector<__nv_bfloat16> x, w, v;
  std::vector<float> bias, gain_bias;
  int columns = 0;
  __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dv = nullptr;
  float *dbias = nullptr, *dgain_bias = nullptr;

  ~Inputs() {
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dv);
    cudaFree(dbias);
    cudaFree(dgain_bias);
  }
};

//: a hash of `i` in [-1, 1)
inline float unit(unsigned long long i) {
  i = (i + 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
  i ^= i >> 31;
  i *= 0x94D049BB133111EBull;
  i ^= i >> 29;
  return static_cast<float>(static_cast<double>(i >> 11) / 4503599627370496.0 - 1.0);
}

//: the inputs at a shape, `columns` the routing's projection columns a write head
void inputs_of(const Shape& sh, int columns, Inputs& in) {
  in.columns = columns;
  const size_t tokens = static_cast<size_t>(sh.batch) * sh.tokens;
  const int hidden = sh.hidden > 0 ? sh.hidden : 8;
  in.x.resize(tokens * hidden);
  in.w.resize(static_cast<size_t>(sh.write_heads) * (columns + 1) * hidden);
  in.v.resize(static_cast<size_t>(sh.write_heads) * sh.d_v * hidden);
  in.bias.resize(static_cast<size_t>(sh.write_heads) * columns);
  in.gain_bias.resize(sh.write_heads);
  //: a logit is hidden products of x in [-2, 2) and a weight in [-3, 3) / sqrt(hidden): about two units' spread
  const float spread = 3.0f / std::sqrt(static_cast<float>(hidden));
  for (size_t i = 0; i < in.x.size(); ++i) in.x[i] = __float2bfloat16(2.0f * unit(i));
  for (size_t i = 0; i < in.w.size(); ++i) in.w[i] = __float2bfloat16(spread * unit(i + (1ull << 40)));
  for (size_t i = 0; i < in.v.size(); ++i) in.v[i] = __float2bfloat16(spread * unit(i + (1ull << 42)));
  for (size_t i = 0; i < in.bias.size(); ++i) in.bias[i] = 0.5f * unit(i + (1ull << 41));
  for (size_t i = 0; i < in.gain_bias.size(); ++i) in.gain_bias[i] = unit(i + (1ull << 43));
  const auto up = [](auto& host, auto*& dev) {
    LAB_CHECK(cudaMalloc(&dev, host.size() * sizeof(host[0])));
    LAB_CHECK(cudaMemcpy(dev, host.data(), host.size() * sizeof(host[0]), cudaMemcpyHostToDevice));
  };
  up(in.x, in.dx);
  up(in.w, in.dw);
  up(in.v, in.dv);
  up(in.bias, in.dbias);
  up(in.gain_bias, in.dgain_bias);
}

//: THE PLAN'S TENSOR MAPS over the inputs: `x` {hidden, T, B} in boxes {64, 128, 1}, `route_W` {hidden, C, H_w} in
//: boxes {64, 64, 1} and {64, 16, 1}, bf16, 128-byte swizzled, past every edge zeros
void maps_of(const Shape& sh, const Inputs& in, lab::TensorMapEncode encode, pk::Plan& p) {
  static_assert(sizeof(CUtensorMap) == sizeof(pk::Map), "the plan's map is the driver's");
  const cuuint64_t hidden = static_cast<cuuint64_t>(sh.hidden > 0 ? sh.hidden : 8);
  const auto map = [&](pk::Map& m, void* at, cuuint64_t rows, cuuint64_t outer, cuuint32_t box) {
    const cuuint64_t dims[3] = {hidden, rows, outer}, strides[2] = {hidden * 2, rows * hidden * 2};
    const cuuint32_t boxes[3] = {64, box, 1}, steps[3] = {1, 1, 1};
    if (encode(reinterpret_cast<CUtensorMap*>(&m), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, at, dims, strides, boxes,
               steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
      std::fprintf(stderr, "produce_skeleton: cuTensorMapEncodeTiled refused a map\n");
      std::exit(2);
    }
  };
  map(p.x, in.dx, static_cast<cuuint64_t>(sh.tokens), static_cast<cuuint64_t>(sh.batch), pk::kTileTokens);
  const cuuint64_t columns = static_cast<cuuint64_t>(in.columns + 1), heads = static_cast<cuuint64_t>(sh.write_heads);
  map(p.weights, in.dw, columns, heads, pk::kWideBox);
  map(p.weights16, in.dw, columns, heads, pk::kNarrowBox);
  map(p.values_w, in.dv, static_cast<cuuint64_t>(sh.d_v), heads, pk::kNarrowBox);
  p.route_bias = in.dbias;
  p.bias_columns = in.columns;
  p.gain_column = in.columns;
  p.gain_bias = in.dgain_bias;
}

//: A ROW'S LEVEL, exactly: `z` its logits, the activation's level of each (in place) and its max returned
double solve_row(std::vector<double>& z, int activation) {
  const int n = static_cast<int>(z.size());
  const double top = *std::max_element(z.begin(), z.end());
  if (activation == pk::kSoftmax) {
    double sum = 0.0;
    for (double& v : z) sum += (v = std::exp(v - top));
    for (double& v : z) v /= sum;
    return 1.0 / sum;
  }
  std::vector<double> s(z);
  std::sort(s.begin(), s.end(), std::greater<double>());
  double P = 0.0, Q = 0.0, tau = s[0] - 1.0;
  for (int k = 1; k <= n; ++k) {
    P += s[k - 1];
    Q += s[k - 1] * s[k - 1];
    double t;
    if (activation == pk::kEntmax2) {
      t = (P - 1.0) / k;
    } else {
      const double disc = P * P - k * (Q - 4.0);
      if (disc < 0.0) break;
      t = (P - std::sqrt(disc)) / k;
    }
    if (t >= s[k - 1]) break;
    tau = t;
  }
  for (double& v : z) {
    const double r = std::max(v - tau, 0.0);
    v = activation == pk::kEntmax2 ? r : 0.25 * r * r;
  }
  return activation == pk::kEntmax2 ? top - tau : 0.25 * (top - tau) * (top - tau);
}

//: the host's dot product of token `t` of sequence `b` with the bf16 row `row` of `hidden` values
double dot(const Shape& sh, const Inputs& in, int b, int t, const __nv_bfloat16* row) {
  const __nv_bfloat16* xt = in.x.data() + (static_cast<size_t>(b) * sh.tokens + t) * std::max(sh.hidden, 8);
  double acc = 0.0;
  for (int k = 0; k < sh.hidden; ++k) acc += static_cast<double>(__bfloat162float(xt[k])) * __bfloat162float(row[k]);
  return acc;
}

//: THE HOST'S SCALE of token `t` of sequence `b`, write head `w`, for the level job `job` of the plan
float reference_scale(const pk::Plan& p, const Shape& sh, const Inputs& in, int b, int t, int w, const pk::Job& job,
                      std::vector<double>* levels = nullptr) {
  const int width = p.widths[job.level];
  std::vector<double> local(width);
  std::vector<double>& z = levels ? *levels : local;
  z.assign(width, 0.0);
  for (int c = 0; c < width; ++c) {
    const size_t col = static_cast<size_t>(w) * (in.columns + 1) + job.column + c;
    z[c] = in.bias[static_cast<size_t>(w) * in.columns + job.column + c]
           + dot(sh, in, b, t, in.w.data() + col * std::max(sh.hidden, 8));
  }
  return static_cast<float>(solve_row(z, job.activation));
}

//: THE HOST'S GAIN of token `t` of sequence `b`, write head `w`: softplus of its gain column and `gain_bias`
float reference_gain(const Shape& sh, const Inputs& in, int b, int t, int w) {
  const size_t col = static_cast<size_t>(w) * (in.columns + 1) + in.columns;
  const double y = in.gain_bias[w] + dot(sh, in, b, t, in.w.data() + col * std::max(sh.hidden, 8));
  return static_cast<float>(std::max(y, 0.0) + std::log1p(std::exp(-std::fabs(y))));
}

constexpr uint8_t kSentinel = 0xA5;
constexpr size_t kGuard = 256;

//: ONE BUFFER: its device bytes (and a guard past them)
struct Buffer {
  uint8_t* at = nullptr;
  size_t bytes = 0;
};

//: THE OUTPUTS of a plan and their checks: the outputs filled with the sentinel before every launch, the workspace zero
struct Outputs {
  std::vector<Buffer> planes, workspace;
  //: a plane's expected elements (fp32, or bf16 where `halves`), NaN where unchecked, each within `tolerance` of it
  //: relatively; none: every byte zero
  std::vector<std::vector<float>> expect;
  std::vector<float> tolerance;
  std::vector<bool> halves, custom;
  Buffer density;
  pk::Plan plan{};

  static Buffer make(size_t bytes) {
    Buffer b;
    b.bytes = bytes;
    LAB_CHECK(cudaMalloc(&b.at, bytes + kGuard));
    return b;
  }

  uint8_t* output(size_t bytes) {
    planes.push_back(make(bytes));
    expect.emplace_back();
    tolerance.push_back(0.0f);
    halves.push_back(false);
    custom.push_back(false);
    return planes.back().at;
  }

  //: a plane `check_format` reads (the rows, the lo plane, the masks): `wrong` reads its guard alone
  uint8_t* formatted(size_t bytes) {
    uint8_t* const at = output(bytes);
    custom.back() = true;
    return at;
  }

  //: a plane of fp32 (or bf16) elements each checked against the host's within `tol` (NaN: not checked)
  float* scales(size_t elements, float tol = 1e-3f, bool half = false) {
    planes.push_back(make(elements * (half ? 2 : 4)));
    expect.emplace_back(elements, std::nanf(""));
    tolerance.push_back(tol);
    halves.push_back(half);
    custom.push_back(false);
    return reinterpret_cast<float*>(planes.back().at);
  }

  std::vector<float>& of(const void* at) {
    for (size_t k = 0; k < planes.size(); ++k)
      if (planes[k].at == static_cast<const uint8_t*>(at)) return expect[k];
    std::fprintf(stderr, "produce_skeleton: a plane the outputs do not hold\n");
    std::exit(2);
  }

  uint8_t* zeroed(size_t bytes) {
    workspace.push_back(make(bytes));
    LAB_CHECK(cudaMemset(workspace.back().at, 0, bytes));
    return workspace.back().at;
  }

  void fill() const {
    for (const Buffer& b : planes) LAB_CHECK(cudaMemset(b.at, kSentinel, b.bytes + kGuard));
    LAB_CHECK(cudaMemset(density.at, kSentinel, density.bytes + kGuard));
  }

  //: the bytes that are wrong: a scale's 4 bytes where it is not the host's (within 1e-3 of it: entmax 1.5's bound
  //: settles within 2.5e-5 of its threshold, about 4e-4 of a scale whose threshold is near -1 / 8), another output byte not zero, a guard
  //: byte not the sentinel, a density byte not its row's, a workspace byte not zero
  long long wrong() const {
    long long n = 0;
    std::vector<uint8_t> h;
    for (size_t k = 0; k < planes.size(); ++k) {
      const Buffer& b = planes[k];
      h.resize(b.bytes + kGuard);
      LAB_CHECK(cudaMemcpy(h.data(), b.at, h.size(), cudaMemcpyDeviceToHost));
      for (size_t i = b.bytes; i < h.size(); ++i) n += h[i] != kSentinel;
      if (custom[k]) continue;
      if (expect[k].empty()) {
        for (size_t i = 0; i < b.bytes; ++i) n += h[i] != 0;
        continue;
      }
      const size_t size = halves[k] ? 2 : 4;
      for (size_t i = 0; i < b.bytes; i += size) {
        float f;
        if (halves[k]) {
          __nv_bfloat16 v;
          std::memcpy(&v, h.data() + i, 2);
          f = __bfloat162float(v);
        } else {
          std::memcpy(&f, h.data() + i, 4);
        }
        const float want = expect[k][i / size];
        n += !std::isnan(want) && !(std::fabs(f - want) <= tolerance[k] * std::fabs(want) + 1e-30f)
                 ? static_cast<long long>(size)
                 : 0;
      }
    }
    for (const Buffer& b : workspace) {
      h.resize(b.bytes);
      LAB_CHECK(cudaMemcpy(h.data(), b.at, h.size(), cudaMemcpyDeviceToHost));
      for (uint8_t v : h) n += v != 0;
    }
    h.resize(density.bytes + kGuard);
    LAB_CHECK(cudaMemcpy(h.data(), density.at, h.size(), cudaMemcpyDeviceToHost));
    //: a masked row's density byte from its mask's set bits, the nearest 256th held to 1..256 less one (api.md
    //: section 2.6); a tied read head's the write side's mask's, by its write job's tied bits (its entry null); 255
    //: unmasked
    for (size_t i = 0; i < h.size(); ++i) {
      int row = static_cast<int>(i) / plan.levels;
      const int level = static_cast<int>(i) % plan.levels;
      int want = kSentinel;
      if (i < density.bytes) {
        want = 255;
        for (int j = 0; j < plan.jobs; ++j)
          if (plan.job[j].kind == pk::kWriteJob && plan.job[j].level == level && row < plan.group &&
              ((plan.job[j].tied >> row) & 1u) != 0u)
            row = plan.group;
        if (plan.masked[row][level]) {
          const unsigned long long total = static_cast<unsigned long long>(plan.batch) * plan.tokens *
                                           plan.write_heads * plan.widths[level];
          const size_t words = static_cast<size_t>(plan.batch) * plan.write_heads * ((plan.tokens + 31) / 32) *
                               plan.widths[level];
          std::vector<uint32_t> m(words);
          LAB_CHECK(cudaMemcpy(m.data(), plan.masks[row][level], words * 4, cudaMemcpyDeviceToHost));
          unsigned long long live = 0;
          for (uint32_t x : m) live += __builtin_popcount(x);
          const unsigned long long share = (2ull * 256ull * live + total) / (2ull * total);
          want = static_cast<int>(std::min(std::max(share, 1ull), 256ull)) - 1;
        }
      }
      n += h[i] != want;
    }
    return n;
  }

  ~Outputs() {
    for (const Buffer& b : planes) cudaFree(b.at);
    for (const Buffer& b : workspace) cudaFree(b.at);
    cudaFree(density.at);
  }
};

//: THE PLAN'S EXTENTS, as the kernel derives them from the plan alone, against what was allocated: a field the kernel
//: reads and the host did not set refuses the run before any launch
void refuse_unsized(const Outputs& o, bool lo) {
  const pk::Plan& p = o.plan;
  const size_t streams = static_cast<size_t>(p.batch) * p.write_heads, tiles = (p.tokens + 63) / 64;
  const size_t words = (p.tokens + 31) / 32;
  std::vector<size_t> want;
  for (int l = 0; l < p.levels; ++l) {
    const size_t tile = static_cast<size_t>((p.widths[l] + 15) / 16) * 1024;
    for (int side = 0; side < pk::kSides; ++side) {
      const size_t heads = side == pk::kWrite ? 1 : p.group;
      want.push_back(heads * streams * tiles * tile);
      want.push_back(heads * streams * p.tokens * 4);
      if (lo) want.push_back(heads * streams * tiles * tile);
    }
    for (int row = p.group; row >= 0; --row)
      if (p.masks[row][l] != nullptr) want.push_back(streams * words * p.widths[l] * 4);
  }
  if (lo) want.push_back(streams * p.tokens * 4);
  want.push_back(streams * p.tokens * p.d_v * 2);
  want.push_back(streams * p.d_v * 4);
  //: the value job's stores are 4-byte channel pairs: d_v even
  //: and the plan's one value job holds every channel: d_v at most the widest class
  bool same = want.size() == o.planes.size() && p.d_v % 2 == 0 && p.d_v <= pk::kMostColumns;
  for (size_t i = 0; same && i < want.size(); ++i)
    same = want[i] == o.planes[i].bytes && want[i] > 0;
  if (!same) {
    std::fprintf(
        stderr,
        "produce_skeleton: the plan's extents (the kernel's view) are not its outputs' allocations, or its d_v is odd\n");
    std::exit(2);
  }
}

//: THE PLAN of a routing at a shape: one write head's job table (each level job's span of `route_W`'s columns, the
//: write levels' end to end, then each untied read entry's, head by head: `RouterLayout`'s) and every output in its
//: layout (docs/internals/produce/produce.md#plan); its projection columns a write head returned
int plan_of(const Routing& r, const Shape& sh, bool lo, Outputs& o) {
  pk::Plan& p = o.plan;
  const int levels = static_cast<int>(r.widths.size()), group = static_cast<int>(r.read.size());
  p.batch = sh.batch;
  p.tokens = sh.tokens;
  p.write_heads = sh.write_heads;
  p.group = group;
  p.levels = levels;
  p.hidden = sh.hidden;
  p.d_v = sh.d_v;
  const auto zeros = [&](int a) { return a != pk::kSoftmax; };
  const size_t streams = static_cast<size_t>(sh.batch) * sh.write_heads,
               tokens = streams * sh.tokens;
  const size_t row_tiles = (sh.tokens + 63) / 64, words = (sh.tokens + 31) / 32;
  int jobs = 0, columns = 0;
  for (int l = 0; l < levels; ++l) {
    p.widths[l] = r.widths[l];
    const size_t width = r.widths[l], blocks = (width + 15) / 16;
    //: the level-sides' tensors, then each row's mask (the write side's, then each read head's): a tied head none -- it
    //: reads the write side's, and the kernel reads no tied entry (its density is the write side's by the job's tied bits)
    p.masked[group][l] = zeros(r.write[l]);
    for (int side = 0; side < pk::kSides; ++side) {
      const size_t heads = side == pk::kWrite ? 1 : group;
      p.rows[side][l] = o.formatted(heads * streams * row_tiles * blocks * 1024);
      p.scales[side][l] = o.scales(heads * tokens);
      p.lo[side][l] = lo ? o.formatted(heads * streams * row_tiles * blocks * 1024) : nullptr;
    }
    uint16_t tied = 0;
    for (int row = group; row >= 0; --row) {
      const bool tie = row < group && r.read[row][l] == kTied;
      if (tie) {
        tied |= static_cast<uint16_t>(1u << row);
        p.masked[row][l] = p.masked[group][l];
      } else if (row < group) {
        p.masked[row][l] = zeros(r.read[row][l]);
      }
      p.masks[row][l] = p.masked[row][l] && !tie
                            ? reinterpret_cast<uint32_t*>(o.formatted(streams * words * width * 4))
                            : nullptr;
    }
    p.job[jobs++] = {pk::kWriteJob, static_cast<uint8_t>(l), 0, static_cast<uint8_t>(r.write[l]),
                     tied, static_cast<uint16_t>(columns), 0};
    columns += r.widths[l];
  }
  for (int g = 0; g < group; ++g)
    for (int l = 0; l < levels; ++l)
      if (r.read[g][l] != kTied) {
        p.job[jobs++] = {pk::kReadJob, static_cast<uint8_t>(l), static_cast<uint8_t>(g),
                         static_cast<uint8_t>(r.read[g][l]), 0, static_cast<uint16_t>(columns), 0};
        columns += r.widths[l];
      }
  p.job[jobs++] = {pk::kValueJob, 0, 0, 0, 0, 0, static_cast<uint16_t>(sh.d_v)};
  p.jobs = jobs;
  p.gain = lo ? o.scales(tokens) : nullptr;
  //: the values within a bf16 step of the host's (a sum in fp32 against one in double, each rounded once), the growth
  //: within 5e-3 (its tokens' coefficients each a product of scales within 1e-3)
  p.values = reinterpret_cast<__nv_bfloat16*>(o.scales(tokens * sh.d_v, 1.0f / 128, true));
  p.growth = o.scales(streams * sh.d_v, 5e-3f);
  p.growth_sums = reinterpret_cast<float*>(o.zeroed(streams * sh.d_v * 4));
  p.sequence_tickets = reinterpret_cast<uint32_t*>(o.zeroed(streams * 4));
  p.counts = reinterpret_cast<unsigned long long*>(
      o.zeroed(sizeof(unsigned long long) * pk::kMaxRows * pk::kMaxLevels));
  p.ticket = reinterpret_cast<uint32_t*>(o.zeroed(4));
  o.density = Outputs::make(static_cast<size_t>(group + 1) * levels);
  p.density = o.density.at;
  refuse_unsized(o, lo);
  return columns;
}

//: THE HOST'S SCALES of every level-side's checked tokens (every token, or every `sample`-th): a write job's on the
//: write side and each read head it is tied on, a read job's on its head
void expect_scales(Outputs& o, const Shape& sh, const Inputs& in, int sample) {
  const pk::Plan& p = o.plan;
  const auto plane = [&](const float* at) -> std::vector<float>& {
    for (size_t k = 0; k < o.planes.size(); ++k)
      if (o.planes[k].at == reinterpret_cast<const uint8_t*>(at)) return o.expect[k];
    std::fprintf(stderr, "produce_skeleton: a scales plane the outputs do not hold\n");
    std::exit(2);
  };
  for (int j = 0; j < p.jobs; ++j) {
    const pk::Job& job = p.job[j];
    if (job.kind == pk::kValueJob) continue;
    std::vector<int> heads;
    if (job.kind == pk::kReadJob) heads.push_back(job.head);
    else {
      heads.push_back(p.group);
      for (int g = 0; g < p.group; ++g)
        if ((job.tied >> g) & 1u) heads.push_back(g);
    }
    for (int b = 0; b < sh.batch; ++b)
      for (int w = 0; w < sh.write_heads; ++w)
        for (int t = 0; t < sh.tokens; t += sample) {
          const float want = reference_scale(p, sh, in, b, t, w, job);
          //: write level 0's scale carries the gain (its tied read copies do not)
          const bool gained = job.kind == pk::kWriteJob && job.level == 0;
          const float gain = gained ? reference_gain(sh, in, b, t, w) : 1.0f;
          if (gained && p.gain != nullptr)
            plane(p.gain)[(static_cast<size_t>(b) * sh.write_heads + w) * sh.tokens + t] = gain;
          for (int row : heads) {
            const bool write = row == p.group;
            const int H = write ? sh.write_heads : sh.write_heads * p.group, h = write ? w : w * p.group + row;
            plane(p.scales[write ? pk::kWrite : pk::kRead][job.level])[(static_cast<size_t>(b) * H + h) * sh.tokens + t] =
                write ? want * gain : want;
          }
        }
  }
}

//: THE HOST'S VALUES of every checked token (every `sample`-th), raw bf16, and with every token checked the growth: a
//: channel's sum of `|v|` times its token's write levels' scales' product, the host's own scales read back
void expect_values(Outputs& o, const Shape& sh, const Inputs& in, int sample) {
  const pk::Plan& p = o.plan;
  std::vector<float>& values = o.of(p.values);
  std::vector<float>& growth = o.of(p.growth);
  std::vector<double> sums(growth.size(), 0.0);
  for (int b = 0; b < sh.batch; ++b)
    for (int w = 0; w < sh.write_heads; ++w)
      for (int t = 0; t < sh.tokens; t += sample) {
        double coef = 1.0;
        const size_t run = (static_cast<size_t>(b) * sh.write_heads + w) * sh.tokens + t;
        for (int l = 0; l < p.levels; ++l) coef *= o.of(p.scales[pk::kWrite][l])[run];
        for (int c = 0; c < sh.d_v; ++c) {
          const size_t row = static_cast<size_t>(w) * sh.d_v + c;
          const float v = __bfloat162float(
              __float2bfloat16(static_cast<float>(dot(sh, in, b, t, in.v.data() + row * std::max(sh.hidden, 8)))));
          values[((static_cast<size_t>(b) * sh.tokens + t) * sh.write_heads + w) * sh.d_v + c] = v;
          sums[(static_cast<size_t>(b) * sh.write_heads + w) * sh.d_v + c] += std::fabs(v) * coef;
        }
      }
  if (sample == 1)
    for (size_t i = 0; i < growth.size(); ++i) growth[i] = static_cast<float>(sums[i]);
}

//: THE FORMAT'S CHECK at every `sample`-th token (with every token, the tiles' pad tokens too): each digit within one of
//: the host's `rint(255 level / max)`, the lo byte's rebuilt level `(hi + lo / 254) / 255` within 1e-3 of the
//: host's ratio, each mask bit the digit's nonzero, a pad digit and a pad token zero; the wrong elements
long long check_format(const Outputs& o, const Shape& sh, const Inputs& in, int sample) {
  const pk::Plan& p = o.plan;
  const int tiles = (sh.tokens + 63) / 64, words = (sh.tokens + 31) / 32;
  long long n = 0;
  const auto fetch = [](const void* at, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    LAB_CHECK(cudaMemcpy(h.data(), at, bytes, cudaMemcpyDeviceToHost));
    return h;
  };
  std::vector<double> levels;
  for (int j = 0; j < p.jobs; ++j) {
    const pk::Job& job = p.job[j];
    if (job.kind == pk::kValueJob) continue;
    const int l = job.level, width = p.widths[l], blocks = (width + 15) / 16;
    std::vector<int> rows;
    if (job.kind == pk::kReadJob) rows.push_back(job.head);
    else {
      rows.push_back(p.group);
      for (int g = 0; g < p.group; ++g)
        if ((job.tied >> g) & 1u) rows.push_back(g);
    }
    for (int row : rows) {
      const bool write = row == p.group;
      const int side = write ? pk::kWrite : pk::kRead, H = write ? sh.write_heads : sh.write_heads * p.group;
      const size_t tile = static_cast<size_t>(blocks) * 1024, plane = static_cast<size_t>(sh.batch) * H * tiles * tile;
      const std::vector<uint8_t> hi = fetch(p.rows[side][l], plane);
      const std::vector<uint8_t> lo = p.lo[side][l] ? fetch(p.lo[side][l], plane) : std::vector<uint8_t>();
      const bool own = write || job.kind == pk::kReadJob;
      const std::vector<uint8_t> mask = own && p.masked[row][l]
          ? fetch(p.masks[row][l], static_cast<size_t>(sh.batch) * sh.write_heads * words * width * 4)
          : std::vector<uint8_t>();
      for (int b = 0; b < sh.batch; ++b)
        for (int w = 0; w < sh.write_heads; ++w) {
          const int h = write ? w : w * p.group + row;
          const int end = sample == 1 ? tiles * 64 : sh.tokens;
          for (int t = 0; t < end; t += sample) {
            const bool real = t < sh.tokens;
            const double max = real ? reference_scale(p, sh, in, b, t, w, job, &levels) : 1.0;
            for (int d = 0; d < blocks * 16; ++d) {
              const size_t at = (((static_cast<size_t>(b) * H + h) * tiles + t / 64) * blocks + d / 16) * 1024 +
                                (t % 64) * 16 + d % 16;
              const bool live = real && d < width;
              const double ratio = live ? levels[d] / max : 0.0;
              const int digit = hi[at];
              n += live ? std::abs(digit - static_cast<int>(std::nearbyint(255.0 * ratio))) > 1 : digit != 0;
              if (!lo.empty() && live)
                n += std::fabs((digit + static_cast<int8_t>(lo[at]) / 254.0) / 255.0 - ratio) > 1e-3;
              if (!lo.empty() && !real) n += lo[at] != 0;
              if (!mask.empty() && live) {
                const size_t word = ((static_cast<size_t>(b) * sh.write_heads + w) * words + t / 32) * width + d;
                uint32_t bits;
                std::memcpy(&bits, mask.data() + 4 * word, 4);
                n += (((bits >> (t % 32)) & 1u) != 0) != (digit != 0);
              }
            }
          }
        }
    }
  }
  return n;
}

//: THE LO BYTE'S RULE on the device, the library's `level_bytes` over levels from an exact zero through the tiny (under
//: half a digit, under half a residual step) to the max: each level's (hi, lo) bytes
__global__ void lo_rule(const float* r, uint8_t* bytes, int n) {
  const int i = static_cast<int>(threadIdx.x);
  if (i >= n) return;
  float hi, lo;
  pk::level_bytes(r[i], hi, lo);
  bytes[2 * i] = static_cast<uint8_t>(__float_as_uint(hi));
  bytes[2 * i + 1] = static_cast<uint8_t>(__float_as_uint(lo));
}

//: THE RULE'S CHECK: an exact zero is (0, 0) and rebuilds to 0; every other level rebuilds `(hi + lo / 254) / 255` within
//: half a residual step (`1 / (2 254 255)`) and fp32's rounding of it; the wrong levels
long long check_lo_rule() {
  const std::vector<float> r = {0.0f, 1e-7f, 3e-6f, 7.7e-6f, 1.0f / 510.0f, 1.0f / 255.0f, 0.0371f, 0.5f, 0.99999f, 1.0f};
  const int n = static_cast<int>(r.size());
  float* dr = nullptr;
  uint8_t* db = nullptr;
  LAB_CHECK(cudaMalloc(&dr, n * 4));
  LAB_CHECK(cudaMalloc(&db, 2 * n));
  LAB_CHECK(cudaMemcpy(dr, r.data(), n * 4, cudaMemcpyHostToDevice));
  lo_rule<<<1, 32>>>(dr, db, n);
  std::vector<uint8_t> h(2 * n);
  LAB_CHECK(cudaMemcpy(h.data(), db, 2 * n, cudaMemcpyDeviceToHost));
  LAB_CHECK(cudaFree(dr));
  LAB_CHECK(cudaFree(db));
  long long wrong = 0;
  for (int i = 0; i < n; ++i) {
    const double p = (h[2 * i] + static_cast<int8_t>(h[2 * i + 1]) / 254.0) / 255.0;
    wrong += r[i] == 0.0f ? (h[2 * i] != 0 || h[2 * i + 1] != 0 || p != 0.0)
                          : std::fabs(p - r[i]) > 0.5 / (254.0 * 255.0) + 1e-7;
  }
  return wrong;
}

//: the grid: a CTA a sequence's 128-token tile and a write head
int grid_of(const pk::Plan& p) {
  return p.batch * ((p.tokens + pk::kTileTokens - 1) / pk::kTileTokens) * p.write_heads;
}

template <int LO, int CTAS, int TRACE>
void launch(const pk::Plan& p, unsigned long long* rows) {
  constexpr int kBytes = kReserved<CTAS>;
  skeleton<LO, CTAS, TRACE><<<grid_of(p), pk::kThreads, kBytes>>>(p, rows);
}

//: THE CHECK of one plan: two launches, each from the sentinels
template <int LO, int CTAS>
long long covered(Outputs& o, const Shape& sh, const Inputs& in, int sample) {
  long long n = 0;
  for (int rep = 0; rep < 2; ++rep) {
    o.fill();
    launch<LO, CTAS, 0>(o.plan, nullptr);
    LAB_CHECK(cudaDeviceSynchronize());
    n += o.wrong() + check_format(o, sh, in, sample);
  }
  return n;
}

}  // namespace produce_skeleton

//: A ROW: the variant's check over the test matrix and the cell, its launch a timed row, and (TRACE) its stamped twin a
//: timed row beside it and two CTAs' timelines
template <int LO, int CTAS, int TRACE>
void run(lab::Bench& b, const std::string& name, int hidden, unsigned long long* rows,
         lab::TensorMapEncode encode) {
  using namespace produce_skeleton;
  if constexpr (TRACE != 0)
    LAB_CHECK(cudaFuncSetAttribute(skeleton<LO, CTAS, 1>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, kReserved<CTAS>));
  LAB_CHECK(cudaFuncSetAttribute(skeleton<LO, CTAS, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kReserved<CTAS>));
  long long wrong = 0, plans = 0;
  std::string first;
  for (int e : {static_cast<int>(pk::kEntmax15), static_cast<int>(pk::kEntmax2)})
    for (const Routing& r : routings(e))
      for (const Shape& sh : {Shape{3, 40, 2, 96, 16}, Shape{2, 300, 3, 64, 24}}) {
        Outputs o;
        Inputs in;
        inputs_of(sh, plan_of(r, sh, LO != 0, o), in);
        maps_of(sh, in, encode, o.plan);
        expect_scales(o, sh, in, 1);
        expect_values(o, sh, in, 1);
        const long long n = covered<LO, CTAS>(o, sh, in, 1);
        ++plans;
        if (n && first.empty())
          first = std::string(r.name) + " at " + std::to_string(sh.tokens) + " tokens";
        wrong += n;
      }
  //: THE CELL, its scales checked at every 61st token (the host's solve of every row is minutes); its outputs and inputs
  //: kept for the timing session's server: its timed rows read them past this function
  Outputs& o = *new Outputs;
  Inputs& in = *new Inputs;
  const Shape cell{kCellShape.batch, kCellShape.tokens, kCellShape.write_heads, hidden, kCellShape.d_v};
  inputs_of(cell, plan_of(kCell, cell, LO != 0, o), in);
  maps_of(cell, in, encode, o.plan);
  expect_scales(o, cell, in, 61);
  expect_values(o, cell, in, 61);
  const long long n = covered<LO, CTAS>(o, cell, in, 61);
  wrong += n;
  if (n && first.empty()) first = "the cell";
  //: with the lo plane, the lo byte's rule at an exact zero and the tiny levels
  if constexpr (LO != 0) {
    const long long rule = check_lo_rule();
    wrong += rule;
    if (rule && first.empty()) first = "the lo byte's rule";
  }
  b.check(name, wrong == 0,
          std::to_string(wrong) + " wrong bytes over " + std::to_string(plans + 1) + " plans"
              + (first.empty() ? "" : ", the first at " + first));
  const pk::Plan plan = o.plan;
  b.timed(name, "microseconds a launch", [plan] { launch<LO, CTAS, 0>(plan, nullptr); });
  if constexpr (TRACE != 0) {
    const std::string traced = name + ", every warp's phases stamped";
    b.timed(traced, "microseconds a launch", [plan, rows] { launch<LO, CTAS, 1>(plan, rows); });
    std::vector<std::string> roles;
    for (int w = 0; w < kWarps; ++w)
      roles.push_back(w < pk::kMathWarps ? "math " + std::to_string(w / 4) : "loader");
    std::vector<std::pair<uint32_t, std::string>> legend;
    for (int s = 0; s < pk::kStages<Bt, CTAS>; ++s) {
      legend.push_back({static_cast<uint32_t>(s), "stage " + std::to_string(s) + " loaded"});
      legend.push_back(
          {static_cast<uint32_t>(pk::kEmptyId + s), "stage " + std::to_string(s) + " released"});
    }
    legend.insert(legend.end(), {{kPhases + pk::kSiteEntry, "entry"},
                                 {kPhases + pk::kSiteSetup, "setup"},
                                 {kPhases + pk::kSiteWindow, "window"},
                                 {kPhases + pk::kSiteSolve, "solve"},
                                 {kPhases + pk::kSiteEpilogue, "epilogue"},
                                 {kPhases + pk::kSiteTicket, "ticket"},
                                 {kPhases + pk::kSiteExit, "exit"}});
    b.trace(traced, rows, kWarps, {0, grid_of(o.plan) / 2}, roles, legend);
  }
}

int main(int argc, char** argv) {
  using namespace produce_skeleton;
  lab::Bench b(argc, argv);
  //: its rows are traced (`run`'s twins): the lab runs it under `warpline run --stamps`
  b.traces();
  std::vector<std::string> names;
  for (const auto& v : std::vector<std::vector<long long>>{{0, 1, 0}, {0, 1, 1}, {1, 1, 0}})
    names.push_back(lab::kernel("skeleton", {v[0], v[1], v[2]}));
  for (const std::string& k : names) {
    //: the projection's stage, twice a width class (a job's first stage, then its loop's): 4 k16 slices, each its
    //: class's 64-column steps (16, 8, 4, 4, 4 a stage from 256 down to 16)
    b.expect(k, "HGMMA", "==", 2 * 4 * (4 + 2 + 1 + 1 + 1));
    //: a stage's copies: x's box and the weight boxes' loop
    b.expect(k, "UTMALDG", ">=", 2);
    //: the joins inside the job loop, each a lane's own store or add once a job: quad lane 0's scale stores
    //: (`store_scales`, the write row and each tied copy), a warp's lane 0 adding its live count (`format`), the value
    //: job's growth adds and the gain's quad lanes (`add_growth`, `form_gain`), the epilogue's tied loop and the share's
    //: last-token guards: 20, the traced twin's lane 0 stamps 2 more
    b.expect(k, "LOOP_CONVERGENCE", "<=", 22);
    //: write level 0's gain part, a stage's CUDA-core products under its steps, is a branch on a vote (warp-uniform, no
    //: join) around work that touches no accumulator; the traced twin's stamps around a stage's FULL wait are lane 0's
    //: writes, a branch before the stage's steps
    b.expect(k, "BSSY", ">=", 0);
    //: a tied read head's copy reads back the lane's own stored line words, a word a block a token (each width class's
    //: 2 kBlocks words a head, the lo plane's again), then writes them: one exposed round trip a tied head a job, a
    //: tied routing's (the cell has none); and the tickets' tied density, a count read once a launch
    b.expect(k, "LOAD_IN_TRIP", "<=", k == names[2] ? 125 : 63);
    b.exempt(
        k,
        "the library's producer, every component built: its budget is tools/budgets/produce.json, a component's warp "
        "instructions a CTA (KERNEL_STANDARDS s19), read against its profiled run by tools/region_ledger.py, not a per-MMA "
        "divisor (its level jobs' solves and epilogues are most of its instructions and none is an MMA's)");
  }
  if (b.expect_only) return 0;
  unsigned long long* rows = nullptr;
  const size_t words = static_cast<size_t>(grid_of([] {
                         pk::Plan p{};
                         p.batch = kCellShape.batch;
                         p.tokens = kCellShape.tokens;
                         p.write_heads = kCellShape.write_heads;
                         return p;
                       }()))
                       * kWarps * lab::Trace<true>::kRow;
  LAB_CHECK(cudaMalloc(&rows, words * 8));
  LAB_CHECK(cudaMemset(rows, 0, words * 8));
  const std::string cell = "the empty pipeline at the cell";
  const auto encode = lab::tensor_map_encoder("produce_skeleton");
  run<0, 1, 1>(b, cell, kCellShape.hidden, rows, encode);
  run<0, 1, 1>(b, cell + ", hidden 0", 0, rows, encode);
  run<1, 1, 0>(b, cell + ", the lo plane", kCellShape.hidden, rows, encode);
  return b.serve();
}
