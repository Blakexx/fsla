// THE PRODUCER'S LAUNCH -- hand CUDA: one launch a call, a CTA a sequence's 128-token tile and a write head, writing every
// level-side's tile-major rows and scales, the masks, the raw values, the density, and with a gradient on
// the lo plane and the gain. Design of record: docs/specs/kernels/producer.md.
// Gate: `tests/oracle/test_produce_vs_composition.py` (the device oracle tier: every plane against the composition's).
//
// The op's host half: its operands checked, the plan built from the call's shape and the routing's codes, the tensor maps
// encoded, the launch. The device half -- the CTA -- is produce.cuh.

#include <cuda.h>

#include <vector>

#include "common/torch_seam.cuh"

#include "common/arch_runtime.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "produce/produce.cuh"
#include "produce/produce_api.cuh"
#include "produce/produce_stamps.cuh"

namespace fsla {
namespace produce {
namespace detail {

//: FIXED by the stamps and the job count, no card's fact: the entries a warp's row holds beyond warpline's head -- the launch's two
//: marks (two entries each), and a stamp a phase a math warp's job (its window, its solve, its epilogue: the plan holds at most
//: `kMaxJobs` jobs; the loader's one stamp is under it); the host sizes each launch's rows from it (docs/specs/measurement/stamps.md)
inline constexpr std::uint32_t kStampCap = 4 + 3 * kMaxJobs;

static_assert(kGroupThreads / 32 == sites::kGroupWarps
                  && kMathThreads / kGroupThreads == sites::kMathGroups,
              "the record's roles are the kernel's warpgroups");

#if FSLA_STAMPED
//: THE STAMPED VARIANT'S TRACER: a stamp at each phase's begin (the load, a job's window, solve and epilogue), by the warp's cursor
template <class Cursor>
struct StampTrace {
  Cursor& cursor;

  __device__ __forceinline__ void phase(int site) {
    const std::uint32_t named = site == kSiteLoad       ? sites::kLoad
                                : site == kSiteWindow   ? sites::kWindow
                                : site == kSiteSolve    ? sites::kSolve
                                : site == kSiteEpilogue ? sites::kEpilogue
                                                        : 0u;
    if (named != 0u) cursor.stamp(warpline::id(warpline::kPhaseBegin, named));
  }

  __device__ __forceinline__ void wait_begin(int) {}

  __device__ __forceinline__ void wait_end(int) {}

  __device__ __forceinline__ void arrive(int) {}
};
#endif

//: ONE CTA A CALL'S ITEM: the library's CTA at one CTA an SM, its launch's edges and its phases stamped behind the compile switch
template <class Bt, bool LO>
__global__ __launch_bounds__(kThreads, 1) void produce_kernel(const __grid_constant__ Plan p) {
#if FSLA_STAMPED
  auto stamps = stamp_rows::warp_cursor<kStampCap>();
  stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
  StampTrace<decltype(stamps)> tr{stamps};
#else
  NoTrace tr;
#endif
  produce_cta<Bt, 1, LO>(p, static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x), tr);
#if FSLA_STAMPED
  stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
  stamps.close();
#endif
}

//: THE LAUNCH: a CTA an item, one CTA an SM, the ring's stages and their slack reserved
template <class Bt, bool LO>
cudaError_t launch(const Plan& p, int grid, cudaStream_t stream) {
  constexpr int kBytes = kReserved<Bt, 1>;
  const cudaError_t set = cudaFuncSetAttribute(produce_kernel<Bt, LO>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
  if (set != cudaSuccess) return set;
  produce_kernel<Bt, LO><<<grid, kThreads, kBytes, stream>>>(p);
  return cudaGetLastError();
}

//: an operand the kernel reads or writes (`check_operand`), of `sizes`
void check(const Tensor& t, Dtype dtype, int device, std::initializer_list<int64_t> sizes,
           const char* name) {
  check_operand(t, dtype, device, name);
  STD_TORCH_CHECK(t.dim() == static_cast<int64_t>(sizes.size()), name, " has ", sizes.size(),
                  " dimensions, got ", shape(t.sizes()));
  int i = 0;
  for (const int64_t s : sizes) {
    STD_TORCH_CHECK(t.size(i) == s, name, "'s dimension ", i, " is ", s, ", got ",
                    shape(t.sizes()));
    ++i;
  }
}

//: THE DRIVER'S ENCODER, reached through the runtime once a process (no link to the driver library)
using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                            const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                            CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
                            CUtensorMapFloatOOBfill);

Encode encoder() {
  static const Encode encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult found{};
    FSLA_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000,
                                                     cudaEnableDefault, &found));
    STD_TORCH_CHECK(found == cudaDriverEntryPointSuccess && fn != nullptr,
                    "the driver's cuTensorMapEncodeTiled is not reachable");
    return reinterpret_cast<Encode>(fn);
  }();
  return encode;
}

//: a bf16 `{hidden, rows, outer}` tensor's map in boxes of `{64, box, 1}`, 128-byte swizzled, past every edge zeros
void map_of(Map& m, const Tensor& t, int64_t hidden, int64_t rows, int64_t outer, int box) {
  static_assert(sizeof(CUtensorMap) == sizeof(Map), "the plan's map is the driver's");
  const cuuint64_t dims[3] = {static_cast<cuuint64_t>(hidden), static_cast<cuuint64_t>(rows),
                              static_cast<cuuint64_t>(outer)};
  const cuuint64_t strides[2] = {dims[0] * 2, dims[1] * dims[0] * 2};
  const cuuint32_t boxes[3] = {static_cast<cuuint32_t>(kKStep), static_cast<cuuint32_t>(box), 1};
  const cuuint32_t steps[3] = {1, 1, 1};
  const CUresult r = encoder()(
      reinterpret_cast<CUtensorMap*>(&m), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, t.data_ptr(), dims,
      strides, boxes, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  STD_TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled refused a map: ", static_cast<int>(r));
}

//: a routing code the solve serves: softmax 0, entmax 1.5 1, entmax 2 2 (a read entry -1: tied)
int code_of(int64_t code, bool read, const char* name) {
  STD_TORCH_CHECK(code >= (read ? -1 : 0) && code < kActivations, name,
                  " is an activation the producer solves (softmax, entmax 1.5 or 2",
                  read ? ", or tied" : "", "), got code ", code);
  return static_cast<int>(code);
}

}  // namespace detail

void produce_forward(const Tensor& x, const Tensor& route_W,
                     const std::optional<Tensor>& route_bias,
                     const std::optional<Tensor>& gain_bias, const Tensor& v_W,
                     const std::vector<int64_t>& widths, const std::vector<int64_t>& write,
                     const std::vector<int64_t>& read, const std::vector<int64_t>& masked,
                     const std::vector<Tensor>& rows, const std::vector<Tensor>& scales,
                     const std::vector<Tensor>& lo, const std::vector<Tensor>& masks,
                     const std::vector<int64_t>& mask_slots, Tensor& values,
                     const std::optional<Tensor>& gain, Tensor& counts, Tensor& ticket,
                     Tensor& density) {
  check_arch_table();
  using namespace detail;
  STD_TORCH_CHECK(x.is_cuda() && x.dim() == 3, "x is a CUDA [B, T, hidden] tensor, got ",
                  shape(x.sizes()));
  const int device = x.get_device_index();
  const int64_t B = x.size(0), T = x.size(1), hidden = x.size(2);
  const int levels = static_cast<int>(widths.size());
  STD_TORCH_CHECK(levels >= 1 && levels <= kMaxLevels, "the producer takes 1 to 4 levels, got ",
                  levels);
  STD_TORCH_CHECK(
      static_cast<int>(write.size()) == levels && read.size() % levels == 0 && !read.empty(),
      "the routing's codes are one a write level and one a read head's level");
  const int group = static_cast<int>(read.size()) / levels;
  STD_TORCH_CHECK(group <= kMaxGroup, "the producer takes at most ", kMaxGroup,
                  " read heads a write head, got ", group);
  STD_TORCH_CHECK(static_cast<int>(masked.size()) == (group + 1) * levels,
                  "masked is one flag a (row, level): each read head's, then the write side's");
  STD_TORCH_CHECK(
      T >= 1 && hidden >= 8 && hidden % 8 == 0,
      "x's tokens are one or more and its hidden width a multiple of 8 (a row's 16-byte stride), got ",
      shape(x.sizes()));
  check(x, Dtype::BFloat16, device, {B, T, hidden}, "x");

  Plan p{};
  p.batch = static_cast<int>(B);
  p.tokens = static_cast<int>(T);
  p.group = group;
  p.levels = levels;
  p.hidden = static_cast<int>(hidden);

  //: THE JOB TABLE: a write job a level (its tied heads a bit each), then each untied read entry head by head, then the
  //: values -- route_W's columns in the same order (RouterLayout's), the gain's span last
  int jobs = 0, columns = 0;
  for (int l = 0; l < levels; ++l) {
    const int64_t width = widths[static_cast<size_t>(l)];
    STD_TORCH_CHECK(width >= 1 && width <= kMostColumns, "a level's width is 1 to 256, got ",
                    width);
    p.widths[l] = static_cast<int>(width);
    uint16_t tied = 0;
    for (int g = 0; g < group; ++g)
      tied |= read[static_cast<size_t>(g * levels + l)] < 0 ? static_cast<uint16_t>(1u << g) : 0;
    p.job[jobs++] = {
        kWriteJob,
        static_cast<uint8_t>(l),
        0,
        static_cast<uint8_t>(code_of(write[static_cast<size_t>(l)], false, "a write level")),
        tied,
        static_cast<uint16_t>(columns),
        0};
    columns += p.widths[l];
  }
  for (int g = 0; g < group; ++g)
    for (int l = 0; l < levels; ++l) {
      const int code = code_of(read[static_cast<size_t>(g * levels + l)], true, "a read entry");
      if (code < 0) continue;
      p.job[jobs++] = {kReadJob,
                       static_cast<uint8_t>(l),
                       static_cast<uint8_t>(g),
                       static_cast<uint8_t>(code),
                       0,
                       static_cast<uint16_t>(columns),
                       0};
      columns += p.widths[l];
    }

  STD_TORCH_CHECK(route_W.dim() == 3, "route_W is [H_w, columns, hidden], got ",
                  shape(route_W.sizes()));
  const int64_t H_w = route_W.size(0), H = H_w * group;
  const bool has_gain = gain_bias.has_value();
  check(route_W, Dtype::BFloat16, device, {H_w, columns + (has_gain ? 1 : 0), hidden}, "route_W");
  STD_TORCH_CHECK(v_W.dim() == 2 && H_w >= 1 && v_W.size(0) % H_w == 0,
                  "v_W is [H_w d_v, hidden], got ", shape(v_W.sizes()));
  const int64_t d_v = v_W.size(0) / H_w;
  STD_TORCH_CHECK(d_v >= 2 && d_v % 2 == 0 && d_v <= kMostColumns,
                  "the values' channels are even and at most ", kMostColumns, ", got ", d_v);
  check(v_W, Dtype::BFloat16, device, {H_w * d_v, hidden}, "v_W");
  p.write_heads = static_cast<int>(H_w);
  p.d_v = static_cast<int>(d_v);
  p.job[jobs++] = {kValueJob, 0, 0, 0, 0, 0, static_cast<uint16_t>(d_v)};
  p.jobs = jobs;
  if (route_bias.has_value())
    check(*route_bias, Dtype::Float, device, {H_w, columns}, "route_bias");
  p.route_bias =
      route_bias.has_value() ? static_cast<const float*>(route_bias->data_ptr()) : nullptr;
  p.bias_columns = columns;
  if (has_gain) check(*gain_bias, Dtype::Float, device, {H_w, 1}, "gain_bias");
  p.gain_column = has_gain ? columns : -1;
  p.gain_bias = has_gain ? static_cast<const float*>(gain_bias->data_ptr()) : nullptr;

  //: THE PLANES, a level-side's rows and scales (the read side's over H query heads), the lo plane exactly with a gradient
  const bool with_lo = !lo.empty();
  const int64_t tiles = (T + plan::kRowTileTokens - 1) / plan::kRowTileTokens,
                words = (T + kWordTokens - 1) / kWordTokens;
  STD_TORCH_CHECK(
      static_cast<int>(rows.size()) == kSides * levels && rows.size() == scales.size()
          && (!with_lo || lo.size() == rows.size()) && with_lo == gain.has_value(),
      "rows, scales (and with a gradient lo) are one a level-side, the read side's first; the gain "
      "exactly with the lo plane");
  for (int side = 0; side < kSides; ++side)
    for (int l = 0; l < levels; ++l) {
      const size_t at = static_cast<size_t>(side * levels + l);
      const int64_t heads = side == kWrite ? H_w : H,
                    blocks = (widths[static_cast<size_t>(l)] + plan::kRowBlockDigits - 1)
                             / plan::kRowBlockDigits;
      check(rows[at], Dtype::Byte, device,
            {B, heads, tiles, blocks, plan::kRowTileTokens, plan::kRowBlockDigits},
            "a level-side's rows");
      check(scales[at], Dtype::Float, device, {B, heads, T}, "a level-side's scales");
      p.rows[side][l] = static_cast<uint8_t*>(rows[at].data_ptr());
      p.scales[side][l] = static_cast<float*>(scales[at].data_ptr());
      if (with_lo)
        check(lo[at], Dtype::Byte, device,
              {B, heads, tiles, blocks, plan::kRowTileTokens, plan::kRowBlockDigits},
              "a level-side's lo plane");
      p.lo[side][l] = with_lo ? static_cast<uint8_t*>(lo[at].data_ptr()) : nullptr;
    }
  STD_TORCH_CHECK(masks.size() == mask_slots.size(), "a mask its slot (row * kMaxLevels + level)");
  for (int row = 0; row <= group; ++row)
    for (int l = 0; l < levels; ++l)
      p.masked[row][l] = masked[static_cast<size_t>(row * levels + l)] != 0;
  for (size_t i = 0; i < masks.size(); ++i) {
    const int row = static_cast<int>(mask_slots[i] / kMaxLevels),
              l = static_cast<int>(mask_slots[i] % kMaxLevels);
    STD_TORCH_CHECK(
        row >= 0 && row <= group && l < levels && p.masked[row][l] && p.masks[row][l] == nullptr,
        "a mask's slot is a distinct masked (row, level)");
    check(masks[i], Dtype::Int, device, {B, H_w, words, widths[static_cast<size_t>(l)]}, "a mask");
    p.masks[row][l] = static_cast<uint32_t*>(masks[i].data_ptr());
  }
  for (int row = 0; row <= group; ++row)
    for (int l = 0; l < levels; ++l) {
      const bool tie = row < group && ((p.job[l].tied >> row) & 1u) != 0u;
      STD_TORCH_CHECK(
          tie || p.masked[row][l] == (p.masks[row][l] != nullptr),
          "every masked (row, level) but a tied read head's has its mask, and no other");
    }
  check(values, Dtype::BFloat16, device, {B, T, H_w, d_v}, "values");
  if (with_lo) check(*gain, Dtype::Float, device, {B, H_w, T}, "gain");
  check(counts, Dtype::Long, device, {kMaxRows * kMaxLevels}, "counts");
  check(ticket, Dtype::Int, device, {1}, "ticket");
  check(density, Dtype::Byte, device, {group + 1, levels}, "density");
  p.values = static_cast<__nv_bfloat16*>(values.data_ptr());
  p.gain = with_lo ? static_cast<float*>(gain->data_ptr()) : nullptr;
  p.counts = static_cast<unsigned long long*>(counts.data_ptr());
  p.ticket = static_cast<uint32_t*>(ticket.data_ptr());
  p.density = static_cast<uint8_t*>(density.data_ptr());

  map_of(p.x, x, hidden, T, B, kTileTokens);
  const int64_t weight_rows = columns + (has_gain ? 1 : 0);
  map_of(p.weights, route_W, hidden, weight_rows, H_w, kWideBox);
  map_of(p.weights16, route_W, hidden, weight_rows, H_w, kNarrowBox);
  map_of(p.values_w, v_W, hidden, d_v, H_w, kNarrowBox);

  const int64_t grid = B * ((T + kTileTokens - 1) / kTileTokens) * H_w;
  STD_TORCH_CHECK(grid < (int64_t{1} << 31), "the producer's grid is fewer than 2^31 CTAs");
  const DeviceGuard guard(device);
  build_switch(card_of(device), [&](auto b) {
    constexpr ::denseref::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB)) {
      using Bt = ::denseref::arch::BuildTag<kB>;
      auto stream = current_stream();
      stamp_rows::bind(stream, "produce_kernel", dim3(static_cast<unsigned>(grid)), kThreads,
                       detail::kStampCap);
      const cudaError_t launched = with_lo ? launch<Bt, true>(p, static_cast<int>(grid), stream)
                                           : launch<Bt, false>(p, static_cast<int>(grid), stream);
      FSLA_CUDA_CHECK(launched);
    }
  });
}

}  // namespace produce
}  // namespace fsla
