// THE PRODUCER'S LAUNCH -- hand CUDA: one launch a call, a CTA a sequence's 128-token tile and a write head, writing every
// level-side's tile-major rows and scales, the masks, the raw values, the density, and with a gradient on
// the lo plane and the gain. Design of record: docs/specs/kernels/producer.md.
// Gate: `tests/oracle/test_produce_vs_composition.py` (the device oracle tier: every plane against the composition's).
//
// The op's host half: its operands checked, the plan built from the call's shape and the routing's codes, the tensor maps
// encoded, the launch of the call's arm (its own unit: produce_arm.cuh, the family in arms.bzl). The device half -- the CTA -- is produce.cuh.

#include <cuda.h>

#include <vector>

#include "common/torch_seam.cuh"

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "common/tensor_map.cuh"
#include "produce/produce.cuh"
#include "produce/produce_api.cuh"
#include "produce/produce_launch.cuh"
#include "plan/environment.h"
#include "plan/produce/contract.h"
#include "plan/produce_arms.h"
#include "plan/produce_backward/contract.h"
#include "produce_selection.inc"

namespace fsla {
namespace produce {
namespace detail {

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

//: a bf16 `{hidden, rows, outer}` tensor's map in boxes of `{64, box, 1}`, 128-byte swizzled, past every edge zeros
void map_of(Map& m, const Tensor& t, int64_t hidden, int64_t rows, int64_t outer, int box) {
  static_assert(sizeof(Map) == 128, "the plan's map is the driver's");
  encode_map_3d(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), hidden, rows, outer, kKStep,
                box, CU_TENSOR_MAP_SWIZZLE_128B);
}

//: a routing code the solve serves: softmax 0, entmax 1.5 1, entmax 2 2 (a read entry -1: tied)
int code_of(int64_t code, bool read, const char* name) {
  STD_TORCH_CHECK(code >= (read ? -1 : 0) && code < kActivations, name,
                  " is an activation the producer solves (softmax, entmax 1.5 or 2",
                  read ? ", or tied" : "", "), got code ", code);
  return static_cast<int>(code);
}

//: A LEVEL'S ALIGNED WIDTH: the next power of two at or above 16 holding its logical width `width` (1 to 256), the data format its
//: rows and masks are written in (`fsla.routing.topology.padded_level_width`, docs/specs/state/format.md#two-topologies)
inline int aligned_width(int width) {
  int aligned = plan::kRowBlockDigits;
  while (aligned < width) aligned <<= 1;
  return aligned;
}

//: A CALL'S FACT AGAINST THE DESCRIPTOR'S: the descriptor states `fact` as a point, and the call's operands are that value
void same_fact(plan::Interval stated, int64_t held, const char* fact) {
  STD_TORCH_CHECK(stated.point() && stated.lo == held, "the call's ", fact, " is ", held,
                  "; the descriptor states ", stated.lo, " (the operands are not the descriptor's form)");
}

//: THE DESCRIPTOR OF PROFILE `K` (`produce` or `produce_backward`), checked against the device and the call's operands; its matcher's arm's `lo`
template <typename K>
int profile_arm(const std::vector<int64_t>& words, int device, const std::vector<int64_t>& widths,
                int group, int64_t write_heads, int64_t hidden, int64_t d_v, int64_t tokens,
                int64_t batch_heads, const bool (&solves)[kActivations], bool tied) {
  using R = typename K::Reader;
  const auto d = plan::checked_descriptor<K>(words, device);
  same_fact(R::levels(d), static_cast<int64_t>(widths.size()), "levels");
  const plan::Interval stated[4] = {R::width_1(d), R::width_2(d), R::width_3(d), R::width_4(d)};
  for (int l = 0; l < 4; ++l)
    same_fact(stated[l], l < static_cast<int>(widths.size()) ? widths[static_cast<size_t>(l)] : 0,
              ("level " + std::to_string(l + 1) + "'s width").c_str());
  same_fact(R::group(d), group, "group");
  same_fact(R::write_heads(d), write_heads, "write heads");
  same_fact(R::hidden(d), hidden, "hidden width");
  same_fact(R::d_v(d), d_v, "d_v");
  same_fact(R::tokens(d), tokens, "tokens");
  same_fact(R::batch_heads(d), batch_heads, "batch heads");
  same_fact(R::solve_softmax(d), solves[0], "softmax solve");
  same_fact(R::solve_entmax_15(d), solves[1], "entmax 1.5 solve");
  same_fact(R::solve_entmax_2(d), solves[2], "entmax 2 solve");
  same_fact(R::copy_tied(d), tied, "tied copy");
  return plan::produce_arm(d).lo;
}

}  // namespace detail

//: THE PRODUCER'S ARM SET over the generated selection header: the key `(lo)` -- see docs/rules/kernels/uniform-switch.md
FSLA_DEFINE_ARM_SET(ProduceArmSet, PRODUCE);

std::vector<std::vector<int64_t>> fsla_produce_arms() { return ProduceArmSet::rows(); }

void produce_forward(const Tensor& x, const Tensor& route_W,
                     const std::optional<Tensor>& route_bias,
                     const std::optional<Tensor>& gain_bias, const Tensor& v_W,
                     const std::vector<int64_t>& widths, const std::vector<int64_t>& write,
                     const std::vector<int64_t>& read, const std::vector<int64_t>& masked,
                     const std::vector<Tensor>& rows, const std::vector<Tensor>& scales,
                     const std::vector<Tensor>& lo, const std::vector<Tensor>& masks,
                     const std::vector<int64_t>& mask_slots, Tensor& values,
                     const std::optional<Tensor>& gain, Tensor& counts, Tensor& ticket,
                     Tensor& density, std::string profile,
                     const std::vector<int64_t>& descriptor) {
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
    p.logical_widths[l] = static_cast<int>(width);
    p.widths[l] = aligned_width(p.logical_widths[l]);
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
    columns += p.logical_widths[l];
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
      columns += p.logical_widths[l];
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
      const int64_t heads = side == kWrite ? H_w : H, blocks = p.widths[l] / plan::kRowBlockDigits;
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
    check(masks[i], Dtype::Int, device, {B, H_w, words, p.widths[l]}, "a mask");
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

  //: THE DESCRIPTOR'S ARM, the matcher's: the profile's descriptor (the forward's, or the backward profile's with the lo plane), whose
  //: facts the call's operands must be and whose arm's `lo` is the call's
  bool solves[kActivations] = {};
  bool tied = false;
  for (int l = 0; l < levels; ++l) solves[write[static_cast<size_t>(l)]] = true;
  for (const int64_t code : read) {
    if (code < 0)
      tied = true;
    else
      solves[code] = true;
  }
  STD_TORCH_CHECK(profile == "produce" || profile == "produce_backward",
                  "the producer's descriptor is of the kernel 'produce' (the forward) or "
                  "'produce_backward' (the training forward, with the lo plane), got '", profile, "'");
  const int64_t batch_heads = B * H;
  const int arm_lo = profile == "produce"
                         ? profile_arm<plan::produce::Kernel>(descriptor, device, widths, group, H_w,
                                                              hidden, d_v, T, batch_heads, solves, tied)
                         : profile_arm<plan::produce_backward::Kernel>(
                               descriptor, device, widths, group, H_w, hidden, d_v, T, batch_heads,
                               solves, tied);
  STD_TORCH_CHECK(arm_lo == (with_lo ? 1 : 0), "the call ",
                  with_lo ? "writes the lo plane and the gain (a gradient's)" : "writes no lo plane",
                  "; the descriptor's arm (",
                  profile, ") ", arm_lo ? "writes them" : "writes none");

  map_of(p.x, x, hidden, T, B, kTileTokens);
  const int64_t weight_rows = columns + (has_gain ? 1 : 0);
  map_of(p.weights, route_W, hidden, weight_rows, H_w, kWideBox);
  map_of(p.weights16, route_W, hidden, weight_rows, H_w, kNarrowBox);
  map_of(p.values_w, v_W, hidden, d_v, H_w, kNarrowBox);

  const int64_t grid = B * ((T + kTileTokens - 1) / kTileTokens) * H_w;
  STD_TORCH_CHECK(grid < (int64_t{1} << 31), "the producer's grid is fewer than 2^31 CTAs");
  const DeviceGuard guard(device);
  //: the descriptor's arm (`lo`: a gradient's), refused by name where the build carries none
  arm_switch<ProduceArmSet>({{arm_lo}}, [&](auto built) {
    constexpr int kLo = decltype(built)::values[0];
    const cudaError_t launched =
        host::launch_arm<kLo>(card_of(device), p, static_cast<int>(grid), current_stream());
    FSLA_CUDA_CHECK(launched);
  });
}

}  // namespace produce
}  // namespace fsla
