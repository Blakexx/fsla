// THE CARRY -- hand CUDA: a CTA a (box, write head, batch), launched dependent on the planning launch, from a zero state. Design of record:
// docs/internals/carry/carry.md. Gate: `tests/oracle/test_carry_vs_oracle.py` (`num` and `den` against the fp64 inter term, the device tier).
//
// The op's host half: every operand checked and every form the kernel does not build refused by name before any launch, then the planning launch, the
// carry's arguments from the call's shape, the dependent launch. The device half is carry_kernel.cuh.

#include "common/torch_seam.cuh"

#include "carry.cuh"
#include "carry/carry_kernel.cuh"
#include "carry_plan/carry_plan.cuh"
#include "common/arch_runtime.cuh"
#include "common/select.cuh"
#include "common/trace.cuh"
#include "plan/carry_plan.h"
#include "plan/carry_work.h"
#include "plan/levels.h"

namespace fsla {
namespace carry {
namespace detail {

//: FIXED by the kernel's compiled forms (carry_read.cuh's `read_role`): the readout's inner and outer level, depth 2's
constexpr int kDepth = 2;

//: THE CARRY: the launch's edges (the stamped variant's) around the CTA at depth 2, with no tracer of a component's -- see
//: docs/internals/carry/carry.md#kernel
template <class Bt>
__global__ __launch_bounds__(ce::kThreads, 1) void carry_cta_kernel(
    const __grid_constant__ ce::CarryArgs a) {
  trace::edge<warpline::kLaunchBegin>();
  NoTrace none;
  carry_cta<Bt, kDepth>(a, none);
  trace::edge<warpline::kLaunchEnd>();
}

}  // namespace detail

namespace host {

//: THE CALL'S 32-BIT PLACES: a token's value row (`(b T + t) H_w + h`), its tile place in a side's rows (`(b H + h) ceil(T / 64) 64 + t`, a line of a
//: level's plane at most 16 times it) and its head-major scale's place (`(b H + h) T + t`) are under 2^32 -- see
//: docs/internals/carry/carry.md#refusals
constexpr std::int64_t kRows = std::int64_t{1} << 32;

void check_on(const Tensor& t, Dtype dtype, int device, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.get_device_index() == device, name, " is on the values' card");
  STD_TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype, got ", t.scalar_type());
}

//: A LEVEL-SIDE'S ROWS, uint8 tile-major `[B, H, ceil(T / 64), ceil(width / 16), 64, 16]` (docs/api.md, the bundle), contiguous
void check_rows(const Tensor& rows, std::int64_t B, std::int64_t H, std::int64_t T,
                std::int64_t width, int device, const char* name) {
  check_on(rows, Dtype::Byte, device, name);
  STD_TORCH_CHECK(
      rows.dim() == 6 && rows.size(0) == B && rows.size(1) == H && rows.size(2) == (T + 63) / 64
          && rows.size(3) == (width + 15) / 16 && rows.size(4) == 64 && rows.size(5) == 16
          && rows.is_contiguous(),
      name,
      " is a contiguous uint8 [B, H, ceil(T / 64), ceil(width / 16), 64, 16], its side's heads and its level's width");
}

//: A LEVEL-SIDE'S SCALES, fp32 `[B, H, T]` head-major (docs/api.md#head-major-scales), contiguous
void check_scales(const Tensor& scales, std::int64_t B, std::int64_t H, std::int64_t T, int device,
                  const char* name) {
  check_on(scales, Dtype::Float, device, name);
  STD_TORCH_CHECK(scales.dim() == 3 && scales.size(0) == B && scales.size(1) == H
                      && scales.size(2) == T && scales.is_contiguous(),
                  name, " is a contiguous fp32 [B, H, T], its side's heads");
}

//: the carry's launch: the card's build, its shared bytes reserved once, the CTA dependent on the planning launch before it on `stream`
template <class Bt>
void launch(const entry::CarryArgs& a, dim3 grid, cudaStream_t stream) {
  const auto kernel = detail::carry_cta_kernel<Bt>;
  constexpr auto kSmem = detail::Smem<Bt>::bytes;
  static const bool kReserved = [&] {
    FSLA_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(kSmem)));
    return true;
  }();
  (void)kReserved;
  trace::bind(stream, "carry_cta_kernel", grid, entry::kThreads);
  FSLA_CUDA_CHECK(entry::launch_dependent(kernel, grid, kSmem, stream, true, a));
}

}  // namespace host

void carry(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
           const std::vector<Tensor>& read_rows, const std::vector<Tensor>& read_scales,
           const std::vector<Tensor>& write_rows, const std::vector<Tensor>& write_scales,
           const std::vector<int64_t>& widths, const Tensor& values, const Tensor& density,
           int64_t inner, Tensor& workspace, Tensor& num, Tensor& den) {
  check_arch_table();
  using namespace host;
  const int levels = static_cast<int>(read_rows.size());
  STD_TORCH_CHECK(write_rows.size() == read_rows.size() && read_scales.size() == read_rows.size()
                      && write_scales.size() == read_rows.size(),
                  "the carry takes each side's rows and scales a level, the same levels");
  STD_TORCH_CHECK(levels == detail::kDepth, "the carry at depth ", levels,
                  " is not built: its readout's inner and outer level are depth 2's");
  STD_TORCH_CHECK(values.is_cuda() && values.dim() == 4,
                  "the carry's values are bf16 [B, T, H_w, d_v]");
  const int device = values.get_device_index();
  check_on(values, Dtype::BFloat16, device, "the carry's values");
  STD_TORCH_CHECK(values.is_contiguous(), "the carry's values are contiguous");
  const std::int64_t B = values.size(0), T = values.size(1), H_w = values.size(2),
                     d_v = values.size(3), H = read_rows[0].dim() == 6 ? read_rows[0].size(1) : 0;
  STD_TORCH_CHECK(d_v == detail::kChannels,
                  "the carry's channel share is 64 (the image's rows form); a d_v of ", d_v,
                  " is not built");
  const plan::CarryForm form = plan::carry_ruled_form(plan::carry_leaf_budget(detail::kChannels),
                                                      plan::CarryMask::kLevelPass);
  STD_TORCH_CHECK(form.fold_cap <= plan::kCarryFoldTileMost, "the plan's fold tile may reach ",
                  form.fold_cap, " leaves, past the fold's compiled forms' ",
                  plan::kCarryFoldTileMost);
  STD_TORCH_CHECK(
      T >= 1 && H_w >= 1 && H >= H_w && H % H_w == 0,
      "the carry takes a call of a token or more, its query heads a multiple of its write heads");

  STD_TORCH_CHECK(static_cast<int>(widths.size()) == levels, "the carry takes each level's width");
  int width_bits[plan::kCarryMaxLevels] = {};
  entry::CarryArgs a{};
  for (int l = 0; l < levels; ++l) {
    const std::size_t i = static_cast<std::size_t>(l);
    width_bits[l] = plan::carry_width_bits(widths[i]);
    STD_TORCH_CHECK(width_bits[l] > 0, "a level's width is a power of two from 2 to 256");
    STD_TORCH_CHECK(B * H * ((T + 63) / 64) * 64 * ((widths[i] + 15) / 16) < kRows,
                    "the carry's places are 32-bit: a read level's 16-byte lines are under 2^32");
    check_rows(read_rows[i], B, H, T, widths[i], device, "a read level's rows");
    check_rows(write_rows[i], B, H_w, T, widths[i], device, "a write level's rows");
    check_scales(read_scales[i], B, H, T, device, "a read level's scales");
    check_scales(write_scales[i], B, H_w, T, device, "a write level's scales");
    a.rows[0][l] = static_cast<const std::uint8_t*>(read_rows[i].data_ptr());
    a.rows[1][l] = static_cast<const std::uint8_t*>(write_rows[i].data_ptr());
    a.scales[0][l] = static_cast<const float*>(read_scales[i].data_ptr());
    a.scales[1][l] = static_cast<const float*>(write_scales[i].data_ptr());
    a.width_bits[l] = width_bits[l];
  }
  check_on(num, Dtype::Float, device, "the carry's num");
  check_on(den, Dtype::Float, device, "the carry's den");
  STD_TORCH_CHECK(num.dim() == 4 && num.size(0) == B && num.size(1) == T && num.size(2) == H
                      && num.size(3) == d_v && num.is_contiguous(),
                  "the carry's num is a contiguous fp32 [B, T, H, d_v]");
  STD_TORCH_CHECK(den.dim() == 3 && den.size(0) == B && den.size(1) == T && den.size(2) == H
                      && den.is_contiguous(),
                  "the carry's den is a contiguous fp32 [B, T, H]");
  const Card& card = card_of(device);
  const int window = plan::window_of_cc(card.cc);
  STD_TORCH_CHECK(window == detail::kWindowTokens, "the carry's window is ", detail::kWindowTokens,
                  " tokens; this card's is ", window);

  //: the masked level-sides of the planning launch's layout, a bit a level each side: a slot is row * 4 + level, read head `g`'s row `g`, the
  //: write side's `G` (a read level masked where any read head's is)
  const std::int64_t group = H / H_w;
  int masked[plan::kPlanSides] = {};
  for (const int64_t slot : slots) {
    const std::int64_t row = slot / plan::kCarryMaxLevels;
    STD_TORCH_CHECK(slot >= 0 && row <= group,
                    "a mask's slot is row * 4 + level, a row of the density's 1 + G");
    masked[row < group ? 0 : 1] |= 1 << (slot % plan::kCarryMaxLevels);
  }
  const std::int64_t each[plan::kPlanSides] = {B * H, B * H_w};
  const DeviceGuard guard(device);
  carry_plan::carry_plan(masks, slots, widths, {B * H, B * H_w}, T, inner, d_v, -1, density,
                         workspace);

  std::int64_t leaves = 1;
  for (const int64_t w : widths) leaves *= w;
  const std::int64_t box = leaves < plan::carry_leaf_budget(detail::kChannels)
                               ? leaves
                               : plan::carry_leaf_budget(detail::kChannels);
  a.workspace = static_cast<const std::uint8_t*>(workspace.data_ptr());
  a.layout = plan::carry_plan_layout(levels, width_bits, masked, each, T, window);
  a.values = static_cast<const __nv_bfloat16*>(values.data_ptr());
  a.num = static_cast<float*>(num.data_ptr());
  a.den = static_cast<float*>(den.data_ptr());
  a.tokens = T;
  a.windows = static_cast<int>((T + window - 1) / window);
  a.write_heads = static_cast<int>(H_w);
  a.read_heads = static_cast<int>(H);
  a.group = static_cast<int>(H / H_w);
  a.d_v = a.dv = static_cast<int>(d_v);
  a.slices = 1;
  a.levels = levels;
  a.cta_leaves = static_cast<int>(box);
  const dim3 grid(static_cast<unsigned>(leaves / box), static_cast<unsigned>(H_w),
                  static_cast<unsigned>(B));
  build_switch(card, [&](auto b) {
    constexpr ::denseref::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB)) launch<::denseref::arch::BuildTag<kB>>(a, grid, current_stream());
  });
}

}  // namespace carry
}  // namespace fsla
