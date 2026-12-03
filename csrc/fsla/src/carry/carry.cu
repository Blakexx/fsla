// THE CARRY -- hand CUDA: a CTA a (box, write head, batch), launched dependent on the planning launch, its box from the state's plane or a zero state. Design of record:
// docs/specs/kernels/carry.md. Gate: `tests/oracle/test_carry_vs_oracle.py` (`num` and `den` against the fp64 inter term, the device tier).
//
// The op's host half: every operand checked and every form the kernel does not build refused by name before any launch, then the planning launch, the
// carry's arguments from the call's shape, the dependent launch of the call's arm (its own unit: carry_arm.cuh, the family in arms.bzl).

#include "common/torch_seam.cuh"

#include "carry.cuh"
#include "carry/carry_entry.cuh"
#include "carry/carry_launch.cuh"
#include "carry_plan/carry_plan.cuh"
#include "carry_selection.inc"
#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "common/state_page.cuh"
#include "plan/carry_plan.h"
#include "plan/carry_work.h"
#include "plan/environment.h"
#include "plan/levels.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_arms.h"
#include "plan/prefill_launch.h"

namespace fsla {
namespace carry {

//: THE CARRY'S ARM SET over the generated selection header: the key `(levels, share, window, state)` -- see docs/rules/kernels/uniform-switch.md
FSLA_DEFINE_ARM_SET(CarryArmSet, CARRY);

std::vector<std::vector<int64_t>> fsla_carry_arms() { return CarryArmSet::rows(); }

namespace host {

//: THE CALL'S 32-BIT PLACES: a token's value row (`(b T + t) H_w + h`), its tile place in a side's rows (`(b H + h) ceil(T / 64) 64 + t`, a line of a
//: level's plane at most 16 times it) and its head-major scale's place (`(b H + h) T + t`) are under 2^32 -- see
//: docs/specs/kernels/carry.md
constexpr std::int64_t kRows = std::int64_t{1} << 32;

void check_on(const Tensor& t, Dtype dtype, int device, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.get_device_index() == device, name, " is on the values' card");
  STD_TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype, got ", t.scalar_type());
}

//: A LEVEL-SIDE'S ROWS, uint8 tile-major `[B, H, ceil(T / 64), ceil(width / 16), 64, 16]` (docs/specs/interface/bundle.md, the bundle), contiguous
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

//: A LEVEL-SIDE'S SCALES, fp32 `[B, H, T]` head-major (docs/specs/interface/bundle.md), contiguous
void check_scales(const Tensor& scales, std::int64_t B, std::int64_t H, std::int64_t T, int device,
                  const char* name) {
  check_on(scales, Dtype::Float, device, name);
  STD_TORCH_CHECK(scales.dim() == 3 && scales.size(0) == B && scales.size(1) == H
                      && scales.size(2) == T && scales.is_contiguous(),
                  name, " is a contiguous fp32 [B, H, T], its side's heads");
}

//: THE STATE'S PLANES, each where the call has one: uint8 `[B H_w, N / 16, page bytes]` contiguous at the stored width (d_v to the 32-channel group,
//: docs/specs/state/format.md), the leaves in the order `order` (the declared levels, outermost first); each declared level's stride in it
void check_state(entry::CarryArgs& a, const std::vector<int64_t>& widths,
                 const std::vector<int64_t>& order, const std::optional<Tensor>& state_in,
                 const std::optional<Tensor>& state_out, std::int64_t heads, std::int64_t d_v,
                 int device) {
  const int levels = static_cast<int>(widths.size());
  STD_TORCH_CHECK(static_cast<int>(order.size()) == levels,
                  "the carry takes the state's level order, a declared level a place");
  std::int64_t stride = 1;
  bool seen[plan::kCarryMaxLevels] = {};
  for (int k = levels - 1; k >= 0; --k) {
    const std::int64_t l = order[static_cast<std::size_t>(k)];
    STD_TORCH_CHECK(l >= 0 && l < levels && !seen[l],
                    "the state's level order is a permutation of the levels");
    seen[l] = true;
    a.leaf_stride[l] = static_cast<int>(stride);
    stride *= widths[static_cast<std::size_t>(l)];
  }
  STD_TORCH_CHECK(stride < kRows, "the state's leaves a write head are under 2^32");
  const std::int64_t dv = (d_v + 31) / 32 * 32, pages = stride / 16;
  STD_TORCH_CHECK(
      dv <= 128,
      "the state's stored width is at most 128: a record's tail holds the mass and four exponents");
  //: the page's bytes: its 16 mirrored records and its lo plane (state_page.cuh's one accessor)
  const std::int64_t bytes = state_page::Geometry{static_cast<std::uint32_t>(dv)}.atom();
  STD_TORCH_CHECK(pages * bytes < kRows, "a write head's pages are under 2^32 bytes");
  a.state_dv = static_cast<int>(dv);
  a.state_pages = pages;
  for (const auto* plane : {&state_in, &state_out}) {
    if (!plane->has_value()) continue;
    const Tensor& t = plane->value();
    check_on(t, Dtype::Byte, device, "the carry's state plane");
    STD_TORCH_CHECK(
        t.dim() == 3 && t.size(0) == heads && t.size(1) == pages && t.size(2) == bytes
            && t.is_contiguous(),
        "the carry's state plane is a contiguous uint8 [B H_w, N / 16, page bytes], got its pages ",
        t.dim() == 3 ? t.size(1) : -1, " of ", pages);
  }
  STD_TORCH_CHECK(
      state_in.has_value() == state_out.has_value(),
      "the carry's state is read at entry and stored at exit: hand both planes (the same one for an update in place) or neither");
  a.state_in =
      state_in.has_value() ? static_cast<const std::uint8_t*>(state_in->data_ptr()) : nullptr;
  a.state_out = state_out.has_value() ? static_cast<std::uint8_t*>(state_out->data_ptr()) : nullptr;
}

}  // namespace host

void carry(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
           const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
           const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
           const Tensor& values, const Tensor& density, int64_t inner,
           const std::vector<int64_t>& order, const std::optional<Tensor>& state_in,
           const std::optional<Tensor>& state_out, Tensor& workspace, Tensor& num, Tensor& den,
           const std::vector<int64_t>& descriptor) {
  check_arch_table();
  using namespace host;
  const int levels = static_cast<int>(read_rows.size());
  STD_TORCH_CHECK(
      write_rows.size() == read_rows.size() && write_scales.size() == read_rows.size(),
      "the carry takes each side's rows and the write side's scales a level, the same levels");
  STD_TORCH_CHECK(levels >= 1 && levels <= plan::kCarryMaxLevels, "the carry takes 1 to ",
                  plan::kCarryMaxLevels, " levels, got ", levels);
  STD_TORCH_CHECK(values.is_cuda() && values.dim() == 4,
                  "the carry's values are bf16 [B, T, H_w, d_v]");
  const int device = values.get_device_index();
  check_on(values, Dtype::BFloat16, device, "the carry's values");
  STD_TORCH_CHECK(values.is_contiguous(), "the carry's values are contiguous");
  const std::int64_t B = values.size(0), T = values.size(1), H_w = values.size(2),
                     d_v = values.size(3), H = read_rows[0].dim() == 6 ? read_rows[0].size(1) : 0;
  //: the arm's channel share (`prefill_channel_share`: the head to its 32-channel group, 32 or 64, a wider head in slices of 64), a tile inside
  //: the CTA; the values read and `num` added at stride `d_v` in 8-channel pieces, a `d_v` off the piece not built (two-contracts.md#unaligned-edge)
  const int share = plan::prefill_channel_share(static_cast<int>(d_v));
  STD_TORCH_CHECK(
      share > 0 && d_v <= plan::kPrefillWidestStored,
      "the carry reads the caller's values at stride d_v in 16-byte pieces: it takes a d_v of whole 8-channel pieces up to ",
      plan::kPrefillWidestStored, " (a d_v off the piece is not built), got ", d_v);
  STD_TORCH_CHECK(
      T >= 1 && H_w >= 1 && H >= H_w && H % H_w == 0,
      "the carry takes a call of a token or more, its query heads a multiple of its write heads");

  STD_TORCH_CHECK(static_cast<int>(widths.size()) == levels, "the carry takes each level's width");
  int width_bits[plan::kCarryMaxLevels] = {};
  entry::CarryArgs a{};
  //: a side's digits' unit, `kRowTop^-1` a level, rounded to fp32 once
  double unit = 1.0;
  for (int l = 0; l < levels; ++l) {
    const std::size_t i = static_cast<std::size_t>(l);
    unit /= plan::kRowTop;
    width_bits[l] = plan::carry_width_bits(widths[i]);
    STD_TORCH_CHECK(width_bits[l] > 0, "a level's width is a power of two from 2 to 256");
    STD_TORCH_CHECK(B * H * ((T + 63) / 64) * 64 * ((widths[i] + 15) / 16) < kRows,
                    "the carry's places are 32-bit: a read level's 16-byte lines are under 2^32");
    check_rows(read_rows[i], B, H, T, widths[i], device, "a read level's rows");
    check_rows(write_rows[i], B, H_w, T, widths[i], device, "a write level's rows");
    check_scales(write_scales[i], B, H_w, T, device, "a write level's scales");
    a.rows[0][l] = static_cast<const std::uint8_t*>(read_rows[i].data_ptr());
    a.rows[1][l] = static_cast<const std::uint8_t*>(write_rows[i].data_ptr());
    a.scales[l] = static_cast<const float*>(write_scales[i].data_ptr());
    a.width_bits[l] = width_bits[l];
  }
  a.unit = static_cast<float>(unit);
  check_on(num, Dtype::Float, device, "the carry's num");
  check_on(den, Dtype::Float, device, "the carry's den");
  STD_TORCH_CHECK(num.dim() == 4 && num.size(0) == B && num.size(1) == T && num.size(2) == H
                      && num.size(3) == d_v && num.is_contiguous(),
                  "the carry's num is a contiguous fp32 [B, T, H, d_v]");
  STD_TORCH_CHECK(den.dim() == 3 && den.size(0) == B && den.size(1) == T && den.size(2) == H
                      && den.is_contiguous(),
                  "the carry's den is a contiguous fp32 [B, T, H]");
  const Card& card = card_of(device);
  //: the window, the matcher's from the card (`window_of_cc`), a form parameter of the arm
  const int window = plan::window_of_cc(card.cc);
  STD_TORCH_CHECK(window > 0, "the carry has no window for this card");

  //: THE DESCRIPTOR'S ARM, the matcher's (`carry_arm`): the call's operands must be the form it says
  const plan::PrefillDescriptor d =
      plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device);
  const plan::CarryArm arm = plan::carry_arm(d);
  STD_TORCH_CHECK(arm.levels == levels, "the call has ", levels,
                  " levels; the descriptor's arm serves ", arm.levels);
  STD_TORCH_CHECK(arm.share == share, "the values are ", d_v, " channels, a share of ", share,
                  "; the descriptor's arm runs a share of ", arm.share);
  STD_TORCH_CHECK(arm.window == window, "the card's window is ", window,
                  " tokens; the descriptor's arm runs ", arm.window);

  const DeviceGuard guard(device);
  //: the planning launch's record and range words, and the layout it wrote them by (the supply reads the words by it)
  const plan::CarryPlanLayout layout = carry_plan::carry_plan_launch(
      masks, slots, widths, {B * H, B * H_w}, T, inner, share, -1, density, workspace, d);

  //: the launch's host half: the CTA's box leaves, the CTAs a head and the slices, the prefill launch function's (one derivation); the grid's x a
  //: head's boxes of slice 0, then of slice 1
  const plan::PrefillLaunch launch_of =
      plan::prefill_launch_of(width_bits, levels, static_cast<int>(d_v));
  a.workspace = static_cast<const std::uint8_t*>(workspace.data_ptr());
  a.layout = layout;
  a.values = static_cast<const __nv_bfloat16*>(values.data_ptr());
  a.num = static_cast<float*>(num.data_ptr());
  a.den = static_cast<float*>(den.data_ptr());
  a.tokens = T;
  a.windows = static_cast<int>((T + window - 1) / window);
  a.write_heads = static_cast<int>(H_w);
  a.read_heads = static_cast<int>(H);
  a.group = static_cast<int>(H / H_w);
  a.d_v = static_cast<int>(d_v);
  a.dv = launch_of.dv;
  a.slices = launch_of.slices;
  a.levels = levels;
  a.cta_leaves = launch_of.cta_leaves;
  a.box_bits = 0;
  while ((std::int64_t{1} << a.box_bits) < launch_of.ctas_per_head) ++a.box_bits;
  STD_TORCH_CHECK(std::int64_t{1} << a.box_bits == launch_of.ctas_per_head,
                  "the carry's CTAs a head are a power of two");
  check_state(a, widths, order, state_in, state_out, B * H_w, d_v, device);
  STD_TORCH_CHECK(launch_of.ctas_per_head * launch_of.slices < (std::int64_t{1} << 31),
                  "the carry's CTAs a head are under the grid's 2^31");
  const dim3 grid(static_cast<unsigned>(launch_of.ctas_per_head * launch_of.slices),
                  static_cast<unsigned>(H_w), static_cast<unsigned>(B));
  //: the descriptor's arm, refused by name where the build carries none
  const int stateful = a.state_in != nullptr ? 1 : 0;
  STD_TORCH_CHECK(arm.state == stateful, "the call's state form is ", stateful,
                  " (1: a state handed); the descriptor's arm's is ", arm.state);
  arm_switch<CarryArmSet>({{arm.levels, arm.share, arm.window, arm.state}}, [&](auto built) {
    constexpr int kLevels = decltype(built)::values[0], kShare = decltype(built)::values[1],
                  kWindow = decltype(built)::values[2], kState = decltype(built)::values[3];
    const cudaError_t launched =
        host::launch_arm<kLevels, kShare, kWindow, kState>(card, a, grid, current_stream());
    FSLA_CUDA_CHECK(launched);
  });
}

}  // namespace carry
}  // namespace fsla
