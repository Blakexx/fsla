// THE CARRY'S PLANNING LAUNCH -- hand CUDA: one cooperative grid a call, the carve's search in CTA 0 and the range words in the writers, the carry's launch
// let in at every CTA's entry. Design of record: docs/specs/kernels/planning-launch.md.
// Gate: `tests/unit/test_carry_plan.py` (the record against the host's search, the range words against each read head's and the write side's masks' ORs,
// exactly).
//
// The op's host half: its operands checked, the launch's facts from the call's shape, the launch. The device half -- the search, the record, the writers -- is
// carry_plan_kernel.cuh.

#include "common/torch_seam.cuh"

#include "carry_plan.cuh"
#include "carry_plan_kernel.cuh"
#include "carry_plan_launch.cuh"
#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "carry_plan_selection.inc"
#include "plan/carry_plan.h"
#include "plan/environment.h"
#include "plan/levels.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_arms.h"

namespace fsla {
namespace carry_plan {
namespace detail {

//: the card `device`'s window in tokens (`plan::window_of_cc`); a card with none is refused by name
int window_of(int device) {
  const int window = plan::window_of_cc(card_of(device).cc);
  STD_TORCH_CHECK(window > 0, "carry_plan has no window for this card");
  return window;
}

//: a level's digits as log2: a power of two from 2 to 256
int width_bits_of(std::int64_t width) {
  const int bits = plan::carry_width_bits(width);
  STD_TORCH_CHECK(bits > 0, "a level's width is a power of two from 2 to 256");
  return bits;
}

//: THE ARM'S CHANNEL SHARE the host decides (the search split, docs/specs/kernels/carry-carve.md): a step's N of 8, 16, 32 or 64
void check_dv(std::int64_t dv) {
  STD_TORCH_CHECK(plan::carry_step_index(static_cast<int>(dv)) >= 0,
                  "carry_plan's channel share is 8, 16, 32 or 64, got ", dv);
}

}  // namespace detail

//: THE PLANNING LAUNCH'S ARM SET over the generated selection header: the key `(levels)` -- see docs/rules/kernels/uniform-switch.md
FSLA_DEFINE_ARM_SET(CarryPlanArmSet, CARRY_PLAN);

std::vector<std::vector<int64_t>> fsla_carry_plan_arms() { return CarryPlanArmSet::rows(); }

plan::CarryPlanLayout carry_plan_launch(const std::vector<Tensor>& masks,
                                        const std::vector<int64_t>& slots,
                                        const std::vector<int64_t>& widths,
                                        const std::vector<int64_t>& heads, int64_t tokens,
                                        int64_t inner, int64_t dv, int64_t writers,
                                        const Tensor& density, Tensor& workspace,
                                        const plan::PrefillDescriptor& d) {
  check_arch_table();
  using namespace detail;
  STD_TORCH_CHECK(
      masks.size() == slots.size() && masks.size() <= plan::kPlanRows * plan::kCarryMaxLevels,
      "carry_plan takes one slot (row * 4 + level) a mask");
  STD_TORCH_CHECK(
      heads.size() == plan::kPlanSides && heads[0] >= 1 && heads[1] >= 1 && heads[0] % heads[1] == 0
          && heads[0] / heads[1] <= plan::kPlanMaxReadHeads,
      "carry_plan takes each side's batch-heads, the read side's first, 1 to 8 read heads a write head");
  const int group = static_cast<int>(heads[0] / heads[1]);
  STD_TORCH_CHECK(
      density.dim() == 2 && density.size(0) == group + 1 && density.size(1) >= 1
          && density.size(1) <= plan::kCarryMaxLevels,
      "carry_plan's density is uint8 [1 + G, D], a row a read head then the write side, D 1 to 4");
  STD_TORCH_CHECK(density.is_cuda(), "carry_plan's density is on a card");
  const int device = density.get_device_index();
  check_operand(density, Dtype::Byte, device, "carry_plan's density");
  check_operand(workspace, Dtype::Byte, device, "carry_plan's workspace");

  //: the record is read as whole 16-byte words
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(workspace.data_ptr()) % 16 == 0,
                  "carry_plan's workspace is 16-byte aligned");

  const int levels = static_cast<int>(density.size(1));
  STD_TORCH_CHECK(static_cast<std::int64_t>(widths.size()) == levels,
                  "carry_plan takes the width of each level of the density's depth");
  int width_bits[plan::kCarryMaxLevels] = {};
  for (int l = 0; l < levels; ++l)
    width_bits[l] = width_bits_of(widths[static_cast<std::size_t>(l)]);
  STD_TORCH_CHECK(tokens >= 1, "carry_plan takes a call of a token or more");
  STD_TORCH_CHECK(inner >= 0 && inner < levels,
                  "carry_plan's storage-innermost level is one of the call's");
  check_dv(dv);

  const std::int64_t words = (tokens + 31) / 32;
  //: a (row, level)'s mask: read head `g`'s at row `g`, the write side's at `G`, each over the write batch-heads
  int rows_masked[plan::kPlanRows] = {}, masked[plan::kPlanSides] = {};
  const std::uint32_t* mask[plan::kPlanRows][plan::kCarryMaxLevels] = {};
  for (std::size_t i = 0; i < masks.size(); ++i) {
    const Tensor& m = masks[i];
    const int s = static_cast<int>(slots[i]);
    const int row = s / plan::kCarryMaxLevels, level = s % plan::kCarryMaxLevels;
    check_operand(m, Dtype::Int, device, "a mask");
    STD_TORCH_CHECK(
        s >= 0 && row <= group && level < levels && mask[row][level] == nullptr,
        "carry_plan's slots are distinct (row, level)s of the density's rows and depth");
    STD_TORCH_CHECK(
        m.dim() == 4 && m.size(2) == words && m.size(3) == widths[static_cast<std::size_t>(level)],
        "a mask is int32 [B, H_w, ceil(T / 32), width], the width its level's");
    STD_TORCH_CHECK(m.size(0) * m.size(1) == heads[1], "a mask's batch-heads are the write side's");

    //: a (row, level)'s words are addressed by a 32-bit offset
    STD_TORCH_CHECK(m.numel() < (std::int64_t{1} << 31), "a mask holds fewer than 2^31 words");
    mask[row][level] = static_cast<const std::uint32_t*>(m.data_ptr());
    rows_masked[row] |= 1 << level;
    masked[row < group ? plan::kPlanRead : plan::kPlanWrite] |= 1 << level;
  }

  const std::int64_t each[plan::kPlanSides] = {heads[0], heads[1]};
  const int window = window_of(device);
  const plan::CarryPlanLayout layout =
      plan::carry_plan_layout(levels, width_bits, masked, each, tokens, window);
  STD_TORCH_CHECK(workspace.numel() >= layout.bytes,
                  "carry_plan's workspace holds the plan's layout");
  STD_TORCH_CHECK(layout.items < (std::int64_t{1} << 31), "carry_plan's items are fewer than 2^31");
  const Card& card = card_of(device);
  const int w = writers < 0 ? static_cast<int>(carry_plan_writers(card.sms, layout.items))
                            : static_cast<int>(writers < layout.items ? writers : layout.items);
  STD_TORCH_CHECK(w <= card.sms - 1, "carry_plan's writers leave the card a CTA for the search");
  const DeviceGuard guard(device);
  //: THE DESCRIPTOR'S ARM, the matcher's (`carry_plan_arm`), refused by name where the build carries none
  const plan::CarryPlanArm arm = plan::carry_plan_arm(d);
  STD_TORCH_CHECK(arm.levels == levels, "carry_plan's density has ", levels,
                  " levels; the descriptor's arm serves ", arm.levels);
  arm_switch<CarryPlanArmSet>({{arm.levels}}, [&](auto built) {
    constexpr int kLevels = decltype(built)::values[0];
    build_switch(card, [&](auto b) {
      constexpr ::fsla::arch::Build kB = decltype(b)::build;
      if constexpr (in_image(kB)) {
        using Bt = ::fsla::arch::BuildTag<kB>;
        const Args a =
            args_of(levels, width_bits, static_cast<int>(inner), rows_masked, each, group, tokens,
                    static_cast<int>(dv), window, w, part_bytes<Bt>(), mask);
        STD_TORCH_CHECK(a.sizes.bytes > 0, "carry_plan's search fits the card's shared memory");
        const cudaError_t launched = host::launch_arm<kLevels>(
            card, a, static_cast<const std::uint8_t*>(density.data_ptr()),
            static_cast<std::uint8_t*>(workspace.data_ptr()), current_stream());
        FSLA_CUDA_CHECK(launched);
      }
    });
  });
  return layout;
}

void carry_plan(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
                const std::vector<int64_t>& widths, const std::vector<int64_t>& heads,
                int64_t tokens, int64_t inner, int64_t dv, int64_t writers, const Tensor& density,
                Tensor& workspace, const std::vector<int64_t>& descriptor) {
  check_arch_table();
  STD_TORCH_CHECK(density.is_cuda(), "carry_plan's density is on a card");
  carry_plan_launch(
      masks, slots, widths, heads, tokens, inner, dv, writers, density, workspace,
      plan::checked_descriptor<plan::prefill::Kernel>(descriptor, density.get_device_index()));
}

int64_t carry_plan_bytes(const std::vector<int64_t>& widths, const std::vector<int64_t>& masked,
                         const std::vector<int64_t>& heads, int64_t tokens, int64_t device) {
  using namespace detail;
  STD_TORCH_CHECK(!widths.empty() && widths.size() <= plan::kCarryMaxLevels,
                  "carry_plan_bytes takes the digits of 1 to 4 levels");
  STD_TORCH_CHECK(masked.size() == plan::kPlanSides && heads.size() == plan::kPlanSides,
                  "carry_plan_bytes takes each side's masked levels and batch-heads");
  STD_TORCH_CHECK(tokens >= 1, "carry_plan_bytes takes a call of a token or more");
  int bits[plan::kCarryMaxLevels] = {};
  for (std::size_t l = 0; l < widths.size(); ++l) bits[l] = width_bits_of(widths[l]);
  const int listed[plan::kPlanSides] = {static_cast<int>(masked[0]), static_cast<int>(masked[1])};
  const std::int64_t each[plan::kPlanSides] = {heads[0], heads[1]};
  return plan::carry_plan_layout(static_cast<int>(widths.size()), bits, listed, each, tokens,
                                 window_of(static_cast<int>(device)))
      .bytes;
}

}  // namespace carry_plan
}  // namespace fsla
