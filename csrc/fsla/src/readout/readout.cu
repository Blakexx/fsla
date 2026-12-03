// THE PREFILL'S READOUT -- hand CUDA: a CTA one read head's tile of tokens, `y = num / (den + eps / r)` in fp32 written bf16. Design of record:
// docs/specs/kernels/intra.md#readout. Gate: `tests/oracle/test_readout_vs_model.py` (`y` against the host model, bit for bit, the device
// tier).
//
// The op's host half: every operand checked and every form the kernel does not build refused by name before any launch, the arguments from
// the call's shape, the launch of the call's arm (its own unit: readout_arm.cuh, the family in arms.bzl).

#include "common/torch_seam.cuh"

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "plan/environment.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_arms.h"
#include "readout/readout.cuh"
#include "readout/readout_launch.cuh"
#include "readout_selection.inc"

namespace fsla {
namespace readout {

//: THE READOUT'S ARM SET over the generated selection header: the key `(levels)` -- see docs/rules/kernels/uniform-switch.md
FSLA_DEFINE_ARM_SET(ReadoutArmSet, READOUT);

std::vector<std::vector<int64_t>> fsla_readout_arms() { return ReadoutArmSet::rows(); }

namespace host {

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

//: an operand's first byte on the 16 bytes a step's access reads or writes
void check_aligned(const Tensor& t, const char* name) {
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0, name,
                  " starts on 16 bytes");
}

//: FIXED by CUDA: a grid's second extent, the call's sequences, at most
constexpr int64_t kMostSequences = 65535;

}  // namespace host

void readout(const Tensor& num, const Tensor& den, const std::vector<Tensor>& read_scales,
             double eps, Tensor& y, const std::vector<int64_t>& descriptor) {
  check_arch_table();
  using namespace host;
  STD_TORCH_CHECK(num.is_cuda() && num.dim() == 4, "num is a CUDA [B, T, H, d_v] tensor, got ",
                  shape(num.sizes()));
  const int device = num.get_device_index();
  const int64_t B = num.size(0), T = num.size(1), H = num.size(2), d_v = num.size(3);
  const int levels = static_cast<int>(read_scales.size());
  STD_TORCH_CHECK(levels >= 1 && levels <= detail::kMaxLevels, "the readout of ", levels,
                  " levels is not built: it takes 1 to 4");
  STD_TORCH_CHECK(
      d_v >= detail::kStepChannels && d_v % detail::kStepChannels == 0, "the readout of ", d_v,
      " value channels is not built: it reads `num` and writes `y` at stride d_v in 8-channel steps, a multiple of 8");
  //: a tile's offsets into the planes are 32-bit, its CTAs a sequence's fewer than 2^31
  const int64_t tiles = (T + detail::kTileTokens - 1) / detail::kTileTokens;
  STD_TORCH_CHECK(
      T >= 1 && B >= 1 && B <= kMostSequences && H >= 1
          && detail::kTileTokens * H * d_v < (int64_t{1} << 31) && tiles * H < (int64_t{1} << 31),
      "the readout takes 1 to 65535 sequences, a token or more and a tile of 64 tokens' "
      "planes under 2^31 values, got ",
      shape(num.sizes()));
  check(num, Dtype::Float, device, {B, T, H, d_v}, "num");
  check(den, Dtype::Float, device, {B, T, H}, "den");
  check(y, Dtype::BFloat16, device, {B, T, H, d_v}, "y");
  check_aligned(num, "num");
  check_aligned(y, "y");

  detail::Args a{};
  a.num = static_cast<const float*>(num.data_ptr());
  a.den = static_cast<const float*>(den.data_ptr());
  a.y = static_cast<__nv_bfloat16*>(y.data_ptr());
  for (int l = 0; l < levels; ++l) {
    const Tensor& scale = read_scales[static_cast<size_t>(l)];
    check(scale, Dtype::Float, device, {B, H, T}, "a read level's scales");
    a.scales[l] = static_cast<const float*>(scale.data_ptr());
  }
  a.tokens = static_cast<int>(T);
  a.heads = static_cast<int>(H);
  a.channels = static_cast<int>(d_v);
  a.steps = static_cast<int>(d_v / detail::kStepChannels);
  a.advance_tokens = detail::kThreads / a.steps;
  a.advance_steps = detail::kThreads % a.steps;
  a.eps = static_cast<float>(eps);

  const dim3 grid(static_cast<unsigned>(tiles * H), static_cast<unsigned>(B));
  const Card& card = card_of(device);
  //: THE DESCRIPTOR'S ARM, the matcher's (`readout_arm`), refused by name where the build carries none
  const plan::ReadoutArm arm =
      plan::readout_arm(plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device));
  STD_TORCH_CHECK(arm.levels == levels, "the call reads ", levels,
                  " levels' scales; the descriptor's arm serves ", arm.levels);
  const DeviceGuard guard(device);
  arm_switch<ReadoutArmSet>({{arm.levels}}, [&](auto built) {
    constexpr int kLevels = decltype(built)::values[0];
    const cudaError_t launched = host::launch_arm<kLevels>(card, a, grid, current_stream());
    FSLA_CUDA_CHECK(launched);
  });
}

}  // namespace readout
}  // namespace fsla
