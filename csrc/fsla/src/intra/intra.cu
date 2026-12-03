// THE INTRA -- hand CUDA: a CTA two items (a read head's 64-token row tile each) of a window and a write head, FlashAttention-3's form. Design of
// record: docs/specs/kernels/intra.md. Gate: `tests/oracle/test_intra_vs_oracle.py` (`num` and `den` against the fp64 within-window term, the
// device tier).
//
// The op's host half: every operand checked and every form the kernel does not build refused by name before any launch, the arguments from
// the call's shape, the values' tensor map, the launch of the call's arm (its own unit: intra_arm.cuh, the family in arms.bzl).

#include "common/torch_seam.cuh"

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "common/tensor_map.cuh"
#include "intra/intra.cuh"
#include "intra/intra_launch.cuh"
#include "intra_selection.inc"
#include "plan/environment.h"
#include "plan/levels.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_arms.h"

namespace fsla {
namespace intra {

//: THE INTRA'S ARM SET over the generated selection header: the key `(channels, window)` -- see docs/rules/kernels/uniform-switch.md
FSLA_DEFINE_ARM_SET(IntraArmSet, INTRA);

std::vector<std::vector<int64_t>> fsla_intra_arms() { return IntraArmSet::rows(); }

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

//: FIXED by the kernel's contract (docs/specs/kernels/intra.md#contract): a level's widths, the value width's granule (a brick's 8
//: channels, the edges' 16-byte lines at stride `d_v`) and its most
constexpr int64_t kLeastWidth = 16, kMostWidth = 256, kChannelGranule = 8, kMostChannels = 128;

}  // namespace host

void intra(const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
           const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
           const Tensor& values, Tensor& num, Tensor& den, bool dependent,
           const std::vector<int64_t>& descriptor) {
  check_arch_table();
  using namespace host;
  STD_TORCH_CHECK(values.is_cuda() && values.dim() == 4,
                  "values is a CUDA [B, T, H_w, d_v] tensor, got ", shape(values.sizes()));
  const int device = values.get_device_index();
  const int64_t B = values.size(0), T = values.size(1), H_w = values.size(2), d_v = values.size(3);
  const int levels = static_cast<int>(widths.size());
  STD_TORCH_CHECK(levels >= 1 && levels <= detail::kMaxLevels, "the intra of ", levels,
                  " levels is not built: it takes 1 to 4");
  STD_TORCH_CHECK(read_rows.size() == widths.size() && write_rows.size() == widths.size()
                      && write_scales.size() == widths.size(),
                  "the read rows, the write rows and the write scales are one a level");
  STD_TORCH_CHECK(
      d_v % kChannelGranule == 0 && d_v >= kChannelGranule && d_v <= kMostChannels, "the intra of ",
      d_v,
      " value channels is not built: it reads and adds at stride d_v in 8-channel bricks, a multiple of 8 up to 128");
  STD_TORCH_CHECK(
      T >= 1 && T < (int64_t{1} << 31) && B >= 1 && B <= 65535 && H_w >= 1 && H_w <= 65535,
      "the intra takes 1 to 2^31 - 1 tokens, 1 to 65535 sequences and write heads, got ",
      shape(values.sizes()));
  check(values, Dtype::BFloat16, device, {B, T, H_w, d_v}, "values");
  STD_TORCH_CHECK(
      read_rows[0].dim() == 6 && read_rows[0].size(1) % H_w == 0,
      "a level's read rows are [B, H, tiles, blocks, 64, 16], H a multiple of the write heads, got ",
      shape(read_rows[0].sizes()));
  const int64_t H = read_rows[0].size(1), group = H / H_w;
  const int64_t tiles = (T + plan::kRowTileTokens - 1) / plan::kRowTileTokens;

  detail::Args a{};
  a.batch = static_cast<int>(B);
  a.tokens = static_cast<int>(T);
  a.write_heads = static_cast<int>(H_w);
  a.group = static_cast<int>(group);
  a.levels = levels;
  a.d_v = static_cast<int>(d_v);
  a.tiles = static_cast<int>(tiles);
  a.unit = 1.0f;
  for (int l = 0; l < levels; ++l) {
    const int64_t width = widths[static_cast<size_t>(l)];
    STD_TORCH_CHECK(
        width >= kLeastWidth && width <= kMostWidth && (width & (width - 1)) == 0,
        "the intra of a level ", width,
        " wide is not built: a level is a power of two from 16 to 256 (the seam pads the rest)");
    const int64_t blocks = width / plan::kRowBlockDigits;
    check(read_rows[static_cast<size_t>(l)], Dtype::Byte, device,
          {B, H, tiles, blocks, plan::kRowTileTokens, plan::kRowBlockDigits},
          "a level's read rows");
    check(write_rows[static_cast<size_t>(l)], Dtype::Byte, device,
          {B, H_w, tiles, blocks, plan::kRowTileTokens, plan::kRowBlockDigits},
          "a level's write rows");
    check(write_scales[static_cast<size_t>(l)], Dtype::Float, device, {B, H_w, T},
          "a level's write scales");
    a.blocks[l] = static_cast<int>(blocks);
    a.unit *= 1.0f / static_cast<float>(plan::kRowTop * plan::kRowTop);
    a.read_rows[l] = static_cast<const uint8_t*>(read_rows[static_cast<size_t>(l)].data_ptr());
    a.write_rows[l] = static_cast<const uint8_t*>(write_rows[static_cast<size_t>(l)].data_ptr());
    a.write_scales[l] = static_cast<const float*>(write_scales[static_cast<size_t>(l)].data_ptr());
  }
  check(num, Dtype::Float, device, {B, T, H, d_v}, "num");
  check(den, Dtype::Float, device, {B, T, H}, "den");
  a.num = static_cast<float*>(num.data_ptr());
  a.den = static_cast<float*>(den.data_ptr());

  const Card& card = card_of(device);
  const int window = plan::window_of_cc(card.cc);
  STD_TORCH_CHECK(window > 0, "the intra is not built for compute capability ", card.cc,
                  ": no window is derived for it");
  //: THE GRID: a window's pairs of items (its row tiles times the read heads, two a CTA) for each window, a write head, a sequence
  const int64_t windows = (T + window - 1) / window;
  const int64_t pairs =
      (window / plan::kRowTileTokens * group + detail::kConsumers - 1) / detail::kConsumers;
  STD_TORCH_CHECK(windows * pairs < (int64_t{1} << 31),
                  "the intra's grid is fewer than 2^31 CTAs a write head");
  a.windows = static_cast<int>(windows);
  a.pairs = static_cast<int>(pairs);
  encode_map_3d(&a.values, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, values.data_ptr(), H_w * d_v, T, B,
                detail::kBrickChannels, detail::kHalfTokens, CU_TENSOR_MAP_SWIZZLE_NONE);

  const dim3 grid(static_cast<unsigned>(windows * pairs), static_cast<unsigned>(H_w),
                  static_cast<unsigned>(B));
  //: THE DESCRIPTOR'S ARM, the matcher's (`intra_arm`), refused by name where the build carries none
  const plan::IntraArm arm =
      plan::intra_arm(plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device));
  STD_TORCH_CHECK(arm.channels == plan::prefill_stored_width(d_v), "the values are ", d_v,
                  " channels, a tile of ", plan::prefill_stored_width(d_v),
                  "; the descriptor's arm runs a tile of ", arm.channels);
  STD_TORCH_CHECK(arm.window == window, "the card's window is ", window,
                  " tokens; the descriptor's arm runs ", arm.window);
  const DeviceGuard guard(device);
  arm_switch<IntraArmSet>({{arm.channels, arm.window}}, [&](auto built) {
    constexpr int kChannels = decltype(built)::values[0], kWindow = decltype(built)::values[1];
    const cudaError_t launched =
        host::launch_arm<kChannels, kWindow>(card, a, grid, current_stream(), dependent);
    FSLA_CUDA_CHECK(launched);
  });
}

}  // namespace intra
}  // namespace fsla
