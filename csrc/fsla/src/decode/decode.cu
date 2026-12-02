// THE T=1 DECODE STEP -- ONE KERNEL a call, an arm `(d_v, D, G)`: resident CTAs visit write heads from a work
// queue; a visit's prologue stages its write head's and G read heads' digits and lists the touched atoms, its warps
// walk them -- each touched leaf of the state updated in place, then read -- and the head's last visit writes its G
// query heads' outputs (docs/specs/kernels/decode.md)
#include "common/torch_seam.cuh"
#include <cuda_bf16.h>

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "common/state_page.cuh"
#include "common/stamp_rows.cuh"
#include "decode.cuh"
#include "decode_kernel.cuh"
#include "decode_api.cuh"
#include "decode_stamps.cuh"
#include "decode_selection.inc"
#include "plan/decode/contract.h"
#include "plan/decode_launch.h"
#include "plan/environment.h"

namespace fsla {
namespace decode {
namespace detail {

//: FIXED by the stamps, no card's fact: a warp's row records a visit's 25 entries (its three parts' begins, its nine CTA barriers'
//: waits and its two fences' spans) for `kStampVisits` visits, and `kStampItems` walk items at 6 entries each (the copy's issue,
//: the ring wait's two edges, the item computed and a take's read); a CTA's later entries are counted past the row, not stored
inline constexpr std::uint32_t kStampVisits = 4, kStampVisit = 25, kStampItems = 64;
//: and the entries a warp's row holds beyond warpline's head: the launch's two marks (two entries each), the geometry's span,
//: the exit's fence and wait, then the visits' and the items' (docs/specs/measurement/stamps.md)
inline constexpr std::uint32_t kStampCap = 4 + 2 + 4 + kStampVisits * kStampVisit + 6 * kStampItems;

static_assert(static_cast<int>(decode::sites::kPrologue) == kPhaseStage
                  && static_cast<int>(decode::sites::kWalk) == kPhaseWalk
                  && static_cast<int>(decode::sites::kFinish) == kPhaseFold
                  && static_cast<int>(decode::sites::kStaged) == kSiteStaged
                  && static_cast<int>(decode::sites::kListed) == kSiteListed
                  && static_cast<int>(decode::sites::kTermed) == kSiteTermed
                  && static_cast<int>(decode::sites::kWalked) == kSiteWalked
                  && static_cast<int>(decode::sites::kFolded) == kSiteFolded
                  && static_cast<int>(decode::sites::kJoined) == kSiteJoined
                  && static_cast<int>(decode::sites::kCounted) == kSiteCounted
                  && static_cast<int>(decode::sites::kWritten) == kSiteWritten
                  && static_cast<int>(decode::sites::kTicket) == kSiteTicket
                  && static_cast<int>(decode::sites::kExit) == kSiteExit
                  && static_cast<int>(decode::sites::kCopy) == kSiteCopy
                  && static_cast<int>(decode::sites::kRing) == kSiteRing
                  && static_cast<int>(decode::sites::kTake) == kSiteTake
                  && static_cast<int>(decode::sites::kTaken) == kSiteTaken
                  && static_cast<int>(decode::sites::kConsumed) == kSiteConsumed
                  && static_cast<int>(decode::sites::kGeometry) == kSiteGeometry
                  && static_cast<int>(decode::sites::kFence) == kSiteFence,
              "a record names the sites the step's tracer stamps (decode_stamps.cuh)");

#if FSLA_STAMPED
//: THE VISIT'S STAMPS: the step's tracer in the stamped variant -- a part's begin (a region's `kPhaseBegin`, its site the part's
//: `Phase`: the prologue, the walk and the finish; the prologue's lists and terms and the finish's join and outputs stamp nothing),
//: a wait's two edges (a CTA barrier's end after warpline's `after_wait`), an issue, a point and a span's edges at their `Site`
template <std::uint32_t Cap>
struct VisitStamps {
  warpline::Cursor<Cap>& stamps;

  __device__ __forceinline__ void phase(int part) const {
    if (part == kPhaseStage || part == kPhaseWalk || part == kPhaseFold)
      stamps.stamp(warpline::id(warpline::kPhaseBegin, static_cast<std::uint32_t>(part)));
  }

  __device__ __forceinline__ void at(std::uint32_t kind, int site) const {
    stamps.stamp(warpline::id(kind, static_cast<std::uint32_t>(site)));
  }

  __device__ __forceinline__ void wait(int site) const { at(warpline::kWaitBegin, site); }

  __device__ __forceinline__ void met(int site) const {
    warpline::after_wait();
    at(warpline::kWaitEnd, site);
  }

  __device__ __forceinline__ void waited(int site) const { at(warpline::kWaitEnd, site); }

  __device__ __forceinline__ void issued(int site) const { at(warpline::kIssue, site); }

  __device__ __forceinline__ void mark(int site) const { at(decode::sites::kMark, site); }

  __device__ __forceinline__ void open(int site) const { at(decode::sites::kOpen, site); }

  __device__ __forceinline__ void close(int site) const { at(decode::sites::kClose, site); }
};
#endif

//: THE STEP: the launch's edges around the step's visits (`Step::run`) -- see docs/specs/kernels/decode.md
template <class Bt, int D_V, int LEVELS, int GROUP>
__global__ __launch_bounds__(DecodePlan<Bt::build, GROUP>::kThreads, 1) void decode_step_kernel(
    DecodeParams p) {
#if FSLA_STAMPED
  auto stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
  stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
#endif
  const Step<Bt, D_V, LEVELS, GROUP> step(p, static_cast<int>(threadIdx.x),
                                          static_cast<int>(blockIdx.x));
#if FSLA_STAMPED
  step.run(VisitStamps<kStampCap>{stamps});
#else
  step.run(NoPhases{});
#endif
#if FSLA_STAMPED
  stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
  stamps.close();
#endif
}

//: THE STEP'S OWN FOOTPRINT, recompiled with this translation unit, so a test that reads it proves the binary is the
//: source: its parameters' bytes and its warps at G 1 and at the wide group -- see docs/specs/kernels/decode.md
template <class Bt>
__global__ __launch_bounds__(1) void decode_stamp_kernel(int64_t* out) {
  *out = static_cast<int64_t>(sizeof(DecodeParams)) * 1000003
         + DecodePlan<Bt::build, 1>::kWarps * 64
         + DecodePlan<Bt::build, plan::kDecodeWideGroup>::kWarps;
}

void check_f32(const Tensor& t, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.scalar_type() == Dtype::Float && t.is_contiguous(), name,
                  " is a contiguous CUDA fp32 tensor");
}

void check_i32(const Tensor& t, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.scalar_type() == Dtype::Int && t.is_contiguous(), name,
                  " is a contiguous CUDA int32 tensor");
}

//: THE STEP'S 32-BIT BOUND: an operand's farthest element, the state's pages and the outputs' elements are under 2^31,
//: so the device forms every offset in 32 bits -- see docs/specs/kernels/decode.md
constexpr int64_t kOffsets = int64_t{1} << 31;

//: a view's strides, refused unless non-negative with its farthest element under 2^31 elements past its base
Span span_from(const Tensor& t, const int64_t (&sizes)[3], const int64_t (&strides)[3],
               const char* name) {
  int64_t far = 0;
  for (int i = 0; i < 3; ++i) {
    STD_TORCH_CHECK(strides[i] >= 0, name, " has a negative stride ", strides[i]);
    far += (sizes[i] - 1) * strides[i];
  }
  STD_TORCH_CHECK(
      far < kOffsets, name, "'s farthest element is ", far,
      " elements past its base; the decode step addresses an operand in 32 bits (under 2^31)");
  return Span{t.data_ptr(), static_cast<int32_t>(strides[0]), static_cast<int32_t>(strides[1]),
              static_cast<int32_t>(strides[2])};
}

//: a `[B, 1, heads, width]` operand's view, refused unless it is that shape on the device
Span span_of(const Tensor& t, int64_t B, int64_t heads, int64_t width, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.dim() == 4 && t.size(0) == B && t.size(1) == 1
                      && t.size(2) == heads && t.size(3) == width,
                  name, " must be a CUDA [", B, ", 1, ", heads, ", ", width, "] tensor, got ",
                  shape(t.sizes()));
  return span_from(t, {B, heads, width}, {t.stride(0), t.stride(2), t.stride(3)}, name);
}

//: a level's u8 rows, tile-major `[B, heads, 1, ceil(width / 16), 64, 16]` (the token is tile 0's line 0), refused unless
//: that shape with its tile contiguous: the view's strides are a sequence's and a head's, a block `kRowBlock` bytes on
Span rows_of(const Tensor& t, int64_t B, int64_t heads, int64_t width, const char* name) {
  const int64_t blocks = (width + kBlockDigits - 1) / kBlockDigits;
  STD_TORCH_CHECK(t.is_cuda() && t.scalar_type() == Dtype::Byte && t.dim() == 6 && t.size(0) == B
                      && t.size(1) == heads && t.size(2) == 1 && t.size(3) == blocks
                      && t.size(4) == kTileTokens && t.size(5) == kBlockDigits && t.stride(5) == 1
                      && t.stride(4) == kBlockDigits && t.stride(3) == kRowBlock,
                  name, " must be the CUDA u8 tile-major rows [", B, ", ", heads, ", 1, ", blocks,
                  ", 64, 16], a tile contiguous, got ", shape(t.sizes()));
  return span_from(t, {B, heads, blocks * kRowBlock}, {t.stride(0), t.stride(1), 1}, name);
}

//: a head-major `[B, heads, 1]` fp32 scale's view
Span scale_of(const Tensor& t, int64_t B, int64_t heads, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.scalar_type() == Dtype::Float && t.dim() == 3 && t.size(0) == B
                      && t.size(1) == heads && t.size(2) == 1,
                  name, " must be a CUDA fp32 [", B, ", ", heads, ", 1] tensor (head-major), got ",
                  shape(t.sizes()));
  return span_from(t, {B, heads, 1}, {t.stride(0), t.stride(1), 0}, name);
}

}  // namespace detail

//: THE DECODE ARM SET over the generated selection header: the key `(d_v, levels, group)` -- see docs/rules/kernels/uniform-switch.md
FSLA_DEFINE_ARM_SET(DecodeArmSet, DECODE);

std::vector<std::vector<int64_t>> fsla_decode_arms() { return DecodeArmSet::rows(); }

int64_t fsla_decode_build_stamp() {
  auto out = empty_cuda({1}, Dtype::Long);
  build_switch(current_card(), [&](auto b) {
    constexpr ::fsla::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB))
      detail::decode_stamp_kernel<::fsla::arch::BuildTag<kB>>
          <<<1, 1, 0, current_stream()>>>(out.mutable_data_ptr<int64_t>());
  });
  FSLA_CUDA_LAUNCH_CHECK();
  return item<int64_t>(out);
}

//: THE ONE LAUNCH SITE: the arm's kernel at the card's build, one wave of one CTA an SM -- see docs/specs/kernels/decode.md
void launch_decode_step(const Card& card, const plan::DecodeLaunch& launch, const DecodeParams& p) {
  const plan::DecodeArm& arm = launch.arm;
  auto stream = current_stream();
  arm_switch<DecodeArmSet>({{arm.d_v, arm.levels, arm.group}}, [&](auto built) {
    constexpr int kDv = decltype(built)::values[0], kLevels = decltype(built)::values[1];
    constexpr int kGroup = decltype(built)::values[2];
    build_switch(card, [&](auto b) {
      constexpr ::fsla::arch::Build kB = decltype(b)::build;
      if constexpr (in_image(kB)) {
        constexpr int kThreads = DecodePlan<kB, kGroup>::kThreads;
        STD_TORCH_CHECK(launch.args.threads == kThreads, "the descriptor's CTA is ",
                        launch.args.threads, " threads, the step's compiled plan ", kThreads);
        using Bt = ::fsla::arch::BuildTag<kB>;
        const auto kernel = detail::decode_step_kernel<Bt, kDv, kLevels, kGroup>;
        constexpr auto kSmem = detail::Step<Bt, kDv, kLevels, kGroup>::Smem::kBytes;
        //: the rings' bytes past the 48 KB a launch reserves by default: set once an arm
        static const bool kReserved = [&] {
          FSLA_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(kSmem)));
          return true;
        }();
        (void)kReserved;
        if (stamp_rows::bind(stream, "decode_step_kernel", dim3(p.ctas), launch.args.threads,
                             detail::kStampCap))
          kernel<<<dim3(p.ctas), launch.args.threads, kSmem, stream>>>(p);
      }
    });
  });
  FSLA_CUDA_LAUNCH_CHECK();
}

Tensor fsla_decode_forward(std::vector<Tensor> read, std::vector<Tensor> write,
                           std::vector<Tensor> read_scale, std::vector<Tensor> write_scale,
                           Tensor v, Tensor state, Tensor yacc, Tensor queue, int64_t ctas,
                           double eps, std::vector<int64_t> descriptor) {
  check_arch_table();
  const int D = static_cast<int>(read.size());
  STD_TORCH_CHECK(
      D >= 1 && D <= kMaxLevels && static_cast<int>(write.size()) == D
          && static_cast<int>(read_scale.size()) == D && static_cast<int>(write_scale.size()) == D,
      "a decode step has 1 to 4 levels, each one read and one write row and scale; got ", D);
  STD_TORCH_CHECK(
      v.is_cuda() && v.dim() == 4 && v.size(1) == 1 && v.scalar_type() == Dtype::BFloat16,
      "v is the raw bf16 [B, 1, H_w, d_v] value, got ", shape(v.sizes()));
  const int64_t B = v.size(0), H_w = v.size(2), d_v = v.size(3), H = read[0].size(1);
  STD_TORCH_CHECK(H_w >= 1 && H % H_w == 0, "the read side's ", H,
                  " query heads are a whole group of the ", H_w, " write heads");
  const int64_t bh_w = B * H_w;

  //: THE DESCRIPTOR'S LAUNCH: the arm and its arguments from the call's facts; the operands must be the shape it says
  const Card& card = card_of(v.get_device_index());
  const plan::DecodeLaunch launch = plan::decode_launch(
      plan::checked_descriptor<plan::decode::Kernel>(descriptor, v.get_device_index()));
  STD_TORCH_CHECK(launch.arm.levels == D, "the call has ", D,
                  " levels; the descriptor's arm serves ", launch.arm.levels);
  STD_TORCH_CHECK(launch.arm.group * H_w == H, "the descriptor's arm reads ", launch.arm.group,
                  " query heads a write head; the call's bundle has ", H, " over ", H_w);
  STD_TORCH_CHECK(d_v + launch.args.pad == launch.arm.d_v, "v is ", d_v,
                  " channels wide; the descriptor's arm serves ", launch.arm.d_v, " padded by ",
                  launch.args.pad);
  STD_TORCH_CHECK(plan::decode_order_lawful(launch),
                  "the descriptor's stored levels are no permutation of its ", D, " levels");

  DecodeParams p{};
  for (int l = 0; l < D; ++l) {
    const int width = launch.args.widths[l];
    p.read[l] = detail::rows_of(read[l], B, H, width, "read[l]");
    p.write[l] = detail::rows_of(write[l], B, H_w, width, "write[l]");
    p.read_scale[l] = detail::scale_of(read_scale[l], B, H, "read_scale[l]");
    p.write_scale[l] = detail::scale_of(write_scale[l], B, H_w, "write_scale[l]");
    p.widths[l] = width;
    p.row_offsets[l] = launch.args.row_offsets[l];
    p.stored[l] = launch.args.stored[l];
  }
  p.v = detail::span_of(v, B, H_w, d_v, "v");

  const int64_t page_bytes = state_page::Geometry{static_cast<uint32_t>(launch.arm.d_v)}.atom();
  STD_TORCH_CHECK(state.is_cuda() && state.scalar_type() == Dtype::Byte && state.is_contiguous()
                      && state.dim() == 3 && state.size(0) == bh_w
                      && state.size(1) == launch.layout.atoms && state.size(2) == page_bytes,
                  "the state is the contiguous CUDA uint8 [B H_w, N / ", kAtomLeaves, ", ",
                  page_bytes, "] = [", bh_w, ", ", launch.layout.atoms, ", ", page_bytes,
                  "] pages; got ", shape(state.sizes()));
  detail::check_f32(yacc, "yacc");
  detail::check_i32(queue, "queue");
  STD_TORCH_CHECK(yacc.dim() == 2 && yacc.size(0) == B * H && yacc.size(1) == launch.arm.d_v + 1,
                  "yacc must be [B H, DV + 1] = [", B * H, ", ", launch.arm.d_v + 1, "]");
  STD_TORCH_CHECK(queue.dim() == 1 && queue.size(0) == 3 * bh_w + 2,
                  "queue must be [3 B H_w + 2] int32");
  STD_TORCH_CHECK(
      bh_w * launch.layout.atoms < detail::kOffsets
          && B * H * (launch.arm.d_v + 1) < detail::kOffsets,
      "the decode step numbers the state's pages and the outputs' elements in 32 bits (under 2^31); ",
      "this call has ", bh_w * launch.layout.atoms, " pages and ", B * H * (launch.arm.d_v + 1),
      " sums");
  STD_TORCH_CHECK(ctas == -1 || ctas >= 1,
                  "ctas is -1 (the card's grid) or a gate's forced count of at least 1, got ",
                  ctas);

  //: `empty`, not `zeros`: every element is written by its write head's finisher -- see docs/specs/kernels/decode.md
  auto y = empty_cuda({B * H, d_v}, Dtype::BFloat16, v.get_device_index());
  p.state = state.mutable_data_ptr<uint8_t>();
  p.y = reinterpret_cast<__nv_bfloat16*>(y.mutable_data_ptr());
  p.yacc = yacc.mutable_data_ptr<float>();
  p.queue = queue.mutable_data_ptr<int32_t>();
  p.atoms = static_cast<int>(launch.layout.atoms);
  p.bh_w = static_cast<int>(bh_w);
  p.write_heads = static_cast<int>(H_w);
  p.by_bh_w = divisor_of(p.bh_w);
  p.by_write_heads = divisor_of(p.write_heads);
  p.d_v = static_cast<int>(d_v);
  p.levels = D;
  p.total_rows = launch.layout.total_rows;
  p.eps = static_cast<float>(eps);
  const plan::DecodeGrid grid =
      plan::decode_grid(launch.arm, launch.args, bh_w, launch.layout.atoms, ctas);
  p.ctas = grid.ctas;
  p.visits = grid.visits;
  launch_decode_step(card, launch, p);
  return y;
}

//: THE LAUNCH A DESCRIPTOR MEANS, for the host: the arm's `d_v`, levels and group, the padding of the call's
//: value width, then the level widths and the stored levels (`kDecodeMaxLevels` each, 0 beyond the call's levels)
std::vector<int64_t> fsla_decode_launch(std::vector<int64_t> descriptor, int64_t device) {
  const auto launch = plan::decode_launch(
      plan::checked_descriptor<plan::decode::Kernel>(descriptor, static_cast<int>(device)));
  std::vector<int64_t> out = {launch.arm.d_v, launch.arm.levels, launch.arm.group, launch.args.pad};
  out.insert(out.end(), launch.args.widths, launch.args.widths + plan::kDecodeMaxLevels);
  out.insert(out.end(), launch.args.stored, launch.args.stored + plan::kDecodeMaxLevels);
  return out;
}

}  // namespace decode
}  // namespace fsla
