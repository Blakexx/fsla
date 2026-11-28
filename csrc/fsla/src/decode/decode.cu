// THE T=1 DECODE STEP -- ONE KERNEL a call, an arm `(d_v, D, decay, G)`: resident CTAs visit write heads from a work
// queue; a visit's prologue stages its write head's and G read heads' digits, its walk updates the touched atoms of the
// state in place and reads them, and its finish writes its G query heads' outputs.
//
// THE SKELETON (KERNEL_STANDARDS section 19): the visits, the queue and the finish are the step's own; the prologue (the
// fold and its ballots, the lists and the term table) and the walk (the ring a warp) are stubs that leave the sums zero
// and the plane unchanged, so a step writes y = 0 / (0 + eps) for every query head. Each lands into this form in turn:
// docs/internals/decode/decode.md#build-order

#include "common/torch_seam.cuh"
#include <cuda_bf16.h>

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "common/smem_layout.cuh"
#include "common/state_page.cuh"
#include "decode.cuh"
#include "decode_api.cuh"
#include "decode_selection.inc"
#include "plan/decode/contract.h"
#include "plan/decode_launch.h"
#include "plan/environment.h"

namespace fsla {
namespace decode {
namespace detail {

//: THE STEP'S SHARED MEMORY: the write head a CTA's visit took, broadcast to its warps -- see docs/internals/decode/decode.md#queue
struct Visit;
template <class Bt>
using Smem = SmemLayout<Bt, 1, One<Visit, int>>;

//: THE STEP: a CTA takes write heads by the queue's cursor until none is left, and the last CTA out resets the queue
//: -- see docs/internals/decode/decode.md#queue
template <class Bt, int D_V, int LEVELS, bool DECAY, int GROUP>
__global__ __launch_bounds__(DecodePlan<Bt::build>::kThreads, 1) void decode_step_kernel(
    DecodeParams p) {
  constexpr int kCols = D_V + 1;
  int* const visit = Smem<Bt>::template get<Visit>();
  int32_t* const cursor = p.queue + 3 * p.bh_w;
  for (;;) {
    if (threadIdx.x == 0) *visit = atomicAdd(cursor, 1);
    __syncthreads();
    const int w = *visit;
    __syncthreads();
    if (w >= p.bh_w) break;

    //: THE FINISH: each of the write head's GROUP query heads, `num / (den + eps)`, its sums zeroed for the next step
    const int b = w / p.write_heads, h0 = (w % p.write_heads) * GROUP;
#pragma unroll 1
    for (int i = threadIdx.x; i < GROUP * p.d_v; i += blockDim.x) {
      const int q = b * p.heads + h0 + i / p.d_v, c = i % p.d_v;
      float* const sums = p.yacc + static_cast<int64_t>(q) * kCols;
      p.y[static_cast<int64_t>(q) * p.d_v + c] = __float2bfloat16(sums[c] / (sums[D_V] + p.eps));
    }
    __syncthreads();
#pragma unroll 1
    for (int i = threadIdx.x; i < GROUP * kCols; i += blockDim.x)
      p.yacc[static_cast<int64_t>(b * p.heads + h0 + i / kCols) * kCols + i % kCols] = 0.0f;
  }

  //: THE EXIT: every thread fences its own writes, the CTA meets, then thread 0 takes the exit count -- see docs/internals/decode/decode.md#queue
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(cursor + 1, 1) == p.ctas - 1) {
    cursor[0] = 0;
    cursor[1] = 0;
  }
}

//: THE STEP'S OWN FOOTPRINT, recompiled with this translation unit, so a test that reads it proves the binary is the
//: source -- see docs/internals/decode/decode.md#decodestampkernel
template <class Bt>
__global__ void decode_stamp_kernel(int64_t* out) {
  *out = static_cast<int64_t>(sizeof(DecodeParams)) * 1000003 + DecodePlan<Bt::build>::kWarps;
}

int step_warps(const Card& card) {
  int warps = 0;
  build_switch(card, [&](auto b) { warps = DecodePlan<decltype(b)::build>::kWarps; });
  return warps;
}

void check_f32(const Tensor& t, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.scalar_type() == Dtype::Float && t.is_contiguous(), name,
                  " is a contiguous CUDA fp32 tensor");
}

void check_i32(const Tensor& t, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.scalar_type() == Dtype::Int && t.is_contiguous(), name,
                  " is a contiguous CUDA int32 tensor");
}

//: a `[B, 1, heads, width]` operand's view, refused unless it is that shape on the device
Span span_of(const Tensor& t, int64_t B, int64_t heads, int64_t width, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.dim() == 4 && t.size(0) == B && t.size(1) == 1
                      && t.size(2) == heads && t.size(3) == width,
                  name, " must be a CUDA [", B, ", 1, ", heads, ", ", width, "] tensor, got ",
                  shape(t.sizes()));
  return Span{t.data_ptr(), t.stride(0), t.stride(2), t.stride(3)};
}

//: a `[B, 1, heads]` fp32 scale's view
Span scale_of(const Tensor& t, int64_t B, int64_t heads, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.scalar_type() == Dtype::Float && t.dim() == 3 && t.size(0) == B
                      && t.size(1) == 1 && t.size(2) == heads,
                  name, " must be a CUDA fp32 [", B, ", 1, ", heads, "] tensor, got ",
                  shape(t.sizes()));
  return Span{t.data_ptr(), t.stride(0), t.stride(2), 0};
}

}  // namespace detail

//: THE DECODE ARM SET over the generated selection header: the key `(d_v, levels, decay, group)` -- see docs/internals/common/arm_switch.md#arm-set
FSLA_DEFINE_ARM_SET(DecodeArmSet, DECODE);

std::vector<std::vector<int64_t>> fsla_decode_arms() { return DecodeArmSet::rows(); }

int64_t fsla_decode_build_stamp() {
  auto out = empty_cuda({1}, Dtype::Long);
  build_switch(current_card(), [&](auto b) {
    constexpr ::denseref::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB))
      detail::decode_stamp_kernel<::denseref::arch::BuildTag<kB>>
          <<<1, 1, 0, current_stream()>>>(out.mutable_data_ptr<int64_t>());
  });
  FSLA_CUDA_LAUNCH_CHECK();
  return item<int64_t>(out);
}

//: THE ONE LAUNCH SITE: the arm's kernel at the card's build, one wave of one CTA an SM -- see docs/internals/decode/decode.md#launch
void launch_decode_step(const Card& card, const plan::DecodeLaunch& launch, const DecodeParams& p) {
  const plan::DecodeArm& arm = launch.arm;
  auto stream = current_stream();
  arm_switch<DecodeArmSet>({{arm.d_v, arm.levels, arm.decay, arm.group}}, [&](auto built) {
    constexpr int kDv = decltype(built)::values[0], kLevels = decltype(built)::values[1];
    constexpr bool kDecay = decltype(built)::values[2] != 0;
    constexpr int kGroup = decltype(built)::values[3];
    build_switch(card, [&](auto b) {
      constexpr ::denseref::arch::Build kB = decltype(b)::build;
      if constexpr (in_image(kB)) {
        STD_TORCH_CHECK(launch.args.threads == DecodePlan<kB>::kThreads, "the descriptor's CTA is ",
                        launch.args.threads, " threads, the step's compiled plan ",
                        DecodePlan<kB>::kThreads);
        detail::decode_step_kernel<::denseref::arch::BuildTag<kB>, kDv, kLevels, kDecay, kGroup>
            <<<dim3(p.ctas), launch.args.threads, 0, stream>>>(p);
      }
    });
  });
  FSLA_CUDA_LAUNCH_CHECK();
}

Tensor fsla_decode_forward(std::vector<Tensor> read, std::vector<Tensor> write,
                           std::vector<Tensor> read_scale, std::vector<Tensor> write_scale,
                           std::optional<Tensor> dials, Tensor v, Tensor state, Tensor yacc,
                           Tensor queue, int64_t ctas, double eps,
                           std::vector<int64_t> descriptor) {
  check_arch_table();
  const int D = static_cast<int>(read.size());
  STD_TORCH_CHECK(
      D >= 1 && D <= kMaxLevels && static_cast<int>(write.size()) == D
          && static_cast<int>(read_scale.size()) == D && static_cast<int>(write_scale.size()) == D,
      "a decode step has 1 to 4 levels, each one read and one write row and scale; got ", D);
  STD_TORCH_CHECK(
      v.is_cuda() && v.dim() == 4 && v.size(1) == 1 && v.scalar_type() == Dtype::BFloat16,
      "v is the raw bf16 [B, 1, H_w, d_v] value, got ", shape(v.sizes()));
  const int64_t B = v.size(0), H_w = v.size(2), d_v = v.size(3), H = read[0].size(2);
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
    STD_TORCH_CHECK(read[l].scalar_type() == Dtype::Byte && write[l].scalar_type() == Dtype::Byte,
                    "the coefficient rows are u8; level ", l, " is ", read[l].scalar_type(),
                    " and ", write[l].scalar_type());
    p.read[l] = detail::span_of(read[l], B, H, width, "read[l]");
    p.write[l] = detail::span_of(write[l], B, H_w, width, "write[l]");
    p.read_scale[l] = detail::scale_of(read_scale[l], B, H, "read_scale[l]");
    p.write_scale[l] = detail::scale_of(write_scale[l], B, H_w, "write_scale[l]");
    p.widths[l] = width;
    p.row_offsets[l] = launch.args.row_offsets[l];
    p.stored[l] = launch.args.stored[l];
  }
  p.v = detail::span_of(v, B, H_w, d_v, "v");

  const int64_t page_bytes =
      launch.arm.d_v == 32 ? state_page::Blocks<32>::kBytes : state_page::Blocks<64>::kBytes;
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
  STD_TORCH_CHECK(dials.has_value() == (launch.arm.decay != 0), "the call's dials are ",
                  dials.has_value() ? "present" : "absent", "; the descriptor's arm is the ",
                  launch.arm.decay != 0 ? "decaying" : "non-decaying", " one");
  if (dials) {
    detail::check_f32(*dials, "dials");
    STD_TORCH_CHECK(
        dials->dim() == 2 && dials->size(0) == H_w && dials->size(1) == launch.layout.total_rows,
        "dials must be [H_w, sum_l width_l]");
    p.dials = dials->mutable_data_ptr<float>();
  }
  STD_TORCH_CHECK(ctas == -1 || ctas >= 1,
                  "ctas is -1 (the card's grid) or a gate's forced count of at least 1, got ",
                  ctas);

  //: `empty`, not `zeros`: every element is written by its write head's finisher -- see docs/internals/decode/decode.md#y
  auto y = empty_cuda({B * H, d_v}, Dtype::BFloat16, v.get_device_index());
  p.state = state.mutable_data_ptr<uint8_t>();
  p.y = reinterpret_cast<__nv_bfloat16*>(y.mutable_data_ptr());
  p.yacc = yacc.mutable_data_ptr<float>();
  p.queue = queue.mutable_data_ptr<int32_t>();
  p.atoms = launch.layout.atoms;
  p.bh_w = static_cast<int>(bh_w);
  p.heads = static_cast<int>(H);
  p.write_heads = static_cast<int>(H_w);
  p.d_v = static_cast<int>(d_v);
  p.levels = D;
  p.total_rows = launch.layout.total_rows;
  p.eps = static_cast<float>(eps);
  //: one wave of one CTA an SM, at most a CTA a write head, or a gate's forced count
  p.ctas = static_cast<int>(ctas >= 1 ? ctas : std::min<int64_t>(launch.args.sms, bh_w));
  launch_decode_step(card, launch, p);
  return y;
}

//: THE LAUNCH A DESCRIPTOR MEANS, for the host: the arm's `d_v`, levels, decay and group, the padding of the call's
//: value width, then the level widths and the stored levels (`kDecodeMaxLevels` each, 0 beyond the call's levels)
std::vector<int64_t> fsla_decode_launch(std::vector<int64_t> descriptor, int64_t device) {
  const auto launch = plan::decode_launch(
      plan::checked_descriptor<plan::decode::Kernel>(descriptor, static_cast<int>(device)));
  std::vector<int64_t> out = {launch.arm.d_v, launch.arm.levels, launch.arm.decay, launch.arm.group,
                              launch.args.pad};
  out.insert(out.end(), launch.args.widths, launch.args.widths + plan::kDecodeMaxLevels);
  out.insert(out.end(), launch.args.stored, launch.args.stored + plan::kDecodeMaxLevels);
  return out;
}

}  // namespace decode
}  // namespace fsla
