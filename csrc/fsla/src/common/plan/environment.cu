// csrc/fsla/src/common/plan/environment.cu -- a device's facts read once, and the descriptors made
// from them, a kernel's contract at a time. see docs/specs/interface/descriptors.md

#include "common/torch_seam.cuh"
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <string>

#include "plan/carry_plan.h"
#include "plan/decode/contract.h"
#include "plan/decode_launch.h"
#include "plan/environment.h"
#include "plan/levels.h"
#include "plan/plan_api.cuh"
#include "plan/prefill/contract.h"
#include "plan/produce_arms.h"
#include "plan/produce/contract.h"
#include "plan/produce_backward/contract.h"
#include "plan/segments.h"

namespace fsla::plan {

namespace {

template <typename K>
typename K::Descriptor settle_device(const DeviceFacts& facts);

//: THE ONE READ of a device: the properties and attributes the schema's DEVICE facts name, refused unless every kernel's contract holds the device
DeviceFacts read_device(int device) {
  cudaDeviceProp prop{};
  FSLA_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int smem_per_sm = 0, smem_per_cta_optin = 0;
  FSLA_CUDA_CHECK(
      cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
  FSLA_CUDA_CHECK(
      cudaDeviceGetAttribute(&smem_per_cta_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  const int cc = prop.major * 100 + prop.minor * 10;
  char pci[16];
  std::snprintf(pci, sizeof pci, "0x%x", prop.pciDeviceID);
  const std::string model = "cc=" + std::to_string(cc) + " pci=" + pci + " name=" + prop.name;
  Named read = {{"cc", cc},
                {"regs_per_sm", prop.regsPerMultiprocessor},
                {"smem_per_sm", smem_per_sm},
                {"smem_per_cta_optin", smem_per_cta_optin},
                {"max_threads_per_sm", prop.maxThreadsPerMultiProcessor},
                {"sm_count", prop.multiProcessorCount}};
  DeviceFacts facts{std::move(read), model, cc, prop.multiProcessorCount};
  settle_device<decode::Kernel>(facts);
  settle_device<prefill::Kernel>(facts);
  settle_device<produce::Kernel>(facts);
  settle_device<produce_backward::Kernel>(facts);
  return facts;
}

//: THE DEVICE'S DESCRIPTOR for kernel `K`: the read settled against `K`'s contract, refused when no context holds it
template <typename K>
typename K::Descriptor settle_device(const DeviceFacts& facts) {
  const Planned<K> planned = device_descriptor<K>(facts.read, facts.model);
  STD_TORCH_CHECK(planned.ok(), planned.refusal,
                  ". This binary is closed-world: it runs the devices the contract holds and "
                  "refuses the rest.");
  return planned.descriptor;
}

//: the device's descriptor for kernel `K`, settled once a device
template <typename K>
const typename K::Descriptor& kernel_device(int device) {
  static std::mutex mu;
  static std::map<int, typename K::Descriptor> settled;
  const std::lock_guard<std::mutex> hold(mu);
  const auto at = settled.find(device);
  if (at != settled.end()) return at->second;
  return settled.emplace(device, settle_device<K>(device_facts(device))).first->second;
}

//: THE KERNELS the planner serves: `run` is called with the definition of the one named `kernel`
template <typename Run>
auto with_kernel(const std::string& kernel, Run run) {
  if (kernel == decode::Kernel::name) return run(decode::Kernel{});
  if (kernel == produce::Kernel::name) return run(produce::Kernel{});
  if (kernel == produce_backward::Kernel::name) return run(produce_backward::Kernel{});
  STD_TORCH_CHECK(kernel == prefill::Kernel::name, "no kernel '", kernel,
                  "' is planned: the kernels are ", decode::Kernel::name, ", ",
                  prefill::Kernel::name, ", ", produce::Kernel::name, ", ",
                  produce_backward::Kernel::name);
  return run(prefill::Kernel{});
}

Named named_call(const std::string& kernel, const std::vector<int64_t>& call,
                 const std::string_view* names, std::size_t count) {
  STD_TORCH_CHECK(call.size() == count, "a ", kernel, " call supplies ", count, " facts, got ",
                  call.size());
  Named named;
  for (std::size_t i = 0; i < call.size(); ++i) named.emplace_back(names[i], call[i]);
  return named;
}

}  // namespace

const DeviceFacts& device_facts(int device) {
  static std::mutex mu;
  static std::map<int, DeviceFacts> read;
  const std::lock_guard<std::mutex> hold(mu);
  const auto at = read.find(device);
  if (at != read.end()) return at->second;
  return read.emplace(device, read_device(device)).first->second;
}

template <typename K>
typename K::Descriptor descriptor_of(int device, const Named& call) {
  const DeviceFacts& facts = device_facts(device);
  const Planned<K> planned = describe<K>(kernel_device<K>(device), call, facts.model);
  STD_TORCH_CHECK(planned.ok(), planned.refusal);
  return planned.descriptor;
}

template <typename K>
typename K::Descriptor checked_descriptor(const std::vector<std::int64_t>& words_, int device) {
  const Planned<K> planned = from_words<K>(words_);
  STD_TORCH_CHECK(planned.ok(), planned.refusal);
  const std::vector<std::string> differs =
      device_differs<K>(planned.descriptor, kernel_device<K>(device));
  if (!differs.empty()) {
    std::string text;
    for (const std::string& fact : differs) text += " " + fact + ";";
    STD_TORCH_CHECK(false, "the descriptor was made for another device than ", device, ":", text,
                    " the device: ", device_facts(device).model);
  }
  return planned.descriptor;
}

template decode::Kernel::Descriptor descriptor_of<decode::Kernel>(int, const Named&);
template decode::Kernel::Descriptor checked_descriptor<decode::Kernel>(
    const std::vector<std::int64_t>&, int);
template prefill::Kernel::Descriptor descriptor_of<prefill::Kernel>(int, const Named&);
template prefill::Kernel::Descriptor checked_descriptor<prefill::Kernel>(
    const std::vector<std::int64_t>&, int);
template produce::Kernel::Descriptor descriptor_of<produce::Kernel>(int, const Named&);
template produce::Kernel::Descriptor checked_descriptor<produce::Kernel>(
    const std::vector<std::int64_t>&, int);
template produce_backward::Kernel::Descriptor descriptor_of<produce_backward::Kernel>(int,
                                                                                      const Named&);
template produce_backward::Kernel::Descriptor checked_descriptor<produce_backward::Kernel>(
    const std::vector<std::int64_t>&, int);

namespace {

//: the descriptor states `fact` as a point: the call's operands are that value
void same_fact(Interval stated, std::int64_t held, const std::string& fact) {
  STD_TORCH_CHECK(stated.point() && stated.lo == held, "the call's ", fact, " is ", held,
                  "; the descriptor states ", stated.lo,
                  " (the operands are not the descriptor's form)");
}

//: THE DESCRIPTOR OF PROFILE `K`, checked against the device and the call's operands; its matcher's arm's `lo`
template <typename K>
int profile_arm(const std::vector<std::int64_t>& words, int device, const ProduceCall& call) {
  using R = typename K::Reader;
  const auto d = checked_descriptor<K>(words, device);
  same_fact(R::levels(d), static_cast<std::int64_t>(call.widths.size()), "levels");
  const Interval stated[4] = {R::width_1(d), R::width_2(d), R::width_3(d), R::width_4(d)};
  for (std::size_t l = 0; l < 4; ++l)
    same_fact(stated[l], l < call.widths.size() ? call.widths[l] : 0,
              "level " + std::to_string(l + 1) + "'s width");
  same_fact(R::group(d), call.group, "group");
  same_fact(R::write_heads(d), call.write_heads, "write heads");
  same_fact(R::hidden(d), call.hidden, "hidden width");
  same_fact(R::d_v(d), call.d_v, "d_v");
  same_fact(R::tokens(d), call.tokens, "tokens");
  same_fact(R::batch_heads(d), call.batch_heads, "batch heads");
  same_fact(R::solve_softmax(d), call.solves[0], "softmax solve");
  same_fact(R::solve_entmax_15(d), call.solves[1], "entmax 1.5 solve");
  same_fact(R::solve_entmax_2(d), call.solves[2], "entmax 2 solve");
  same_fact(R::copy_tied(d), call.tied, "tied copy");
  return produce_arm(d).lo;
}

//: the window of the card `device`, in tokens; a card with none is refused
int window_of_device(int64_t device) {
  const int window = window_of_cc(device_facts(static_cast<int>(device)).cc);
  STD_TORCH_CHECK(window > 0, "no window is derived for this card");
  return window;
}

//: A STEP'S SHAPE from an entry's arguments (`plan::step_shape`), a part outside the op's refused
StepShape shape_of(const std::vector<int64_t>& widths, const std::vector<int64_t>& masked,
                   const std::vector<int64_t>& heads, int64_t value_width) {
  STD_TORCH_CHECK(masked.size() == kPlanSides && heads.size() == kPlanSides,
                  "a step has each side's masked levels and batch-heads");
  const StepShape s = step_shape(widths.data(), static_cast<int64_t>(widths.size()), masked.data(),
                                 heads.data(), value_width);
  STD_TORCH_CHECK(
      s.levels > 0, "a step has 1 to ", kCarryMaxLevels,
      " levels, each a power of two from 2 to 256 wide, a batch-head or more a side "
      "(the read side's a whole number of the write side's) and a value channel or more");
  return s;
}

}  // namespace

std::vector<int64_t> fsla_segment_plan(int64_t length, int64_t max_tokens, int64_t max_heads,
                                       int64_t batch, int64_t heads, int64_t device) {
  STD_TORCH_CHECK(length >= 1 && batch >= 1 && heads >= 1 && max_tokens >= kNoMaximum
                      && max_heads >= kNoMaximum,
                  "a segment plan takes a token, a sequence and a write head or more, and each "
                  "maximum 0 (no limit) or more");
  const int window = window_of_device(device);
  const SegmentPlan plan = segment_plan(length, max_tokens, max_heads, batch, heads, window);
  STD_TORCH_CHECK(plan.steps > 0, "a call of ", length, " tokens under a maximum of ", max_tokens,
                  " must be split, and a split sits on a window boundary: the window is ", window,
                  " tokens, so no step of at most ", max_tokens,
                  " exists. The least maximum that serves a call longer than itself is ", window);
  return {plan.steps, plan.tokens, plan.sequences, plan.heads};
}

std::vector<int64_t> fsla_step_bytes(std::vector<int64_t> widths, std::vector<int64_t> masked,
                                     std::vector<int64_t> heads, int64_t value_width,
                                     int64_t tokens, int64_t device) {
  STD_TORCH_CHECK(tokens >= 1, "a step is a token or more");
  const StepShape shape = shape_of(widths, masked, heads, value_width);
  const int window = window_of_device(device);
  const int64_t windows = (tokens + window - 1) / window;
  return {workspace_bytes(shape, windows, window), operand_bytes(shape, windows, window)};
}

std::vector<int64_t> fsla_step_policy(std::vector<int64_t> widths, std::vector<int64_t> masked,
                                      std::vector<int64_t> heads, int64_t value_width,
                                      int64_t limit, int64_t device) {
  STD_TORCH_CHECK(limit >= 1, "a memory limit is a byte or more");
  const StepShape shape = shape_of(widths, masked, heads, value_width);
  const int window = window_of_device(device);
  const StepPolicy policy = step_policy_within(shape, limit, window);
  if (policy.tokens == 0) {
    const StepShape one = write_head_of(shape);
    const int64_t held = workspace_bytes(one, 1, window), given = operand_bytes(one, 1, window);
    std::string why = "no segmentation serves a memory limit of " + std::to_string(limit);
    why += " bytes on this call: one window of " + std::to_string(window) + " tokens of one write";
    why +=
        " head needs " + std::to_string(held + given) + " bytes, the op's workspace at its worst";
    why += " case " + std::to_string(held) + " and its projected inputs " + std::to_string(given);
    STD_TORCH_CHECK(false, why);
  }
  return {policy.tokens, policy.heads};
}

std::vector<int64_t> fsla_decode_launch(std::vector<int64_t> descriptor, int64_t device) {
  const auto launch =
      decode_launch(checked_descriptor<decode::Kernel>(descriptor, static_cast<int>(device)));
  std::vector<int64_t> out = {launch.arm.d_v, launch.arm.levels, launch.arm.group, launch.args.pad};
  out.insert(out.end(), launch.args.widths, launch.args.widths + kDecodeMaxLevels);
  out.insert(out.end(), launch.args.stored, launch.args.stored + kDecodeMaxLevels);
  return out;
}

int64_t carry_plan_bytes(std::vector<int64_t> widths, std::vector<int64_t> masked,
                         std::vector<int64_t> heads, int64_t tokens, int64_t device) {
  STD_TORCH_CHECK(!widths.empty() && widths.size() <= kCarryMaxLevels,
                  "carry_plan_bytes takes the digits of 1 to 4 levels");
  STD_TORCH_CHECK(masked.size() == kPlanSides && heads.size() == kPlanSides,
                  "carry_plan_bytes takes each side's masked levels and batch-heads");
  STD_TORCH_CHECK(tokens >= 1, "carry_plan_bytes takes a call of a token or more");
  int bits[kCarryMaxLevels] = {};
  for (std::size_t l = 0; l < widths.size(); ++l) {
    bits[l] = carry_width_bits(widths[l]);
    STD_TORCH_CHECK(bits[l] > 0, "a level's width is a power of two from 2 to 256");
  }
  const int listed[kPlanSides] = {static_cast<int>(masked[0]), static_cast<int>(masked[1])};
  const std::int64_t each[kPlanSides] = {heads[0], heads[1]};
  return carry_plan_layout(static_cast<int>(widths.size()), bits, listed, each, tokens,
                           window_of_device(device))
      .bytes;
}

std::string fsla_call_facts(std::string kernel) {
  return with_kernel(kernel, [](auto k) {
    std::string out;
    for (std::string_view name : decltype(k)::call_fact_names)
      out += (out.empty() ? "" : ",") + std::string(name);
    return out;
  });
}

std::vector<int64_t> fsla_descriptor(std::string kernel, int64_t device,
                                     std::vector<int64_t> call) {
  return with_kernel(kernel, [&](auto k) {
    using K = decltype(k);
    const Named named =
        named_call(kernel, call, std::begin(K::call_fact_names), std::size(K::call_fact_names));
    return words<K>(descriptor_of<K>(static_cast<int>(device), named));
  });
}

std::string fsla_owed_kernels(std::string kernel, int64_t device, std::vector<int64_t> call) {
  return with_kernel(kernel, [&](auto k) {
    using K = decltype(k);
    const DeviceFacts& facts = device_facts(static_cast<int>(device));
    const Named named =
        named_call(kernel, call, std::begin(K::call_fact_names), std::size(K::call_fact_names));
    const Planned<K> planned =
        describe<K>(kernel_device<K>(static_cast<int>(device)), named, facts.model);
    std::string out;
    for (const std::string& owed : planned.owed) out += (out.empty() ? "" : ",") + owed;
    return out;
  });
}

int produce_profile_arm(const std::string& profile, const std::vector<std::int64_t>& words,
                        int device, const ProduceCall& call) {
  STD_TORCH_CHECK(profile == produce::Kernel::name || profile == produce_backward::Kernel::name,
                  "the producer's descriptor is of the kernel '", produce::Kernel::name,
                  "' (the forward) or '", produce_backward::Kernel::name,
                  "' (the training forward, with the lo plane), got '", profile, "'");
  return profile == produce::Kernel::name
             ? profile_arm<produce::Kernel>(words, device, call)
             : profile_arm<produce_backward::Kernel>(words, device, call);
}

}  // namespace fsla::plan
