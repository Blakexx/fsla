// THE EXTENSION'S OPERATOR REGISTRATION -- the only TU that registers with torch (host-only, so a `.cpp` rather than
// recompiled per `-gencode` in a `.cu`). Through torch's STABLE ABI: every entry is an operator in the `fsla` namespace
// (`torch.ops.fsla.<entry>`), declared by schema and implemented by a boxed function, so the binary depends on torch's
// stable C shim and never on its C++ ABI. The module object `fsla_cu13._C` is only the handle an import loads the library by.
// Full entry inventory, the schemas and the VMM owner's handle protocol: see docs/specs/build/stable-abi.md

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <torch/csrc/stable/library.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "common/arch_runtime.cuh"
#include "common/build_stamp.cuh"
#include "common/l2_grain.cuh"
#include "common/select.cuh"
#include "common/torch_seam.cuh"
#include "common/stamp_rows.cuh"
#include "plan/prefill_launch.h"
#include "src/carry/carry.cuh"
#include "src/carry/carry_stamps.cuh"
#include "src/carry_plan/carry_plan.cuh"
#include "src/carry_plan/carry_plan_stamps.cuh"
#include "src/common/plan/plan_api.cuh"
#include "src/decode/decode_api.cuh"
#include "src/decode/decode_stamps.cuh"
#include "src/intra/intra.cuh"
#include "src/intra/intra_stamps.cuh"
#include "src/produce/produce_api.cuh"
#include "src/produce/produce_stamps.cuh"
#include "src/readout/readout.cuh"
#include "src/readout/readout_stamps.cuh"

using fsla::check_arch_table;
using fsla::Tensor;

namespace {

//: A DEVICE'S CARD (`common/select.cuh`): its compute capability, its family's name (`kFamilyNames`, generated from
//: the one list the `Family` enum is) and W, the window the planner's matcher derives from the device's facts (`plan::prefill_window`)
std::tuple<int64_t, std::string, int64_t> device_card_op(int64_t device) {
  const fsla::Card& c = fsla::card_of(static_cast<int>(device));
  fsla::plan::PrefillDescriptor facts;
  facts.assign("cc", fsla::plan::Interval{c.cc, c.cc});
  return {c.cc, fsla::arch::kFamilyNames[static_cast<int>(c.traits.family)],
          fsla::plan::prefill_window(facts)};
}

#if FSLA_STAMPED
//: THE STAMPED VARIANT'S OPS (`common/stamp_rows.cuh`): its entries bound, its launches listed, a launch's record written into
//: the run -- see docs/specs/measurement/stamps.md
void trace_bind_op(Tensor& rows) {
  STD_TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == fsla::Dtype::Int && rows.is_contiguous()
                      && rows.dim() == 2 && rows.size(1) == 2,
                  "the stamp entries are a contiguous CUDA int32 [entries, 2] tensor, got ",
                  fsla::shape(rows.sizes()));
  fsla::stamp_rows::bind_rows(reinterpret_cast<warpline::Entry*>(rows.mutable_data_ptr()),
                              rows.size(0));
}

std::string trace_launches_op() { return fsla::stamp_rows::launches(); }

//: A CALL OF SEVERAL LAUNCHES HELD (docs/specs/measurement/stamps.md#bound-before-the-first-launch): its first pass binds every
//: launch's rows and launches none, its second launches each on them, so no copy sits between two of its launches
bool trace_hold_op() { return fsla::stamp_rows::hold(); }

void trace_play_op() { fsla::stamp_rows::play(); }

void trace_done_op() { fsla::stamp_rows::done(); }

bool trace_write_op(const Tensor& rows, int64_t launch, std::string name, double plain,
                    double recorded) {
  STD_TORCH_CHECK(!rows.is_cuda() && rows.scalar_type() == fsla::Dtype::Int && rows.is_contiguous()
                      && rows.dim() == 2 && rows.size(0) == fsla::stamp_rows::bound().capacity
                      && rows.size(1) == 2,
                  "the entries are the bound buffer's host copy, int32 [",
                  fsla::stamp_rows::bound().capacity, ", 2]");
  return fsla::stamp_rows::write_record(
      reinterpret_cast<const warpline::Entry*>(rows.const_data_ptr()), launch, name, plain,
      recorded,
      [](warpline::host::Record& rec, const std::string& kernel, int64_t warps) {
        if (kernel == "decode_step_kernel") fsla::decode::sites::declare(rec, warps);
        if (kernel == "produce_kernel") fsla::produce::sites::declare(rec);
        if (kernel == "carry_plan_kernel") fsla::carry_plan::sites::declare(rec);
        if (kernel == "carry_cta_kernel") fsla::carry::sites::declare(rec);
        if (kernel == "intra_kernel") fsla::intra::sites::declare(rec);
        if (kernel == "readout_kernel") fsla::readout::sites::declare(rec);
      },
      [](const std::string& kernel, int64_t cta, int64_t warp) {
        if (kernel == "produce_kernel") return fsla::produce::sites::role_of(warp);
        if (kernel == "carry_plan_kernel") return fsla::carry_plan::sites::role_of(cta);
        if (kernel == "carry_cta_kernel") return fsla::carry::sites::role_of(warp);
        if (kernel == "intra_kernel") return fsla::intra::sites::role_of(warp);
        if (kernel == "readout_kernel") return fsla::readout::sites::role_of(warp);
        if (kernel == "decode_step_kernel") return fsla::decode::sites::role_of(warp);
        return std::string("warp");
      });
}
#endif

}  // namespace

STABLE_TORCH_LIBRARY(fsla, m) {
  // ---- the device's card and the stamps -------------------
  m.def("device_card(int device) -> (int, str, int)");
  m.def("csrc_build_stamp() -> int");
  m.def("sm_clock_ghz(int spin_cycles=20000000) -> float");
  m.def("l2_fetch_grain(int device) -> int");
  m.def("set_l2_fetch_grain(int bytes, int device) -> ()");

  // ---- the producer's one launch ----------------------------------------------
  m.def(
      "produce_forward(Tensor x, Tensor route_W, Tensor? route_bias, Tensor? gain_bias, Tensor v_W, int[] widths, "
      "int[] write, int[] read, int[] masked, Tensor(a!)[] rows, Tensor(b!)[] scales, Tensor(c!)[] lo, "
      "Tensor(d!)[] masks, int[] mask_slots, Tensor(e!) values, Tensor(f!)? gain, Tensor(g!) counts, "
      "Tensor(h!) ticket, Tensor(i!) density, str profile, int[] descriptor) -> ()");
  m.def("fsla_produce_arms() -> int[][]");

  // ---- the carry's planning launch -------------------------------------------
  m.def(
      "carry_plan(Tensor[] masks, int[] slots, int[] widths, int[] heads, int tokens, int inner, "
      "int dv, int writers, Tensor density, Tensor(a!) workspace, int[] descriptor) -> ()");
  m.def("carry_plan_bytes(int[] widths, int[] masked, int[] heads, int tokens, int device) -> int");
  m.def("fsla_carry_plan_arms() -> int[][]");

  // ---- the carry, dependent on its planning launch ------------------------------
  m.def(
      "carry(Tensor[] masks, int[] slots, Tensor[] read_rows, Tensor[] write_rows, "
      "Tensor[] write_scales, int[] widths, Tensor values, Tensor density, int inner, int[] order, Tensor? state_in, "
      "Tensor(d!)? state_out, Tensor(a!) workspace, Tensor(b!) num, Tensor(c!) den, int[] descriptor) -> ()");
  m.def("fsla_carry_arms() -> int[][]");

  // ---- the intra: the within-window pairs into the carry's planes ---------------
  m.def(
      "intra(Tensor[] read_rows, Tensor[] write_rows, Tensor[] write_scales, int[] widths, Tensor values, Tensor(a!) num, "
      "Tensor(b!) den, bool dependent, int[] descriptor) -> ()");
  m.def("fsla_intra_arms() -> int[][]");

  // ---- the prefill's readout: y from the planes, after the intra ------------------
  m.def(
      "readout(Tensor num, Tensor den, Tensor[] read_scales, float eps, Tensor(a!) y, int[] descriptor) -> ()");
  m.def("fsla_readout_arms() -> int[][]");

  // ---- the T=1 decode path -------------------------------------------------
  m.def(
      "fsla_decode_forward(Tensor[] read, Tensor[] write, Tensor[] read_scale, Tensor[] write_scale, "
      "Tensor v, Tensor(a!) state, Tensor(b!) yacc, Tensor(c!) queue, int ctas, float eps, "
      "int[] descriptor) -> Tensor");
  m.def("fsla_call_facts(str kernel) -> str");
  m.def("fsla_descriptor(str kernel, int device, int[] call) -> int[]");
  m.def("fsla_owed_kernels(str kernel, int device, int[] call) -> str");
  m.def(
      "fsla_segment_plan(int length, int max_tokens, int max_heads, int batch, int heads, "
      "int device) -> int[]");
  m.def(
      "fsla_step_bytes(int[] widths, int[] masked, int[] heads, int value_width, int tokens, "
      "int device) -> int[]");
  m.def(
      "fsla_step_policy(int[] widths, int[] masked, int[] heads, int value_width, int limit, "
      "int device) -> int[]");
  m.def("fsla_decode_build_stamp() -> int");
  m.def("fsla_decode_launch(int[] descriptor, int device) -> int[]");
  m.def("fsla_decode_arms() -> int[][]");

#if FSLA_STAMPED
  // ---- the stamped variant's rows and records (--//:stamped alone) ---------
  m.def("fsla_trace_bind(Tensor(a!) rows) -> ()");
  m.def("fsla_trace_launches() -> str");
  m.def("fsla_trace_hold() -> bool");
  m.def("fsla_trace_play() -> ()");
  m.def("fsla_trace_done() -> ()");
  m.def("fsla_trace_write(Tensor rows, int launch, str name, float plain, float recorded) -> bool");
#endif
}

STABLE_TORCH_LIBRARY_IMPL(fsla, CompositeExplicitAutograd, m) {
  m.impl("device_card", TORCH_BOX(&device_card_op));
  m.impl("fsla_call_facts", TORCH_BOX(&fsla::plan::fsla_call_facts));
  m.impl("fsla_descriptor", TORCH_BOX(&fsla::plan::fsla_descriptor));
  m.impl("fsla_owed_kernels", TORCH_BOX(&fsla::plan::fsla_owed_kernels));
  m.impl("fsla_segment_plan", TORCH_BOX(&fsla::plan::fsla_segment_plan));
  m.impl("fsla_step_bytes", TORCH_BOX(&fsla::plan::fsla_step_bytes));
  m.impl("fsla_step_policy", TORCH_BOX(&fsla::plan::fsla_step_policy));
  m.impl("fsla_decode_launch", TORCH_BOX(&fsla::decode::fsla_decode_launch));

  m.impl("csrc_build_stamp", TORCH_BOX(&fsla::csrc_build_stamp));
  m.impl("sm_clock_ghz", TORCH_BOX(&fsla::sm_clock_ghz));
  m.impl("l2_fetch_grain", TORCH_BOX(&fsla::l2_fetch_grain));
  m.impl("set_l2_fetch_grain", TORCH_BOX(&fsla::set_l2_fetch_grain));
  m.impl("produce_forward", TORCH_BOX(&fsla::produce::produce_forward));
  m.impl("fsla_produce_arms", TORCH_BOX(&fsla::produce::fsla_produce_arms));
  m.impl("carry_plan", TORCH_BOX(&fsla::carry_plan::carry_plan));
  m.impl("carry_plan_bytes", TORCH_BOX(&fsla::carry_plan::carry_plan_bytes));
  m.impl("fsla_carry_plan_arms", TORCH_BOX(&fsla::carry_plan::fsla_carry_plan_arms));
  m.impl("carry", TORCH_BOX(&fsla::carry::carry));
  m.impl("fsla_carry_arms", TORCH_BOX(&fsla::carry::fsla_carry_arms));
  m.impl("intra", TORCH_BOX(&fsla::intra::intra));
  m.impl("fsla_intra_arms", TORCH_BOX(&fsla::intra::fsla_intra_arms));
  m.impl("readout", TORCH_BOX(&fsla::readout::readout));
  m.impl("fsla_readout_arms", TORCH_BOX(&fsla::readout::fsla_readout_arms));
  m.impl("fsla_decode_forward", TORCH_BOX(&fsla::decode::fsla_decode_forward));
  m.impl("fsla_decode_build_stamp", TORCH_BOX(&fsla::decode::fsla_decode_build_stamp));
  m.impl("fsla_decode_arms", TORCH_BOX(&fsla::decode::fsla_decode_arms));
#if FSLA_STAMPED
  m.impl("fsla_trace_bind", TORCH_BOX(&trace_bind_op));
  m.impl("fsla_trace_launches", TORCH_BOX(&trace_launches_op));
  m.impl("fsla_trace_hold", TORCH_BOX(&trace_hold_op));
  m.impl("fsla_trace_play", TORCH_BOX(&trace_play_op));
  m.impl("fsla_trace_done", TORCH_BOX(&trace_done_op));
  m.impl("fsla_trace_write", TORCH_BOX(&trace_write_op));
#endif
}

// THE MODULE OBJECT: importing `fsla_cu13._C` loads this library, whose static registrations above run on load. The module
// itself carries nothing, so it is built against Python's limited API and one binary serves every CPython from the
// limited API's floor (3.10, torch's build flag) on.
extern "C" PyObject* PyInit__C(void) {
  static PyModuleDef module = {PyModuleDef_HEAD_INIT,
                               "_C",
                               "fsla's operators, registered as torch.ops.fsla",
                               -1,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr};
  return PyModule_Create(&module);
}
