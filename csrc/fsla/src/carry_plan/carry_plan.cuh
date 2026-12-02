// THE CARRY'S PLANNING LAUNCH, its entry points -- docs/specs/kernels/planning-launch.md
#pragma once

#include <cstdint>
#include <vector>

#include "common/plan/carry_plan.h"
#include "common/torch_seam.cuh"

namespace fsla {
namespace carry_plan {

//: the launch over a call: the plan's record and range words into the workspace, and its layout -- see docs/specs/kernels/planning-launch.md
plan::CarryPlanLayout carry_plan_launch(const std::vector<Tensor>& masks,
                                        const std::vector<int64_t>& slots,
                                        const std::vector<int64_t>& widths,
                                        const std::vector<int64_t>& heads, int64_t tokens,
                                        int64_t inner, int64_t dv, int64_t writers,
                                        const Tensor& density, Tensor& workspace);

//: the op's launch, `carry_plan_launch` with its layout dropped -- see docs/specs/kernels/planning-launch.md
void carry_plan(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
                const std::vector<int64_t>& widths, const std::vector<int64_t>& heads,
                int64_t tokens, int64_t inner, int64_t dv, int64_t writers, const Tensor& density,
                Tensor& workspace);

//: THE ARMS THIS BINARY CARRIES, a row `(levels)` each: the arm set the launch dispatches over -- see docs/rules/kernels/uniform-switch.md
std::vector<std::vector<int64_t>> fsla_carry_plan_arms();

//: the bytes of the plan's workspace, from the call's shape alone -- see docs/specs/kernels/planning-launch.md
int64_t carry_plan_bytes(const std::vector<int64_t>& widths, const std::vector<int64_t>& masked,
                         const std::vector<int64_t>& heads, int64_t tokens, int64_t device);

}  // namespace carry_plan
}  // namespace fsla
