// THE CARRY, its entry point -- docs/specs/kernels/carry.md
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla {
namespace carry {

//: THE CARRY OF A CALL: the planning launch, then the carry dependent on it, its sums added into `num` and `den`, its box loaded from `state_in`
//: and stored into `state_out` where the call has them (in the state's leaf order `order`), each launch's arm its matcher's over the call's
//: `descriptor` (the prefill's, as words) -- see docs/specs/kernels/carry.md
void carry(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
           const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
           const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
           const Tensor& values, const Tensor& density, int64_t inner,
           const std::vector<int64_t>& order, const std::optional<Tensor>& state_in,
           const std::optional<Tensor>& state_out, Tensor& workspace, Tensor& num, Tensor& den,
           const std::vector<int64_t>& descriptor);

std::vector<std::vector<int64_t>> fsla_carry_arms();

}  // namespace carry
}  // namespace fsla
