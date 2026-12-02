// THE CARRY, its entry point -- docs/specs/kernels/carry.md
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla {
namespace carry {

//: THE CARRY OF A CALL: the planning launch over the call's masks and density, then the carry dependent on it, its sums added into `num` and `den`;
//: its box loaded from `state_in` at entry and stored into `state_out` at exit where the call has them (planes `[B H_w, N / 16, page bytes]` in the
//: state's leaf order `order`, the declared levels outermost first), from a zero state where it has none -- see docs/specs/kernels/carry.md
void carry(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
           const std::vector<Tensor>& read_rows, const std::vector<Tensor>& read_scales,
           const std::vector<Tensor>& write_rows, const std::vector<Tensor>& write_scales,
           const std::vector<int64_t>& widths, const Tensor& values, const Tensor& density,
           int64_t inner, const std::vector<int64_t>& order,
           const std::optional<Tensor>& state_in, const std::optional<Tensor>& state_out,
           Tensor& workspace, Tensor& num, Tensor& den);

//: THE CARRY'S BUILT ARMS, the rows of the selection header's arm set: `(levels, share, window, state)` each
std::vector<std::vector<int64_t>> fsla_carry_arms();

}  // namespace carry
}  // namespace fsla
