// THE PRODUCER'S LAUNCH, its entry point -- docs/internals/produce/produce_api.md
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla {
namespace produce {

//: the one launch over a call: every plane the producer writes, from `x` and the weights -- see
//: docs/internals/produce/produce_api.md
void produce_forward(const Tensor& x, const Tensor& route_W,
                     const std::optional<Tensor>& route_bias,
                     const std::optional<Tensor>& gain_bias, const Tensor& v_W,
                     const std::vector<int64_t>& widths, const std::vector<int64_t>& write,
                     const std::vector<int64_t>& read, const std::vector<int64_t>& masked,
                     const std::vector<Tensor>& rows, const std::vector<Tensor>& scales,
                     const std::vector<Tensor>& lo, const std::vector<Tensor>& masks,
                     const std::vector<int64_t>& mask_slots, Tensor& values, Tensor& growth,
                     const std::optional<Tensor>& gain, Tensor& growth_sums,
                     Tensor& sequence_tickets, Tensor& counts, Tensor& ticket, Tensor& density);

}  // namespace produce
}  // namespace fsla
