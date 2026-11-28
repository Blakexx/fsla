#pragma once

// THE DECODE PATH'S HOST-FACING DECLARATIONS, the one decode header `csrc/fsla/fsla_api.cpp` includes: docs/internals/decode/decode_api.md

#include "common/torch_seam.cuh"

#include <cstdint>
#include <vector>

namespace fsla {
namespace decode {

//: THE BOUND SURFACE: the build stamp, the built arms `[d_v, D, decay, group]` and the launch a descriptor means on `device` -- see decode_api.md#bound-surface
int64_t fsla_decode_build_stamp();
std::vector<std::vector<int64_t>> fsla_decode_arms();
std::vector<int64_t> fsla_decode_launch(std::vector<int64_t> descriptor, int64_t device);

//: ONE STEP, the state plane advanced in place; returns `y` bf16 `[B H, d_v]` -- see decode_api.md#the-step
Tensor fsla_decode_forward(std::vector<Tensor> read, std::vector<Tensor> write,
                           std::vector<Tensor> read_scale, std::vector<Tensor> write_scale,
                           std::optional<Tensor> dials, Tensor v, Tensor state, Tensor yacc,
                           Tensor queue, int64_t ctas, double eps, std::vector<int64_t> descriptor);

}  // namespace decode
}  // namespace fsla
