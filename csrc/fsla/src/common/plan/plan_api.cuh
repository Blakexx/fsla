#pragma once

// THE PLANNER'S HOST-FACING DECLARATIONS, as `csrc/fsla/fsla_api.cpp` binds them;
// see docs/specs/interface/descriptors.md

#include <cstdint>
#include <string>
#include <vector>

namespace fsla {
namespace plan {

//: THE PLANNING LAUNCH'S WORKSPACE BYTES for a call's shape on `device`'s window: host only, no launch
int64_t carry_plan_bytes(std::vector<int64_t> widths, std::vector<int64_t> masked,
                         std::vector<int64_t> heads, int64_t tokens, int64_t device);

//: THE DECODE LAUNCH a descriptor means, for the host: the arm's `d_v`, levels and group, the padding of the call's value
//: width, then the level widths and the stored levels (`kDecodeMaxLevels` each, 0 beyond the call's levels); host only
std::vector<int64_t> fsla_decode_launch(std::vector<int64_t> descriptor, int64_t device);

std::string fsla_call_facts(std::string kernel);

std::vector<int64_t> fsla_descriptor(std::string kernel, int64_t device, std::vector<int64_t> call);

std::string fsla_owed_kernels(std::string kernel, int64_t device, std::vector<int64_t> call);

std::vector<int64_t> fsla_segment_plan(int64_t length, int64_t max_tokens, int64_t max_heads,
                                       int64_t batch, int64_t heads, int64_t device);

std::vector<int64_t> fsla_step_bytes(std::vector<int64_t> widths, std::vector<int64_t> masked,
                                     std::vector<int64_t> heads, int64_t value_width,
                                     int64_t tokens, int64_t device);

std::vector<int64_t> fsla_step_policy(std::vector<int64_t> widths, std::vector<int64_t> masked,
                                      std::vector<int64_t> heads, int64_t value_width,
                                      int64_t limit, int64_t device);

}  // namespace plan
}  // namespace fsla
