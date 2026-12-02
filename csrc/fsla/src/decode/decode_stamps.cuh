// THE DECODE STEP'S STAMPS, the host's half: the sites a visit's stamps name, their names and each warp's role in a record
// (docs/specs/measurement/stamps.md, docs/specs/kernels/decode.md).
#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace decode {
namespace sites {

//: where a visit's prologue, walk and finish begin, then what the step's tracer stamps inside them (decode_kernel.cuh `Phase`
//: and `Site`, held by decode.cu): the CTA's barriers, the walk's copies and ring wait, its take reads and items, two spans
enum Site : std::uint32_t {
  kPrologue = 0,
  kWalk = 1,
  kFinish = 2,
  kStaged = 3,
  kListed = 4,
  kTermed = 5,
  kWalked = 6,
  kFolded = 7,
  kJoined = 8,
  kCounted = 9,
  kWritten = 10,
  kTicket = 11,
  kExit = 12,
  kCopy = 13,
  kRing = 14,
  kTake = 15,
  kTaken = 16,
  kConsumed = 17,
  kGeometry = 18,
  kFence = 19
};

//: the step's own entry kinds: a point, and a span's begin and end (warpline's user kinds)
enum Kind : std::uint32_t {
  kMark = warpline::kUser,
  kOpen = warpline::kUser + 1,
  kClose = warpline::kUser + 2
};

//: every warp runs every part of a visit: one role
inline std::string role_of(std::int64_t /*warp*/) { return "visit"; }

//: THE RECORD'S NAMES for a launch of `warps` warps a CTA: the parts; each CTA barrier a rendezvous of the CTA's warps; the
//: walk's copies an operation whose ring wait learns it done; the points and the spans by their full ids
inline void declare(warpline::host::Record& rec, std::int64_t warps) {
  rec.name(kPrologue, "prologue");
  rec.name(kWalk, "walk");
  rec.name(kFinish, "finish");
  const std::pair<Site, const char*> barriers[] = {
      {kStaged, "staged"}, {kListed, "listed"}, {kTermed, "termed"},   {kWalked, "walked"},
      {kFolded, "folded"}, {kJoined, "joined"}, {kCounted, "counted"}, {kWritten, "written"},
      {kTicket, "ticket"}, {kExit, "exit"}};
  for (const auto& [site, name] : barriers) {
    rec.name(site, name);
    rec.rendezvous(name, static_cast<std::uint32_t>(warps));
  }
  rec.name(kCopy, "copy");
  rec.name(kRing, "ring");
  rec.operation("copy", "ring");
  rec.name(warpline::id(kMark, kTake), "take");
  rec.name(warpline::id(kMark, kTaken), "taken");
  rec.name(warpline::id(kMark, kConsumed), "consumed");
  rec.name(warpline::id(kOpen, kGeometry), "geometry.begin");
  rec.name(warpline::id(kClose, kGeometry), "geometry.end");
  rec.name(warpline::id(kOpen, kFence), "fence.begin");
  rec.name(warpline::id(kClose, kFence), "fence.end");
}

}  // namespace sites
}  // namespace decode
}  // namespace fsla
