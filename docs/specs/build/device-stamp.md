---
id: build/device-stamp
spec: The library's freshness is a fact the device returns: a one-thread kernel returns the digest of the source compiled in, asserted before any gate.
applies-to:
  - "csrc/fsla/src/common/build_stamp.cu"
  - "csrc/fsla/src/common/build_stamp.cuh"
  - "tools/ratify.py"
---
## What

`csrc_build_stamp()` launches a one-thread kernel that returns `FSLA_CSRC_STAMP`, 60 bits of the sha256 of
`csrc/fsla/src`, the digest the census record carries as `csrc_sha256`. The device writes it out of a constant the
translation unit compiled in, so it is a fact about the loaded fatbin, not the host process; an import path, a file hash
and an mtime are each one level too high. Every gate asserts it before it runs.

## Why

Approved by Blake (2026-12-01): the GPU returns a hash of the source baked in at compile time, so a stale binary -- the
failure this repository has met more than any other -- is caught.
