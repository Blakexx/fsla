---
id: kernels/atoms
rule: Each primitive is wrapped once, in its concern's atom under common/atoms/, one primitive a job; call sites use the wrapper.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //tools/lint:primitives_census, //:ratchet_inline_ptx (no inline PTX outside the atoms), //:ratchet_warp_primitives (no raw warp intrinsic or `cub::Warp*` outside the atoms); review: a kernel-local copy of a primitive
guide: docs/guides/atoms.md
---
An atom's contract is what the algorithm needs, never what an instruction does.

## Good

A matrix load through common/atoms/copy.cuh's wrapper at every call site.

## Bad

A kernel defines its own `ldmatrix` wrapper beside the atom's, or two atoms both issue the same fence.

## Warp primitives

Raw warp intrinsics (a shuffle, a ballot, a vote) and CUB's warp primitives are primitives too: a kernel reaches them
through an atom.

Blake (2026-12-02): "lets put them in atoms".
