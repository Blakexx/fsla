---
id: kernels/entmax-hazards
rule: The entmax solves keep their three measured hazards closed: a logical warp's collectives name only its own lanes, each physical warp stages its support words only in its own slot, and support is read from the value as stored.
applies-to:
  - "csrc/fsla/src/entmax/**"
enforced-by: //:lint_standards (check_docs_cited: each stub `//: HAZARD <slug>` cites this rule, which names the slug); review: the invariants themselves, which no lint reads
---
1. THE LOGICAL-WARP MEMBER MASK (`logical-warp-mask`): with logical warps (`LW < 32`) and a ragged last support word,
   only some logical warps of a physical warp have a live token, so a broadcast naming all 32 lanes waits on lanes that
   are elsewhere and deadlocks. A hand `__shfl_sync` names exactly this logical warp's lanes:
   `((1u << LW) - 1u) << (((threadIdx.x % 32) / LW) * LW)`, the full mask only at `LW == 32`. The forward and the
   backward both.
2. THE SUPPORT WORDS' STAGING ALIASES THE SORT SCRATCH (`smem-slot-alias`): the forward's slot is sized the larger of the
   sort's bytes and the stage's per physical warp and serves both in sequence, with no barrier before the staging write,
   because each physical warp writes only its own slot after its own sorts retired. A shared slot, a warp's write past its
   slot, or a read of another warp's slot before the barrier reintroduces a race the compiler does not flag. The slot is
   rounded up to 16 bytes.
3. SUPPORT AT THE STORAGE BOUNDARY (`bf16-support-boundary`): the support bit is packed from the value as stored
   (`bf16_nonzero(value)`), never from the pre-quantization solve, so a numerically live stored factor is never skipped.

## Good

```
const unsigned lmask = (LW == 32) ? 0xffffffffu : (((1u << LW) - 1u) << (((threadIdx.x % 32) / LW) * LW));
v = __shfl_sync(lmask, v, 0);
bit = bf16_nonzero(stored);
```

## Bad

```
v = __shfl_sync(0xffffffffu, v, 0);   // a logical warp of 8 lanes beside idle ones: deadlock
bit = solve_value > 0.0f;             // support from the float before the cast
```
