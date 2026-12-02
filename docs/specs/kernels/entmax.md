---
id: kernels/entmax
spec: The forward solve is the fused producer's; the routing solve's backward is a rank-1 correction taking the support as an input, one routing row a warp, and no standalone solve kernel is built.
applies-to:
  - "fsla/routing/entmax/**"
---
## What

<a id="one-forward"></a>THE STANDALONE SOLVE KERNELS ARE DELETED (ruled 2026-11-27 and 2026-12-02): the fused producer (`csrc/fsla/src/produce/`) is
the one forward for inference and training, and no backward kernel is built. <a id="backward-unbuilt"></a>`fsla/routing/entmax/production.py` keeps the
autograd scaffolding and its two backward seams, each refusing by name as not built (`fsla.ops._ext.KernelNotBuilt`); the
producer's backward is several launches, of which the solve's is one (the dx and dW GEMMs are the others), designed later.

THE SOLVE BACKWARD'S DESIGN, kept for that later design. Every collective of the solve runs along ONE TOKEN'S ROW, so one
row is one logical warp (`LW`, a power of two at most 32, `IPT` items a lane, the padded width `LW * IPT`): every
collective is warp-scope and shuffle-based, and the warp count is a lever. The forward emits the route values and the
packed per-leaf SUPPORT WORD, 32 tokens a word, a layout frozen because its readers read it. The backward is a rank-1
correction with the support as an INPUT, unpacked from the same word the forward emitted; its operands are staged a token
ahead and read from memory once. The gates hold each solve against the fp64 oracle, never kernel against kernel.

## Why

Blake (approved 2026-12-01): "Hand-written CUDA, one row per warp."
