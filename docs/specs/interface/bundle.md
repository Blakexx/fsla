---
id: interface/bundle
spec: The bundle is the internal format: one scaled block a level-side, its u8 rows tile-major and its scales head-major, and nothing floating stored.
applies-to:
  - "fsla/routing/types.py"
  - "fsla/routing/quant.py"
  - "fsla/routing/factors.py"
---
## What

`RouteFactors(topology, read, write)` holds one `ScaledBlock` a level-side; `RouteFactors.from_levels(topology, read,
write)` is the framework's epilogue, floating levels in and the blocks out. The read side is the `H` query heads', the write
side the `H_w` write heads'; <a id="grouped-queries"></a>`H_w` divides `H`, and query head `h` reads write head `h // G` (query head `w G + g` is read head
`g` of write head `w`, produced by the routing's `g`-th read tuple).

<a id="tile-major"></a>THE ROWS ARE TILE-MAJOR: a level-side's `data` is u8 `[B, H, ceil(T / 64), ceil(width / 16), 64, 16]`, `width` the level's ALIGNED
width ([two topologies](../state/format.md#two-topologies): the bundle's `aligned_topology`, its `topology` the logical) -- a (sequence,
head)'s 64-token tiles one after another, each tile its 16-digit blocks, each block its 64 tokens' 16 bytes, a token a line.
A stream's last tile is whole, its tokens past `T` zero rows; a row's digits past the level's logical width are zero. THE
<a id="scales-layout"></a>SCALES ARE HEAD-MAJOR, fp32 `[B, H, T]`. A token-major view (`RouteFactors.rows(level, side)`) is a copy for the references.
<a id="layout-follows-readers"></a>The order of a plane's bytes follows its readers' access: the values stay token-major.

Nothing floating is stored. `RouteFactors.dequantized()` computes the levels at a call for a consumer that computes on
floating levels; a block's `source` (the producer's floating level) is held only when it requires a gradient. The bundle
carries no liveness: which digits are live is the masks'. Its fields are the stored levels, their scales and the topology;
`__post_init__` checks structure (one block a level at its width, each `ROWS`, one shared prefix a side, one device, fp32
scales), never values, and the op type-gates on the class. A producer owns the topology; the value width is the value
stream's, read off `v.shape[-1]`.

## Why

Blake (2026-11-28), on a level's public form: the layout follows the readers' access ("The layout should follow the
optimal access patterns", 2026-11-13); the scales' layout is a free axis, the fastest where no consumer is slower.
