---
id: state/format
spec: A state's format -- depth, widths, level order, page rectangle, stored value width -- is fixed when it is constructed, and every call is checked against it.
applies-to:
  - "fsla/_state.py"
  - "fsla/interface.py"
  - "csrc/fsla/src/common/state_page.cuh"
---
## What

<a id="construction"></a>A state is constructed from the `fsla.Routing` and the call's shape (the batch, the write heads, the value width) and its
device; its `StateFormat` is fixed there and its plane allocated and zeroed there. The format holds `D` and the per-level
widths (powers of two, at least 16); the leaf order, MSB-first mixed radix over the STATE'S LEVEL ORDER (the first level
most significant, the storage-innermost varying fastest); the page rectangle, the order's trailing four bits (16 digits of
the storage-innermost level); `DV`, `d_v` rounded up to the format's 32-channel group and no further; and the stored
form. <a id="level-order"></a>THE LEVEL ORDER is set from the routing's static facts, best effort: the levels ordered by how many parties -- the
write side and the `G` read heads -- read them dense, the fewest outermost, ties in the declared order, so the innermost is
the level the carve keeps wide; it is recorded in the format. <a id="declared-order"></a>The oracle and `materialize()` report leaves in the
declared level order, the permutation undone there and nowhere else. <a id="owners-format"></a>The format -- its order, its page and
the page's layout -- is the owner's: fixed axes, never chosen by an agent or by a measurement alone.

A layer or op whose routing or shape differs refuses the state, naming the field; a re-layout is an explicit state
operation, never a call's side effect. Prefill and decode share one admission law, the format: the same depth, widths,
`N`, value width and operand format. `N` is a whole number of pages by construction; a ragged leaf axis is refused, never
padded. <a id="stored-width"></a>The stored width is decoupled from execution: a kernel whose tile is wider than `DV` pads in registers or shared
memory at load and stores back only the stored channels, so one state serves the prefill and decode.

<a id="state-interface"></a>THE STATE IS AN INTERFACE, `fsla.FSLAState` (format, bound shape, device, dtype, whether it carries anything,
`materialize`, `clone`), with one implementation, the DENSE STATE (`fsla.dense_state(...)`; `layer.new_state(batch,
device)` the layer's convenience): one `[B H_w, N/16, page_bytes]` plane with every page resident, addressed by the atom
index. A call's predicate is `state is not None`; a stateless call runs a variant with no state I/O compiled in. The
plane advances in place each call; only the format is immutable. `materialize()` decodes the pages to `[B, H_w, N,
d_v + 1]` for the oracle and tests, never on a measured path.

## Why

Blake (2026-11-28), on the state's layout: "the state is laid out in memory from the topology in a best effort way such
that that inner level tends to be what we want to carve anyway"; on `layer.new_state(batch, device)` as a convenience:
"makes sense, yeah its cool".

Blake (2026-11-27): "No, I will decide the state data format".
