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
widths, the logical and the aligned ([two topologies](#two-topologies)); the leaf order, MSB-first mixed radix over the STATE'S LEVEL ORDER (the first level
most significant, the storage-innermost varying fastest); the page rectangle, the order's trailing four bits (16 digits of
the storage-innermost level); `DV`, `d_v` rounded up to the format's 32-channel group and no further; and the stored
form. <a id="level-order"></a>THE LEVEL ORDER is set from the routing's static facts, best effort: the levels ordered by how many parties -- the
write side and the `G` read heads -- read them dense, the fewest outermost, ties in the declared order, so the innermost is
the level the carve keeps wide; it is recorded in the format. <a id="declared-order"></a>The oracle and `materialize()` report leaves in the
declared level order, the permutation undone there and nowhere else. <a id="owners-format"></a>The format -- its order, its page and
the page's layout -- is the owner's: fixed axes, never chosen by an agent or by a measurement alone.

<a id="two-topologies"></a>TWO TOPOLOGIES. A routing declares each level at any LOGICAL width from 1 to 256 -- what a user reads; its data is
written in the ALIGNED topology, each width the next power of two at or above 16 (`fsla.routing.topology.padded_level_width`,
the one shared function; `Topology.padded`) -- what every kernel reads, and the only widths a kernel takes (its descriptors'
`width_bits_k`, powers of two from 16 to 256: any other is refused by name). The floor, `K_max`, keeps every span inside one
level's run and the atom inside one level. The producer derives the aligned topology from the logical one and writes the
data in it (`RouteFactors.from_levels`, `fsla.ops.produce`): a digit past the logical width is a zero byte and a mask bit
0 (a mask bit says the digit is nonzero). THE BUNDLE AND THE STATE CARRY BOTH: `RouteFactors.topology` (logical) and
`.aligned_topology`; `StateFormat.widths` (logical) and `.B` (aligned, checked at construction against the shared
function), and a state refuses a call whose logical widths differ even where the aligned ones agree. The leaves are
addressed over the aligned widths; a digit past a logical width is never routed, so its leaves stay zero -- exact, since
an unrouted leaf has no mass. READS AT THE LOGICAL WIDTHS are the user's and the references': `RouteFactors.rows` and
`.dequantized`, `Masks.live`, the oracle, `FSLAState.shape` and `materialize()` (the stored-but-unused digits dropped, as
the channels past `d_v` are), and a decay's dials; the density byte counts the logical digits over the aligned width ([density](../interface/density.md#logical-width)).
Every kernel read, its descriptor and the planner's step bytes (`SegmentContext.widths`) are at the aligned widths.
Decode's walk is a mixed radix over the touched digits' counts, never the widths, and a digit past the logical width is a
zero byte its ballot never touches. `d_v` is untouched by this: true at every interface, padded only inside the CTA.

<a id="value-layout"></a>THE VALUE LAYOUT IS THE MIRRORED RECORD. A leaf's RECORD is `2 DV + 8` bytes: its hi mantissas (`2 DV` bytes,
s16) and an 8-byte TAIL -- its mass (fp32) at +0, its 32-channel groups' exponent bytes (s8) at +4 on, then zero pad,
which holds every `DV` up to 128. Records are packed at 8 bytes: an even leaf is `[hi][tail]` and an odd one
`[tail][hi]`, so every hi line starts on 16 bytes and a pair's two tails share one 16-byte chunk. A leaf's READ WINDOW
is the 16-byte-aligned run of `2 DV + 16` bytes over its record -- its hi line and its pair's two tails, the mate's
ignored -- which is all a read moves. An ATOM (one page) is its 16 records and then its lo plane (`DV` bytes a leaf,
u8, in the leaf's order), touched only by writes: `48 DV + 128` bytes, a whole number of 64-byte blocks (1,664 at `DV`
32, 3,200 at 64, 6,272 at 128). One page-accessor component, `csrc/fsla/src/common/state_page.cuh`'s `Geometry` (and
its `Layout<DV>`), alone knows the layout: every kernel addresses a page through it, and each host mirror (the codec,
`fsla.ops.state_format.PageLayout`; the work function's byte map, `measure/floors/decode_step_work.py`'s `Page`) is held to
it by `tests/unit/test_state_page_layout.py`.

A layer or op whose routing or shape differs refuses the state, naming the field; a re-layout is an explicit state
operation, never a call's side effect. Prefill and decode share one admission law, the format: the same depth, widths,
`N`, value width and operand format. `N` is a whole number of pages by construction; a ragged leaf axis is refused, never
padded. <a id="stored-width"></a>The stored width is decoupled from execution: a kernel whose tile is wider than `DV` pads in registers or shared
memory at load and stores back only the stored channels, so one state serves the prefill and decode. It is the state's
storage alone: no interface between ops carries it, the call's values and outputs are `d_v` wide
([true d_v](../interface/two-contracts.md#true-d-v)), and a state channel past `d_v` stays zero.

<a id="state-interface"></a>THE STATE IS AN INTERFACE, `fsla.FSLAState` (format, bound shape, device, dtype, whether it carries anything,
`materialize`, `clone`), with one implementation, the DENSE STATE (`fsla.dense_state(...)`; `layer.new_state(batch,
device)` the layer's convenience): one `[B H_w, N/16, page_bytes]` plane with every page resident, addressed by the atom
index. A call's predicate is `state is not None`; a stateless call runs a variant with no state I/O compiled in. The
plane advances in place each call; only the format is immutable. `materialize()` decodes the pages to `[B, H_w, N,
d_v + 1]` for the oracle and tests, never on a measured path.

## Why

Blake (2026-12-03), on any level width: "if you had a level width that was like 31, why couldnt the cta just own 32
digits on that level, one being zero ... true width is fine. and yeah, this is better, it means we can support basically
any level configuration, adn we also dont really need the miniumum 16 input widht, since we always \"pad\" it up to 16 at
least right"; "the producer can accept anything, the prefill cant"; and (ruled) two topologies: the routes and the state
hold both, logical_topology (the true widths, what users read) and aligned_topology (the data format, each level a power
of two at least 16, what every kernel reads), the producer deriving aligned from logical with one shared function.

Blake (2026-11-28), on the state's layout: "the state is laid out in memory from the topology in a best effort way such
that that inner level tends to be what we want to carve anyway"; on `layer.new_state(batch, device)` as a convenience:
"makes sense, yeah its cool".

Blake (2026-11-27): "No, I will decide the state data format".

Blake (2026-12-02), ruling the value layout (the design in T291: a scattered read leaf moves 192 B against the planes'
272 at `DV` 64 and 128 against 216 at 32, the decode cells' walks 0.80 to 0.93 of the planes' bytes where leaves
scatter, the dense end +0.5%; at rest +1.0% at `DV` 64, +3.0% at 32, equal at 128): "The state's value layout is the
mirrored record: per leaf a record of 2 d_v + 8 bytes, hi mantissas plus an 8-byte tail (fp32 mass, an exponent byte per
32 channels), packed at 8 bytes with even leaves [hi][tail] and odd leaves [tail][hi] so every hi is 16-byte aligned; an
atom is 16 records then its lo plane; one page-accessor component alone knows the layout" -- "mirror record sounds
awesome? ... ok".
