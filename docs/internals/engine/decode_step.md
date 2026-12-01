# The decode step — one plain function

`fsla/engine/decode_step.py`. The kernel-side page is
[`internals/decode/decode.md`](../decode/decode.md); this one is the HOST side — what
the step's values are, in what order they are found, and how the property a decode
step lives or dies by is held: it must be capturable.

Symbols used below: `B` batch, `H` query heads, `H_w` write heads, `G = H / H_w`, `D` level count, `N` leaf count,
`d_v` value width, **atom** = 16 consecutive leaves = the page granule.

## <a id="the-state"></a>1. The step is ONE function over the constructed state

`fsla.decode_step(routes, values, state, *, decay=None)` reads and updates the state's plane in place and returns `(y, state)`. The state is
CONSTRUCTED for the call's routing, batch, write heads and value width (`fsla.dense_state(routing, batch=, write_heads=, d_v=, device=)`, or a layer's
`new_state`), the one dense implementation of the interface ([`state.md#interface`](../state.md#interface)); the step reaches its plane only through the
interface's one seam, `state._entry`, which checks the call against the state's format. There is no host-visible verdict to read: nothing in the step is
conditional on a fact the host holds, which is what makes a CUDA graph captured over it valid for the sequence's life.

`values` are `v_proj`'s output RAW, bf16 `[B, 1, H_w, d_v]` (`docs/specs/precision/formats.md``), and the step takes NO masks: it ballots its own digits.

## <a id="the-order"></a>2. The step, read top to bottom

`decode_step(routes, values, state, *, decay=None)` takes its inputs only. It validates (`validate_context`, the fast-fail, which refuses a decay by name before it reads anything else: no v1 call runs one, [`docs/specs/interface/decay.md`](../../specs/interface/decay.md)) and then calls, in this order:

| step | returns |
|---|---|
| `prepare` | what the step is handed beside its operands, its three parts in one call (below): `(descriptor, scratch, plane)` |
| -- `descriptor_of` | the call's descriptor, from the bundle's declaration, `d_v`, the group, the state's level order, `B H_w`, the L2 fetch grain in force and the device |
| -- `scratch` | the per-sequence buffers |
| -- `backing` | the state's plane, checked against the call |
| `build_launch` | the launch |
| `step` | `y` |

Each step but `prepare` runs inside a profiler range under its own name ([`engine.md`](engine.md#the-profiler-range)); of `prepare`'s parts,
`backing` opens its range on every step and `scratch` on a sequence's first, and `descriptor_of`, a memoized lookup, opens none. `prepare` is the one form of a sequence's
preparation: a caller that holds a sequence ready before its first step (a timing entry, `measure/subjects.py`; the decode oracle tests) calls it as the
step does, so its scratch is the one the step finds held.

**THERE IS NO OPERAND STEP AND NO ADMISSION STEP.** The step's per-token operands are read inside the step kernel, from the producer's own views, so a
decode step is ALWAYS one launch, and has no stage whose only output is a widened copy of an input or a residency answer for a launch still to come.

`build_launch` derives nothing: every operand on the
launch's `operands` is a view the producer already holds; its `descriptor` is the one `descriptor_of` built, and the state plane's leaf order is the descriptor's
`stored_level_k` facts, the state's own level order ([`state.md#level-order`](../state.md#level-order); [`decode_launch.md`](../common/plan/decode_launch.md)).

The per-step SHAPE agreements — `d_v` against the descriptor's arm, the plane's extent against `[B H_w, N / 16, page bytes]` — are checked per step by the kernel's
entry and not when the descriptor is made, because that is where the plane the step actually indexes is known.

## <a id="capturable"></a>3. The step is capturable: no host read of a device value, no allocation a step

Nothing the step calls reads a device value on the host or allocates per step, which is precisely what a capture requires. The scratch is allocated once per
sequence ([section 4](#the-scratch)), so the first step builds it and every later step finds it.

The property is stated here and owed a test on the GPU tier: the step captured and replayed against the eager run. A step
added to the call that reads a device value, or allocates per step, fails there at someone's first `graph.replay()`.

## <a id="the-scratch"></a>4. The descriptor and the scratch, and why the scratch is held the way it is

THERE IS NO DECODE PLAN. The decode op builds the validated `Descriptor` itself (`descriptor_of`, over `fsla.ops.produce._decode_descriptor`: every device fact and every call fact,
immutable, hashable; the key of the scratch), and what the call derives is the descriptor's or the launch function's: the widths, the state's level order and `d_v`
are call facts the descriptor states and `plan::decode_launch` ([`decode_launch.md`](../common/plan/decode_launch.md)) reads; the L2 fetch grain in force (`fsla.l2_fetch_grain`,
[`docs/specs/interface/l2-fetch-grain.md``](../../specs/interface/l2-fetch-grain.md)) is a call fact the descriptor states and nothing in the launch reads, the step's floor pricing a cell at it; the per-level row offsets are the launch function's output (the widths'
prefix sums); `eps` is data and `ctas` a private keyword of the internal `step`. None of that is a derived axis.

`scratch` holds its buffers in one module-level `WeakKeyDictionary` keyed on the sequence's state object, each value a dict keyed by the descriptor; the terminal values beside it
(the state's plane, the kernel's required buffers) are per-call and never held.

The weakness is REQUIRED and not incidental: a dropped sequence must drop its buffers, and two live sequences must never share one. Holding the scratch is also what hoists the
allocation, and the once-only initialization of the sums and the queue, above any captured region — the step's own finishers and last CTA out reset each of them, so no `memset` ever
stands between two decode steps ([`decode.md#capture`](../decode/decode.md#capture)). The state is the table's key and never an input of the build, so two scratches built for one
geometry are interchangeable by construction (`tests/unit/test_decode_scratch.py`).

A call under a different descriptor builds and holds a scratch of its own beside the first: the table is keyed by the descriptor, and the first call under each pays its allocation.
