# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""WHAT is timed: one lean callable per kernel this line carries.

A subject takes a REGISTRY cell, builds everything the launch does not pay for, and
returns a :class:`Launch` whose call issues exactly the launch being priced.
The roster mirrors the oracle roster one for one -- a bench roster that does not match
the correctness roster is a roster with kernels nobody measures -- and it includes the
carry. A subject that is absent from the roster while its kernel exists is the defect the
mirroring exists to catch; a subject whose kernel is unbuilt refuses by name, which is an
honest report rather than a number for something that did not run.

**THREE CELL KINDS, ONE FORM** (fsla-devtools' central cells, `fsla_devtools.cells.form.Cell`). A subject declares which
kind it takes. ``kind="carry"`` is a drawn cell (`fsla_devtools.cells.carry`): amplitudes put directly on the simplex,
with the state the sequence enters with, which is what the carry family's oracle and probe run -- read through
`measure.cells`. ``kind="layer"`` is a layer cell (`fsla_devtools.cells.layer`): an input and the routing and logit gain
its layer is built with (`measure.cells.layer`), from which the amplitudes are PRODUCED -- the only way to price the
producer's own solve or the layer's decoded token. ``kind="decode"`` is a decode cell (`fsla_devtools.cells.decode`): one
step's routing drawn at a stated density on its write heads and read heads, its values and the state it steps from
(`measure.cells.decode`), which is what the decode step's work function prices.

**EVERYTHING OUTSIDE THE LAUNCH IS BUILT ONCE, HERE.** The bundle and its descriptor:
all of it happens before the callable is returned, so a timed span wraps the launch and nothing else.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Launch:
    """One thing to time: the zero-argument callable that issues it. `reset`, for a launch that changes what
    its next call reads (a carried state, a decode step), restores ONLY WHAT A CALL CHANGED back to what the first call
    saw -- never a fresh draw, build or allocation of the rest -- and is run untimed between two calls (fsla-devtools'
    timing session, never before the first), so every call does the same work on the same data at the same addresses.
    `outside_allocator`, for a launch that holds device memory torch's caching allocator does not see, returns those bytes
    now."""

    call: Callable[[], object]
    reset: Callable[[], None] | None = None
    outside_allocator: Callable[[], int] | None = None


#: THE LEVELS A SUBJECT MAY PRICE, and what each owes (`Subject.level`). The layer subject is one stateless segment: a
#: call the layer splits into segments carries a state between them, which the prefill refuses until the carry's segment
#: boundary is built. The op-level paths are the stateless prefill and decode's step.
LEVELS = ("kernel", "op", "layer")


@dataclass(frozen=True)
class Subject:
    """One registered bench: at which LEVEL it prices, which cell kind it takes, how it builds; what it prices is the
    comment above its roster entry."""

    name: str
    kind: str
    build: Callable[[dict], Launch]
    #: THE LEVEL IT PRICES (Blake, 2026-09-15), recorded with every sample so a reading never crosses two of them:
    #: `kernel` is one family's launches and nothing around them; `op` is everything the op does over bare operands and
    #: a state -- the facts, the storage format, the packing and the kernels -- as `prefill` calls it; `layer` adds the
    #: projections that produce the routing, and is the ONLY level at which this library is compared with another.
    level: str
    #: The device-side stamp entry that proves THIS binary carries the family (a path or
    #: a hash cannot: only a fact the device produces can catch a stale binary).
    stamp: str
    #: whether it takes only a cell with decode steps (a fact of the cell: `decode_steps`)
    decodes: bool = False

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"subject {self.name!r} prices level {self.level!r}; a subject prices one of {LEVELS}")


# ------------------------------------------------------------------ carry cells

def prefill_op(fx) -> Launch:
    """THE PREFILL AS THE OP RUNS IT: `fsla.prefill` over the cell's bundle, stateless -- the validation, the
    carry, the intra, the glue between them and the readout. A cell the envelope refuses
    raises its refusing clause at the first call."""
    from fsla import prefill
    from measure.cells import realize

    spec = fx["cell"]
    routes, values, masks, density = bundle_of(spec, realize(spec))

    def run():
        return prefill(routes, values, masks, density)

    run()
    return Launch(call=run)


def bundle_of(spec, drawn, tokens: slice = slice(None)):
    """``(routes, values, masks, density)``: the cell's draw over ``tokens`` in the format the kernels read, the
    masks and the density the library's own from the bundle's rows (``fsla.masks_and_density``)."""
    from fsla.routing.factors import RouteFactors
    from fsla.routing.masks import masks_and_density
    from fsla.routing.types import Topology

    topology = Topology.opaque(spec.routing.topology, drawn.read[0].shape[2] // drawn.write[0].shape[2])
    #: the cell's drawn write gain folded into write level 0, as a producer folds its own (docs/specs/interface/operands.md)
    read = [x[:, tokens] for x in drawn.read]
    write = [x[:, tokens] for x in drawn.write]
    write[0] = write[0] * drawn.gain[:, tokens, :, None].float()
    routes = RouteFactors.from_levels(topology, read, write)
    masks, density = masks_and_density(routes)
    values = drawn.v[:, tokens].to(torch.bfloat16)
    return routes, values, masks, density


def carry(fx) -> Launch:
    """THE CARRY on this cell's bundle (`fsla.ops.carry.carry`, docs/specs/kernels/carry.md): the planning launch and the carry
    launched dependent on it, from the state the cell binds, its outputs and workspace made zeroed by the op each call; a form
    the op does not build is refused by name.

    A cell that binds a state (`fresh`: empty; `carried`: its drawn entry, `measure.cells.decode.seed`) runs the stateful form
    on a dense state's plane, read at entry and stored at exit in place, so the launch's reset restores ONLY that plane to the
    bytes the cell put there; a cell that binds none (`none`) runs the stateless form. The carry's work function prices the
    same (measure/floors/carry_work.py)."""
    import fsla
    from fsla.engine.prefill_call import PrefillContext, descriptor_of
    from fsla.ops.carry import carry as carry_op
    from measure.cells import realize
    from measure.cells.decode import seed

    spec = fx["cell"]
    drawn = realize(spec)
    routes, values, masks, density = bundle_of(spec, drawn)
    if spec.state == "none":
        call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density))

        def run():
            return carry_op(routes, values, masks, density, call)

        run()
        return Launch(call=run)
    state = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads, d_v=values.shape[-1],
                             device=values.device)
    if drawn.entry is not None:
        seed(state, drawn.entry.to(values.device))
    plane = state._plane
    entry = plane.clone()
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density, state=state))

    def run_stateful():
        return carry_op(routes, values, masks, density, call, state_in=plane, state_out=plane)

    run_stateful()
    plane.copy_(entry)
    return Launch(call=run_stateful, reset=lambda: plane.copy_(entry))


def carry_plan(fx) -> Launch:
    """THE CARRY'S PLANNING LAUNCH ALONE on this cell's bundle (docs/specs/kernels/planning-launch.md): the search over the
    cell's density and the writers' range words over its masks, one cooperative launch, as the carry's call shape hands it --
    the batch-heads of each side, the tokens, the state's storage-innermost level (its level order's last) and the arm's
    channel share (the widest step of 64 to 8 dividing d_v: the host's `prefill_channel_share`, which has no Python face).
    Its arguments and its workspace are made once (`fsla.ops.carry_plan.plan_carry`'s, the workspace zeroed: every call
    leaves its flag words zero), so a call is the launch alone; the op's whole call is the prefill's own entry. A shape
    outside the launch's contract is refused by name."""
    from fsla._state import level_order
    from fsla.engine.prefill_call import PrefillContext, descriptor_of
    from fsla.ops._ext import extension
    from fsla.ops.carry_plan import plan_carry, present_masks
    from measure.cells import realize

    spec = fx["cell"]
    routes, values, masks, density = bundle_of(spec, realize(spec))
    heads = [routes.batch * routes.heads, routes.batch * routes.write_heads]
    share = max((n for n in (8, 16, 32, 64) if values.shape[-1] % n == 0), default=0)
    inner = level_order(routes.topology)[-1]
    widths = [int(w) for w in spec.routing.topology]
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density))
    workspace = plan_carry(masks, density, widths, heads, routes.tokens, inner, share, call)
    tensors, slots, _ = present_masks(masks)
    launch, words = extension().carry_plan, list(call.words)

    def run():
        launch(tensors, slots, widths, heads, int(routes.tokens), int(inner), int(share), -1, density, workspace, words)

    run()
    return Launch(call=run)


def intra(fx) -> Launch:
    """THE INTRA on this cell's bundle (`fsla.ops.intra.intra`, docs/specs/kernels/intra.md): every within-window pair
    added into zeroed planes, made once and zeroed by each call as the carry's op makes its own, the values padded to their
    stored width as the call pads them; a form the op does not build is refused by name."""
    from fsla._state import stored_width
    from fsla.engine.prefill_call import PrefillContext, descriptor_of
    from fsla.ops.intra import intra as intra_op
    from fsla.ops.padding import pad_v
    from measure.cells import realize

    routes, values, masks, density = bundle_of(fx["cell"], realize(fx["cell"]))
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density))
    stored = pad_v(values, stored_width(int(values.shape[-1]))).contiguous()
    B, T, H = routes.batch, routes.tokens, routes.heads
    num = torch.zeros((B, T, H, stored.shape[-1]), dtype=torch.float32, device=values.device)
    den = torch.zeros((B, T, H), dtype=torch.float32, device=values.device)

    def run():
        num.zero_()
        den.zero_()
        intra_op(routes, stored, num, den, call)
        return num, den

    run()
    return Launch(call=run)


# ------------------------------------------------------------------ layer cells

def layer_prefill(fx) -> Launch:
    """THE LAYER'S STATELESS PREFILL, one segment: the hidden states to the op's output -- the producer (every
    projection in) and the op. The output projection is the same GEMM as attention's and is outside both entries."""
    spec, layer = fx["cell"], fx["layer"]
    x = fx["x"][:, :spec.tokens].contiguous()

    def run():
        with torch.no_grad():
            return layer._prefill(x, None, None)[0]

    return Launch(call=run)


def produce(fx) -> Launch:
    """THE PRODUCER'S ONE LAUNCH on the layer's stretch of tokens (`fsla.ops.produce.launch`): the projection, every level's
    solve and format, the masks, the raw values, the density -- the bundle the op takes, no gradient."""
    spec, layer = fx["cell"], fx["layer"]
    x = fx["x"][:, :spec.tokens].contiguous()

    def run():
        with torch.no_grad():
            return layer._produce(x)

    return Launch(call=run)


def layer_op(fx) -> Launch:
    """THE OP ALONE on the layer's own bundle (the producer run once, untimed): `fsla.prefill`, stateless --
    the carry, the intra, the glue and the readout. Beside `layer_prefill` it splits the
    layer into the producer and the op; beside the stage subjects, the op into its launches and its glue."""
    from fsla import prefill

    spec, layer = fx["cell"], fx["layer"]
    with torch.no_grad():
        routes, values, masks, density = layer._produce(fx["x"][:, :spec.tokens].contiguous())

    def run():
        return prefill(routes, values, masks, density)[0]

    run()
    return Launch(call=run)


def _decode_seed(routes, values, state):
    """A DECODE STATE MADE READY ONCE, by the decode step's own `prepare` (`fsla.engine.decode_step`), as its first step would
    make it: the sequence's scratch held, so every timed step finds it, and the plane the step updates in place, which the
    reset zeroes."""
    from fsla.engine.decode_step import prepare

    return prepare(routes, values, state)[2]


def decode_step(fx) -> Launch:
    """ONE single-token step on a decode cell, from the state the cell states.

    The state's plane is MUTATED by the call, which is what a decode step is, so the launch's reset restores ONLY WHAT A
    CALL CHANGED -- the plane, back to the bytes the cell's state put there (zeroed for a fresh cell) -- and nothing else:
    each timed call is the same step over the same plane at the same addresses. What the step is HANDED is built once,
    here (`measure.cells.decode.step`): the cell's operands, its state, and the sequence's scratch, which its first step
    would otherwise allocate and zero inside the timed call and every later step of a sequence reuses.
    """
    import fsla
    from measure.cells.decode import step

    routes, values, state = step(fx["cell"], device=fx.get("device", "cuda"))
    plane = _decode_seed(routes, values, state)
    entry = plane.clone()

    def run():
        with torch.no_grad():
            y, _state = fsla.decode_step(routes, values, state)
        return y

    return Launch(call=run, reset=lambda: plane.copy_(entry))


def layer_decode(fx) -> Launch:
    """THE LAYER'S DECODED TOKEN, one step on a state made once: the token's hidden state to the op's output as
    the layer decodes it (`FSLA._decode`: the producer's launch, its envelope, the decode step); the output projection
    is the same GEMM as attention's and is outside both entries. The state's plane is mutated by the call, so the reset
    restores only it, zeroed as it was seeded; the state and its per-sequence scratch are made once, by the step's own
    preparation."""
    from fsla.ops.produce import produce_decode

    spec, layer = fx["cell"], fx["layer"]
    token = fx["x"][:, spec.tokens:spec.tokens + 1].contiguous()
    with torch.no_grad():
        routes, values = produce_decode(token, layer.routing, layer._weights(token))
    state = layer.new_state(spec.B, token.device)
    plane = _decode_seed(routes, values, state)

    def run():
        with torch.no_grad():
            return layer._decode(token, state)

    return Launch(call=run, reset=plane.zero_)


#: THE ROSTER: one entry per kernel this line carries, and the op's and the layer's paths over them; a call of a form no
#: kernel builds refuses by name.
SUBJECTS = {
    #: the stateless prefill as `prefill` runs it: carry, intra, glue and readout
    "prefill": Subject("prefill", "carry", prefill_op, level="op", stamp="csrc_build_stamp"),
    #: the carry from the state its cell binds: its planning launch and the carry dependent on it
    "carry": Subject("carry", "carry", carry, level="kernel", stamp="csrc_build_stamp"),
    #: the carry's planning launch: the search and the writers' range words, one cooperative launch
    "carry_plan": Subject("carry_plan", "carry", carry_plan, level="kernel", stamp="csrc_build_stamp"),
    #: the intra: every within-window pair added into zeroed planes
    "intra": Subject("intra", "carry", intra, level="kernel", stamp="csrc_build_stamp"),
    #: the producer's one launch: the projection, the solves, the format, the masks and the values
    "produce": Subject("produce", "layer", produce, level="kernel", stamp="csrc_build_stamp"),
    #: the layer's stateless prefill, one segment: the producer and the op, the output projection outside it as it is
    #: outside attention's
    "layer_prefill": Subject("layer_prefill", "layer", layer_prefill, level="layer", stamp="csrc_build_stamp"),
    #: the op alone on the layer's own bundle: den, carry, intra, glue and readout
    "layer_op": Subject("layer_op", "layer", layer_op, level="op", stamp="csrc_build_stamp"),
    #: one single-token step on a decode cell through the engine over the dense plane, as the op runs it
    "decode_step": Subject("decode_step", "decode", decode_step, level="op", stamp="fsla_decode_build_stamp"),
    #: the layer's decoded token, the output projection outside it as it is outside attention's: the producer and the
    #: decode step, the layer level a comparison with attention's decode is made at
    "layer_decode": Subject("layer_decode", "layer", layer_decode, level="layer", stamp="fsla_decode_build_stamp",
                            decodes=True),
}


def _intra_reads(widths, d_v) -> bool:
    from fsla.ops import intra as intra_ops

    return intra_ops.reads(widths, d_v)


def applicable(spec) -> list[str]:
    """Which subjects a cell can carry, by the cell's own FACTS: its kind, its backing, and each subject's own
    condition (its decode steps, its widths). A limit of a kernel is the kernel's to refuse, by name, when it is called: none
    is restated here."""
    out = []
    for name, subject in SUBJECTS.items():
        if subject.kind != spec.kind:
            continue
        if subject.decodes and spec.decode_steps == 0:
            continue
        #: the state is the dense state alone (docs/specs/interface/op.md): a paged backing has no constructor
        if spec.backing != "dense":
            continue
        #: the intra runs at widths it reads, at the stored width the call pads the values to (any length: a partial last
        #: window has its own arms)
        if name == "prefill" and not _intra_reads(spec.routing.topology, spec.dv):
            continue
        out.append(name)
    return out
