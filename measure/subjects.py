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

**TWO CELL KINDS, ONE FORM** (fsla-devtools' central cells, `fsla_devtools.cells.form.Cell`). A subject declares which
kind it takes. ``kind="carry"`` is a drawn cell (`fsla_devtools.cells.carry`): amplitudes put directly on the simplex,
with the state the sequence enters with, which is what the carry family's oracle and probe run -- read through
`measure.cells`. ``kind="layer"`` is a layer cell (`fsla_devtools.cells.layer`): an input and the routing and logit gain
its layer is built with (`measure.cells.layer`), from which the amplitudes are PRODUCED -- the only way to price the
producer's own solve or a decode step through the layer.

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
    its next call reads (a carried state, a decode step), restores exactly what the first call saw, and is run untimed
    before every call, so every call does the same work on the same data. `outside_allocator`, for a launch that holds
    device memory torch's caching allocator does not see, returns those bytes now."""

    call: Callable[[], object]
    reset: Callable[[], None] | None = None
    outside_allocator: Callable[[], int] | None = None


#: THE LEVELS A SUBJECT MAY PRICE, and what each owes (`Subject.level`). The layer subject is one stateless segment: a
#: call the layer splits into segments carries a state between them, which the prefill refuses until the carry's segment
#: boundary is built (`docs/open-work.md` C-e). The op-level paths are the stateless prefill and decode's step.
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
    #: a state -- the facts, the paging, the packing and the kernels -- as `prefill` calls it; `layer` adds the
    #: projections that produce the routing, and is the ONLY level at which this library is compared with another.
    level: str
    #: The device-side stamp entry that proves THIS binary carries the family (a path or
    #: a hash cannot: only a fact the device produces can catch a stale binary).
    stamp: str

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
    from fsla.routing import quant
    from fsla.routing.factors import RouteFactors
    from fsla.routing.masks import masks_and_density
    from fsla.routing.types import Topology

    topology = Topology.opaque(spec.routing.topology)
    #: the cell's drawn write gain folded into write level 0, as a producer folds its own (docs/CONSTITUTION.md#r23)
    read = [x[:, tokens] for x in drawn.read]
    write = [x[:, tokens] for x in drawn.write]
    write[0] = write[0] * drawn.gain[:, tokens, :, None].float()
    routes = RouteFactors.from_levels(topology, read, write)
    masks, density = masks_and_density(routes)
    values = quant.ScaledBlock.quantize(drawn.v[:, tokens], quant.VALUES)
    return routes, values, masks, density


# ------------------------------------------------------------------ layer cells

def entmax_solve(fx) -> Launch:
    """The producer's batched multi-level solve, on this cell's own routing.

    The logits are drawn once from the cell's seed and held: what is priced is the
    SOLVE, not the projection that produced them.
    """
    from fsla.routing.entmax.production import production_routing_levels

    spec, layer = fx["cell"], fx["layer"]
    layout = layer.routing.layout()
    gen = torch.Generator(device="cuda").manual_seed(spec.seed + 900)
    shape = (spec.B * spec.H, spec.tokens, layout.packed_router_width)
    logits = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    def run():
        return production_routing_levels(logits, layout)

    return Launch(call=run)


def layer_prefill(fx) -> Launch:
    """THE LAYER'S STATELESS PREFILL, one segment: the hidden states to the op's output -- the producer (every
    projection in) and the op. The output projection is the same GEMM as attention's and is outside both entries."""
    spec, layer = fx["cell"], fx["layer"]
    x = fx["x"][:, :spec.tokens].contiguous()

    def run():
        with torch.no_grad():
            return layer._prefill(x, None, None)[0]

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


def decode_step(fx) -> Launch:
    """ONE carried single-token step, on a state the seeding call populated.

    The state is MUTATED by the call, which is what a decode step is, so the launch's reset
    seeds a fresh state before every call: each timed call is the same step, at the same
    context position, over the same plane. What the step is HANDED is built once, here: the
    token's operands produced by the layer's producer (the subject prices the op, `op`, and the
    producer is the layer's), and in every reset the fresh state's per-sequence scratch, which
    its first step would otherwise allocate and zero inside the timed call.
    """
    import fsla
    from fsla.engine.decode_step import descriptor_of, scratch
    from fsla.ops.produce import produce_decode

    spec = fx["cell"]
    if spec.decode_steps == 0:
        raise ValueError(f"{spec.name} is a prefill-only cell; it has no decode subject")
    #: The seed is a constructed state, its plane zeroed -- a decode step's cost is a function of the routing, not of
    #: the numbers stored, so nothing has to have computed them.
    layer = fx["layer"]
    token = fx["x"][:, spec.tokens:spec.tokens + 1]
    with torch.no_grad():
        step_routes, _v = produce_decode(token, layer.routing, layer._weights(token))
        values = fx["v"][:, spec.tokens:spec.tokens + 1].to(torch.bfloat16).contiguous()
    seeded: dict = {}

    def reset():
        seeded.clear()
        state = layer.new_state(spec.B, token.device)
        scratch(state, descriptor_of(step_routes, values, None, state), step_routes.batch, step_routes.heads,
                step_routes.write_heads, state.format.cols, token.device)
        seeded.update(state=state)

    reset()

    def run():
        with torch.no_grad():
            y, _state = fsla.decode_step(step_routes, values, seeded["state"])
        return y

    return Launch(call=run, reset=reset)


def layer_decode(fx) -> Launch:
    """THE LAYER'S DECODED TOKEN, one step on a state the reset seeds: the token's hidden state to the op's output --
    the producer's launch (`produce_decode`, every projection in) and the decode step, as `FSLA._step` runs them; the
    output projection is the same GEMM as attention's and is outside both entries. The state is mutated by the call,
    so the reset seeds a fresh one before every call, its per-sequence scratch made there (`decode_step`'s)."""
    import fsla
    from fsla.engine.decode_step import descriptor_of, scratch
    from fsla.ops.produce import produce_decode

    spec, layer = fx["cell"], fx["layer"]
    if spec.decode_steps == 0:
        raise ValueError(f"{spec.name} is a prefill-only cell; it has no decoded token")
    token = fx["x"][:, spec.tokens:spec.tokens + 1].contiguous()
    weights = layer._weights(token)
    with torch.no_grad():
        routes, values = produce_decode(token, layer.routing, weights)
    seeded: dict = {}

    def reset():
        seeded.clear()
        state = layer.new_state(spec.B, token.device)
        scratch(state, descriptor_of(routes, values, None, state), routes.batch, routes.heads, routes.write_heads,
                state.format.cols, token.device)
        seeded.update(state=state)

    reset()

    def run():
        with torch.no_grad():
            step_routes, step_values = produce_decode(token, layer.routing, weights)
            y, _state = fsla.decode_step(step_routes, step_values, seeded["state"])
        return y

    return Launch(call=run, reset=reset)


#: THE ROSTER: one entry per kernel this line carries; no kernel of the op is built on this line, so an op-level launch
#: refuses by name.
SUBJECTS = {
    #: the stateless prefill as `prefill` runs it: carry, intra, glue and readout
    "prefill": Subject("prefill", "carry", prefill_op, level="op", stamp="csrc_build_stamp"),
    #: the producer's batched multi-level solve
    "entmax_solve": Subject("entmax_solve", "layer", entmax_solve, level="kernel", stamp="csrc_build_stamp"),
    #: the layer's stateless prefill, one segment: the producer and the op, the output projection outside it as it is
    #: outside attention's
    "layer_prefill": Subject("layer_prefill", "layer", layer_prefill, level="layer", stamp="csrc_build_stamp"),
    #: the op alone on the layer's own bundle: den, carry, intra, glue and readout
    "layer_op": Subject("layer_op", "layer", layer_op, level="op", stamp="csrc_build_stamp"),
    #: one carried single-token step through the engine over the dense plane, as the op runs it
    "decode_step": Subject("decode_step", "layer", decode_step, level="op", stamp="fsla_decode_build_stamp"),
    #: the layer's decoded token, the output projection outside it as it is outside attention's: the producer and the
    #: decode step, the layer level a comparison with attention's decode is made at
    "layer_decode": Subject("layer_decode", "layer", layer_decode, level="layer", stamp="fsla_decode_build_stamp"),
}


def _intra_reads(widths) -> bool:
    from fsla.ops import intra as intra_ops

    return intra_ops.reads(widths)


def applicable(spec) -> list[str]:
    """Which subjects a cell can carry, by the cell's own FACTS: its kind, its backing, and each subject's own
    condition (its decode steps, its widths). A limit of a kernel is the kernel's to refuse, by name, when it is called: none is restated here."""
    out = []
    for name, subject in SUBJECTS.items():
        if subject.kind != spec.kind:
            continue
        if name in ("decode_step", "layer_decode") and spec.decode_steps == 0:
            continue
        #: the state is the dense state alone (docs/api.md section 1): a paged backing has no constructor
        if spec.backing != "dense":
            continue
        #: the intra runs at widths it reads (any length: a partial last window has its own arms)
        if name == "prefill" and not _intra_reads(spec.routing.topology):
            continue
        out.append(name)
    return out
