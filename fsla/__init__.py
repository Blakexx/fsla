# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA — Factored Sparse Linear Attention.

FSLA is linear attention under a structured feature map. A head's recurrent state is
expanded into many sub-states that share the head's projections, and a learned routing
decides which sub-states each token reads and writes. That reduction IS this API: a
user who knows linear attention meets exactly ONE new concept here, the feature map,
and everything else is linear attention's own contract.

    y, state = fsla.prefill(routes, values, masks, density, state=state, decay=decay)

``routes`` is the ``(q, k)`` pair after the map -- a ``RouteFactors`` bundle, a scaled block a level-side, its rows tile-major
-- ``values`` is the value stream RAW, ``v_proj``'s bf16 ``[B, T, H_w, d_v]`` output as it is -- ``masks`` is the DATA beside
the rows (a bit per (head, level), digit and token; a bit of 0 is the caller's guarantee that the row is zero; a (head,
level)'s mask may be absent, ``None``, which means dense), ``density`` is how full each level is for each head (a uint8 ``[1 +
G, D]``, 255 for every aligned digit live, built by ``fsla.masks_and_density`` or
``fsla.density_of_masks``; it chooses how the work is
laid out and changes no result), the ``state`` is its own argument, in and out, and ``decay`` is the recurrence dial. The call
carries only its inputs: it builds its own descriptor and workspace inside. The one-token decode step is
``fsla.decode_step(routes, values, state, decay=decay)``. The layer DECLARES its routing -- the topology once, a flat
nonnegative activation a write level, and the read heads' tuples -- and computes the bundles itself, in one producer call; a
caller of the op with its own levels builds the bundles with the same format utilities, ``RouteFactors.from_levels`` and
``ScaledBlock.quantize``, and hands its bf16 values as they are:

    routing = Routing(topology=(64, 64), write=(entmax(1.5), softmax()), read=((softmax(), entmax(1.5)),))
    layer = FSLA(routing, hidden_size=1024, num_heads=8, d_v=64,
                 decay=LearnedDecay(widths=routing.widths, num_heads=8))

**No public name says `v3`.** This repository IS that generation; encoding it in the
API would force a break at the next one for a reason that is not an API reason.

**What is deliberately NOT here.** Plans, schedules, launch geometry, numeric arms,
allocator caps -- every one of them is how the op RUNS rather than what the model IS,
and the op decides how it runs, inside the call.

| Group | Names | Stability |
|---|---|---|
| op | `prefill`, `decode_step` | STABLE, semver-major to break |
| feature map | `RouteFactors`, `Masks`, `masks_and_density`, `density_of_masks`, `Routing` | STABLE |
| scaled blocks | `ScaledBlock` (a routing level-side's rows) | STABLE |
| recurrence dials | `ConstantDecay`, `LearnedDecay`, `DecaySource`, `LeafMassDecay` | STABLE |
| layer | `FSLA`, `LayerContinuation` | STABLE |
| state | `dense_state(...)`, `FSLAState` | STABLE |
| segmentation | `SegmentPolicy(max_tokens, max_heads)`, `max_tokens(n)`, `max_memory(bytes)`, `segment_plan(length, policy, *,
batch, heads)` | STABLE |
| the L2 fetch grain | `set_l2_fetch_grain(bytes)`, `l2_fetch_grain(device=None)`: the caller's process-wide opt-in | STABLE |
| configuration | `Topology`, `softmax()`, `entmax(alpha)`, `tied()` | STABLE |
| oracle | `naive_fsla` | STABLE signature, EXACT semantics — it is the definition |
"""

__version__ = "0.1.0.dev0"

from typing import TYPE_CHECKING

#: EACH PUBLIC NAME IS LOADED WHEN FIRST ASKED FOR (PEP 562), by the module that defines it: importing any `fsla` module runs
#: this file, so an eager list of every name made every module a dependency of every other, and a build target could not name
#: what a file really imports (docs/guides/build-graph.md#python). `from fsla import prefill` and `fsla.prefill` work as
#: before; `__all__` and the type checkers' view are the eager imports under `TYPE_CHECKING`.
#: `fsla.dense_state` is the CONSTRUCTOR and nothing else. The interface and the function live in the private `fsla._state`
#: (docs/specs/state/format.md)
_EXPORTS = {
    "FSLAState": "fsla._state",
    "dense_state": "fsla._state",
    "decode_step": "fsla.engine.decode_step",
    "prefill": "fsla.interface",
    "l2_fetch_grain": "fsla.l2_grain",
    "set_l2_fetch_grain": "fsla.l2_grain",
    "FSLA": "fsla.layer",
    "LayerContinuation": "fsla.layer",
    "naive_fsla": "fsla.ops.naive",
    "ConstantDecay": "fsla.routing.decay",
    "DecaySource": "fsla.routing.decay",
    "LearnedDecay": "fsla.routing.decay",
    "RouteFactors": "fsla.routing.factors",
    "Masks": "fsla.routing.masks",
    "density_of_masks": "fsla.routing.masks",
    "masks_and_density": "fsla.routing.masks",
    "Routing": "fsla.routing.producer",
    "ScaledBlock": "fsla.routing.quant",
    "EntmaxActivation": "fsla.routing.types",
    "LeafMassDecay": "fsla.routing.types",
    "SoftmaxActivation": "fsla.routing.types",
    "Topology": "fsla.routing.types",
    "entmax": "fsla.routing.types",
    "softmax": "fsla.routing.types",
    "tied": "fsla.routing.types",
    "SegmentPolicy": "fsla.segmentation",
    "max_memory": "fsla.segmentation",
    "max_tokens": "fsla.segmentation",
    "segment_plan": "fsla.segmentation",
}

if TYPE_CHECKING:
    from fsla._state import FSLAState, dense_state
    from fsla.engine.decode_step import decode_step
    from fsla.interface import prefill
    from fsla.l2_grain import l2_fetch_grain, set_l2_fetch_grain
    from fsla.layer import FSLA, LayerContinuation
    from fsla.ops.naive import naive_fsla
    from fsla.routing.decay import ConstantDecay, DecaySource, LearnedDecay
    from fsla.routing.factors import RouteFactors
    from fsla.routing.masks import Masks, density_of_masks, masks_and_density
    from fsla.routing.producer import Routing
    from fsla.routing.quant import ScaledBlock
    from fsla.routing.types import EntmaxActivation, LeafMassDecay, SoftmaxActivation, Topology, entmax, softmax, tied
    from fsla.segmentation import SegmentPolicy, max_memory, max_tokens, segment_plan


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'fsla' has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted([*globals(), *_EXPORTS])


__all__ = [
    # the ops — the prefill, the single autograd boundary (fsla/interface.py), and the decode step
    # (fsla/engine/decode_step.py)
    "prefill",
    "decode_step",
    # the feature map: the bundle (the whole producer contract) and the shipped producer
    "RouteFactors",
    "Masks",
    "masks_and_density",
    "density_of_masks",
    "Routing",
    # the scaled block: a routing level-side's rows and the values (fsla/routing/quant.py)
    "ScaledBlock",
    # the decay-source slot — where the recurrence's rates come from
    "DecaySource",
    "ConstantDecay",
    "LearnedDecay",
    "LeafMassDecay",
    # layer
    "FSLA",
    "LayerContinuation",
    # the stateful surface — a fixed-size recurrent state, NOT a KV cache
    "dense_state",
    "FSLAState",
    # segmentation: the policy a layer is given, its makers, and the one function that plans a call (fsla/segmentation.py)
    "SegmentPolicy",
    "max_tokens",
    "max_memory",
    "segment_plan",
    # the L2 fetch grain: the caller's process-wide opt-in, read into decode's descriptor (fsla/l2_grain.py)
    "set_l2_fetch_grain",
    "l2_fetch_grain",
    # oracle — ships in the wheel; it is the definition (docs/guides/testing.md)
    "naive_fsla",
    # configuration
    "Topology",
    "SoftmaxActivation",
    "EntmaxActivation",
    # tagged activation constructors and the tied marker — users write these, never property metadata
    "softmax",
    "entmax",
    "tied",
    "__version__",
]
