# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The prefill call's one plain function, its fast-fail, and the context it runs over.

ONE SEGMENT in, its readout out: the planning launch, the carry and the intra over the segment's masks, then the post
pass ``y = num / (den + eps / r)``. The stateless and stateful calls are one function. Segmentation is the LAYER's
(docs/specs/interface/engine.md): this call runs whatever segment it is handed, against whatever state it is handed. The
call carries only its inputs: :func:`descriptor_of` builds its descriptor from them and :func:`run_prefill` builds the
workspace that passes between its steps.

THE VALUE WIDTH'S SEAM (docs/specs/interface/two-contracts.md): the call takes any ``d_v``; its kernels see only the stored
width ``DV``, ``d_v`` rounded up to the state format's 32-channel group (:func:`fsla._state.stored_width`). The descriptor is
made at ``DV`` (:func:`descriptor_of`), the values are padded with zero channels to it on the way in (:func:`stored_values`)
and the readout is sliced to ``d_v`` on the way out (:func:`run_prefill`): a width the carry builds only padded is served
padded, never refused. """
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from fsla.engine.facts.call import refuse_backward
from fsla.engine.plan import PrefillLaunch, PrefillOperands, PrefillWorkspace
from fsla.engine.trace import span
from fsla.routing.masks import PREFILL, Masks


@dataclass(frozen=True, slots=True)
class PrefillContext:
    """One segment's RAW inputs -- everything before a single fact is found.

    `state` is the facade's :class:`~fsla.FSLAState`, which owns its own plane, or ``None`` for a stateless call.
    """

    routes: Any
    values: Any
    masks: Any
    density: Any
    decay: Any = None
    state: Any = None


def backing(state, routes, d_v):
    """The plane a stateful call reads and stores into, IN PLACE: the state's own, zeroed where the state was constructed
    (docs/specs/state/format.md), after the state checks the call against its format; ``None`` for a
    stateless call."""
    with span("backing"):
        return None if state is None else state._entry(routes, d_v=d_v)


def launch(descriptor, workspace, routes, values, masks, density, decay, state_in, state_out):
    """The planning launch, the carry dependent on it and the intra dependent on the carry, into the same planes: ``num
    [B, T, H, d_v]`` and ``den [B, T, H]``, fp32, each over the reader factor (`fsla.ops.prefill.prefill`), over the
    launch's three named parts -- the descriptor, the operands and the workspace
    (:class:`fsla.engine.plan.PrefillLaunch`)."""
    from fsla.ops import prefill as prefill_ops

    with span("launch"):
        bundle = PrefillLaunch(
            descriptor=descriptor,
            operands=PrefillOperands(routes=routes, values=values, masks=masks, density=density, decay=decay,
                                     state_in=state_in, state_out=state_out),
            workspace=PrefillWorkspace(buffer=workspace))
        return prefill_ops.prefill(bundle)


def post(num, den, routes):
    """THE POST PASS: ``y = num / (den + eps)``, ``[B, T, H, d_v]`` fp32 (`fsla.ops.prefill.readout`)."""
    from fsla.ops import prefill as prefill_ops

    with span("post"):
        return prefill_ops.readout(num, den, routes)


def descriptor_of(ctx: PrefillContext):
    """THE CALL'S DESCRIPTOR, from what the call is handed: the declaration and the bundles' extents, the stored value
    width ``DV`` its kernels run at, whether a decay is handed, whether a state is handed, and the operands' device.
    Memoized by the call and the device (:func:`fsla.ops.produce._prefill_descriptor`). The device refusal is
    `fsla.ops._ext.device_index`'s and the unbuilt-kernel refusal the owed descriptor's, both when the descriptor is
    made."""
    from fsla._state import level_order, stored_width
    from fsla.ops._ext import device_index
    from fsla.ops.produce import _prefill_descriptor

    routes = ctx.routes
    order = ctx.state.format.order if ctx.state is not None else level_order(routes.topology)
    return _prefill_descriptor(routes.topology, stored_width(int(ctx.values.shape[-1])), ctx.decay is not None,
                               routes.tokens, routes.batch * routes.heads, ctx.state is not None, order,
                               device_index(routes.device))


def validate_context(ctx: PrefillContext) -> None:
    """THE FAST-FAIL, in ONE call: the operand-type, mask, density and gradient refusals of a prefill call (the
    descriptor's refusals -- the device's and the unbuilt kernel's -- are :func:`descriptor_of`'s, which the call runs
    after this).

    It runs before the call's first step, so nothing here can refuse a call whose
    operands a launch has already consumed.

    THE MASKS' RULE: THE DENSE FLAG IS THE DENSITY BYTE 255 -- a (head, level) at 255 is computed with every digit live
    and its mask is never read -- so a ``Masks`` bundle's entry for such a (head, level) may be ABSENT (``None``). An
    absent entry's byte is 255: its supplier's duty, as a mask's guarantee is. The library's producer and helpers leave
    the mask absent and state the 255 where the (head, level)'s activation cannot make exact zeros (softmax); one that
    can make zeros (entmax, an opaque level) always gets its mask. The call validates no value of the masks or the
    density and reads nothing back to the host. """
    from fsla._state import FSLAState
    from fsla.routing.factors import RouteFactors

    routes, values, decay = ctx.routes, ctx.values, ctx.decay
    if type(routes) is not RouteFactors:
        raise TypeError(
            "prefill's first argument must be a RouteFactors bundle, got "
            f"{type(routes).__name__}. The routing sides are the feature-mapped (q, k) pair; "
            "a layer builds one with its producer, and RouteFactors.from_levels builds one from any levels -- "
            "its invariants are checked either way.")
    if not isinstance(values, torch.Tensor) or values.ndim != 4 or not values.dtype.is_floating_point:
        raise TypeError(
            "prefill's second argument is the values RAW, v_proj's floating [B, T, H_w, d_v] output as it is (bf16 on "
            f"the kernels; docs/specs/interface/operands.md), got {getattr(values, 'dtype', type(values).__name__)} "
            f"{tuple(getattr(values, 'shape', ()))}")
    #: THE LAST DIM IS NOT CHECKED, IT IS READ. `d_v` is the value stream's own width
    #: and the routing carries no value geometry, so there is nothing to agree with;
    #: what must match the bundle is the token addressing, `[B, T, H_w]`, a write head's.
    expected = (routes.batch, routes.tokens, routes.write_heads)
    if tuple(values.shape[:3]) != expected:
        raise ValueError(
            f"values must be [B, T, H_w, d_v] with [B, T, H_w]={expected} (a write head's) to match the routing "
            f"bundle, got {tuple(values.shape)}")
    if values.device != routes.device:
        raise ValueError(f"values are on {values.device} but the routing bundle is on {routes.device}")
    if decay is not None:
        decay.validate_against(routes.topology)
    if ctx.state is not None and not isinstance(ctx.state, FSLAState):
        raise TypeError(
            "prefill's `state` argument is a fsla.FSLAState (fsla.dense_state(...), or a layer's new_state), got "
            f"{type(ctx.state).__name__}. A raw tensor is not one: the state owns its own "
            "plane and the shape it is bound to.")
    if type(ctx.masks) is not Masks:
        raise TypeError(f"prefill's `masks` is a fsla.routing.masks.Masks, got {type(ctx.masks).__name__}; the producer "
                        "emits it beside the bundle (docs/specs/interface/masks.md)")
    if ctx.masks.consumer != PREFILL:
        raise ValueError(f"prefill takes the {PREFILL!r}-layout masks, got {ctx.masks.consumer!r}")
    ctx.masks.check(routes)
    _check_density(ctx.density, routes)
    refuse_backward(routes, values, decay)


def _check_density(density, routes) -> None:
    """The density's type, shape, uint8 dtype and device against the rows, and nothing about its values: every byte is a
    valid density."""
    shape = (routes.group + 1, routes.topology.D)
    if not isinstance(density, torch.Tensor):
        raise TypeError(f"prefill's `density` is a uint8 torch.Tensor [1 + G, D], got {type(density).__name__}; build it with "
                        "fsla.masks_and_density or fsla.density_of_masks (docs/specs/interface/masks.md)")
    if tuple(density.shape) != shape:
        raise ValueError(
            f"prefill's `density` is [1 + G, D]={shape} (rows 0 .. G - 1 the read heads, row G the write side, an "
            f"entry a level), got {tuple(density.shape)}"
        )
    if density.dtype is not torch.uint8:
        raise ValueError(
            f"prefill's `density` is a uint8 tensor (a byte b is the share (b + 1) / 256 of a level's digits; 255 is every "
            f"digit live), got {density.dtype}"
        )
    if density.device != routes.device:
        raise ValueError(f"prefill's `density` is on {density.device} but the rows are on {routes.device}")


def stored_values(values: torch.Tensor) -> torch.Tensor:
    """THE VALUES AT THE STORED WIDTH, ``[B, T, H_w, DV]``: the caller's ``d_v`` channels and ``DV - d_v`` zero channels
    after them, contiguous (the values themselves where ``d_v`` is already ``DV``). A zero channel is never read into any
    of the caller's channels: every sum is per channel, so its planes stay zero and the readout drops them."""
    from fsla._state import stored_width
    from fsla.ops.padding import pad_v

    return pad_v(values, stored_width(int(values.shape[-1]))).contiguous()


def run_prefill(ctx: PrefillContext, descriptor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the prefill over a VALIDATED `ctx` and its `descriptor` (:func:`validate_context`, which the caller runs in its own
    grad mode): ``(y, plane)``, ``y`` the readout's first ``d_v`` channels (a view), the state's plane the call advanced in
    place, or ``None``.

    The carry and the intra read the bundle: the carry its tile-major rows and head-major scales as stored (`fsla.ops.carry`),
    both the values at the stored width (:func:`stored_values`). The state is checked against the caller's ``d_v``: its
    format's ``DV`` is the same rounding (docs/specs/state/format.md).
    """
    from fsla.ops import prefill as prefill_ops
    from fsla.ops.padding import slice_y

    d_v = int(ctx.values.shape[-1])
    plane = backing(ctx.state, ctx.routes, d_v)
    values = stored_values(ctx.values)
    workspace = prefill_ops._build_workspace(descriptor, ctx.routes, ctx.masks)
    num, den = launch(descriptor, workspace, ctx.routes, values, ctx.masks, ctx.density, ctx.decay, plane, plane)
    return slice_y(post(num, den, ctx.routes), d_v), plane
