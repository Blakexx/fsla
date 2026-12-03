# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER: one call from a stretch of tokens to the bundle -- the routes and the values, in the internal format.

    routes, values, masks, density = produce_prefill(x, routing, weights)     # or produce_decode: (routes, raw v), no masks

The layer declares WHAT it routes (:class:`fsla.routing.producer.Routing`) and owns the weights; these two are the one
primitive per consumer that computes the bundle from them, and the masks beside it in the layout of that consumer
(:mod:`fsla.routing.masks`). The heads, the hidden width and the value width are read off the arguments, never declared twice.
It is the whole job -- the projection, every level's solve, the write gain (folded into write level 0's scale), the
quantization into unit-max tile-major rows and the raw bf16 values -- because every step reads the same declaration, and it is
one call so that one fused kernel stands behind it (docs/specs/interface/bundle.md): on CUDA with no gradient, the producer
kernel's one launch (:func:`launch`). The torch composition is the reference -- fp64, the host -- and, until the native
backward has the kernel write the levels a gradient reads, the path a gradient takes. The bundles it returns are the ones the
ops take; a caller with its own levels builds them with :meth:`RouteFactors.from_levels` (the same format utilities) and hands
its bf16 values as they are.

TWO TOPOLOGIES (Blake 2026-12-03, docs/specs/state/format.md#two-topologies): the producer takes the declared, LOGICAL
topology (any level width from 1 to 256) and writes its data -- the rows, the masks -- in the ALIGNED one, each width the
next power of two at or above 16 (:meth:`~fsla.routing.types.Topology.padded`, the one shared function), a digit past the
logical width a zero byte and a mask bit 0. The bundle carries both (:class:`~fsla.routing.factors.RouteFactors`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F
from einops import rearrange

from fsla.engine.facts.operands import requires_backward
from fsla.ops._ext import device_index, extension
from fsla.ops.descriptor import Descriptor, call_facts, descriptor
from fsla.routing import quant
from fsla.routing.entmax.production import production_routing_levels
from fsla.routing.factors import RouteFactors
from fsla.routing.masks import PREFILL, WORD_BITS, WORD_DTYPE, Masks, aligned_words, density_of_masks, pack_tokens
from fsla.routing.producer import Routing
from fsla.routing.projection import RouterLayout, router_logits
from fsla.routing.quant import BLOCK_DIGITS, TILE_TOKENS, ScaledBlock
from fsla.routing.side_gain import WRITE_GAIN, softplus_side_gain
from fsla.routing.types import Tied, mask_rows

__all__ = [
    "Produced",
    "ProducerWeights",
    "launch",
    "level_facts",
    "produce_decode",
    "produce_prefill",
    "producer_call_facts",
    "producer_descriptor",
    "projection_dtype",
    "route_logits",
]


@dataclass(frozen=True)
class ProducerWeights:
    """The tensors a producer call reads, as the call reads them, a slice a WRITE head: ``route_W [H_w, columns,
    hidden]`` in the projection's dtype (``projection_dtype``; its columns the routing's,
    :meth:`~fsla.routing.producer.Routing.columns`), ``route_bias [H_w, routing columns]`` or ``None`` (the routing
    columns' alone), ``gain_bias [H_w, gain columns]`` (the gain columns' one bias), and ``v_W [H_w * d_v, hidden]`` (a
    linear's weight) in bf16. Both weights are a linear's own layout, hidden contiguous: the axis the kernel reads them
    along."""

    route_W: torch.Tensor
    route_bias: torch.Tensor | None
    gain_bias: torch.Tensor
    v_W: torch.Tensor


def projection_dtype(x: torch.Tensor) -> torch.dtype:
    """The routing projection's arithmetic: fp64 in, fp64 out (the oracle-equivalence gate runs there); on CUDA bf16
    operands with fp32 accumulate, the tensor-core class; fp32 on the host, which has no tensor cores to reach."""
    if x.dtype == torch.float64:
        return torch.float64
    return torch.bfloat16 if x.is_cuda else torch.float32


def produce_prefill(x: torch.Tensor, routing: Routing, weights: ProducerWeights,
                    ) -> tuple[RouteFactors, torch.Tensor, Masks, torch.Tensor]:
    """``x [B, T, hidden]`` -> ``(RouteFactors, v, Masks, density)``, the operands the prefill takes: the values RAW,
    ``v_proj``'s output as it is (bf16 ``[B, T, H_w, d_v]``; fp64 on the fp64 reference), the masks one a (head, level),
    token-packed (:data:`fsla.routing.masks.PREFILL`), and the density ``[1 + G, D]`` of those masks
    (:func:`fsla.routing.masks.density_of_masks`, after the solve; a (head, level) whose activation cannot make exact
    zeros is its logical over its aligned width): the fused kernel's one launch on CUDA with no gradient
    (:func:`launch`), the composition's otherwise."""
    layout = _admitted(x, routing, weights)
    if _fused(x, weights):
        made = launch(x, routing, weights)
        return made.routes, made.values, made.masks, made.density
    routes, v, _read, _write, support = _composition(x, routing, layout, weights)
    masks = _masks(layout, routes, support, B=x.shape[0], H_w=routes.write_heads)
    return routes, v, masks, density_of_masks(routes, masks)


def produce_decode(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> tuple[RouteFactors, torch.Tensor]:
    """``x [B, 1, hidden]`` -> ``(RouteFactors, v)``, the operands the decode step takes: the bundle and the values RAW,
    ``v_proj``'s output as it is (bf16 ``[B, 1, H_w, d_v]``; fp64 on the fp64 reference), no scale and no mask
    (docs/specs/precision/formats.md; the step ballots its own digits); the fused
    kernel's one launch on CUDA with no gradient (:func:`launch`), the composition's otherwise."""
    layout = _admitted(x, routing, weights)
    if _fused(x, weights):
        made = launch(x, routing, weights)
        return made.routes, made.values
    routes, v, _read, _write, _support = _composition(x, routing, layout, weights)
    return routes, v


def _admitted(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> RouterLayout:
    """The call's layout, after the shapes are checked."""
    layout = routing.layout()
    _geometry(x, weights)
    return layout


def _fused(x: torch.Tensor, weights: ProducerWeights) -> bool:
    """Whether the call is the fused kernel's: CUDA, not the fp64 reference, and no gradient to carry (a gradient takes the
    composition until the backward kernels land, docs/specs/precision/lo-plane.md)."""
    operands = (x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W)
    return x.is_cuda and x.dtype != torch.float64 and not requires_backward(*(t for t in operands if t is not None))


#: THE SOLVE'S CODES, produce/solve.cuh's `Activation` in its order, a registry tag each -- the tag lowered to the kernel's
#: solve, a dispatch: softmax, entmax 1.5, entmax 2; a tied read entry -1 (produce.cu's `code_of`). These and the plan's
#: bounds below are the C++'s facts; tests/unit/test_produce_plan_facts.py reads the headers and holds them equal
_CODES = {("softmax", None): 0, ("entmax", 1.5): 1, ("entmax", 2.0): 2}
_TIED = -1
#: THE PLAN'S BOUNDS (produce/produce.cuh): levels at most (`kMaxLevels`, a mask slot's stride) and rows (`kMaxRows`, the
#: read heads and the write side), whose product sizes the live counts
_MAX_LEVELS = 4
_MAX_ROWS = 17


def _code(entry) -> int:
    """A routing entry's solve code, or a refusal naming it: the kernel solves softmax and entmax at 1.5 and 2."""
    if type(entry) is Tied:
        return _TIED
    tag = entry.tag
    code = _CODES.get((tag[0], None if tag[1] is None else float(tag[1])))
    if code is None:
        raise ValueError(f"the producer kernel solves softmax and entmax at alpha 1.5 and 2; the routing declares {entry!r}")
    return code


@dataclass(frozen=True)
class Produced:
    """Every plane one launch writes: the bundle, the raw values, the masks and their density, and with ``lo`` the lo
    plane a level-side and the gain ``[B, H_w, T]`` the backward reads (``None`` without)."""

    routes: RouteFactors
    values: torch.Tensor
    masks: Masks
    density: torch.Tensor
    lo: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None
    gain: torch.Tensor | None


def _tickets(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """THE CALL'S TICKETS, its own (docs/specs/kernels/producer.md): the live counts and the launch's ticket,
    zeroed, which the launch leaves zero."""
    return (
        torch.zeros(_MAX_ROWS * _MAX_LEVELS, dtype=torch.int64, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
    )


#: THE PRODUCER'S PROFILES, each a registry of ``hardware/kernels/``: the forward (no lo plane) and the backward profile
#: (the training forward, which writes the lo plane and the gain a gradient reads)
FORWARD, BACKWARD = "produce", "produce_backward"


def producer_call_facts(widths: tuple[int, ...], group: int, write_heads: int, hidden: int, d_v: int, tokens: int,
                        batch_heads: int, write: list[int], read: list[int]) -> dict[str, int]:
    """THE PRODUCER'S CALL FACTS (the schema of ``hardware/kernels/produce``) from the call's run-time context: the levels,
    each level's LOGICAL width (1 to 256, any width; 0 beyond the depth), the read heads a write head, the write heads, the
    hidden width, the value width, the tokens, the batch-heads and the solves the routing's codes use. A context no
    descriptor of the producer allows is refused here, by name (the planner refuses the rest against the registry's
    contract)."""
    levels = len(widths)
    if not 1 <= levels <= _MAX_LEVELS:
        raise ValueError(f"the producer takes 1 to {_MAX_LEVELS} levels, got {levels}")
    for level, width in enumerate(widths):
        if not 1 <= width <= 256:
            raise ValueError(f"the producer's level {level + 1} is {width} wide: a level's logical width is 1 to 256")
    if not 1 <= group <= 16:
        raise ValueError(f"the producer takes 1 to 16 read heads a write head, got {group}")
    if hidden < 8 or hidden % 8:
        raise ValueError(f"the producer's hidden width is a multiple of 8 (a row's 16-byte stride), at least 8, got {hidden}")
    if d_v < 2 or d_v % 2 or d_v > 256:
        raise ValueError(f"the producer's value channels are even and at most 256, got {d_v}")
    if tokens < 1 or write_heads < 1 or batch_heads < 1:
        raise ValueError(f"the producer takes a token, a write head and a batch-head or more, got tokens {tokens}, "
                         f"write heads {write_heads}, batch-heads {batch_heads}")
    codes = [*write, *read]
    facts = {"levels": levels, "group": group, "write_heads": write_heads, "hidden": hidden, "d_v": d_v, "tokens": tokens,
             "batch_heads": batch_heads, "solve_softmax": int(0 in codes), "solve_entmax_15": int(1 in codes),
             "solve_entmax_2": int(2 in codes), "copy_tied": int(_TIED in read)}
    for level in range(_MAX_LEVELS):
        facts[f"width_{level + 1}"] = widths[level] if level < levels else 0
    return facts


@cache
def _produce_descriptor(profile: str, device: int, call: tuple[tuple[str, int], ...]) -> Descriptor:
    return descriptor(kernel=profile, device=device, **dict(call))


def producer_descriptor(  #: reserved: ``lo`` is the backward profile, the oracle tier's until the backward reads it
        x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, lo: bool = False) -> Descriptor:
    """THE CALL'S DESCRIPTOR: the forward's (``produce``), or the backward profile's (``produce_backward``) with ``lo``, the
    training forward whose gradient is on, built from the call's run-time context (the logical level widths, ``G``, ``H_w``,
    the hidden width, ``d_v``, the tokens, the batch-heads and the routing's solves) and refused, by name, when no
    descriptor of that profile allows it. Memoized by the call and the device."""
    layout = routing.layout()
    topology = layout.topology
    H_w, d_v = _geometry(x, weights)
    B, T, hidden = x.shape
    G = layout.group
    write = [_code(a) for a in topology.write]
    read = [_code(entry) for head in layout.heads for entry in head]
    facts = producer_call_facts(tuple(topology.widths), G, H_w, hidden, d_v, T, B * H_w * G, write, read)
    return _produce_descriptor(BACKWARD if lo else FORWARD, device_index(x.device), tuple(sorted(facts.items())))


def launch(  #: reserved: ``lo`` is the training forward's variant, the oracle tier's until the backward reads it
    x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, lo: bool = False
) -> Produced:
    """THE FUSED PRODUCER, one launch (``produce_forward``, csrc/fsla/src/produce/produce.cu): ``x [B, T, hidden]`` and the
    weights in, every plane the call's bundle is a view of out, the lo plane and the gain with ``lo`` (the training
    forward's variant). A routing the kernel does not solve, or a shape outside its plan, is refused by name."""
    layout = routing.layout()
    topology = layout.topology
    H_w, d_v = _geometry(x, weights)
    B, T, _ = x.shape
    call = producer_descriptor(x, routing, weights, lo=lo)
    #: the data in the ALIGNED topology: the kernel solves each level at its logical width and writes the aligned one
    G, D, widths, aligned = layout.group, topology.D, tuple(topology.widths), tuple(topology.padded_widths)
    device = x.device
    write = [_code(a) for a in topology.write]
    read = [_code(entry) for head in layout.heads for entry in head]
    masked_rows = mask_rows(topology)
    tiles = -(-T // TILE_TOKENS)

    def planes(heads: int):
        return ([torch.empty(B, heads, tiles, w // BLOCK_DIGITS, TILE_TOKENS, BLOCK_DIGITS, dtype=torch.uint8,
                             device=device) for w in aligned],
                [torch.empty(B, heads, T, dtype=torch.float32, device=device) for _ in widths])

    (read_rows, read_scales), (write_rows, write_scales) = planes(H_w * G), planes(H_w)
    lo_planes = ((planes(H_w * G)[0], planes(H_w)[0]) if lo else None)
    words = -(-T // WORD_BITS)
    write_masks = [torch.empty(B, H_w, words, w, dtype=WORD_DTYPE, device=device) if masked_rows[G][level] else None
                   for level, w in enumerate(aligned)]
    read_masks = [[None if read[head * D + level] == _TIED or not masked_rows[head][level]
                   else torch.empty(B, H_w, words, w, dtype=WORD_DTYPE, device=device) for level, w in enumerate(aligned)]
                  for head in range(G)]
    slots, masks = [], []
    for row, entries in enumerate((*read_masks, write_masks)):
        for level, mask in enumerate(entries):
            if mask is not None:
                slots.append(row * _MAX_LEVELS + level)
                masks.append(mask)
    values = torch.empty(B, T, H_w, d_v, dtype=torch.bfloat16, device=device)
    gain = torch.empty(B, H_w, T, dtype=torch.float32, device=device) if lo else None
    density = torch.empty(G + 1, D, dtype=torch.uint8, device=device)
    route_bias = None if weights.route_bias is None else weights.route_bias.float().contiguous()
    gain_bias = weights.gain_bias.float().contiguous() if routing.gain_columns else None
    extension().produce_forward(
        x.to(torch.bfloat16).contiguous(), weights.route_W.to(torch.bfloat16).contiguous(), route_bias, gain_bias,
        weights.v_W.to(torch.bfloat16).contiguous(), list(widths), write, read,
        [int(flag) for row in masked_rows for flag in row], [*read_rows, *write_rows], [*read_scales, *write_scales],
        [] if lo_planes is None else [*lo_planes[0], *lo_planes[1]], masks, slots, values, gain,
        *_tickets(device), density, call.kernel, list(call.words))

    def blocks(rows, scales):
        return tuple(ScaledBlock(data=r, scale=s, form=quant.ROWS, width=w) for r, s, w in zip(rows, scales, aligned))

    routes = RouteFactors(topology=topology, read=blocks(read_rows, read_scales), write=blocks(write_rows, write_scales))
    tied_masks = tuple(tuple(write_masks[level] if read[head * D + level] == _TIED else read_masks[head][level]
                             for level in range(D)) for head in range(G))
    return Produced(routes=routes, values=values, masks=Masks(PREFILL, tied_masks, tuple(write_masks)), density=density,
                    lo=None if lo_planes is None else (tuple(lo_planes[0]), tuple(lo_planes[1])), gain=gain)


def _geometry(x: torch.Tensor, weights: ProducerWeights) -> tuple[int, int]:
    """``(write heads, d_v)`` as the arguments state them: the write heads are ``route_W``'s leading extent, ``hidden`` is
    ``x``'s last (and ``route_W``'s middle), ``d_v`` is ``v_W``'s rows over the heads. A shape that does not state them is
    refused naming the shapes."""
    route_W, v_W = weights.route_W, weights.v_W
    if route_W.ndim != 3:
        raise ValueError(f"route_W must be [H, columns, hidden], got {tuple(route_W.shape)}")
    num_heads, hidden = route_W.shape[0], route_W.shape[2]
    if x.ndim != 3 or x.shape[-1] != hidden or hidden < 1:
        raise ValueError(
            f"x must be [B, T, hidden] with hidden = route_W's {hidden} (route_W {tuple(route_W.shape)}), got {tuple(x.shape)}"
        )
    if v_W.ndim != 2 or num_heads < 1 or v_W.shape[0] < num_heads or v_W.shape[0] % num_heads:
        raise ValueError(f"v_W must be [H * d_v, hidden] with H = route_W's {num_heads}, so a whole d_v of at least 1 a head; "
                         f"got v_W {tuple(v_W.shape)} against route_W {tuple(route_W.shape)}")
    return num_heads, v_W.shape[0] // num_heads


def _composition(x: torch.Tensor, routing: Routing, layout: RouterLayout, weights: ProducerWeights):
    """The producer in torch: the fp64 and host reference, and the path a gradient takes. ``(routes, v, read levels, write
    levels, support)``: the bundle, the raw values ``[B, T, H_w, d_v]``, the public levels and the solve's support words."""
    B, T, _ = x.shape
    H_w, d_v = _geometry(x, weights)
    logits, gain_logits = route_logits(x, routing, weights)
    read_bh, write_bh, support = production_routing_levels(logits, layout)

    #: THE LEVELS AS THEY ARE: no level need sum to 1 (docs/specs/interface/operands.md). The producer's write gain is its
    #: own, folded into write level 0, so its scale carries it as the kernel's level-0 job stores it.
    read_levels, write_levels = _public(read_bh, B=B, H=H_w * layout.group), _public(write_bh, B=B, H=H_w)
    g_write = _write_gain(gain_logits, weights.gain_bias, B=B, T=T, H=H_w, dtype=read_levels[0].dtype,
                          device=x.device)
    write_levels = (write_levels[0] * g_write.unsqueeze(-1), *write_levels[1:])
    routes = RouteFactors.from_levels(routing.topology, read_levels, write_levels)

    #: `v` FLOWS bf16 into the format (docs/specs/interface/layer.md); the fp64 reference computes it in fp64
    v_dtype = torch.float64 if x.dtype == torch.float64 else torch.bfloat16
    v = F.linear(x.to(v_dtype), weights.v_W.to(v_dtype))
    return routes, rearrange(v, "b l (h d) -> b l h d", d=d_v), read_levels, write_levels, support


def route_logits(x: torch.Tensor, routing: Routing, weights: ProducerWeights):
    """The projection step alone: ``(logits, gain_logits)`` as the solve reads them
    (:func:`fsla.routing.projection.router_logits`).

    TOKEN-MAJOR ``[B, T, H_w, W]`` on the bf16 (CUDA) path -- the GEMM's own output order, so the head axis is free
    (docs/specs/kernels/entmax.md); the fp64 and host paths read the flat plane. Named so a gate that
    needs the logits the producer computes reads this step rather than reconstructing it.
    """
    dtype = projection_dtype(x)
    return router_logits(
        x, weights.route_W, routing.layout(), route_bias=weights.route_bias, projection_dtype=dtype,
        token_major=dtype is torch.bfloat16, gain_columns=routing.gain_columns)


def _write_gain(gain_logits, gain_bias, *, B, T, H, dtype, device) -> torch.Tensor:
    """``g_write [B, T, H]``: ``softplus(logit + bias)``, or the constant 1 when the gain column is ablated."""
    if gain_logits is None or gain_logits.shape[-1] == 0:
        return torch.ones(B, T, H, dtype=dtype, device=device)
    biased = gain_logits + gain_bias.to(gain_logits.dtype)[None, None, :, :]
    return softplus_side_gain(biased[..., WRITE_GAIN]).to(dtype)


def _public(levels: tuple[torch.Tensor, ...], *, B: int, H: int) -> tuple[torch.Tensor, ...]:
    """Each level from the solve's ``[BH, T, width]`` to the public ``[B, T, H, width]`` (a permute of it)."""
    return tuple(level.reshape(B, H, -1, level.shape[-1]).permute(0, 2, 1, 3) for level in levels)


def _masks(layout: RouterLayout, routes: RouteFactors, support, *, B: int, H_w: int) -> Masks:
    """THE PREFILL'S MASKS the producer emits, one a (head, level), token-packed: a bit where the STORED u8 digit is nonzero
    (a mask bit says the digit is nonzero; a tiny level that rounds to digit 0 has no bit). A (head, level) the CUDA solve
    wrote support words for takes them as the kernel wrote them (:func:`_solve_words`); the host composition packs the
    bundle's digits. A (head, level) whose declared activation cannot make exact zeros gets no mask (``None``: dense), and a
    tied read head takes the write side's own tensor. The words are at the ALIGNED widths, zero past the logical ones."""
    read_levels = tuple(block.rows() for block in routes.read)
    write_levels = tuple(block.rows() for block in routes.write)
    rows, G = mask_rows(layout.topology), layout.group
    aligned = routes.aligned_topology.widths

    def made(row: int, level: int, digits: torch.Tensor) -> torch.Tensor | None:
        if not rows[row][level]:
            return None
        words = None if support is None else _solve_words(layout, level, row, support, B=B, H_w=H_w)
        return aligned_words(pack_tokens(digits != 0) if words is None else words, aligned[level])

    write = tuple(made(G, level, digits) for level, digits in enumerate(write_levels))
    read = tuple(tuple(write[level] if type(layout.heads[head][level]) is Tied
                       else made(head, level, digits[:, :, head::G]) for level, digits in enumerate(read_levels))
                 for head in range(G))
    return Masks(PREFILL, read, write)


def _solve_words(layout: RouterLayout, index: int, row: int, support, *, B: int, H_w: int) -> torch.Tensor | None:
    """The CUDA solve's own support words of row ``row``'s level ``index`` (read head ``row`` below ``G``, the write side
    at ``G``) as ``[B, H_w, ceil(T / 32), width]``, or ``None`` where no solve wrote words for it. The write side's are a
    free view of its plane, whose stream axis is ``B * H_w``; an untied read head's its heads of the read plane, whose
    stream axis is ``B * H_w * G`` with ``G`` inner (query head ``w * G + g``)."""
    write_support, read_support = support
    width, group = layout.widths[index], layout.group

    def words(plane: torch.Tensor, heads: int, offset: int) -> torch.Tensor:
        return plane.view(B, heads, plane.shape[1], -1)[..., offset:offset + width]

    if row == group:
        offset = layout.write_support_offsets[index]
        return None if offset < 0 else words(write_support, H_w, offset)
    offset = layout.read_support_offsets[index]
    if offset < 0:
        return None
    return words(read_support, H_w * group, offset)[:, row::group].contiguous()


def level_facts(kernel: str, topology, widths: tuple[int, ...]) -> dict[str, int]:
    """The facts a call of ``kernel`` states per level: each width of the ALIGNED topology as its log2 (a power of two from
    16 to 256: the kernels read no other, docs/specs/state/format.md#two-topologies) and ``levels``; a level beyond the
    call's depth is 0. The kernel's own call facts
    name how many levels its contract holds. No fact states a side's walk or density: the prefill's densities are the
    call's own input, and decode ballots its own digits."""
    for level, width in enumerate(widths):
        if width < 1 or width & (width - 1):
            raise ValueError(
                f"level {level + 1}'s width is {width}: a level's width is a power of two (the contract states it as "
                f"width_bits_{level + 1}, its log2)"
            )
    depth = sum(name.startswith("width_bits_") for name in call_facts(kernel))
    facts = {"levels": len(widths)}
    for level in range(depth):
        facts[f"width_bits_{level + 1}"] = widths[level].bit_length() - 1 if level < len(widths) else 0
    return facts


def order_facts(kernel: str, order: tuple[int, ...]) -> dict[str, int]:
    """The state's level order as a call's facts (docs/specs/state/format.md): ``stored_level_k`` the declared
    level (from 1) the state stores at position ``k`` from the outermost, 0 beyond the call's depth -- the runtime field
    a kernel addresses the state's pages through."""
    depth = sum(name.startswith("stored_level_") for name in call_facts(kernel))
    return {f"stored_level_{k + 1}": order[k] + 1 if k < len(order) else 0 for k in range(depth)}


@cache
def _decode_descriptor(topology, d_v: int, group: int, order: tuple[int, ...], batch_heads: int, l2_fetch_grain: int,
                       device: int) -> Descriptor:
    return descriptor(kernel="decode", device=device, d_v=d_v, group=group, batch_heads=batch_heads,
                      l2_fetch_grain=l2_fetch_grain,
                      **level_facts("decode", topology, tuple(topology.widths)), **order_facts("decode", order))


@cache
def _prefill_descriptor(topology, d_v: int, decay: bool, tokens: int, batch_heads: int, stateful: bool, order,
                        device: int) -> Descriptor:
    return descriptor(
        kernel="prefill",
        device=device,
        d_v=d_v,
        decay=int(decay),
        tokens=tokens,
        batch_heads=batch_heads,
        stateful=int(stateful),
        **level_facts("prefill", topology, tuple(topology.widths)),
        **order_facts("prefill", order),
    )
