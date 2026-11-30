# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER: one call from a stretch of tokens to the bundle -- the routes and the values, in the internal format.

    routes, values, masks, density = produce_prefill(x, routing, weights)     # or produce_decode: (routes, raw v), no masks

The layer declares WHAT it routes (:class:`fsla.routing.producer.Routing`) and owns the weights; these two are the one primitive per
consumer that computes the bundle from them, and the masks beside it in the layout of that consumer (:mod:`fsla.routing.masks`). The heads, the
hidden width and the value width are read off the arguments, never declared twice. It is the whole job --
the projection, every level's solve, the write gain (folded into write level 0's scale), the quantization into
unit-max tile-major rows and the raw bf16 values -- because every step reads the same declaration, and it is one call so that one fused kernel stands
behind it (docs/api.md section 2): on CUDA with no gradient, the producer kernel's one launch (:func:`launch`). The torch
composition is the reference -- fp64, the host -- and, until the
native backward has the kernel write the levels a gradient reads, the path a gradient takes. The bundles it
returns are the ones the ops take; a caller with its own levels builds them with :meth:`RouteFactors.from_levels` (the
same format utilities) and hands its bf16 values as they are.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F
from einops import rearrange

from fsla.engine.facts.operands import requires_backward
from fsla.ops._ext import extension
from fsla.ops.descriptor import Descriptor, call_facts, descriptor
from fsla.routing import quant
from fsla.routing.entmax.production import production_routing_levels
from fsla.routing.factors import RouteFactors
from fsla.routing.masks import PREFILL, WORD_BITS, WORD_DTYPE, Masks, density_of_masks, pack_tokens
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
    "projection_dtype",
    "route_logits",
]


@dataclass(frozen=True)
class ProducerWeights:
    """The tensors a producer call reads, as the call reads them, a slice a WRITE head: ``route_W [H_w, columns,
    hidden]`` in the projection's dtype (``projection_dtype``; its columns the routing's,
    :meth:`~fsla.routing.producer.Routing.columns`), ``route_bias [H_w, routing columns]`` or ``None`` (the routing
    columns' alone), ``gain_bias [H_w, gain columns]`` (the gain columns' one bias), and ``v_W [H_w * d_v, hidden]`` (a linear's weight) in bf16. Both weights are a linear's own layout, hidden
    contiguous: the axis the kernel reads them along."""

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
    zeros is 255): the fused kernel's one launch on CUDA with no gradient (:func:`launch`), the composition's otherwise."""
    layout = _admitted(x, routing, weights)
    if _fused(x, weights):
        made = launch(x, routing, weights)
        return made.routes, made.values, made.masks, made.density
    routes, v, read_levels, write_levels, support = _composition(x, routing, layout, weights)
    masks = _masks(layout, read_levels, write_levels, support, B=x.shape[0], H_w=routes.write_heads)
    return routes, v, masks, density_of_masks(routes, masks)


def produce_decode(x: torch.Tensor, routing: Routing, weights: ProducerWeights) -> tuple[RouteFactors, torch.Tensor]:
    """``x [B, 1, hidden]`` -> ``(RouteFactors, v)``, the operands the decode step takes: the bundle and the values RAW,
    ``v_proj``'s output as it is (bf16 ``[B, 1, H_w, d_v]``; fp64 on the fp64 reference), no scale and no mask
    (docs/CONSTITUTION.md#r17; the step ballots its own digits); the fused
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
    composition until the backward kernels land, docs/api.md#training)."""
    operands = (x, weights.route_W, weights.route_bias, weights.gain_bias, weights.v_W)
    return x.is_cuda and x.dtype != torch.float64 and not requires_backward(*(t for t in operands if t is not None))


#: THE SOLVE'S CODES (produce/solve.cuh's `Activation`), a registry tag each -- the tag lowered to the kernel's solve, a
#: dispatch: softmax, entmax 1.5, entmax 2; a tied read entry -1
_CODES = {("softmax", None): 0, ("entmax", 1.5): 1, ("entmax", 2.0): 2}
_TIED = -1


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
    """Every plane one launch writes: the bundle, the raw values, the masks and their density, the values' growth part
    ``[B, H_w, d_v]`` (docs/CONSTITUTION.md#r17), and with ``lo`` the lo plane a level-side and the gain ``[B, H_w, T]``
    the backward reads (``None`` without)."""

    routes: RouteFactors
    values: torch.Tensor
    masks: Masks
    density: torch.Tensor
    growth: torch.Tensor
    lo: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None
    gain: torch.Tensor | None


#: THE TICKETS' WORKSPACE a (device, batch-write-heads, d_v): the growth's running sums, the sequence tickets, the live
#: counts and the launch's ticket, zeroed once and left zero by every launch (docs/internals/produce/produce.md#density)
_WORKSPACES: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}
#: FIXED by the kernel's plan: its rows (read heads and the write side) and levels at most (`kMaxRows`, `kMaxLevels`)
_COUNTS = 17 * 4


def _workspace(device: torch.device, B: int, H_w: int, d_v: int) -> tuple[torch.Tensor, ...]:
    key = (device.index, B * H_w, d_v)
    if key not in _WORKSPACES:
        _WORKSPACES[key] = (torch.zeros(B, H_w, d_v, dtype=torch.float32, device=device),
                            torch.zeros(B * H_w, dtype=torch.int32, device=device),
                            torch.zeros(_COUNTS, dtype=torch.int64, device=device),
                            torch.zeros(1, dtype=torch.int32, device=device))
    return _WORKSPACES[key]


def launch(x: torch.Tensor, routing: Routing, weights: ProducerWeights, *, lo: bool = False) -> Produced:  #: reserved: ``lo`` is the training forward's variant, the oracle tier's until the backward kernels read it (docs/api.md#training)
    """THE FUSED PRODUCER, one launch (``produce_forward``, csrc/fsla/src/produce/produce.cu): ``x [B, T, hidden]`` and the
    weights in, every plane the call's bundle is a view of out, the lo plane and the gain with ``lo`` (the training
    forward's variant). A routing the kernel does not solve, or a shape outside its plan, is refused by name."""
    layout = routing.layout()
    topology = layout.topology
    H_w, d_v = _geometry(x, weights)
    if routing.gain_columns > 1:
        raise ValueError(f"the producer kernel folds one gain column into write level 0, the routing declares {routing.gain_columns}")
    B, T, _ = x.shape
    G, D, widths = layout.group, topology.D, tuple(topology.widths)
    device = x.device
    write = [_code(a) for a in topology.write]
    read = [_code(entry) for head in layout.heads for entry in head]
    masked_rows = mask_rows(topology)
    tiles = -(-T // TILE_TOKENS)

    def planes(heads: int):
        return ([torch.empty(B, heads, tiles, -(-w // BLOCK_DIGITS), TILE_TOKENS, BLOCK_DIGITS, dtype=torch.uint8,
                             device=device) for w in widths],
                [torch.empty(B, heads, T, dtype=torch.float32, device=device) for _ in widths])

    (read_rows, read_scales), (write_rows, write_scales) = planes(H_w * G), planes(H_w)
    lo_planes = ((planes(H_w * G)[0], planes(H_w)[0]) if lo else None)
    words = -(-T // WORD_BITS)
    write_masks = [torch.empty(B, H_w, words, w, dtype=WORD_DTYPE, device=device) if masked_rows[G][level] else None
                   for level, w in enumerate(widths)]
    read_masks = [[None if read[head * D + level] == _TIED or not masked_rows[head][level]
                   else torch.empty(B, H_w, words, w, dtype=WORD_DTYPE, device=device) for level, w in enumerate(widths)]
                  for head in range(G)]
    slots, masks = [], []
    for row, entries in enumerate((*read_masks, write_masks)):
        for level, mask in enumerate(entries):
            if mask is not None:
                slots.append(row * 4 + level)
                masks.append(mask)
    values = torch.empty(B, T, H_w, d_v, dtype=torch.bfloat16, device=device)
    growth = torch.empty(B, H_w, d_v, dtype=torch.float32, device=device)
    gain = torch.empty(B, H_w, T, dtype=torch.float32, device=device) if lo else None
    density = torch.empty(G + 1, D, dtype=torch.uint8, device=device)
    route_bias = None if weights.route_bias is None else weights.route_bias.float().contiguous()
    gain_bias = weights.gain_bias.float().contiguous() if routing.gain_columns else None
    extension().produce_forward(
        x.to(torch.bfloat16).contiguous(), weights.route_W.to(torch.bfloat16).contiguous(), route_bias, gain_bias,
        weights.v_W.to(torch.bfloat16).contiguous(), list(widths), write, read,
        [int(flag) for row in masked_rows for flag in row], [*read_rows, *write_rows], [*read_scales, *write_scales],
        [] if lo_planes is None else [*lo_planes[0], *lo_planes[1]], masks, slots, values, growth, gain,
        *_workspace(device, B, H_w, d_v), density)

    def blocks(rows, scales):
        return tuple(ScaledBlock(data=r, scale=s, form=quant.ROWS, width=w) for r, s, w in zip(rows, scales, widths))

    routes = RouteFactors(topology=topology, read=blocks(read_rows, read_scales), write=blocks(write_rows, write_scales))
    tied_masks = tuple(tuple(write_masks[level] if read[head * D + level] == _TIED else read_masks[head][level]
                             for level in range(D)) for head in range(G))
    return Produced(routes=routes, values=values, masks=Masks(PREFILL, tied_masks, tuple(write_masks)), density=density,
                    growth=growth, lo=None if lo_planes is None else (tuple(lo_planes[0]), tuple(lo_planes[1])), gain=gain)


def _geometry(x: torch.Tensor, weights: ProducerWeights) -> tuple[int, int]:
    """``(write heads, d_v)`` as the arguments state them: the write heads are ``route_W``'s leading extent, ``hidden`` is ``x``'s last (and
    ``route_W``'s middle), ``d_v`` is ``v_W``'s rows over the heads. A shape that does not state them is refused naming the shapes."""
    route_W, v_W = weights.route_W, weights.v_W
    if route_W.ndim != 3:
        raise ValueError(f"route_W must be [H, columns, hidden], got {tuple(route_W.shape)}")
    num_heads, hidden = route_W.shape[0], route_W.shape[2]
    if x.ndim != 3 or x.shape[-1] != hidden or hidden < 1:
        raise ValueError(f"x must be [B, T, hidden] with hidden = route_W's {hidden} (route_W {tuple(route_W.shape)}), got {tuple(x.shape)}")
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

    #: THE LEVELS AS THEY ARE: no level need sum to 1 (docs/CONSTITUTION.md#r23). The producer's write gain is its
    #: own, folded into write level 0, so its scale carries it as the kernel's level-0 job stores it.
    read_levels, write_levels = _public(read_bh, B=B, H=H_w * layout.group), _public(write_bh, B=B, H=H_w)
    g_write = _write_gain(gain_logits, weights.gain_bias, B=B, T=T, H=H_w, dtype=read_levels[0].dtype,
                          device=x.device)
    write_levels = (write_levels[0] * g_write.unsqueeze(-1), *write_levels[1:])
    routes = RouteFactors.from_levels(routing.topology, read_levels, write_levels)

    #: `v` FLOWS bf16 into the format (docs/api.md section 4.1); the fp64 reference computes it in fp64
    v_dtype = torch.float64 if x.dtype == torch.float64 else torch.bfloat16
    v = F.linear(x.to(v_dtype), weights.v_W.to(v_dtype))
    return routes, rearrange(v, "b l (h d) -> b l h d", d=d_v), read_levels, write_levels, support


def route_logits(x: torch.Tensor, routing: Routing, weights: ProducerWeights):
    """The projection step alone: ``(logits, gain_logits)`` as the solve reads them
    (:func:`fsla.routing.projection.router_logits`).

    TOKEN-MAJOR ``[B, T, H_w, W]`` on the bf16 (CUDA) path -- the GEMM's own output order, so the head axis is free
    (docs/internals/entmax/entmax.md#stream-split); the fp64 and host paths read the flat plane. Named so a gate that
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


def _masks(layout: RouterLayout, read_levels, write_levels, support, *, B: int, H_w: int) -> Masks:
    """THE PREFILL'S MASKS the producer emits, one a (head, level), token-packed: a bit where the producer's own level is
    nonzero (the producer knows what it gives). A (head, level) the CUDA solve wrote support words for takes them as the
    kernel wrote them (:func:`_solve_words`); the host composition packs the floating level. A (head, level) whose
    declared activation cannot make exact zeros gets no mask (``None``: dense), and a tied read head takes the write
    side's own tensor."""
    rows, G = mask_rows(layout.topology), layout.group

    def made(row: int, level: int, floating: torch.Tensor) -> torch.Tensor | None:
        if not rows[row][level]:
            return None
        words = None if support is None else _solve_words(layout, level, row, support, B=B, H_w=H_w)
        return pack_tokens(floating != 0) if words is None else words

    write = tuple(made(G, level, floating) for level, floating in enumerate(write_levels))
    read = tuple(tuple(write[level] if type(layout.heads[head][level]) is Tied
                       else made(head, level, floating[:, :, head::G]) for level, floating in enumerate(read_levels))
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
    """The facts a call of ``kernel`` states per level: each width as its log2 (a level's width is a power of two,
    ``fsla._state.StateFormat``'s law) and ``levels``; a level beyond the call's depth is 0. The kernel's own call facts
    name how many levels its contract holds. No fact states a side's walk or density: the prefill's densities are the
    call's own input, and decode ballots its own digits."""
    for level, width in enumerate(widths):
        if width < 1 or width & (width - 1):
            raise ValueError(f"level {level + 1}'s width is {width}: a level's width is a power of two (the contract states it as "
                             f"width_bits_{level + 1}, its log2)")
    depth = sum(name.startswith("width_bits_") for name in call_facts(kernel))
    facts = {"levels": len(widths)}
    for level in range(depth):
        facts[f"width_bits_{level + 1}"] = widths[level].bit_length() - 1 if level < len(widths) else 0
    return facts


def order_facts(kernel: str, order: tuple[int, ...]) -> dict[str, int]:
    """The state's level order as a call's facts (docs/internals/state.md#level-order): ``stored_level_k`` the declared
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
    return descriptor(kernel="prefill", device=device, d_v=d_v, decay=int(decay), tokens=tokens, batch_heads=batch_heads, stateful=int(stateful),
                      **level_facts("prefill", topology, tuple(topology.padded_widths)), **order_facts("prefill", order))
