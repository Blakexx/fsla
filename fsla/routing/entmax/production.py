"""Production routing factors: the exact sorted alpha=1.5/2.0 solve (the torch lowering) and the autograd scaffolding of its
backward.

This module is deliberately separate from ``routing.entmax.reference``. The reference is an fp64
bisection oracle; this module owns the host and fp64 value path, and its analytic fixed-alpha VJP. Its
plan-level surface is ``production_routing_levels``: dense per-level ``[BH, T, width_l]`` factors, the
contract the consumer and its fp64 oracle both consume.

THE ONE FORWARD ON CUDA IS THE FUSED PRODUCER (``fsla.ops.produce.launch``, csrc/fsla/src/produce/): the standalone
solve kernels are deleted, and so are the standalone backward kernels. The scaffolding of the backward stays as
the seam a later backward design fills: :class:`_ProductionLevelsFn` and the two ``_launch_*_backward_into_logits``
seams keep their signatures, and each kernel call refuses by name as unbuilt (:class:`fsla.ops._ext.KernelNotBuilt`; the
CUDA forward of :class:`_ProductionLevelsFn` refuses the same way). The torch lowering (CPU, fp64) is the sorted
closed form of the same semantics with its analytic VJP; the fp64 bisection in ``entmax/reference.py`` is the
test oracle, never a fallback.
"""

from __future__ import annotations

import torch

from fsla.routing.projection import RouterLayout
from fsla.routing.types import EntmaxActivation, SoftmaxActivation


def _arena_shape(logits: torch.Tensor) -> tuple[int, int]:
    """``(streams, tokens)`` for either logit layout.

    Rank 3 is the flat ``[BH, T, W]`` plane; rank 4 is the TOKEN-MAJOR ``[B, T, H, W]``
    the packed router GEMM writes directly, whose stream ``b*H + h`` is two axes.
    """
    if logits.ndim == 4:
        return logits.shape[0] * logits.shape[2], logits.shape[1]
    if logits.ndim != 3:
        raise ValueError(
            f"production routing logits must be [BH, T, W] or [B, T, H, W], got "
            f"{tuple(logits.shape)}")
    return logits.shape[0], logits.shape[1]


# ---------------------------------------------------------------------------
# THE BACKWARD'S SEAMS: one call per level-side, the kernels' signatures kept, each refusing by name as unbuilt.
# ---------------------------------------------------------------------------


def _not_built(kernel: str):
    """THE REFUSAL BY NAME, the op's own not-built style (:class:`fsla.ops._ext.KernelNotBuilt`): the standalone solve kernels
    are deleted, the fused producer is the one forward, and a backward is a later design."""
    from fsla.ops._ext import not_built

    not_built(kernel)


def _launch_factor_backward_into_logits(
    output: torch.Tensor,
    d_output: torch.Tensor,
    d_output_second: torch.Tensor | None,
    support_words: torch.Tensor,
    d_logits: torch.Tensor,
    alpha: float,
) -> None:
    _not_built("entmax_factor_backward")


def _launch_softmax_backward_into_logits(
    output: torch.Tensor,
    d_output: torch.Tensor,
    d_output_second: torch.Tensor | None,
    d_logits: torch.Tensor,
) -> None:
    _not_built("routing_softmax_backward")


class _ProductionLevelsFn(torch.autograd.Function):
    """Solve a routing plan into per-level dense ``[BH, T, width_l]`` factors.

    The plan walk -- the same
    kernels, the same tied/independent dispatch, the same packed support -- against one
    dense plane per side rather than the tile-major arena the earlier chunk ABI took.

    The CUDA solve wrote the STORED form:
    ``bfloat16`` is what the consumer reads and therefore what the producer emits, and
    the solve writes it directly rather than through a narrowing pass.

    Read and write are always distinct allocations, even where one solve serves both
    (a tied read entry): the kernels already write a second output and accumulate
    a second incoming gradient, and returning one tensor twice from a single
    ``autograd.Function`` would alias two graph outputs.

    THE READ SIDE IS ``G`` HEADS A WRITE HEAD. The read plane is ``[B * H_w * G, T, ·]``, query head ``w * G + g``'s
    rows at stream ``(b * H_w + w) * G + g`` -- the public ``[B, T, H, ·]`` as a permute -- and each solve of head ``g``
    writes the strided view of its rows (:func:`_head`), whose streams are the logits' ``b * H_w + w``. A level's write
    solve writes the first tied head's rows as its second output; a further tied head's rows are copied from the write
    side's. The backward hands the write solve its two cotangents, the tied head's and the write side's; a level several
    read heads tie has more than two, and its gradient is refused at the call (:func:`production_routing_levels`).
    """

    @staticmethod
    def forward(ctx, logits, layout):
        #: the fused producer (`fsla.ops.produce.launch`) is the one forward on CUDA
        _not_built("standalone entmax and softmax solve")

    @staticmethod
    def backward(ctx, *grads):
        layout = ctx.layout
        D, G = layout.D, layout.group
        saved = ctx.saved_tensors
        read_levels, write_levels = saved[:D], saved[D:2 * D]
        write_support, read_support = saved[2 * D], saved[2 * D + 1]

        d_logits = torch.zeros(ctx.logits_shape, dtype=ctx.logits_dtype, device=write_support.device)
        n_streams, tokens = _arena_shape(d_logits)
        if n_streams == 0 or tokens == 0:
            return d_logits, None

        def words_of(support, offset, width):
            return None if offset < 0 else support[:, :, offset:offset + width]

        def backward_into(activation, output, d_output, d_second, words, target):
            if isinstance(activation, EntmaxActivation):
                _launch_factor_backward_into_logits(output, d_output, d_second, words, target, activation.alpha)
            else:
                _launch_softmax_backward_into_logits(output, d_output, d_second, target)

        for index, width in enumerate(layout.widths):
            read_output, write_output = read_levels[index], write_levels[index]
            d_read = grads[index]
            d_write = grads[D + index]
            d_read = (torch.zeros_like(read_output) if d_read is None else d_read).contiguous()
            d_write = (torch.zeros_like(write_output) if d_write is None else d_write).contiguous()
            write_words = words_of(write_support, layout.write_support_offsets[index], width)
            write_target = d_logits[..., layout.write_columns(index)]
            tied = layout.tied_heads(index)
            if tied:
                #: the tied solve's form: the ONE tied head's rows and gradient first, the write side's second (a level
                #: several heads tie is refused before the forward)
                first = tied[0]
                backward_into(layout.topology.write[index], _head(read_output, G, first), _head(d_read, G, first),
                              d_write, write_words, write_target)
            else:
                backward_into(layout.topology.write[index], write_output, d_write, None, write_words, write_target)
            read_words = words_of(read_support, layout.read_support_offsets[index], width)
            for g, entries in enumerate(layout.heads):
                columns = layout.read_columns(g, index)
                if columns is not None:
                    backward_into(entries[index], _head(read_output, G, g), _head(d_read, G, g), None,
                                  None if read_words is None else _head(read_words, G, g), d_logits[..., columns])
        return d_logits, None


def _head(plane: torch.Tensor, group: int, head: int) -> torch.Tensor:
    """Read head ``head``'s rows of a ``[S * group, ...]`` read-side plane as ``[S, ...]``, a strided view: stream ``s``
    of the logits is rows ``s * group + head``. At ``group`` 1 it is the plane itself, as a view."""
    return plane.view(plane.shape[0] // group, group, *plane.shape[1:])[:, head]


# ---------------------------------------------------------------------------
# Torch lowering of the SAME exact solve, for the domains the kernels do not cover
# (CPU, and fp64 -- the oracle-equivalence gate projects fp64 logits end to end).
#
# This is a second *lowering* of the production semantics, not a fallback to the
# reference: it computes the identical sorted closed form the CUDA kernels do
# (row-max shift, descending sort, prefix/prefix-square scans, greatest valid k)
# with the identical analytic fixed-alpha VJP. The fp64 bisection in
# ``entmax/reference.py`` is reachable from no runtime path at all -- it is the
# test oracle, and the point of an oracle is that nothing in production shares
# its code.
# ---------------------------------------------------------------------------


def _sorted_solve(z: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``(values, support)`` for alpha=1.5/2.0 by the sorted closed form."""
    width = z.shape[-1]
    z = z - z.amax(dim=-1, keepdim=True)
    sorted_z, _ = torch.sort(z, dim=-1, descending=True)
    prefix = sorted_z.cumsum(dim=-1)
    k = torch.arange(1, width + 1, device=z.device, dtype=z.dtype)
    if alpha == 2.0:
        tau_candidates = (prefix - 1.0) / k
        candidate = sorted_z > tau_candidates
    else:
        prefix_sq = (sorted_z * sorted_z).cumsum(dim=-1)
        discriminant = prefix * prefix - k * (prefix_sq - 4.0)
        tau_candidates = (prefix - discriminant.clamp(min=0.0).sqrt()) / k
        candidate = (discriminant >= 0.0) & (sorted_z > tau_candidates)
    columns = torch.arange(width, device=z.device)
    chosen = torch.where(candidate, columns, torch.full_like(columns, -1)).amax(dim=-1, keepdim=True)
    tau = torch.gather(tau_candidates, -1, chosen.clamp(min=0))
    tau = torch.where(chosen >= 0, tau, torch.zeros_like(tau))
    support = z > tau
    base = ((alpha - 1.0) * (z - tau)).clamp(min=0.0)
    values = torch.where(support, base if alpha == 2.0 else base * base, torch.zeros_like(base))
    return values, support


class _SortedEntmaxFn(torch.autograd.Function):
    """Sorted exact solve with the analytic sparse fixed-alpha Jacobian-vector product."""

    @staticmethod
    def forward(ctx, z, alpha):
        values, support = _sorted_solve(z, float(alpha))
        s = torch.where(
            support, values.clamp(min=0.0).pow(2.0 - float(alpha)), torch.zeros_like(values))
        ctx.save_for_backward(s)
        return values

    @staticmethod
    def backward(ctx, dp):
        (s,) = ctx.saved_tensors
        num = (s * dp).sum(dim=-1, keepdim=True)
        den = s.sum(dim=-1, keepdim=True)
        den = torch.where(den > 0, den, torch.ones_like(den))
        return s * (dp - num / den), None


def _torch_activation(logits: torch.Tensor, activation) -> torch.Tensor:
    if isinstance(activation, SoftmaxActivation):
        return torch.softmax(logits, dim=-1)
    return _SortedEntmaxFn.apply(logits, activation.alpha)


def _torch_routing_factor_levels(
    logits: torch.Tensor, layout: RouterLayout,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    reads, writes = [], []
    for index in range(layout.D):
        write_factor = _torch_activation(logits[..., layout.write_columns(index)], layout.topology.write[index])
        heads = []
        for g, entries in enumerate(layout.heads):
            columns = layout.read_columns(g, index)
            heads.append(write_factor if columns is None else _torch_activation(logits[..., columns], entries[index]))
        reads.append(_interleaved(heads))
        writes.append(write_factor)
    return tuple(reads), tuple(writes)


def _interleaved(heads: list[torch.Tensor]) -> torch.Tensor:
    """``G`` read heads' ``[S, T, w]`` as the read side's ``[S * G, T, w]``, head ``g`` at rows ``s * G + g``; one head
    is itself."""
    return heads[0] if len(heads) == 1 else torch.stack(heads, dim=1).flatten(0, 1)


def production_routing_levels(
    logits: torch.Tensor,
    layout: RouterLayout,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, torch.Tensor] | None]:
    """Exact per-level ``(read, write)`` routing factors on the production solve, and the solve's support words.

    THE SUPPORT WORDS ARE ROUTED OUT as the kernels write them, ``(write, read)``: int32 ``[B * H_w, ceil(T / 32), ·]``
    on the write side and ``[B * H, ceil(T / 32), ·]`` on the read side (``H = H_w * G`` the query heads), stream
    ``b * H + h`` (so ``[B, H, ...]`` is a free view), bit ``t % 32`` of word ``t // 32`` at a digit's column = token
    ``t`` live at that digit, a level's columns at ``layout.write_support_offsets`` and ``layout.read_support_offsets``.
    ``None`` on the torch lowering, which writes no words.

    Returns one tensor per level-side: ``[B * H_w, T, width_l]`` write and ``[B * H, T, width_l]`` read, query head
    ``w * G + g`` read head ``g`` of write head ``w`` -- the shape the producer hands ``naive_fsla`` and the consumer.
    A tied read entry's rows are its write level's. Lowered to the sorted closed form in torch
    (CPU and fp64); CUDA bf16 logits are refused by name, since the standalone solve kernel is deleted and the fused
    producer is the one forward on CUDA.

    CUDA LOGITS ARRIVE IN ``float64``, which takes the torch lowering (the oracle-equivalence gate runs there); a CUDA
    ``bfloat16`` call is refused by name and any other CUDA dtype too.

    LAYOUT: the projection's logits (:func:`fsla.routing.projection.router_logits`), flat
    ``[B * H_w, T, packed_router_width]`` or the TOKEN-MAJOR ``[B, T, H_w, packed_router_width]`` the packed router
    GEMM writes without a transpose; every solve reads its level's column span of the one plane. The OUTPUT layout is
    the same either way. The torch lowering flattens it first, a transpose the oracle's path does not mind paying.

    The torch lowering returns its own dtype, the domains (CPU, fp64) where the stored form is not
    the question.
    """
    if type(layout) is not RouterLayout:
        raise TypeError(f"layout must be a RouterLayout, got {type(layout).__name__}")
    if not isinstance(logits, torch.Tensor) or logits.ndim not in (3, 4) \
            or logits.shape[-1] != layout.packed_router_width:
        raise ValueError(
            "routing logits must be [B * H_w, T, packed_router_width] or [B, T, H_w, packed_router_width] with "
            f"packed_router_width={layout.packed_router_width}, got {tuple(getattr(logits, 'shape', ()))}")
    if logits.is_cuda and logits.dtype not in (torch.bfloat16, torch.float64):
        raise TypeError(
            "the CUDA routing solve takes bfloat16 logits (refused: the standalone kernels are deleted) or float64 logits "
            f"(the torch lowering the oracle-equivalence gate runs), got {logits.dtype}")
    if logits.is_cuda and logits.dtype is torch.bfloat16:
        if logits.requires_grad and torch.is_grad_enabled():
            several = [level for level in range(layout.D) if len(layout.tied_heads(level)) > 1]
            if several:
                raise NotImplementedError(
                    f"the solve's backward adds two cotangents a level, and level(s) {several} are tied by several "
                    "read heads, whose gradients are each one more: the gradient of such a level is not built "
                    "The forward, without a gradient, is.")
        #: THE STANDALONE CUDA SOLVE IS DELETED: the Function's forward refuses by name (the fused producer is the forward)
        outputs = _ProductionLevelsFn.apply(logits, layout)
        D = layout.D
        return tuple(outputs[:D]), tuple(outputs[D:2 * D]), (outputs[2 * D], outputs[2 * D + 1])
    reads, writes = _torch_routing_factor_levels(_flat(logits), layout)
    return reads, writes, None


def _flat(logits: torch.Tensor) -> torch.Tensor:
    """Token-major ``[B, T, H, W]`` as the flat ``[BH, T, W]`` plane, or itself.

    This IS the transpose the token-major layout exists to avoid; it is here because the
    torch lowering has no stride tuple to read the head axis through, and it runs on the
    fp64 oracle path where a pass over the plane is not the cost that matters.
    """
    if logits.ndim != 4:
        return logits
    return logits.permute(0, 2, 1, 3).reshape(
        logits.shape[0] * logits.shape[2], logits.shape[1], logits.shape[3])


__all__ = [
    "production_routing_levels",
]
