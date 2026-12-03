# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S MASKS: its DATA operand beside the rows, like attention's mask -- a bit per (head, level), digit and
token, ONE MASK A (HEAD, LEVEL), THE WRITE SIDE INCLUDED: each write head's on each level and each read head's own
(docs/specs/interface/masks.md). A bit of 0 is the caller's GUARANTEE that the entry's row is zero and a bit of 1 guarantees
nothing. A bit is data and is never tested against the rows. The decode step takes no masks: it ballots the digits it
loads. The prefill's DENSITY, ``[1 + G, D]``, is its own input beside the masks, a row a head as the masks are -- rows
``0 .. G - 1`` read head ``g``, row ``G`` the write side: :func:`masks_and_density` builds both from a bundle's rows and
:func:`density_of_masks` the density of masks a caller already has.

THE DENSE FLAG IS THE DENSITY BYTE 255: a (head, level) at 255 is computed with every digit live and its mask is never
read, so its entry may be ABSENT, ``None``. An absent entry's byte is 255: its supplier's duty, which the call does not
check. The library's producer and helpers leave a mask absent, and state the 255, exactly where the (head, level)'s
declared activation cannot make exact zeros (:func:`fsla.routing.types.mask_rows`: softmax), from the declaration and
never from the data; one that can make zeros (entmax, an opaque level) always gets its mask, however dense its data
turns out. A TIED read head reads the write side's mask: its entry is the write side's own tensor (or absent with it).

The layout is the consumer's native one, made by :func:`fsla.ops.produce.produce_prefill` with no conversion between the
producer and the op:

* ``PREFILL``: token-packed. A (head, level)'s mask is int32 ``[B, H_w, ceil(T / 32), B_l]`` over the write heads, ``B_l``
  the level's ALIGNED width (the data format, docs/specs/state/format.md#two-topologies) (read head ``g`` of write head
  ``w`` is query head ``w * G + g``): bit ``t % 32`` of word ``t // 32`` at digit ``d`` = token ``t`` live at digit ``d``.
  Bits past ``T`` are zero, and so are the digits' past the level's logical width (never live).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from fsla.routing.types import Tied, mask_rows

if TYPE_CHECKING:
    from fsla.routing.factors import RouteFactors

__all__ = ["PREFILL", "Masks", "aligned_words", "density_of_masks", "head_rows", "masks_and_density", "pack_tokens",
           "unpack_tokens"]

PREFILL = "prefill"
WORD_BITS = 32
WORD_DTYPE = torch.int32


def _words(bits: torch.Tensor) -> torch.Tensor:
    """``[..., 32]`` bool -> ``[...]`` int32, lane ``i`` at bit ``i``."""
    lanes = bits.to(torch.int64) * (1 << torch.arange(WORD_BITS, device=bits.device, dtype=torch.int64))
    words = lanes.sum(dim=-1)
    return (words - (words >= 1 << 31).to(torch.int64) * (1 << 32)).to(WORD_DTYPE)


def _lanes(words: torch.Tensor) -> torch.Tensor:
    """``[...]`` int32 -> ``[..., 32]`` bool."""
    shifts = torch.arange(WORD_BITS, device=words.device, dtype=torch.int32)
    return ((words.unsqueeze(-1) >> shifts) & 1).bool()


def pack_tokens(live: torch.Tensor) -> torch.Tensor:
    """The PREFILL layout of one level: bool ``[B, T, H, width]`` -> int32 ``[B, H, ceil(T / 32), width]``."""
    B, T, H, W = live.shape
    pad = -T % WORD_BITS
    if pad:
        live = torch.cat([live, live.new_zeros((B, pad, H, W))], dim=1)
    lanes = live.permute(0, 2, 3, 1).reshape(B, H, W, -1, WORD_BITS)
    return _words(lanes).permute(0, 1, 3, 2).contiguous()


def aligned_words(words: torch.Tensor, width: int) -> torch.Tensor:
    """One level's PREFILL words ``[B, H, ceil(T / 32), b_l]`` at its ALIGNED width ``width``: the digits past the logical
    width ``b_l`` zero words (never live), contiguous; the words themselves where ``b_l`` is the aligned width."""
    if words.shape[-1] == width:
        return words
    return torch.nn.functional.pad(words, (0, width - words.shape[-1])).contiguous()


def unpack_tokens(words: torch.Tensor, tokens: int) -> torch.Tensor:
    """The inverse of :func:`pack_tokens`: int32 ``[B, H, ceil(T / 32), width]`` -> bool ``[B, T, H, width]``."""
    B, H, _, W = words.shape
    bits = _lanes(words.permute(0, 1, 3, 2)).reshape(B, H, W, -1)[..., :tokens]
    return bits.permute(0, 3, 1, 2)


@dataclass(frozen=True, slots=True)
class Masks:
    """One bit per (head, level), digit and token, in the layout of the consumer named by ``consumer``: ``write`` one
    int32 tensor a level, ``read`` one such tuple a read head, ``G`` of them (:data:`PREFILL` above), an entry ``None``
    where ABSENT -- DENSE, every digit of every token live there. Tensors and a static name, nothing else. They are
    DATA: validated for shape, dtype and device (:meth:`check`), never for their values. A ROW is the density's: rows
    ``0 .. G - 1`` read head ``g``, row ``G`` the write side (:meth:`entry`)."""

    consumer: str
    read: tuple[tuple[torch.Tensor | None, ...], ...]
    write: tuple[torch.Tensor | None, ...]

    def __post_init__(self) -> None:
        if self.consumer != PREFILL:
            raise ValueError(f"Masks.consumer is {PREFILL!r} (the decode step takes no masks), got {self.consumer!r}")
        object.__setattr__(self, "read", tuple(tuple(head) for head in self.read))
        object.__setattr__(self, "write", tuple(self.write))

    @property
    def G(self) -> int:
        """The read heads a write head: one mask tuple each."""
        return len(self.read)

    def entry(self, row: int, level: int) -> torch.Tensor | None:
        """Row ``row``'s mask on ``level`` (read head ``row`` below ``G``, the write side at ``G``), or ``None`` where it
        is absent (dense)."""
        return self.write[level] if row == self.G else self.read[row][level]

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """The mask tensors that are present, each once (a tied read head's is the write side's)."""
        seen: dict[int, torch.Tensor] = {}
        for mask in (*self.write, *(mask for head in self.read for mask in head)):
            if mask is not None:
                seen.setdefault(id(mask), mask)
        return tuple(seen.values())

    def expected_shape(self, routes, level: int) -> tuple[int, ...]:
        """The shape every row's ``level`` mask has against ``routes``: ``[B, H_w, ceil(T / 32), B_l]``, the level's
        ALIGNED width (the data format)."""
        return (routes.batch, routes.write_heads, -(-routes.tokens // WORD_BITS), routes.aligned_topology.widths[level])

    def check(self, routes) -> None:
        """Shape, dtype and device against the bundle, and nothing about the values; an absent (``None``) entry is dense
        and holds nothing to check."""
        D = routes.topology.D
        if routes.group != self.G:
            raise ValueError(f"Masks.read holds one tuple a read head (G={routes.group}), got {self.G}")
        for row in range(self.G + 1):
            name = "write" if row == self.G else f"read[{row}]"
            masks = self.write if row == self.G else self.read[row]
            if len(masks) != D:
                raise ValueError(f"Masks.{name} holds one tensor per level (D={D}), got {len(masks)}")
            for level, mask in enumerate(masks):
                if mask is None:
                    continue
                want = self.expected_shape(routes, level)
                if not isinstance(mask, torch.Tensor) or mask.dtype is not WORD_DTYPE or tuple(mask.shape) != want:
                    raise ValueError(
                        f"Masks.{name}[{level}] ({self.consumer} layout) is int32 {want}; got "
                        f"{getattr(mask, 'dtype', type(mask).__name__)} {tuple(getattr(mask, 'shape', ()))}")
                if mask.device != routes.device:
                    raise ValueError(f"Masks.{name}[{level}] is on {mask.device}, the rows on {routes.device}")

    def bits(self, row: int, level: int, tokens: int) -> torch.Tensor:
        """Row ``row``'s ``level`` as bool ``[B, T, H_w, B_l]`` at the ALIGNED width: the bits unpacked, for the references
        (a digit past the logical width a 0). An absent entry
        holds no tensor to unpack: it is refused here by name and :meth:`live` gives its bits."""
        mask = self.entry(row, level)
        if mask is None:
            raise ValueError(f"Masks row {row}'s level {level} is absent (dense) and holds no bits to unpack; "
                             f"Masks.live(routes, {row}, {level}) gives its bits, all live")
        return unpack_tokens(mask, tokens)

    def live(self, routes, row: int, level: int) -> torch.Tensor:
        """Row ``row``'s ``level`` as bool ``[B, T, H_w, width]`` at its LOGICAL width against ``routes``: :meth:`bits` of a
        present entry to the logical width, and for an absent (dense) one all True on that shape and the rows' device. No
        host read."""
        width = routes.topology.widths[level]
        if self.entry(row, level) is None:
            shape = (routes.batch, routes.tokens, routes.write_heads, width)
            return torch.ones(shape, dtype=torch.bool, device=routes.device)
        return self.bits(row, level, routes.tokens)[..., :width]


def head_rows(routes: RouteFactors, row: int, level: int) -> torch.Tensor:
    """Row ``row``'s ``level`` token-major, ``[B, T, H_w, width]``: the write side's rows at ``G``, read head ``g``'s
    (query heads ``w * G + g``) below it. A copy, for the references."""
    if row == routes.group:
        return routes.rows(level, "write")
    return routes.rows(level, "read")[:, :, row::routes.group]


def _live_byte(live: torch.Tensor, total: int) -> torch.Tensor:
    """The share of a level's ALIGNED ``(token, digit)`` pairs that are live as a byte: ``live`` of them (an int64 scalar)
    of ``total`` (the batch, the tokens, the write heads and the level's ALIGNED width, so the digits past the logical
    width, never live, count in the total) -> int64 scalar ``b = n - 1`` with ``n = (2 * 256 * live + total) // (2 *
    total)`` the share in 256ths, rounded to the nearest, a half up, in integers, and held to ``1..256`` (a level is never
    wholly dead: every token is live on a digit of every level)."""
    return ((2 * 256 * live + total) // (2 * total)).clamp(1, 256) - 1


def _density(rows, device: torch.device) -> torch.Tensor:
    """``[1 + G, D]`` uint8 on ``device``, a row a head (read head ``g``, then the write side) and an entry a level; an entry
    is ``(live, total)``: the live digits and the aligned digits of its (head, level), whose byte :func:`_live_byte` makes. A
    level with no mask (dense) has its LOGICAL width's digits live of the aligned total, a constant made with no read."""
    return torch.stack([torch.stack([_live_byte(torch.as_tensor(live, dtype=torch.int64, device=device), total)
                                     for live, total in row]) for row in rows]).to(torch.uint8)


def masks_and_density(routes: RouteFactors) -> tuple[Masks, torch.Tensor]:
    """THE PREFILL'S MASKS AND DENSITY from a bundle's rows: a digit is live where its row is not zero. Returns the
    :data:`PREFILL`-layout :class:`Masks` and ``density`` ``[1 + G, D]`` uint8 on the rows' device -- a row a head (read
    head ``g``, then the write side), an entry a level: a byte ``b`` for the share ``(b + 1) / 256`` of the (head,
    level)'s ``(token, digit)`` pairs, over the batch and the write heads, that are live, over the
    ALIGNED width (255 where every aligned digit is, 0 where one in 256 or fewer is). With ``live`` those pairs and
    ``total`` all of them,
    ``b = clamp((2 * 256 * live + total) // (2 * total), 1, 256) - 1``: the nearest 256th, a half up, in integer
    arithmetic. The masks built this way keep the guarantee a mask of the prefill gives (docs/specs/interface/masks.md). A
    (head, level) whose declared activation cannot make exact zeros (softmax) gets NO mask (``None``: dense) and the
    byte of its LOGICAL over its ALIGNED width (255 where they are one), decided from the declaration with no read of the
    rows; every other gets its mask, however dense its rows
    are, and a tied read head the write side's. Torch operations on the rows' device; no host read."""
    topology, G = routes.topology, routes.group
    can_zero, aligned = mask_rows(topology), routes.aligned_topology.widths

    def made(row: int, level: int) -> torch.Tensor:
        return aligned_words(pack_tokens(head_rows(routes, row, level) != 0), aligned[level])

    write = tuple(made(G, level) if can_zero[G][level] else None for level in range(topology.D))
    read = tuple(tuple(write[level] if type(topology.read[head][level]) is Tied
                       else made(head, level) if can_zero[head][level] else None
                       for level in range(topology.D)) for head in range(G))
    masks = Masks(PREFILL, read, write)
    return masks, density_of_masks(routes, masks)


def density_of_masks(routes: RouteFactors, masks: Masks) -> torch.Tensor:
    """THE DENSITY of :data:`PREFILL` masks a caller already has: ``[1 + G, D]`` uint8 on the masks' device, a row a head
    (read head ``g``, then the write side), an entry a level -- a byte ``b`` for the share ``(b + 1) / 256`` of the
    (head, level)'s ``(token, digit)`` pairs, over the batch and the write heads, whose bit is set (255 where every bit
    is, 0 where one in 256 or fewer is), rounded as :func:`masks_and_density` rounds it:
    ``b = clamp((2 * 256 * live + total) // (2 * total), 1, 256) - 1``, ``total`` over the ALIGNED width (the digits past
    the logical width are never live). An absent entry (dense) counts its LOGICAL width's digits live (255 where the width
    is the aligned one), with no bits to count. It takes the BUNDLE, not a token count: the bundle carries the token count
    and the shapes the masks are checked against (:meth:`Masks.check` runs first), so a count that
    disagrees with the masks cannot be handed over.
    Torch operations on the masks' device; no host read."""
    if masks.consumer != PREFILL:
        raise ValueError(f"the density is the prefill's: the masks are {masks.consumer!r}-layout, not {PREFILL!r}")
    masks.check(routes)
    cells = routes.batch * routes.tokens * routes.write_heads
    aligned = routes.aligned_topology.widths
    logical = routes.topology.widths

    def counted(row: int, level: int):
        """``(live, total)``: a present entry's set bits (never past the logical width) and a dense one's logical width's
        digits, over ``cells`` of the aligned width."""
        live = (cells * logical[level] if masks.entry(row, level) is None
                else masks.live(routes, row, level).sum(dtype=torch.int64))
        return live, cells * aligned[level]

    rows = tuple(tuple(counted(row, level) for level in range(routes.topology.D)) for row in range(masks.G + 1))
    return _density(rows, routes.device)
