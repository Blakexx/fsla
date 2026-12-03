# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The carried recurrent state: an interface, :class:`FSLAState`, and its one implementation, :class:`DenseState`.

The interface is what a caller may ask of a state (its format, shape, device, a ``materialize`` and a ``clone``) and
the seam the ops take the plane in through. The dense state is the one implementation: one ``[B H_w, N/16,
page_bytes]`` plane of the stored page format, the whole leaf space resident, ZEROED where it is made. Its FORMAT is
fixed when it is constructed, from the routing and the call's shape, and never changes (docs/specs/state/format.md).

    s = fsla.dense_state(routing, batch=B, write_heads=H_w, d_v=d_v, device="cuda")
    y1, s = fsla.prefill(routes1, values1, masks1, density1, state=s)
    y2, s = fsla.decode_step(routes2, values2, s)

``state=None`` is the stateless call and returns ``(y, None)``. That predicate -- ``state is not None`` -- is the whole
engagement signal at the op and at the layer. A layer's ``new_state(batch, device)`` is only a convenience over the
constructor.

**A fixed-size recurrent state is not a KV cache.** A KV cache grows with the sequence; this shape does not mention
``T`` at all, which is why nothing here borrows ``transformers``' cache vocabulary.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from fsla.engine.types import MMA_K_QUANTUM
from fsla.routing.topology import MAX_BRANCH_WIDTH
from fsla.routing.topology import padded_level_width as aligned_width

__all__ = ["DenseState", "FSLAState", "StateFormat", "aligned_width", "dense_state", "format_of", "level_order",
           "stored_width"]

#: The page rectangle, as a bit count: an atom is the trailing ``log2(MMA_K_QUANTUM)`` bits of the leaf order, 16
#: digits of the storage-innermost level, and the page IS that rectangle.
PAGE_RECTANGLE_BITS = MMA_K_QUANTUM.bit_length() - 1

#: THE STATE FORMAT (ruled 2026-09-28; its layout ruled 2026-12-02): a leaf-channel is an s24 at its (leaf, 32-channel
#: group)'s s8 power-of-two exponent, its s16 hi in the leaf's mirrored record beside the exponents and the fp32 mass, its
#: u8 lo in the atom's lo plane (`fsla.ops.state_format.page_layout`, docs/specs/state/format.md#value-layout).
STATE_DTYPE = "s24 at an s8 group exponent, fp32 mass: mirrored records, then a lo plane"

#: The ALIGNED width's floor: a level's stored width ``B_l`` is its logical width's aligned width, the next power of two at
#: or above 16 (= ``K_max``), which is what keeps every span inside one level's run and the atom inside the
#: storage-innermost level. It is no floor on the caller's LOGICAL width, which is any of 1 to 256 (Blake 2026-12-03,
#: docs/specs/state/format.md#two-topologies).
MIN_LEVEL_WIDTH = 16

#: The format's channel group: one exponent a group of 32 channels, so the stored width ``DV`` is ``d_v`` rounded up to it.
CHANNEL_GROUP = 32


def stored_width(d_v: int) -> int:
    """``DV``: the value width rounded up to the format's 32-channel group and no further (docs/specs/state/format.md)."""
    if type(d_v) is not int or d_v < 1:
        raise ValueError(f"d_v is a positive exact int, got {d_v!r}")
    return -(-d_v // CHANNEL_GROUP) * CHANNEL_GROUP


def level_order(topology) -> tuple[int, ...]:
    """THE STATE'S LEVEL ORDER (docs/specs/state/format.md): the declared levels, outermost first, ordered by how
    many parties -- the write side and the ``G`` read heads -- read each one dense (its activation makes no exact
    zeros), the fewest outermost and ties in the declared order. Read from the routing's declaration alone."""
    from fsla.routing.types import Tied, activation_properties

    write = topology.write

    def dense(activation) -> int:
        return 0 if activation_properties(activation).exact_zeros else 1

    counts = [dense(write[level]) + sum(dense(write[level] if type(head[level]) is Tied else head[level])
                                        for head in topology.read)
              for level in range(topology.D)]
    return tuple(sorted(range(topology.D), key=lambda level: (counts[level], level)))


@dataclass(frozen=True, slots=True)
class StateFormat:
    """THE STATE OWNS ITS FORMAT: how a kernel reads these bytes, fixed at construction and checked at every call.

    ``widths`` is each level's LOGICAL width ``b_l`` (1 to 256, the caller's) and ``B`` its STORED width, the ALIGNED width
    ``B_l`` (the next power of two at or above 16 that holds ``b_l``), both in the DECLARED level order: the leaves are
    addressed over ``B`` and a digit at or past ``b_l`` is never routed, so its leaves stay zero
    (docs/specs/state/format.md#two-topologies). ``order`` is the declared levels in the STORAGE order, outermost first (a
    leaf's index is MSB-first mixed radix over ``B`` in that order); ``DV`` the stored value width."""

    D: int
    widths: tuple[int, ...]
    B: tuple[int, ...]
    order: tuple[int, ...]
    page_bits: int
    DV: int
    dtype: str
    ids: int

    def __post_init__(self) -> None:
        if len(self.widths) != self.D or len(self.B) != self.D:
            raise ValueError(f"a format names D={self.D} levels, {len(self.widths)} logical widths and {len(self.B)} "
                             "stored widths")
        for level, (width, stored) in enumerate(zip(self.widths, self.B, strict=True)):
            if type(width) is not int or not 1 <= width <= MAX_BRANCH_WIDTH:
                raise ValueError(f"a level's logical width is 1 to {MAX_BRANCH_WIDTH}; level {level} is {width!r}")
            if stored != aligned_width(width):
                raise ValueError(
                    f"the stored width is the aligned width, the next power of two at or above {MIN_LEVEL_WIDTH} that "
                    f"holds the logical width (the floor is K_max, which keeps every span inside one level's run and the "
                    f"atom inside one level); level {level} is {width} logical and {stored} stored, not "
                    f"{aligned_width(width)}")
        if sorted(self.order) != list(range(self.D)):
            raise ValueError(f"the level order is a permutation of the {self.D} declared levels, got {self.order!r}")
        if self.page_bits != PAGE_RECTANGLE_BITS:
            raise ValueError(f"the page rectangle is the trailing {PAGE_RECTANGLE_BITS} bits of the leaf order")
        if self.dtype != STATE_DTYPE:
            raise ValueError(f"the one stored format is {STATE_DTYPE!r}, got {self.dtype!r}")
        if self.DV % CHANNEL_GROUP:
            raise ValueError(f"a channel group is {CHANNEL_GROUP} channels, so DV is a multiple of it; got {self.DV}")

    @property
    def N(self) -> int:
        """The STORED leaf capacity -- the mixed-radix product of the aligned widths, derived and never configured: what the
        plane holds and every kernel addresses."""
        n = 1
        for width in self.B:
            n *= width
        return n

    @property
    def leaves(self) -> int:
        """The LOGICAL leaf count -- the product of the logical widths: the leaves a route can reach, the ones ``materialize``
        reports."""
        n = 1
        for width in self.widths:
            n *= width
        return n

    @property
    def cols(self) -> int:
        """``DV`` plus the mass column: the page's LOGICAL width, not its layout."""
        return self.DV + 1

    @property
    def atoms_per_bh(self) -> int:
        return self.N >> self.page_bits

    @property
    def stored_widths(self) -> tuple[int, ...]:
        """The stored (aligned) widths in the storage order, outermost first."""
        return tuple(self.B[level] for level in self.order)

    @property
    def page_bytes(self) -> int:
        """One page's bytes: the int8 state page (`fsla.ops.state_format.page_layout`)."""
        from fsla.ops.state_format import page_layout

        return page_layout(self.DV).bytes

    def check(self, other: StateFormat) -> None:
        """Refuse ``other`` against this format, naming the field that differs."""
        for field in ("D", "widths", "B", "order", "page_bits", "DV", "dtype", "ids"):
            mine, theirs = getattr(self, field), getattr(other, field)
            if mine != theirs:
                raise ValueError(
                    f"this state was constructed with {field}={mine!r} and the call presents {field}={theirs!r}. A "
                    "state carries its FORMAT: its leaf order, its page rectangle and its value width are what every "
                    "kernel derives its addressing from, so a call that disagrees is refused here rather than reading "
                    "somebody else's bytes. Construct a state for this call's routing and shape.")


def format_of(topology, *, batch_heads: int, d_v: int) -> StateFormat:
    """The format of ``batch_heads`` write streams over ``topology`` (its logical widths, stored at their aligned widths,
    read by its ``G`` heads a write head), at value width ``d_v``: what construction fixes and what a call presents."""
    widths = tuple(topology.widths)
    stored = tuple(aligned_width(width) for width in widths)
    n = 1
    for width in stored:
        n *= width
    return StateFormat(D=len(widths), widths=widths, B=stored, order=level_order(topology),
                       page_bits=PAGE_RECTANGLE_BITS, DV=stored_width(d_v), dtype=STATE_DTYPE,
                       ids=batch_heads * (n >> PAGE_RECTANGLE_BITS))


def dense_state(routing, *, batch: int, write_heads: int, d_v: int, device) -> DenseState:
    """THE CONSTRUCTOR: a dense state of ``batch`` sequences' ``write_heads`` write heads over ``routing`` (a
    :class:`fsla.Routing`, or its :class:`~fsla.routing.types.Topology`), read by its ``G`` query heads a write head, at
    value width ``d_v``, on ``device``; its plane allocated and zeroed here."""
    from fsla.engine.facts.planes import dense_plane

    topology = getattr(routing, "topology", routing)
    for name, value in (("batch", batch), ("write_heads", write_heads)):
        if type(value) is not int or value < 1:
            raise ValueError(f"a state's {name} is a positive exact int, got {value!r}")
    fmt = format_of(topology, batch_heads=batch * write_heads, d_v=d_v)
    plane = dense_plane(batch * write_heads, fmt.atoms_per_bh, fmt.page_bytes, device=torch.device(device))
    return DenseState(fmt, (batch, write_heads, fmt.leaves, d_v + 1), plane)


class FSLAState(ABC):
    """THE STATE INTERFACE: one sequence's carried state, mutated in place and handed back.

    What a caller may ask is the public half; the underscored half is the seam the ops take the plane in through
    (`fsla/engine/prefill_call.py`, `fsla/engine/decode_step.py`). An implementation owns its storage and the
    parameters that storage takes.
    """

    __slots__ = ()

    @property
    @abstractmethod
    def format(self) -> StateFormat:
        """This state's FORMAT DESCRIPTOR (docs/specs/state/format.md)."""

    @property
    @abstractmethod
    def shape(self) -> tuple[int, int, int, int]:
        """``[B, H_w, N, d_v + 1]``: the sequences, the write heads, the leaves (the LOGICAL widths' product, the leaves a
        route can reach) and the logical columns."""

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """The state's device."""

    @abstractmethod
    def materialize(self) -> torch.Tensor:
        """``[B, H_w, N, d_v + 1]`` fp32, its leaves in the DECLARED level order over the LOGICAL widths. ORACLE AND BRIDGE
        ONLY."""

    @abstractmethod
    def clone(self) -> FSLAState:
        """An EAGER deep copy: an independent sequence, either handle passable into any op with no effect on the other."""

    @abstractmethod
    def _entry(self, routes, *, d_v: int) -> torch.Tensor:
        """The plane a call reads and updates in place, after checking the call's routing and shape against the format."""

    @abstractmethod
    def _view(self, batch: tuple[int, int], heads: tuple[int, int]) -> FSLAState:
        """A state over the rows of sequences ``batch`` and, of each, write heads ``heads`` (each ``(start, end)``), sharing
        this state's plane: a call on it updates this state in place."""


class DenseState(FSLAState):
    """The dense state: one ``[B H_w, N/16, page_bytes]`` plane of the stored page format, mutated in place.

    The plane is the whole leaf space, every page resident, zeroed at construction: a call advances it IN PLACE and
    returns THIS object (docs/specs/state/format.md). It is made by :func:`dense_state`. Its
    device is its plane's, as torch resolved it (``"cuda"`` made on device 0 is ``cuda:0``, which a call's tensors
    carry), so a state compares equal to the call's routing on the device it lives on."""

    __slots__ = ("_format", "_shape", "_plane", "__weakref__")

    def __init__(self, fmt: StateFormat, shape: tuple[int, int, int, int], plane: torch.Tensor) -> None:
        self._format, self._shape, self._plane = fmt, shape, plane

    def __repr__(self) -> str:
        return f"DenseState(shape={self._shape}, order={self._format.order}, device={self._plane.device})"

    @property
    def format(self) -> StateFormat:
        return self._format

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return self._shape

    @property
    def device(self) -> torch.device:
        return self._plane.device

    def materialize(self) -> torch.Tensor:
        """`[B, H_w, N, d_v + 1]`, the leaves in the declared level order over the LOGICAL widths: the storage order's
        permutation is undone here and in the oracle alone, and each level's digits at or past its logical width -- stored,
        never routed, zero -- are dropped here, as the channels past ``d_v`` are. ORACLE AND BRIDGE ONLY: it rejoins every
        page on the host."""
        from fsla.ops.state_format import decode_pages

        B, H, _, cols = self._shape
        fmt = self._format
        pages = decode_pages(self._plane, fmt.DV).reshape(B * H, fmt.N, fmt.cols)
        stored = torch.cat((pages[..., :cols - 1], pages[..., fmt.DV:]), dim=-1)
        declared = stored.reshape(B * H, *fmt.stored_widths, cols).permute(
            0, *(1 + fmt.order.index(level) for level in range(fmt.D)), fmt.D + 1)
        for level, width in enumerate(fmt.widths):
            declared = declared.narrow(1 + level, 0, width)
        return declared.reshape(self._shape)

    def clone(self) -> DenseState:
        return DenseState(self._format, self._shape, self._plane.clone())

    def _entry(self, routes, *, d_v: int) -> torch.Tensor:
        """The plane itself, not a copy, which is what makes a kernel's in-place update the state's update; the call's
        routing, write heads and value width are CHECKED against the format first (docs/specs/state/format.md)."""
        if d_v + 1 != self._shape[3]:
            raise ValueError(f"this state holds d_v={self._shape[3] - 1}; the call presents d_v={d_v}")
        if routes.device != self._plane.device:
            raise ValueError(f"this state is on {self._plane.device}; the call's routing is on {routes.device}")
        self._format.check(format_of(routes.topology,
                                     batch_heads=routes.batch * routes.write_heads, d_v=d_v))
        return self._plane

    def _view(self, batch: tuple[int, int], heads: tuple[int, int]) -> DenseState:
        """The plane's rows ``[b0 * H + h0, (b1 - 1) * H + h1)`` -- one contiguous run, because a view is whole sequences
        or a range of one sequence's write heads -- with its shape and its format's page ids restated for them."""
        (b0, b1), (h0, h1) = batch, heads
        B, H, N, cols = self._shape
        if not (0 <= b0 < b1 <= B and 0 <= h0 < h1 <= H) or (b1 - b0 > 1 and h1 - h0 < H):
            raise ValueError(
                f"a view of a [{B}, {H}] state is whole sequences or a range of one sequence's heads, so its rows "
                f"are one contiguous run; got sequences {batch} and heads {heads}"
            )
        first, last = b0 * H + h0, (b1 - 1) * H + h1
        fmt = dataclasses.replace(self._format, ids=(last - first) * self._format.atoms_per_bh)
        return DenseState(fmt, (b1 - b0, h1 - h0, N, cols), self._plane[first:last])
