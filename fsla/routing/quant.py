# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTERNAL FORMAT: scaled blocks in their storage form, tile-major, and the straight-through view.

A SCALED BLOCK is unit-max rows in a storage FORM and each row's max as its fp32 scale (docs/specs/interface/operands.md): a
routing level's rows on either side -- one type, :class:`ScaledBlock`. A :class:`Form` states the storage type and
whether an entry may be negative, and quantizing into it and dequantizing out of it are written once, on it. The form is
``ROWS`` (u8, the row max at 255, a zero a zero -- every routing level, dense or sparse); the values are raw bf16 and no
block (docs/specs/interface/operands.md). A routing form is nonnegative, because the den, the liveness words and the decay's
shares need it, and :meth:`Form.quantize` refuses an entry its form does not hold. THE ROWS ARE TILE-MAJOR
(docs/specs/interface/bundle.md): u8 ``[B, H, ceil(T / 64), ceil(width / 16), 64, 16]``, a (sequence, head)'s 64-token tiles
one after another, each tile its 16-digit blocks, each block its tokens' 16 bytes, the padding exact zeros.
``straight_through`` hands a consumer the DEQUANTIZED values with an identity gradient, which is how the format trains
(docs/specs/interface/bundle.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "AMP_LEVELS",
    "BLOCK_DIGITS",
    "ROWS",
    "ROW_DTYPE",
    "TILE_TOKENS",
    "Form",
    "ScaledBlock",
    "refuse_unheld",
    "straight_through",
    "tile_major",
    "tile_shape",
    "token_major",
]

#: u8 coefficient levels: the row max at 255.
AMP_LEVELS = 255.0
#: the stored coefficient form: u8 at every depth.
ROW_DTYPE = torch.uint8
#: A TILE'S TOKENS AND A BLOCK'S DIGITS: the tile-major layout's two grains (docs/specs/interface/bundle.md)
TILE_TOKENS = 64
BLOCK_DIGITS = 16
_TINY = 1e-30


def tile_shape(B: int, H: int, T: int, width: int) -> tuple[int, ...]:
    """The tile-major shape of ``[B, T, H, width]`` rows: ``[B, H, ceil(T / 64), ceil(width / 16), 64, 16]``."""
    return (B, H, -(-T // TILE_TOKENS), -(-width // BLOCK_DIGITS), TILE_TOKENS, BLOCK_DIGITS)


def tile_major(rows: torch.Tensor) -> torch.Tensor:
    """Token-major ``[B, T, H, width]`` -> its tile-major copy, contiguous, a padded token and digit zero."""
    B, T, H, W = rows.shape
    shape = tile_shape(B, H, T, W)
    padded = rows.new_zeros((B, shape[2] * TILE_TOKENS, H, shape[3] * BLOCK_DIGITS))
    padded[:, :T, :, :W] = rows
    return padded.view(B, shape[2], TILE_TOKENS, H, shape[3], BLOCK_DIGITS).permute(0, 3, 1, 4, 2, 5).contiguous()


def token_major(data: torch.Tensor, tokens: int, width: int) -> torch.Tensor:
    """Tile-major rows -> the token-major ``[B, T, H, width]`` copy the references read (the padding dropped)."""
    B, H, tiles, blocks = data.shape[:4]
    rows = data.permute(0, 2, 4, 1, 3, 5).reshape(B, tiles * TILE_TOKENS, H, blocks * BLOCK_DIGITS)
    return rows[:, :tokens, :, :width]


@dataclass(frozen=True, slots=True)
class Form:
    """A SCALED BLOCK'S STORAGE FORM: the stored type, whether an entry may be negative and the stored value of a row's
    max (``top``)."""

    name: str
    dtype: torch.dtype
    signed: bool
    top: float

    def unheld(self, x: torch.Tensor) -> torch.Tensor:
        """Whether ``x`` has an entry this form does not hold -- a negative one in a nonnegative form, a non-finite one
        in any -- as a 0-dim bool on ``x``'s device, read by no one yet (:func:`refuse_unheld` reads it)."""
        unfinite = ~torch.isfinite(x).all()
        return unfinite if self.signed else unfinite | (x < 0).any()

    def quantize(self, x: torch.Tensor, *, checked: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """``(rows, scale fp32 [B, T, H])`` of a floating ``[B, T, H, width]``: each row against its own max, rounded
        once to the nearest digit, the rows tile-major (:func:`tile_major`); an all-zero row stays zero. Refuses an
        entry the form does not hold (:func:`refuse_unheld`), unless the caller ``checked`` the block already."""
        exact = x.detach().float()
        if not checked:
            refuse_unheld([(self, exact)])
        scale = exact.abs().amax(dim=-1)
        unit = exact / scale.clamp_min(_TINY).unsqueeze(-1)
        return tile_major(torch.round(unit * self.top).to(self.dtype)), scale

    def dequantize(self, data: torch.Tensor, scale: torch.Tensor, width: int) -> torch.Tensor:
        """The block's values, fp32 ``[B, T, H, width]``: each stored entry over ``top`` times its row's scale
        (head-major ``[B, H, T]``)."""
        rows = token_major(data, scale.shape[-1], width)
        return rows.float() / self.top * scale.transpose(1, 2).unsqueeze(-1)


def refuse_unheld(blocks) -> None:
    """Refuse the first ``(form, x)`` of ``blocks`` with an entry its form does not hold: ONE host read for them all, so
    a factory over many blocks waits on the device once."""
    blocks = list(blocks)
    flags = [form.unheld(x.detach().float()) for form, x in blocks]
    if flags and bool(torch.stack([f.to(flags[0].device) for f in flags]).any()):
        form, _ = next(block for block, flag in zip(blocks, flags) if bool(flag))
        raise ValueError(f"the {form.name} form holds {'finite' if form.signed else 'nonnegative, finite'} entries; "
                         "this block has one it does not")


#: a routing level's rows, dense or sparse: u8, the row max at 255, a zero a zero
ROWS = Form("u8 rows", ROW_DTYPE, signed=False, top=AMP_LEVELS)


def straight_through(exact: torch.Tensor, dequantized: torch.Tensor) -> torch.Tensor:
    """The quantized VALUES, fp32, with ``exact``'s gradient: the rounding is stepped through as identity."""
    wide = exact.float()
    return wide + (dequantized.float() - wide).detach()


def _described(t) -> str:
    return f"{getattr(t, 'dtype', type(t).__name__)} {tuple(getattr(t, 'shape', ()))}"


@dataclass(frozen=True, slots=True)
class ScaledBlock:
    """ONE SCALED BLOCK: a routing level-side's ``width``-digit rows, ``data`` u8 TILE-MAJOR
    ``[B, H, ceil(T / 64), ceil(width / 16), 64, 16]`` and contiguous (docs/specs/interface/bundle.md), ``scale`` fp32
    ``[B, H, T]`` each row's max HEAD-MAJOR (a (sequence, head)'s scales one contiguous run, the producer's form), and
    ``source`` the floating original ``[B, T, H, width]``, held ONLY when it requires a gradient (the straight-through
    anchor of :meth:`dequantized`), ``None`` otherwise. ``__post_init__`` checks the structure -- dtype, shapes, one
    device, contiguity -- and never a value: :meth:`quantize` is what refuses an entry the form does not hold."""

    data: torch.Tensor
    scale: torch.Tensor
    form: Form
    width: int
    source: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if type(self.form) is not Form:
            raise TypeError(f"ScaledBlock.form is a fsla.routing.quant.Form (ROWS), got {self.form!r}")
        if type(self.width) is not int or self.width < 1:
            raise ValueError(f"ScaledBlock.width is the rows' digits, an int of at least 1, got {self.width!r}")
        if (not isinstance(self.scale, torch.Tensor) or self.scale.dtype is not torch.float32
                or self.scale.ndim != 3):
            raise ValueError(f"ScaledBlock.scale is the rows' maxima head-major, fp32 [B, H, T], got {_described(self.scale)}")
        B, H, T = self.scale.shape
        want = tile_shape(B, H, T, self.width)
        data = self.data
        if (not isinstance(data, torch.Tensor) or data.dtype is not self.form.dtype or tuple(data.shape) != want
                or not data.is_contiguous()):
            raise ValueError(f"ScaledBlock.data is the {self.form.name} form's contiguous tile-major {self.form.dtype} "
                             f"[B, H, ceil(T / 64), ceil(width / 16), 64, 16]={want} (docs/specs/interface/bundle.md), "
                             f"got {_described(data)}")
        if self.source is not None and tuple(self.source.shape) != (B, T, H, self.width):
            raise ValueError(f"ScaledBlock.source is the rows' floating original, {(B, T, H, self.width)}, "
                             f"got {_described(self.source)}")
        for name in ("scale", "source"):
            t = getattr(self, name)
            if t is not None and t.device != data.device:
                raise ValueError(f"ScaledBlock.{name} is on {t.device} but the rows are on {data.device}")

    @classmethod
    def quantize(cls, x: torch.Tensor, form: Form, *, checked: bool = False) -> ScaledBlock:
        """A floating ``[B, T, H, width]`` in, its block in ``form`` out (:meth:`Form.quantize`), the original held as
        ``source`` where it requires a gradient. ``checked`` as :meth:`Form.quantize` takes it."""
        if not isinstance(x, torch.Tensor) or x.ndim != 4 or not x.dtype.is_floating_point:
            raise ValueError(f"a scaled block quantizes a floating [B, T, H, width] tensor, got {_described(x)}")
        data, scale = form.quantize(x, checked=checked)
        source = x if torch.is_grad_enabled() and x.requires_grad else None
        return cls(data=data, scale=scale.transpose(1, 2).contiguous(), form=form, width=x.shape[-1], source=source)

    def rows(self) -> torch.Tensor:
        """The rows token-major, ``[B, T, H, width]`` in the form's type: a copy, for the references."""
        return token_major(self.data, self.tokens, self.width)

    def dequantized(self) -> torch.Tensor:
        """The block as fp32 ``[B, T, H, width]``, ``data / top x scale``, computed at the call; with a ``source`` the
        original's gradient steps straight through the rounding. A consumer still computing on floats calls this at its
        seam."""
        exact = self.form.dequantize(self.data, self.scale, self.width)
        return exact if self.source is None else straight_through(self.source, exact)

    @property
    def batch(self) -> int:
        return self.data.shape[0]

    @property
    def tokens(self) -> int:
        return self.scale.shape[2]

    @property
    def heads(self) -> int:
        return self.data.shape[1]

    @property
    def device(self) -> torch.device:
        return self.data.device

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Every tensor the block holds, for the gradient-reachability predicate."""
        return tuple(t for t in (self.data, self.scale, self.source) if t is not None)
