# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The prefill's readout's work function (`readout_kernel`, csrc/fsla/src/readout/readout_kernel.cuh;
docs/specs/kernels/intra.md#readout): a carry cell's facts to the one launch's work, every amount computed from the cell.

A CTA is one read head's tile of 64 tokens; its warps stream the tile's token-heads, a thread a token's 8 channels a
step: the planes' ``num`` and ``den`` and the read scales of each level in, ``y`` in bf16 out. Every byte crosses HBM
once and nothing else binds: the launch is one phase of every warp, a stream.

- HBM read: ``num`` fp32 at the stored width ``DV`` (``d_v`` rounded up to 32), ``den`` fp32 and a read scale fp32 a
  level, each a token-head's.
- HBM write: ``y`` bf16 at ``DV``.

Symbols: ``B`` batch, ``T`` tokens, ``H_w`` write heads, ``G`` read heads a write head, ``DV`` the stored width."""
from __future__ import annotations

import re

#: a bf16's, an fp32's bytes
BF16 = 2
FP32 = 4
#: FIXED by readout_kernel.cuh: a CTA's threads, its tile's tokens, a thread's channels a step
THREADS = 256
TILE_TOKENS = 64
STEP_CHANNELS = 8
#: FIXED by the state format (fsla._state.stored_width): the stored width's group
CHANNEL_GROUP = 32
#: the kernel's law (readout.cu): a call's levels
MAX_LEVELS = 4


def call_of(cell: dict) -> dict:
    """The launch's call on `cell` (readout.cu's `readout`): its shape at the stored width, refused where the kernel's law
    refuses it."""
    if cell["kind"] != "carry" or cell["dtype"] != "bf16":
        raise ValueError(f"readout: a {cell['kind']} cell in {cell['dtype']}: the readout's work is a bf16 carry cell's")
    levels = len(cell["routing"]["topology"])
    if not 1 <= levels <= MAX_LEVELS:
        raise ValueError(f"readout: {levels} levels are outside the kernel's law (1 to {MAX_LEVELS})")
    return {"B": int(cell["B"]), "tokens": int(cell["tokens"]), "H": int(cell["H"]) * int(cell["group"]),
            "DV": -(-int(cell["dv"]) // CHANNEL_GROUP) * CHANNEL_GROUP, "levels": levels}


def ctas(call: dict) -> int:
    """The launch's CTAs: a read head's tiles of 64 tokens, over the heads and the sequences."""
    return call["B"] * call["H"] * -(-call["tokens"] // TILE_TOKENS)


def kernel_pattern() -> str:
    """The kernel's demangled name, every arm, as a run manifest's kernel pattern."""
    return re.escape("fsla::readout::detail::readout_kernel<")


def work(descriptor: dict, cell: dict) -> dict:
    """The readout's work on `cell` (a central cell's facts): `warpline-work/1`, every warp's one phase, its stream. The
    descriptor (the kernel's, `{}` where none is given) names nothing the cell does not."""
    del descriptor

    call = call_of(cell)
    heads = call["B"] * call["tokens"] * call["H"]
    read = heads * (call["DV"] * FP32 + FP32 + call["levels"] * FP32)
    write = heads * call["DV"] * BF16
    return {"format": "warpline-work/1", "kernel": kernel_pattern(),
            "about": f"the prefill's readout: {ctas(call)} CTAs (B {call['B']}, T {call['tokens']}, H {call['H']}, "
                     f"DV {call['DV']}, {call['levels']} levels; measure/floors/readout_work.py)",
            "phases": [{"role": "warp", "phase": "phase.stream", "work": {"hbm": {"read": read, "write": write}}}]}
