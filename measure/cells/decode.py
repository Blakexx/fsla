# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA'S DECODE STEP ON A DECODE CELL: the operands, the routing and the state a central decode cell states, as the step
takes them.

A central decode cell (`fsla_devtools.cells.decode`, kind `decode` of the one form) states one step's input: each
level-side's live digits as a count (`dense`, or `k<n>`), the write heads and the read heads a write head (``G``), the
value width, and the state the step steps from (`fresh`, the empty state; `carried`, a drawn one). `topology` declares
the cell's routing in fsla's terms -- a `dense` entry the dense activation (`softmax`, which makes no exact zeros), a
`k<n>` entry an opaque one (which may) -- so the state's level order is the one the cell's density gives, the order the
step's work function prices (measure/floors/decode_step_work.py `order`). `step` builds what the step is handed.
"""
from __future__ import annotations


def topology(cell):
    """The cell's routing as a `fsla.routing.types.Topology`: a `dense` entry `softmax`, a `k<n>` entry opaque, every
    read head of the group by the cell's one read tuple."""
    from fsla_devtools.cells.form import entry

    from fsla.routing.types import OpaqueActivation, Topology, softmax

    def activation(word):
        return softmax() if entry(word)[0] == "dense" else OpaqueActivation()

    r = cell.routing
    (read,) = r.read
    return Topology(widths=r.topology, write=tuple(map(activation, r.write)),
                    read=(tuple(map(activation, read)),) * cell.group)


def seed(state, entry) -> None:
    """Write a carried cell's entry state -- ``[B H, N, dv + 1]`` fp32 in canonical leaf order (the declared levels, level 0
    the most significant digit) -- into ``state``'s plane, in its stored order and format
    (`fsla.ops.state_format.encode_pages`): the inverse of `DenseState.materialize`."""
    import torch

    from fsla.ops.state_format import encode_pages

    fmt = state.format
    B, H, N, cols = state.shape
    d_v = cols - 1
    declared = entry.reshape(B * H, *fmt.B, cols)
    stored = declared.permute(0, *(1 + level for level in fmt.order), fmt.D + 1).reshape(B * H, N, cols)
    logical = torch.zeros((B * H, N, fmt.cols), dtype=torch.float32, device=entry.device)
    logical[..., :d_v] = stored[..., :d_v]
    logical[..., fmt.DV] = stored[..., d_v]
    pages = encode_pages(logical.reshape(B * H, fmt.atoms_per_bh, N // fmt.atoms_per_bh, fmt.cols))
    state._plane.copy_(pages.view_as(state._plane))


def step(cell, device: str = "cuda"):
    """``(routes, values, state)``: the cell's draw as the step's bundle (`RouteFactors.from_levels` over `topology`) and
    bf16 values, and a dense state over its routing -- empty, or holding a carried cell's entry (`seed`). A level width
    the state would pad is refused: the cell's leaves are the state's."""
    from fsla_devtools.cells.decode import realize

    import fsla
    from fsla.routing.factors import RouteFactors

    routing = topology(cell)
    if tuple(routing.padded_widths) != tuple(cell.routing.topology):
        raise ValueError(f"{cell.name}: the state pads the widths {cell.routing.topology} to {routing.padded_widths}; a "
                         "decode cell's leaves are the state's")
    drawn = realize(cell, device=device)
    routes = RouteFactors.from_levels(routing, drawn.read, drawn.write)
    state = fsla.dense_state(routing, batch=cell.B, write_heads=cell.H, d_v=cell.dv, device=device)
    if drawn.entry is not None:
        seed(state, drawn.entry)
    return routes, drawn.v, state


__all__ = ["seed", "step", "topology"]
