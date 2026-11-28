# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The state plane: the dense plane's allocation."""
from __future__ import annotations

import torch


def dense_plane(batch_heads: int, atoms: int, page_bytes: int, *, device) -> torch.Tensor:
    """A ZEROED `[BH, atoms, page_bytes]` uint8 state plane: one int8-format page an atom, in the state's leaf order
    (`fsla.ops.paging.page_layout`). An all-zero page is the zero state, so the zeroed plane is the state a sequence
    starts from (docs/internals/state.md#dense-state)."""
    return torch.zeros((batch_heads, atoms, page_bytes), device=device, dtype=torch.uint8)
