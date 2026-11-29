# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S PLANNING LAUNCH (csrc/fsla/src/carry_plan/, docs/internals/carry_plan/carry_plan.md): its workspace's layout on the host, no GPU (`plan_tool
--carry-plan`, the header's `carry_plan_layout`), and on a card the launch itself: the record is the host's search of the same cell (`plan_tool --carry-carve`,
the same work function), every range word is the OR of its range's mask words at the record's tile, the flag words are left zero, a second call over the same
workspace writes the same, and the op refuses a call outside its contract by name.

Symbols: ``w`` a level's digits, ``t`` a tile's extent on it, ``words`` a range's token words (the call's rounded up to whole windows), ``G`` the read
heads a write head."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fsla.routing.masks import PREFILL, Masks  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "plan_tool"
#: the record's line and its flag line come first
HEAD = 256


def _layout(widths, masked, heads, tokens, window=1024) -> dict:
    j = lambda v: ",".join(map(str, v))  # noqa: E731
    run = subprocess.run([str(TOOL), "--carry-plan", f"{j(widths)}/{j(masked)}/{j(heads)}/{tokens}/{window}"], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_the_design_cells_workspace_is_the_record_then_a_region_a_masked_level_side_at_its_most_ranges():
    out = _layout([256, 256], [0b10, 0b01], [1, 1], 65536)
    assert out["words"] == 2048 and out["items"] == 2 * 64
    # the read side's level 1, then the write side's level 0, each a range a digit (a tile of one digit's ranges, the most) of 2,048 words
    assert out["regions"] == [-1, HEAD, -1, -1, HEAD + 256 * 2048 * 4, -1, -1, -1]
    assert out["bytes"] == HEAD + 2 * 256 * 2048 * 4


def test_a_level_side_with_no_mask_has_no_region_and_no_items():
    out = _layout([256, 256], [0, 0], [1, 1], 65536)
    assert out["regions"] == [-1] * 8 and out["items"] == 0 and out["bytes"] == HEAD


@pytest.mark.parametrize("tokens, words", [(1, 32), (1024, 32), (1025, 64), (65537, 2080)])
def test_a_ranges_words_are_the_calls_token_words_rounded_up_to_whole_windows(tokens, words):
    out = _layout([16, 16], [0b11, 0b11], [8, 1], tokens)
    assert out["words"] == words
    # the read side's eight batch-heads, the write side's one, on each of two levels; a region rounded up to a 128-byte line
    sizes = [8 * 16 * words * 4] * 2 + [16 * words * 4] * 2
    at = HEAD
    for slot, size in zip((0, 1, 4, 5), sizes):
        assert out["regions"][slot] == at
        at += -(-size // 128) * 128
    assert out["bytes"] == at and out["items"] == (8 + 8 + 1 + 1) * (words // 32)


#: the cells where the readout's tile leaves at most 150 pieces a reader's sum (`kmax` 128: an f16 line), and the design's 512 (an f32 line)
LINES = [
    ("(256,256) sparse", [256, 256], "ss", "ss", 128, True),
    ("(256,256) dense", [256, 256], "dd", "dd", 128, True),
    ("(16,16,16,16) alt", [16, 16, 16, 16], "sddd", "dsdd", 128, True),
    ("design", [256, 256], "sd", "ds", 512, False),
]


@pytest.mark.parametrize("name, widths, write, read, kmax, f16", LINES, ids=[c[0] for c in LINES])
def test_the_devices_search_takes_its_output_line_from_its_read_tile_as_the_hosts_does(name, widths, write, read, kmax, f16):
    # the device's search prices from the table, which holds the streams alone: its solve's output line must be its read tile's, as the work function's is
    byte = lambda kinds, w: [1024 // x - 1 if k == "s" else 255 for x, k in zip(w, kinds)]  # noqa: E731
    density = torch.tensor([byte(read, widths), byte(write, widths)], dtype=torch.uint8)
    out = _host_search(widths, density, len(widths) - 1, 1, 65536, 64)
    assert (out["read"]["kmax"], out["read"]["f16"]) == (kmax, f16)
    assert out["search"]["tables_agree"]


# ------------------------------------------------------------------------------------------------ on a card
def _cell(widths, write, read, G, tokens, seed=0):
    """A call's masks and density: a level-side `s` has a mask of each bit live at 4 / w (the density byte 1024 / w - 1), a `d` one none (255)."""
    gen = torch.Generator().manual_seed(seed)
    words = -(-tokens // 32)
    sides = []
    density = torch.empty(2, len(widths), dtype=torch.uint8)
    for side, (kinds, heads) in enumerate(((read, G), (write, 1))):
        level_masks = []
        for level, (w, kind) in enumerate(zip(widths, kinds)):
            if kind == "d":
                level_masks.append(None)
                density[side, level] = 255
                continue
            p = 4 / w
            bits = torch.rand(1, heads, words, w, 32, generator=gen) < p
            word = (bits.to(torch.int64) << torch.arange(32)).sum(-1)
            level_masks.append(word.to(torch.int64).where(word < 2**31, word - 2**32).to(torch.int32).cuda())
            density[side, level] = 1024 // w - 1
        sides.append(tuple(level_masks))
    return Masks(PREFILL, sides[0], sides[1]), density.cuda()


def _host_search(widths, density, inner, G, tokens, dv):
    j = lambda v: ",".join(map(str, v))  # noqa: E731
    write = [int(b) + 1 for b in density[1].tolist()]
    read = [int(b) + 1 for b in density[0].tolist()]
    budget = 2 * 128 * 128 // dv
    spec = f"{j(widths)}/{j(write)}/{j(read)}/{G},{tokens},{dv},{budget},{dv},1,{inner}/3,0,0,{budget // 2}"
    run = subprocess.run([str(TOOL), "--carry-carve", spec], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _range_words(masks, plan, widths, heads, tokens, workspace, regions, words):
    """Every range word of the workspace against the OR of its range's mask words."""
    for side, name in enumerate(("read", "write")):
        tile = plan["read_tile"] if side == 0 else plan["fold_tile"]
        for level, mask in enumerate(getattr(masks, name)):
            if mask is None:
                assert regions[side * 4 + level] == -1
                continue
            w, t = widths[level], tile[level]
            want = mask.reshape(heads[side], -1, w // t, t).cpu()
            ored = torch.zeros(heads[side], want.shape[1], w // t, dtype=torch.int32)
            for d in range(t):
                ored |= want[..., d]
            at = regions[side * 4 + level]
            got = workspace[at:at + heads[side] * (w // t) * words * 4].cpu().view(torch.int32).reshape(heads[side], w // t, words)
            assert torch.equal(got[:, :, :ored.shape[1]], ored.permute(0, 2, 1)), (name, level)
            assert int(got[:, :, ored.shape[1]:].abs().sum()) == 0


CELLS = [
    ("design", [256, 256], "sd", "ds", 1, 65536, 64),
    ("sparse, 8 read heads", [256, 256], "ss", "ss", 8, 65536, 64),
    ("dense", [256, 256], "dd", "dd", 1, 65536, 64),
    ("three levels", [64, 64, 16], "sss", "sss", 1, 65536, 64),
    ("four levels of 16, a short call", [16, 16, 16, 16], "sddd", "dsdd", 1, 3000, 64),
    ("the design at d_v 32", [256, 256], "sd", "ds", 1, 65536, 32),
    ("one level", [256], "s", "s", 1, 4096, 64),
]


@pytest.mark.cuda
@pytest.mark.parametrize("name, widths, write, read, G, tokens, dv", CELLS, ids=[c[0] for c in CELLS])
@pytest.mark.parametrize("writers", [-1, 1])
def test_the_record_is_the_host_search_and_the_range_words_the_masks_ors(name, widths, write, read, G, tokens, dv, writers):
    from fsla.ops.carry_plan import plan_carry, read_plan

    masks, density = _cell(widths, write, read, G, tokens)
    inner = len(widths) - 1
    workspace = plan_carry(masks, density, widths, (G, 1), tokens, inner, dv)
    torch.cuda.synchronize()
    plan = read_plan(workspace)
    want = _host_search(widths, density.cpu(), inner, G, tokens, dv)
    assert (plan["box"], plan["fold_box"], plan["fold_tile"], plan["read_tile"]) == (
        want["box"], want["fold_box"], want["fold_tile"], want["read_tile"])
    assert plan["stream"] == want["binding"] and abs(plan["cycles"] - want["cycles"]) <= 1e-9 * want["cycles"]
    assert (plan["kmax"], plan["f16"]) == (want["read"]["kmax"], want["read"]["f16"]) and (plan["levels"], plan["read_heads"]) == (len(widths), G)
    masked = [sum(1 << l for l, k in enumerate(read) if k == "s"), sum(1 << l for l, k in enumerate(write) if k == "s")]
    layout = _layout(widths, masked, [G, 1], tokens)
    _range_words(masks, plan, widths, (G, 1), tokens, workspace, layout["regions"], layout["words"])
    # the flag words are left zero, so the next call over the same workspace needs no reset, and writes the same at any count of writers
    assert int(workspace[128:136].abs().sum()) == 0
    again = workspace.clone()
    from fsla.ops._ext import extension
    present = [(s * 4 + l, m) for s, n in enumerate(("read", "write")) for l, m in enumerate(getattr(masks, n)) if m is not None]
    extension().carry_plan([m for _, m in present], [s for s, _ in present], widths, [G, 1], tokens, inner, dv, writers, density, again)
    torch.cuda.synchronize()
    assert torch.equal(again, workspace)


@pytest.mark.cuda
@pytest.mark.parametrize("change, match", [
    (dict(dv=48), "channel share"),
    (dict(heads=[3, 2]), "read heads a write head"),
    (dict(inner=2), "storage-innermost"),
    (dict(tokens=0), "a token or more"),
])
def test_a_call_outside_the_launchs_contract_is_refused_by_name(change, match):
    from fsla.ops._ext import extension

    masks, density = _cell([256, 256], "sd", "ds", 1, 4096)
    call = dict(widths=[256, 256], heads=[1, 1], tokens=4096, inner=1, dv=64) | change
    present = [(s * 4 + l, m) for s, n in enumerate(("read", "write")) for l, m in enumerate(getattr(masks, n)) if m is not None]
    workspace = torch.zeros(1 << 22, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match=match):
        extension().carry_plan([m for _, m in present], [s for s, _ in present], call["widths"], call["heads"], call["tokens"], call["inner"],
                               call["dv"], -1, density, workspace)
