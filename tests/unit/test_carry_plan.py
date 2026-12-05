# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S PLANNING LAUNCH (csrc/fsla/src/carry_plan/, docs/specs/kernels/planning-launch.md): its workspace's layout on
the host, no GPU (`plan_tool --carry-plan`, the header's `carry_plan_layout`), and on a card the launch itself: the record is
the host's search of the same cell (`plan_tool --carry-carve`, the same work function, the read heads' densities their mean),
every range word is the OR of its range's mask words at the record's tile (a read head's its own, an absent head's every token
live), the flag words are left zero, a second call over the same workspace writes the same, and the op refuses a call outside
its contract by name.

Symbols: ``w`` a level's digits, ``t`` a tile's extent on it, ``words`` a range's token words (the call's rounded up to whole
windows), ``G`` the read heads a write head."""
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
    run = subprocess.run(
        [str(TOOL), "--carry-plan", f"{j(widths)}/{j(masked)}/{j(heads)}/{tokens}/{window}"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_the_design_cells_workspace_is_the_record_then_a_region_a_masked_level_side_at_its_most_ranges():
    out = _layout([256, 256], [0b10, 0b01], [1, 1], 65536)
    assert out["words"] == 2048 and out["items"] == 2 * 64
    # the card's SMs less the search's take an item each: 128 writers on an H100's 132
    assert out["writers"] == 128
    # the read side's level 1, then the write side's level 0, each a range a digit (a tile of one digit's ranges, the most) of
    # 2,048 words
    assert out["regions"] == [-1, HEAD, -1, -1, HEAD + 256 * 2048 * 4, -1, -1, -1]
    assert out["bytes"] == HEAD + 2 * 256 * 2048 * 4


def test_a_level_side_with_no_mask_has_no_region_and_no_items():
    out = _layout([256, 256], [0, 0], [1, 1], 65536)
    assert out["regions"] == [-1] * 8 and out["items"] == 0 and out["bytes"] == HEAD and out["writers"] == 0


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


# ------------------------------------------------------------------------------------------------ on a card
class _HostExtension:
    """The extension's host-only entry `carry_plan_bytes` as the planner's header computes it (`plan_tool --carry-plan`, at a
    window of 1024 tokens), so the Python face is tested with no card: its arguments as the entry takes them, its bytes."""

    calls: list

    def __init__(self):
        self.calls = []

    def carry_plan_bytes(self, widths, masked, heads, tokens, device):
        self.calls.append((widths, masked, heads, tokens, device))
        assert all(type(x) is int for x in (*widths, *masked, *heads, tokens, device))
        return _layout(widths, masked, heads, tokens)["bytes"]


@pytest.mark.parametrize("widths, masked, heads, tokens", [
    ((256, 256), (0b10, 0b01), (1, 1), 65536),
    ((16, 16, 8), (0b101, 0b010), (8, 2), 1025),
    ((256,), (0, 0), (1, 1), 1),
])
def test_the_workspace_is_zeroed_uint8_the_layouts_bytes_long(monkeypatch, widths, masked, heads, tokens):
    from fsla.ops import carry_plan as face

    host = _HostExtension()
    monkeypatch.setattr(face, "extension", lambda: host)
    monkeypatch.setattr(face, "device_index", lambda device: 3)
    workspace = face.plan_workspace(list(widths), torch.tensor(masked).tolist(), torch.tensor(heads).tolist(), tokens,
                                    "cpu")
    assert workspace.dtype == torch.uint8 and workspace.dim() == 1
    assert workspace.numel() == _layout(widths, masked, heads, tokens)["bytes"]
    assert not workspace.any()
    assert host.calls == [(list(widths), list(masked), list(heads), tokens, 3)]


def test_the_workspace_of_a_call_with_no_mask_is_the_record_and_its_flag_line_alone(monkeypatch):
    from fsla.ops import carry_plan as face

    monkeypatch.setattr(face, "extension", lambda: _HostExtension())
    monkeypatch.setattr(face, "device_index", lambda device: 0)
    assert face.plan_workspace((256, 256), (0, 0), (1, 1), 4096, "cpu").numel() == HEAD


def _descriptor(widths, read_heads: int, tokens: int, dv: int):
    """The prefill's descriptor of a call of one sequence and write head over ``widths`` (its levels in declared order, the
    last innermost), ``read_heads`` read heads, ``tokens`` tokens and value width ``dv``: the one the planning launch's matcher
    picks its arm from."""
    from fsla.ops.descriptor import descriptor

    D = len(widths)
    facts = {"d_v": dv, "decay": 0, "tokens": tokens, "batch_heads": read_heads, "stateful": 0, "levels": D}
    for k in range(4):
        facts[f"width_bits_{k + 1}"] = int(widths[k]).bit_length() - 1 if k < D else 0
        facts[f"stored_level_{k + 1}"] = k + 1 if k < D else 0
    return descriptor(kernel="prefill", device="cuda", **facts)


def _words(bits: torch.Tensor) -> torch.Tensor:
    word = (bits.to(torch.int64) << torch.arange(32)).sum(-1)
    return word.where(word < 2**31, word - 2**32).to(torch.int32)


def _cell(widths, write, read, tokens, seed=0):
    """A call's masks and density, ``read`` a kinds string a read head: a (head, level) `s` has a mask of each bit live at 4 /
    w (the density byte 1024 / w - 1), a `d` one none (255)."""
    gen = torch.Generator().manual_seed(seed)
    words = -(-tokens // 32)
    rows = []
    density = torch.empty(len(read) + 1, len(widths), dtype=torch.uint8)
    for row, kinds in enumerate((*read, write)):
        level_masks = []
        for level, (w, kind) in enumerate(zip(widths, kinds)):
            if kind == "d":
                level_masks.append(None)
                density[row, level] = 255
                continue
            bits = torch.rand(1, 1, words, w, 32, generator=gen) < 4 / w
            level_masks.append(_words(bits).cuda())
            density[row, level] = 1024 // w - 1
        rows.append(tuple(level_masks))
    return Masks(PREFILL, tuple(rows[:-1]), rows[-1]), density.cuda()


def _host_search(widths, density, inner, G, tokens, dv):
    """The host's search of the cell the device builds: the write side's row, and the read heads' mean (G x window readers
    head-major; its sum in 256ths divides by G at the cells below)."""
    j = lambda v: ",".join(map(str, v))  # noqa: E731
    write = [int(b) + 1 for b in density[G].tolist()]
    sums = [sum(int(density[g, level]) + 1 for g in range(G)) for level in range(len(widths))]
    assert all(total % G == 0 for total in sums), "a cell whose read heads' mean is a whole 256th"
    read = [total // G for total in sums]
    budget = 2 * 128 * 128 // dv
    spec = f"{j(widths)}/{j(write)}/{j(read)}/{G},{tokens},{dv},{budget},{dv},1,{inner},0/0,{budget // 2}"
    run = subprocess.run([str(TOOL), "--carry-carve", spec], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _side_words(masks, side, level, tokens, words, w):
    """A side's mask words over its batch-heads ``[heads, words, w]``: the write side's, or each read head's in query-head
    order (one write head here), an absent read head's every token live; None where the side has no mask on the level."""
    rows = [masks.G] if side == 1 else list(range(masks.G))
    if all(masks.entry(row, level) is None for row in rows):
        return None
    live = torch.zeros(words * 32, dtype=torch.bool)
    live[:tokens] = True
    dense = _words(live.view(words, 32)).unsqueeze(-1).expand(words, w)
    return torch.stack(
        [dense if masks.entry(row, level) is None else masks.entry(row, level).reshape(words, w).cpu() for row in rows]
    )


def _range_words(masks, plan, widths, tokens, workspace, regions, words):
    """Every range word of the workspace against the OR of its range's mask words: a read head's its own, no OR across
    heads."""
    for side in (0, 1):
        tile = plan["read_tile"] if side == 0 else plan["fold_tile"]
        for level, w in enumerate(widths):
            want = _side_words(masks, side, level, tokens, -(-tokens // 32), w)
            if want is None:
                assert regions[side * 4 + level] == -1
                continue
            heads, t = want.shape[0], tile[level]
            want = want.reshape(heads, -1, w // t, t)
            ored = torch.zeros(heads, want.shape[1], w // t, dtype=torch.int32)
            for d in range(t):
                ored |= want[..., d]
            at = regions[side * 4 + level]
            got = workspace[at:at + heads * (w // t) * words * 4].cpu().view(torch.int32).reshape(heads, w // t, words)
            assert torch.equal(got[:, :, :ored.shape[1]], ored.permute(0, 2, 1)), (side, level)
            assert int(got[:, :, ored.shape[1]:].abs().sum()) == 0


def _present(masks):
    return [(row * 4 + level, masks.entry(row, level)) for row in range(masks.G + 1) for level in range(len(masks.write))
            if masks.entry(row, level) is not None]


CELLS = [
    ("design", [256, 256], "sd", ("ds",), 65536, 64),
    ("sparse, 8 read heads", [256, 256], "ss", ("ss",) * 8, 65536, 64),
    ("two read heads, one dense on a level", [256, 256], "sd", ("ds", "dd"), 65536, 64),
    ("dense", [256, 256], "dd", ("dd",), 65536, 64),
    ("three levels", [64, 64, 16], "sss", ("sss",), 65536, 64),
    ("four levels of 16, a short call", [16, 16, 16, 16], "sddd", ("dsdd",), 3000, 64),
    ("the design at d_v 32", [256, 256], "sd", ("ds",), 65536, 32),
    ("one level", [256], "s", ("s",), 4096, 64),
]


@pytest.mark.cuda
@pytest.mark.parametrize("name, widths, write, read, tokens, dv", CELLS, ids=[c[0] for c in CELLS])
@pytest.mark.parametrize("writers", [-1, 1])
def test_the_record_is_the_host_search_and_the_range_words_the_masks_ors(name, widths, write, read, tokens, dv, writers):
    from fsla.ops.carry_plan import plan_carry, read_plan

    G = len(read)
    masks, density = _cell(widths, write, read, tokens)
    inner = len(widths) - 1
    call = _descriptor(widths, G, tokens, dv)
    workspace = plan_carry(masks, density, widths, (G, 1), tokens, inner, dv, call)
    torch.cuda.synchronize()
    plan = read_plan(workspace)
    want = _host_search(widths, density.cpu(), inner, G, tokens, dv)
    assert (plan["box"], plan["fold_box"], plan["fold_tile"], plan["read_tile"]) == (
        want["box"], want["fold_box"], want["fold_tile"], want["read_tile"])
    assert plan["stream"] == want["binding"] and abs(plan["cycles"] - want["cycles"]) <= 1e-9 * want["cycles"]
    assert (plan["levels"], plan["read_heads"]) == (len(widths), G)
    masked = [sum(1 << l for l in range(len(widths)) if any(kinds[l] == "s" for kinds in read)),
              sum(1 << l for l, k in enumerate(write) if k == "s")]
    layout = _layout(widths, masked, [G, 1], tokens)
    _range_words(masks, plan, widths, tokens, workspace, layout["regions"], layout["words"])
    # the flag words are left zero, so the next call over the same workspace needs no reset, and writes the same at any count
    # of writers
    assert int(workspace[128:136].abs().sum()) == 0
    again = workspace.clone()
    from fsla.ops._ext import extension
    present = _present(masks)
    extension().carry_plan(
        [m for _, m in present], [s for s, _ in present], widths, [G, 1], tokens, inner, dv, writers, density, again,
        list(call.words)
    )
    torch.cuda.synchronize()
    assert torch.equal(again, workspace)


@pytest.mark.cuda
@pytest.mark.parametrize("name, widths, write, read, tokens, dv", CELLS[:1], ids=[c[0] for c in CELLS[:1]])
def test_the_launch_captured_into_a_cuda_graph_replays_the_eager_launchs_workspace(name, widths, write, read, tokens, dv):
    """THE REPLAY FORM (a kernel's `:time`, devtools' `graph_replay` stopwatch): the launch captured once into a CUDA graph and
    replayed writes the workspace the eager launch writes, and leaves its flag words zero."""
    from fsla.ops._ext import extension
    from fsla.ops.carry_plan import plan_carry

    G = len(read)
    masks, density = _cell(widths, write, read, tokens)
    inner = len(widths) - 1
    call = _descriptor(widths, G, tokens, dv)
    workspace = plan_carry(masks, density, widths, (G, 1), tokens, inner, dv, call)
    torch.cuda.synchronize()
    eager = workspace.clone()
    present = _present(masks)
    tensors, slots = [m for _, m in present], [s for s, _ in present]

    def launch():
        extension().carry_plan(tensors, slots, widths, [G, 1], tokens, inner, dv, -1, density, workspace, list(call.words))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    workspace.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(workspace, eager)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(workspace, eager)
    # as a timing session runs it: devtools' replay stopwatch, a hundred timed replays, then released as its worker drops an
    # entry (the stopwatch and its graph collected, the device synchronized, the cache emptied)
    import gc

    from fsla_devtools.timing.stopwatch import stopwatch

    del graph
    timed, _ = stopwatch("graph_replay", launch)
    assert all(timed() > 0 for _ in range(100))
    assert torch.equal(workspace, eager)
    del timed
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


@pytest.mark.cuda
@pytest.mark.parametrize("change, match", [
    (dict(dv=48), "channel share"),
    (dict(heads=[3, 2]), "read heads a write head"),
    (dict(inner=2), "storage-innermost"),
    (dict(tokens=0), "a token or more"),
])
def test_a_call_outside_the_launchs_contract_is_refused_by_name(change, match):
    from fsla.ops._ext import extension

    masks, density = _cell([256, 256], "sd", ("ds",), 4096)
    call = dict(widths=[256, 256], heads=[1, 1], tokens=4096, inner=1, dv=64) | change
    present = _present(masks)
    workspace = torch.zeros(1 << 22, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match=match):
        extension().carry_plan(
            [m for _, m in present],
            [s for s, _ in present],
            call["widths"],
            call["heads"],
            call["tokens"],
            call["inner"],
            call["dv"],
            -1,
            density,
            workspace,
            list(_descriptor([256, 256], 1, 4096, 64).words),
        )
