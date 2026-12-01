"""The desk model's checks: the binomial against a direct sum and a simulation, the union growth, the tile rule's
free phase, exact counts at the dense cell, and the stream sums against hand counts.
Run: python3 -m pytest -q test_desk.py"""
from __future__ import annotations

import math
import random

import desk


def test_e_ceil_matches_a_simulation():
    rng = random.Random(1)
    for n, p, k in ((1024, 0.0615, 16), (8192, 0.0078, 64), (1024, 0.5, 16)):
        sim = sum(math.ceil(sum(rng.random() < p for _ in range(n)) / k) for _ in range(400)) / 400
        assert abs(desk.e_ceil(n, p, k) - sim) / sim < 0.03


def test_union_growth_is_one_plus_the_miss():
    p = [4 / 256, 1.0]
    for t in (1, 2, 8, 32):
        g = desk.p_tile(p, [2 * t, 4]) / desk.p_tile(p, [t, 4])
        assert abs(g - (1 + (1 - p[0]) ** t)) < 1e-12
    assert desk.p_tile(p, [3, 7]) == desk.p_tile(p, [3, 1])  # a dense level grows the list by nothing


def test_the_dense_cell_counts_exactly():
    cell = desk.Cell("d", (256, 256), [1, 1], [1, 1], 1, 65536)
    f = desk.fold_tile_cost(cell, [1, 256])
    # 2 tiles of 256 leaves, every token listed: 64 k-steps of 16 tokens x 4 m64 blocks a tile
    assert f["steps"] == 2 * 4 * 64 and f["list_tokens"] == 2 * 1024
    r = desk.read_tile_cost(cell, [2, 256])
    # one tile of 512 leaves, 1,024 readers: 16 blocks of 64 x 32 k-steps of 16 leaves; one line a reader
    assert r["steps"] == 16 * 32 and r["adds_lines"] == 1024
    # the useful MACs equal the steps' (no padding where everything is live): 2 sides x T x N x 64
    assert (f["steps"] + r["steps"]) * 64 * 64 * 16 == 2 * 1024 * 512 * 64


def test_the_fold_tile_grows_free_to_64_leaves_densest_first():
    cell = desk.Cell("a", (256, 256), [4 / 256, 1], [1, 4 / 256], 1, 65536)
    t = desk.grow(cell, [16, 16], "fold", desk.zero(), "high", 2)
    assert math.prod(t) >= 64 and t[1] == 16  # the write-dense level 1 first, to its box


def test_the_readout_tile_stops_its_free_phase_at_64_readers():
    cell = desk.Cell("a", (256, 256), [4 / 256, 1], [1, 4 / 256], 1, 65536)
    r = [32, 4]
    assert cell.G * desk.W * desk.p_tile(cell.rp, r) <= 64 < cell.G * desk.W * desk.p_tile(cell.rp, [32, 8])


def test_the_per_level_pass_is_additive_and_no_pass_needs_none():
    cell = desk.Cell("s", (16, 16, 16, 16), [0.25] * 4, [0.25] * 4, 1, 65536)
    s = {"fold_tile": [1, 1, 4, 16], "read_tile": [1, 1, 16, 16]}
    m = desk.mask_forms(cell, s)
    assert m["per_level"]["bytes_a_token_write"] == (16 + 16 + 4 + 1) / 8 and m["per_level"]["launches"] == 1
    assert m["no_pass"]["launches"] == 0 and m["no_pass"]["workspace_MB"] == 0 and m["no_pass"]["pass_us"] == 0


def test_the_plan_is_the_per_level_pass_with_the_search_moved_into_its_launch():
    _, cell, _ = desk.cells()[0]
    s = desk.best_box(cell)
    m = desk.mask_forms(cell, s, search_us=2.0)
    plan, lv = m["plan"], m["per_level"]
    assert plan["launches"] == 1 and plan["carry_search_us"] == 0.0 and lv["carry_search_us"] == 2.0
    assert plan["supply"] == lv["supply"] and plan["workspace_MB"] == lv["workspace_MB"]
    assert plan["after_search_us"] == max(plan["writers"]["tail_us"], lv["pass_us"])
    assert plan["plan_us"] == desk.PLAN_LAUNCH_US + 2.0 + plan["after_search_us"]
    # the launch is the measured gap (carry_rates.json's PLAN_LAUNCH_US) of a programmatic launch, not an estimate
    assert desk.PLAN_LAUNCH_US == 0.77


def test_the_default_writers_hold_the_fewest_items_a_writer_with_the_fewest_writers():
    """The device's rule (`default_writers`): the items over the SMs but the search's, rounded up, then the fewest writers at that count."""
    assert [desk.plan_writers(n) for n in (0, 32, 128, 256, 576, 1152)] == [0, 32, 128, 128, 116, 128]
    _, cell, _ = next(c for c in desk.cells() if c[0].startswith("(256,256) sparse 64K, 8"))
    w = desk.writers_tail(cell)
    #: 1,152 items: 512 a read level of 8 heads, 64 a write level; nine a writer at 128 writers, the walk's slowest writer nine of 1.3 us
    assert (w["items"], w["writers"], w["items_a_writer"]) == (1152, 128, 9)
    assert w["tail_us"] == desk.PLAN_TAIL_US + 9 * desk.PLAN_ITEM_US[64]
    assert w["one_more_item"]["writers"] == 116 and w["one_more_item"]["tail_us"] > w["tail_us"]
    #: the lab's second row, a quarter of the SMs: the design four items a writer, as the stored record's 33 writers took
    _, design, _ = desk.cells()[0]
    q = desk.writers_tail(design, writers=33)
    assert (q["writers"], q["items_a_writer"]) == (33, 4) and q["tail_us"] == desk.PLAN_TAIL_US + 4 * desk.PLAN_ITEM_US[64]


def test_no_pass_reads_a_masked_level_by_hand():
    """The design cell's fold tile [4, 16]: level 0 masked (4 digits: one 16-byte load a lane, two three-input ORs, the 32 token
    words' rows of 1,024 bytes each its own line, a sector each), level 1 dense (priced as the per-level pass's word)."""
    cell = desk.Cell("a", (256, 256), [4 / 256, 1], [1, 4 / 256], 1, 65536)
    more, smem, l2 = desk.no_pass_reads(cell, [4, 16], cell.wp)
    assert more == 1 + 2 - 1
    assert smem == 4 * desk.LDG_SECTOR_LOW + 32 * desk.LDG_LINE_HIGH and l2 == 128 + 32 * 32
    # a range of 16 digits: 4 loads, 8 three-input ORs, 4 lanes a token word (2 halvings and the move a load), a line a token word
    more, smem, l2 = desk.no_pass_reads(cell, [16, 1], cell.wp)
    assert more == 4 + 8 + 4 * 2 * 3 - 1 and smem == 32 + 4 * desk.LDG_SECTOR_LOW and l2 == 32 * 32 * 2 + 128
    # a tile of one digit a level reads the range word's own instructions: no pass costs the layout's lines alone
    cell = desk.Cell("s", (256, 256), [4 / 256] * 2, [4 / 256] * 2, 1, 65536)
    assert desk.no_pass_reads(cell, [1, 1], cell.wp)[0] == 0


def test_every_hardware_number_is_warpline_s_card():
    """The desk prices with warpline's H100 card alone (its clock, SMs, rows and costs); carry_rates.json holds no
    hardware fact (no stream's rate, no instruction's cost), only the carry's own numbers."""
    rates = desk.CARD.rates
    assert (rates.clock_ghz, desk.CARD["sm_count"], rates.row("issue").rate) == (desk.CLOCK, desk.SMS, desk.ISSUE)
    assert 4 / rates.row("tensor", "m64n64k16", "bf16.f32").rate == desk.STEP
    assert tuple(rates.cost("shared.port", op).cycles for op in ("cp.async.cg", "ld.global.cg", "cp.async.ca")) == (
        desk.LAND, desk.LDG_SECTOR_LOW * 4, desk.LAND_CA)
    assert rates.cost("global.reduce", "red.global.add.v2.f32", "own").cycles == desk.DRAIN * 128
    assert (rates.row("hbm.read").rate, rates.row("hbm.read").clock_ghz) == desk.HBM_READ
    assert [r[0] for r in desk.L2_SHARED] == [131072, 1048576, 4194304, 16777216]
    assert set(desk.RATES["records"]) == {"byte_expand", "cluster_sum", "pool_fill", "readout_role", "state_image", "state_move"}
