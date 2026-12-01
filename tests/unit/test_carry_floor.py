# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The hopper carry's floor model (tools/carry_floor.py): its counts are the expectations they claim, and a cluster
moves the terms it is said to move. No GPU: the rates are warpline's H100 card's, the carry's own numbers measure/floors/carry_rates.json's, whose medians a test holds to the H100's stored records."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import carry_floor  # noqa: E402

ALT = dict(widths=(256, 256), read_listed=(0, 1), write_listed=(1, 0), k=4, box=(16, 16), dv=64, tokens=65536)


def test_a_sides_counts_are_the_expected_ones():
    #: 4 uniform digits of 16 ranges fall in 16 (1 - (15/16)^4) of them
    ranges = 16 * (1 - (15 / 16) ** 4)
    read = carry_floor.side((256, 256), (0, 1), 4, (16, 16), (16, 1))
    assert read.leaves == 1024
    assert read.boxes == pytest.approx(16 * ranges)
    assert read.clusters == pytest.approx(ranges)
    dense = carry_floor.side((256, 256), (0, 0), 4, (16, 16), (4, 4))
    assert (dense.leaves, dense.boxes, dense.clusters, dense.lists) == (65536, 256, 16, 16)


def test_a_clusters_sum_moves_the_drains_and_nothing_else():
    none = carry_floor.floor(cluster=(1, 1), **ALT)["terms"]
    rows = carry_floor.floor(cluster=(16, 1), form="slots", **ALT)["terms"]
    columns = carry_floor.floor(cluster=(1, 16), form="slots", **ALT)["terms"]
    for name in ("tensor, readout", "tensor, fold", "readout operand, expanded"):
        assert none[name] == rows[name] == columns[name]
    drains, loads = "sum: drains to global memory", "fold operands"
    assert rows[drains]["cycles"][0] < columns[drains]["cycles"][0] == pytest.approx(none[drains]["cycles"][0] * 16 / 58.25, rel=0.01)
    #: a cluster shares no load
    assert columns[loads] == rows[loads] == none[loads]
    assert none["sum: partials into the cluster"]["cycles"] == [0.0, 0.0]


def test_the_cluster_forms_read_the_labs_line():
    hop, rounds = "sum: partials into the cluster", "sum: the rounds' barriers"
    slots = carry_floor.floor(cluster=(16, 1), form="slots", **ALT)["terms"]
    s64 = carry_floor.floor(cluster=(16, 1), form="s64", **ALT)["terms"]
    longer = carry_floor.floor(cluster=(16, 1), form="slots", round_partials=512, **ALT)["terms"]
    assert slots[hop]["rate"] == "hop_slots" and s64[hop]["cycles"][0] > slots[hop]["cycles"][0] > 0.0
    assert longer[hop] == slots[hop]
    assert longer[rounds]["cycles"][0] == pytest.approx(slots[rounds]["cycles"][0] / 8)


def test_a_cluster_with_no_sum_is_refused():
    with pytest.raises(SystemExit, match="sums nothing"):
        carry_floor.floor(cluster=(1, 16), **ALT)


def test_a_missing_record_row_is_refused():
    with pytest.raises(SystemExit, match="has no row"):
        carry_floor.median("byte_expand", "a row no record holds")


def test_a_box_every_token_writes_pays_its_steps_and_the_whole_tile():
    even = carry_floor.floor(cluster=(1, 1), **ALT)["terms"]
    strip = carry_floor.floor(cluster=(1, 1), **{**ALT, "box": (256, 1)})["terms"]
    #: the readout's leaves of a list fill whole steps of sixteen in both shapes
    assert even["tensor, readout"]["cycles"] == strip["tensor, readout"]["cycles"]
    #: the fold is its steps' time, a sixteenth of one a (token, list, box): 64 of those square, 1,024 in strips
    rates = carry_floor.measured()
    assert strip["tensor, fold"]["cycles"][0] == pytest.approx(256 * 4 * rates["step_8"][0] / 16)
    assert even["tensor, fold"]["cycles"][0] == pytest.approx(1024 / 16 * rates["step_16"][0] / 16, rel=0.01)
    #: square boxes list their entries: 64 a token, each at the measured entry's cost
    assert even["fold operands"]["rate"].startswith("LISTED")
    assert even["fold operands"]["cycles"][0] == pytest.approx(1024 / 16 * rates["entry_low"][0], rel=0.01)
    #: every token writes every strip, 4 lists each: 1,024 entries a token
    assert strip["fold operands"]["cycles"][0] == pytest.approx(
        min(1024 * rates["entry_low"][0], 256 * rates["load_packed"][0] + 1024 * 2 / rates["shared"][0]
            + 1024 * 64 * 4 / rates["shared"][0]))


def test_a_pair_drains_one_line_for_two_boxes_and_stores_its_image_a_window():
    rates = carry_floor.measured()
    alone = carry_floor.floor(cluster=(1, 1), **ALT)["terms"]
    pair = carry_floor.floor(cluster=(1, 1), pair="f16", **ALT)["terms"]
    line = "readout and sum: a pair's line"
    assert pair["tensor, readout"]["cycles"] == pair["sum: drains to global memory"]["cycles"] == [0.0, 0.0]
    assert pair[line]["cycles"][0] == pytest.approx(58.25 / 2 * rates["line_low"][0], rel=0.01)
    #: the carve is divergent: 128 CTAs store their image once in 1,024 tokens
    assert pair["state image, a window"]["cycles"][0] == pytest.approx(128 * rates["image"][0] / 1024)
    assert pair["fold operands"] == alone["fold operands"] and pair["tensor, fold"] == alone["tensor, fold"]
    #: an fp32 line is one more line of the drain a (token, pair)
    wide = carry_floor.floor(cluster=(1, 1), pair="fp32", **ALT)["terms"]
    assert wide[line]["cycles"][0] - pair[line]["cycles"][0] == pytest.approx(
        58.25 / 2 * rates["drain_own"][0] * 128, rel=0.01)


def test_a_pair_is_priced_only_where_it_was_measured():
    #: sparse on the same level: the image lies along a sparse digit's dense digits, which this tool has no term for
    with pytest.raises(SystemExit, match="has no term for"):
        carry_floor.floor(cluster=(1, 1), pair="f16", **{**ALT, "write_listed": (0, 1)})
    #: a box the whole read-dense level has no neighbour to pair with
    with pytest.raises(SystemExit, match="a pair is two boxes"):
        carry_floor.floor(cluster=(1, 1), pair="f16", **{**ALT, "box": (256, 1)})
    with pytest.raises(SystemExit, match="64 channels alone"):
        carry_floor.floor(cluster=(1, 1), pair="f16", **{**ALT, "dv": 128})


def test_the_rates_file_holds_its_records_medians():
    """`measure/floors/carry_rates.json`'s medians are the stored records' (`data:records/...`, in the pinned data), the card's, row for row."""
    from measure import data

    for lab, held in json.loads(carry_floor.RATES.read_text())["records"].items():
        body = json.loads((data.root() / "records" / held["record"].removeprefix(data.PREFIX).removeprefix("records/")).read_text())
        assert body["device"] == held["device"], lab
        medians = {result["name"]: result["median"] for result in body["results"]}
        assert held["rows"] == {row: medians[row] for row in held["rows"]}, lab
