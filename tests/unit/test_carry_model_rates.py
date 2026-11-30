# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The carry desk model's rates (measure/floors/carry_model/rates.json): each rate that names a row of its stored record holds that
row's median, and a width's step is the difference of its two rows' medians over 4. No GPU: the records are the pinned data's."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from measure import data  # noqa: E402

RATES = json.loads((ROOT / "measure" / "floors" / "carry_model" / "rates.json").read_text())["rates"]


def medians(record: str) -> dict[str, float]:
    body = json.loads((data.root() / "records" / record.removeprefix(data.PREFIX).removeprefix("records/")).read_text())
    return {result["name"]: result["median"] for result in body["results"]}


@pytest.mark.parametrize("name", [name for name, rate in RATES.items() if "median" in rate])
def test_a_rate_is_its_rows_median(name):
    rate = RATES[name]
    held = medians(rate["record"])[rate["row"]]
    assert held == pytest.approx(rate["median"], rel=1e-6)
    assert rate["value"] == pytest.approx(rate["median"] / rate.get("per", 1), rel=rate.get("tolerance", 1e-6))


@pytest.mark.parametrize("name", [name for name, rate in RATES.items() if "rows" in rate])
def test_a_width_step_is_its_rows_difference(name):
    rate = RATES[name]
    more, fewer = (medians(rate["record"])[row] for row in rate["rows"])
    assert rate["value"] == pytest.approx((more - fewer) / 4, abs=1e-4)


def test_every_rate_names_a_stored_record_or_says_it_is_estimated():
    for name, rate in RATES.items():
        assert rate.get("record", "").startswith("data:records/") or "ESTIMATED" in rate["what"], name
