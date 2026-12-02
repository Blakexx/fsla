# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE SANITIZER LANE READS ITS WHOLE REPORT (`tools/sanitize_oracle.py`, docs/guides/testing.md#the-sanitizer-lane), no GPU:
a CUDA API-call error (a probe's error return, named by its error and its call) is told apart from a kernel error; a kernel
error is refused; an API error is decided by the allow-list, never silently; a report whose count the parse does not match
is refused. The reports are compute-sanitizer's own format."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import sanitize_oracle as lane  # noqa: E402

FRAMES = ("=========     Saved host backtrace up to driver entry point at error\n"
          "=========         Host Frame: main in python.c:15 [0x913d3b] in python3\n=========\n")
SAFE = ("cudaErrorNotSupported", "cudaDeviceGetAttribute")
PROBE = ('========= Program hit cudaErrorNotSupported (error 801) due to "operation not supported" '
         "on CUDA API call to cudaDeviceGetAttribute.\n" + FRAMES)
DRIVER = ('========= Program hit CUDA_ERROR_NOT_FOUND (error 500) due to "named symbol not found" '
          "on CUDA Driver API call to cuGetProcAddress_v2.\n" + FRAMES)
KERNEL = ("========= Invalid __global__ read of size 4 bytes\n=========     at produce_kernel+0x40 in produce.cu:200\n"
          "=========     by thread (0,0,0) in block (1,0,0)\n=========\n")
TAIL = ".  [100%]\n1 passed in 2.5s\n========= ERROR SUMMARY: {n} errors\n"


def report(*records: str) -> str:
    return "========= COMPUTE-SANITIZER\n" + "".join(records) + TAIL.format(n=len(records))


def test_a_clean_report_passes_with_nothing_to_say():
    assert lane.judge(report()) == (True, "")


def test_api_errors_are_named_and_refused_until_a_reason_admits_them():
    ok, why = lane.judge(report(PROBE, DRIVER))
    assert not ok
    assert "2 API-call error(s)" in why and "cudaErrorNotSupported on cudaDeviceGetAttribute" in why
    assert "CUDA_ERROR_NOT_FOUND on cuGetProcAddress_v2" in why and "KERNEL" not in why
    #: the whole report rides with a refusal: the headers, the backtraces
    assert "Host Frame: main" in why and "COMPUTE-SANITIZER" in why


def test_an_admitted_api_error_passes_and_prints_its_reason(monkeypatch):
    monkeypatch.setitem(lane.ALLOWED_API_ERRORS, SAFE, "a feature query that falls back")
    ok, why = lane.judge(report(PROBE))
    assert ok and "cudaErrorNotSupported on cudaDeviceGetAttribute -- a feature query that falls back" in why
    #: the entry names ONE error on ONE call: the same call's other error is not admitted
    assert not lane.judge(report(PROBE.replace("801", "1").replace("cudaErrorNotSupported", "cudaErrorInvalidValue")))[0]


def test_a_kernel_error_is_refused_even_beside_admitted_api_errors(monkeypatch):
    monkeypatch.setitem(lane.ALLOWED_API_ERRORS, SAFE, "a feature query that falls back")
    ok, why = lane.judge(report(PROBE, KERNEL))
    assert not ok and "1 KERNEL error(s)" in why and "Invalid __global__ read" in why and "API-call error(s) not in" not in why


def test_records_are_classified_by_form():
    diagnostic = "========= CUDA API Error: Kernel (k) cannot be found in library\n=========\n"
    records = lane.parse_report(report(PROBE, KERNEL, DRIVER, diagnostic))
    assert [r.kind for r in records] == ["api", "kernel", "api", "api"]
    assert (records[0].error, records[0].call) == ("cudaErrorNotSupported", "cudaDeviceGetAttribute")
    assert (records[2].error, records[2].call) == ("CUDA_ERROR_NOT_FOUND", "cuGetProcAddress_v2")


def test_a_count_the_parse_does_not_match_is_refused():
    out = report(PROBE).replace("ERROR SUMMARY: 1 errors", "ERROR SUMMARY: 3 errors")
    ok, why = lane.judge(out)
    assert not ok and "UNPARSED" in why and "3 errors, 1 records" in why


@pytest.mark.parametrize("family", sorted(lane._FAMILIES))
def test_every_family_names_a_test_file_that_exists(family):
    assert (ROOT / lane._FAMILIES[family].test.split("::")[0]).is_file()
