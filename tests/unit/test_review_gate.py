# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A RANGE'S REVIEW IS THE MERGE QUEUE'S (docs/internals/tools/review_gate.md#pipelined): `--range A..B` reviews the
range's messages and its diff, the resolved locks left out, and writes the report as `range-<A>-<B>.json` (each sha's
first 12 hex digits) in the git common dir's `fsla-review/`, where the queue reads it; an empty diff is nothing to
review. A throwaway repository, its reviewer a stand-in: no `claude` runs."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import review_gate  # noqa: E402


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key, value in {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t",
                       "GIT_COMMITTER_NAME": "t", "GIT_AUTHOR_EMAIL": "", "GIT_COMMITTER_EMAIL": ""}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(review_gate, "ROOT", tmp_path)
    git("init", "-q", "-b", "master")
    commit("a.txt", "one\n", "base")
    return tmp_path


def git(*args: str) -> str:
    return review_gate.git(*args).strip()


def commit(path: str, text: str, message: str) -> str:
    target = review_gate.ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    git("add", path)
    git("commit", "-q", "-m", message)
    return git("rev-parse", "HEAD")


def run(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["review_gate.py", *args])
    return review_gate.main()


def test_a_range_s_review_is_written_where_the_queue_reads_it(repo, monkeypatch):
    base = git("rev-parse", "HEAD")
    commit("a.txt", "two\n", "change a")
    head = commit("MODULE.bazel.lock", "{}\n", "re-resolve the lock")
    seen = {}

    def fake(rid, text, model):
        seen.update(rid=rid, text=text)
        return {"id": rid, "model": model, "seconds": 0, "ok": True, "summary": "fine", "findings": []}

    monkeypatch.setattr(review_gate, "review", fake)
    assert run(monkeypatch, "--range", f"{base}..{head}") == 0
    rid = f"range-{base[:12]}-{head[:12]}"
    assert seen["rid"] == rid
    assert "change a" in seen["text"] and "+two" in seen["text"]
    assert "MODULE.bazel.lock" not in seen["text"].split("===== THE DIFF =====")[1]
    report = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=repo,
                                 capture_output=True, text=True, check=True).stdout.strip()) / "fsla-review" / f"{rid}.json"
    assert json.loads(report.read_text())["summary"] == "fine"


def test_an_empty_range_is_nothing_to_review(repo, monkeypatch, capsys):
    base = git("rev-parse", "HEAD")
    head = commit("MODULE.bazel.lock", "{}\n", "only the lock")
    monkeypatch.setattr(review_gate, "review", lambda *a: pytest.fail("reviewed an empty diff"))
    assert run(monkeypatch, "--range", f"{base}..{head}") == 0
    assert "nothing to review" in capsys.readouterr().out
