# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A REVIEW'S BLOCK BINDS ITS AUTHOR'S LINE OF WORK (docs/internals/tools/review_gate.md#blocking): a block on one of
the branch's own commits (`origin/<default>..HEAD`) refuses the next commit, one on a commit the default branch holds
only warns, a rebased commit keeps its review by its patch id, an answer clears a block, and a push to the default
branch with an open block of its own is refused (#pushing). Each case is a throwaway repository whose reviews are
written by hand: no reviewer runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import review_gate  # noqa: E402


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository whose first commit adds the commit hook, `origin/master` at it, the review gate pointed at it."""
    for key, value in {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t",
                       "GIT_COMMITTER_NAME": "t", "GIT_AUTHOR_EMAIL": "", "GIT_COMMITTER_EMAIL": ""}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(review_gate, "ROOT", tmp_path)
    git("init", "-q", "-b", "master")
    git("remote", "add", "origin", str(tmp_path))
    commit(review_gate.HOOK, "hook", "the hook")
    land()
    return tmp_path


def git(*args: str) -> str:
    return review_gate.git(*args).strip()


def commit(path: str, text: str, message: str) -> str:
    file = review_gate.ROOT / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text)
    git("add", path)
    git("commit", "-q", "-m", message)
    return git("rev-parse", "HEAD")


def land() -> None:
    """`origin/master` at HEAD, as a fetch after a push leaves it."""
    git("update-ref", "refs/remotes/origin/master", "HEAD")


def reviewed(sha: str, blocks: int = 0) -> None:
    """A landed review of `sha` with `blocks` block findings, stored and indexed as the review's run does."""
    findings = [{"rule": "R1", "file": "f", "line": i, "severity": "block", "claim": f"claim {i}", "evidence": "e"}
                for i in range(1, blocks + 1)]
    report = {"id": sha, "model": "m", "utc": "", "seconds": 0, "ok": True, "summary": "", "findings": findings}
    (review_gate.store() / f"{sha}.json").write_text(json.dumps(report))
    review_gate.index([sha])


def gate(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["review_gate", *args])
    return review_gate.main()


def test_a_block_on_the_branch_s_own_commit_refuses_the_commit(repo, monkeypatch, capsys):
    own = commit("a", "1\n", "own work")
    reviewed(own, blocks=1)
    mine, landed = review_gate.unanswered("next")
    assert [(sha, n) for sha, n, _ in mine] == [(own, 1)] and landed == []
    (repo / "msg").write_text("next\n")
    assert gate(monkeypatch, "--unanswered", str(repo / "msg")) == 1
    out = capsys.readouterr().out
    assert f"BLOCK {own[:10]}:1" in out and "refusing" in out


def test_a_block_on_the_default_branch_warns_and_refuses_nothing(repo, monkeypatch, capsys):
    on_master = commit("a", "1\n", "landed work")
    reviewed(on_master, blocks=1)
    land()
    reviewed(commit("b", "1\n", "own work"))
    mine, landed = review_gate.unanswered("next")
    assert mine == [] and [(sha, n) for sha, n, _ in landed] == [(on_master, 1)]
    (repo / "msg").write_text("next\n")
    assert gate(monkeypatch, "--unanswered", str(repo / "msg")) == 0
    out = capsys.readouterr().out
    assert f"WARN  {on_master[:10]}:1" in out and "refuse nothing" in out and "refusing" not in out
    #: the listing names it too
    assert gate(monkeypatch, "--open") == 0 and f"{on_master[:10]}:1" in capsys.readouterr().out


def test_a_rebased_commit_keeps_its_finding_and_either_sha_answers_it(repo):
    base = git("rev-parse", "HEAD")
    git("checkout", "-q", "-b", "work")
    old = commit("a", "1\n", "own work")
    reviewed(old, blocks=1)
    git("checkout", "-q", "master")
    commit("b", "1\n", "someone else's work")
    land()
    git("checkout", "-q", "work")
    git("rebase", "-q", "master")
    new = git("rev-parse", "HEAD")
    assert new != old and git("merge-base", "HEAD", "origin/master") != base
    mine, _ = review_gate.unanswered("next")
    assert [(sha, n, f["claim"]) for sha, n, f in mine] == [(new, 1, "claim 1")]
    assert review_gate.unanswered(f"Review-Fix: {old[:10]}:1 the fix is here")[0] == []
    assert review_gate.unanswered(f"Review-Fix: {new[:10]}:1 the fix is here")[0] == []


def test_an_answered_block_clears(repo):
    own = commit("a", "1\n", "own work")
    reviewed(own, blocks=2)
    assert [n for _, n, _ in review_gate.unanswered(f"Review-Fix: {own[:10]}:1 the fix is here")[0]] == [2]
    #: an answer in a later commit's message holds for every commit after it
    reviewed(commit("a", "2\n", f"the fix\n\nReview-Fix: {own[:10]}:1 the fix is here\n"
                                f"Review-Override: {own[:10]}:2 rule R1 does not apply here"))
    assert review_gate.unanswered("next") == ([], [])


def test_a_push_to_the_default_branch_with_an_open_block_of_its_own_is_refused(repo, monkeypatch, capsys):
    base = git("rev-parse", "HEAD")
    own = commit("a", "1\n", "own work")
    reviewed(own, blocks=1)
    later = commit("b", "1\n", "more work")
    reviewed(later)
    refused = review_gate.push_refusals("origin", "refs/heads/master", later, base)
    assert refused == [f"BLOCK {own[:10]}:1 R1 -- f:1: claim 1"]
    assert gate(monkeypatch, "--push", "origin", "refs/heads/master", later, base) == 1
    assert "refusing the push" in capsys.readouterr().out
    #: another branch is not the default's: the review check refuses nothing there
    assert review_gate.push_refusals("origin", "refs/heads/work", later, base) == []
    #: a pushed commit with no landed review is refused; its review landed and its block answered, the push goes
    fix = commit("a", "2\n", f"the fix\n\nReview-Fix: {own[:10]}:1 the fix is here")
    assert [r.split(":")[0] for r in review_gate.push_refusals("origin", "refs/heads/master", fix, base)] == [
        f"UNREVIEWED {fix[:10]}"]
    reviewed(fix)
    assert review_gate.push_refusals("origin", "refs/heads/master", fix, base) == []
    #: a remote with no fetched default branch (an empty mirror): `master` and `main` are checked, another branch is
    #: not, and a commit a remote's default branch holds is not pushed anew -- but one on another remote branch is
    zero = "0" * 40
    assert review_gate.push_refusals("mirror", "refs/heads/master", fix, zero) == []
    unreviewed = commit("a", "3\n", "unreviewed work")
    assert review_gate.push_refusals("mirror", "refs/heads/work", unreviewed, zero) == []
    git("update-ref", "refs/remotes/origin/work", unreviewed)
    assert review_gate.push_refusals("mirror", "refs/heads/main", unreviewed, zero)[0].startswith(
        f"UNREVIEWED {unreviewed[:10]}")


def lock_text(lock: str, version: str) -> str:
    """A lock file's text with one entry at `version`, in the lock's own format."""
    return f"pkg=={version} \\\n    --hash=sha256:{version}\n" if lock.endswith(".lock") else json.dumps({"entry": version}) + "\n"


def rebased_onto_a_moved_master(lock: str, resolved: str | None) -> tuple[str, str]:
    """A commit of `a` and a lock entry at `old`, rebased onto a master that moved the entry to `new`; the rebase keeps
    master's entry (`resolved` None), or sets `resolved` (a re-resolution). (the old sha, the new)."""
    git("checkout", "-q", "-b", "work")
    commit(lock, lock_text(lock, "old"), "own work")
    old = commit("a", "1\n", "own work")
    reviewed(old, blocks=1)
    git("checkout", "-q", "master")
    commit(lock, lock_text(lock, "new"), "master moves the lock")
    land()
    git("checkout", "-q", "work")
    git("rebase", "-q", "-X", "ours", "master")
    if resolved is not None:
        (review_gate.ROOT / lock).write_text(lock_text(lock, resolved))
        git("add", lock)
        git("commit", "-q", "--amend", "--no-edit")
    return old, git("rev-parse", "HEAD")


LOCKS = ["MODULE.bazel.lock", "docs/references.lock.json", "requirements.lock"]


@pytest.mark.parametrize("lock", LOCKS)
def test_a_rebase_that_only_merges_reviewed_lock_entries_keeps_its_review(repo, lock):
    old, new = rebased_onto_a_moved_master(lock, None)
    assert new != old and review_gate.lock_delta(new, old) == []
    assert [(sha, n) for sha, n, _ in review_gate.unanswered("next")[0]] == [(new, 1)]
    assert review_gate.unanswered(f"Review-Fix: {old[:10]}:1 the fix is here")[0] == []


@pytest.mark.parametrize("lock", LOCKS)
def test_a_rebase_that_re_resolves_a_lock_entry_is_reviewed_on_the_delta_alone(repo, lock, monkeypatch):
    old, new = rebased_onto_a_moved_master(lock, "third")
    delta = review_gate.lock_delta(new, old)
    assert len(delta) == 1 and "third" in delta[0]
    assert review_gate.reports([new]) == {}
    asked = []
    finding = {"rule": "R2", "file": lock, "line": 1, "severity": "block", "claim": "stale", "evidence": "e"}

    def fake(rid, text, model):
        asked.append(text)
        return {"id": rid, "ok": True, "findings": [finding], "summary": ""}

    monkeypatch.setattr(review_gate, "review", fake)
    report = review_gate.review_delta(new, old, delta, "m")
    (review_gate.store() / f"{new}.json").write_text(json.dumps(report))
    assert delta[0] in asked[0] and "THE DIFF" not in asked[0]
    assert [f["claim"] for f in review_gate.reports([new])[new]["findings"]] == ["claim 1", "stale"]
    assert review_gate.reports([new])[new]["reviewed"] == old


def test_a_rebase_that_changes_the_code_is_not_the_same_review(repo):
    old, new = rebased_onto_a_moved_master("MODULE.bazel.lock", None)
    (review_gate.ROOT / "a").write_text("2\n")
    git("add", "a")
    git("commit", "-q", "--amend", "--no-edit")
    assert review_gate.unanswered("next")[0] == []
    assert review_gate.reports([git("rev-parse", "HEAD")]) == {}
