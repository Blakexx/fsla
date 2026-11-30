#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE REVIEW GATE: a commit, a branch's range or the staged diff reviewed by an LLM against the repository's standards
-- docs/CONSTITUTION.md and docs/KERNEL_STANDARDS.md -- every finding citing the rule it breaks and the changed line it
breaks it at. A review runs after its commit and never slows one; a landed review's `block` finding on one of the
branch's own commits refuses the NEXT commit until its message answers it, and one on a commit the default branch holds
is an open item that refuses nothing (`--unanswered`, run by tools/git-hooks/commit-msg; Blake, 2026-11-17 and
2026-11-29); a push to the default branch takes every pushed commit's review landed and its blocks answered (`--push`,
run by tools/git-hooks/pre-push).

    bazel run //tools:review_gate                                    # HEAD
    bazel run //tools:review_gate -- 4d9a3210                        # one commit
    bazel run //tools:review_gate -- --range origin/carry-k5..HEAD   # a branch: the local review in place of a PR
    bazel run //tools:review_gate -- --staged                        # what is staged
    bazel run //tools:review_gate -- --show 5                        # the last five reports
    bazel run //tools:review_gate -- --open                          # every open block, the branch's and the default's
    bazel run //tools:review_gate -- HEAD                            # what tools/git-hooks/post-commit runs, detached

The reviewer is `claude -p` (Opus by default, `--model`) in the checkout, its tools read-only (Read, Grep, Glob), its
output a fixed schema. A report is cached by everything it read (the standards, the message, the diff, the model, the
prompt's version) and kept in the git common dir (`fsla-review/`), shared by every worktree, and found by the commit's
sha or by its patch id, so a rebased commit keeps its review. Docs: docs/internals/tools/review_gate.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STANDARDS = ("docs/CONSTITUTION.md", "docs/KERNEL_STANDARDS.md")
#: the rules table: each rule's mechanism, the `review` rows being the rules only this review enforces
RULES = "docs/rules.json"
#: generated or recorded bytes a review reads nothing in, and a commit's change (its patch id) counts nothing of: the
#: resolved locks, which a rebase onto a moved default branch re-resolves while the commit's own change stays (the
#: measurement records are the data repository's, never this tree's)
EXCLUDED = ("docs/references.lock.json", "MODULE.bazel.lock", "requirements.lock")
#: the most diff a prompt carries inline; past it the reviewer reads the files the stat names
DIFF_LIMIT = 200_000
#: bump when the instructions change, so no cached report outlives them
PROMPT_VERSION = 4
SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "rule": {"type": "string"},
                    "file": {"type": "string"},
                    "line": {"type": "integer"},
                    "severity": {"type": "string", "enum": ["block", "warn"]},
                    "claim": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["rule", "file", "line", "severity", "claim", "evidence"],
            },
        },
    },
    "required": ["summary", "findings"],
}
INSTRUCTIONS = """You review a change to the FSLA repository against its standards: the CONSTITUTION (Blake's standing
rulings) and KERNEL_STANDARDS (the laws), both given in full below, then the change's message(s) and diff.

Report ONLY a violation of a specific rule you can cite by its section (e.g. "KERNEL_STANDARDS section 20",
"CONSTITUTION R10") at a specific changed line, with the evidence quoted from the diff or the file. Read the touched
files, their mirror pages under docs/internals/ and anything else in the checkout you need (Read, Grep, Glob) before
asserting; a claim you did not check is not a finding. Severity "block": a clear violation of a constitution rule or a
law as written. "warn": a likely one, or a law's letter met and its stated purpose missed. No style preferences, no
suggestions the standards do not require, no restating what the change does. A change that breaks nothing returns an
empty list. The summary is one or two sentences: what was reviewed and the verdict.

WHAT THE CHANGE MAKES OBSOLETE (the CONSTITUTION's ONE FORM PER MECHANISM and INTERFACE FIRST): for each mechanism the
change adds or replaces, search the checkout for what else does that job or fed the old one, and report what it left
behind -- a second path doing the new mechanism's job (a parallel lookup, a duplicate table or switch); a field, flag,
option or table whose consumers the change removed or replaced, or whose only reader is now a check of itself; a
decision still computed that nothing acts on; a guard or refusal made unreachable; docs, comments or tests
still stating the replaced form. A name with no reader at all is the lints' to catch; this is the semantic case: code
still read, or still compiling, that the change made unneeded. Cite the rule and the changed line that obsoletes it.

THE DOCS' ALTITUDE (the CONSTITUTION's SELF-DOCUMENTING CODE and THE REPO IS ONE ATOMIC DESIGN): a doc passage the change
adds or edits states why a piece exists and how it connects to the rest; one that restates what the code does, step by
step, belongs to the code and is a warn. A passage that points outside the repo for a rule, a design or a fact (a log,
a plan, a tracker) is a block; another project's design cited as the reason ours differs is not.
"""


def git(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, input=stdin, check=True, capture_output=True, text=True).stdout


def resolved(ref: str) -> str | None:
    """`ref`'s commit, or None where the ref does not exist."""
    out = subprocess.run(["git", "rev-parse", "-q", "--verify", f"{ref}^{{commit}}"], cwd=ROOT, capture_output=True,
                         text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def store() -> Path:
    common = Path(git("rev-parse", "--git-common-dir").strip())
    out = (common if common.is_absolute() else ROOT / common) / "fsla-review"
    out.mkdir(parents=True, exist_ok=True)
    return out


def target(args) -> tuple[str, str, str]:
    """``(id, messages, diff)`` of what is reviewed."""
    if args.staged:
        diff = git("diff", "--cached", "--find-renames", *REVIEWED)
        return "staged-" + hashlib.sha256(diff.encode()).hexdigest()[:12], "(staged, not yet committed)", diff
    if args.range:
        a, b = args.range.split("..", 1)
        a, b = git("rev-parse", a).strip(), git("rev-parse", b or "HEAD").strip()
        return (f"range-{a[:12]}-{b[:12]}", git("log", "--format=%h %s%n%n%b", f"{a}..{b}"),
                git("diff", "--find-renames", a, b, *REVIEWED))
    sha = git("rev-parse", args.rev).strip()
    return sha, git("log", "-1", "--format=%B", sha), commit_diff(sha)


#: the paths a review reads: the tree less the excluded paths
REVIEWED = ("--", ".", *(f":(exclude){p}" for p in EXCLUDED))


def commit_diff(sha: str) -> str:
    """The diff a review of the commit reads; a commit whose diff is empty has nothing to review."""
    return git("show", "--format=", "--find-renames", sha, *REVIEWED)


def review_rules() -> str:
    """The `review` rows of the rules table, one line each: the rules no gate, tool or hook checks."""
    rows = json.loads((ROOT / RULES).read_text())["rules"]
    return "\n".join(f"- {row['id']}: {row['statement']}" for row in rows if row["mechanism"] == "review")


def prompt(messages: str, diff: str) -> str:
    parts = [INSTRUCTIONS]
    for name in STANDARDS:
        parts.append(f"===== {name} =====\n{(ROOT / name).read_text()}")
    parts.append(f"===== THE RULES ONLY THIS REVIEW ENFORCES ({RULES}, mechanism `review`: no gate, tool or hook checks "
                 f"them; the ids name the rows) =====\n{review_rules()}")
    parts.append(f"===== THE CHANGE'S MESSAGE(S) =====\n{messages}")
    if len(diff) > DIFF_LIMIT:
        parts.append(f"===== THE DIFF, its first {DIFF_LIMIT} of {len(diff)} bytes (read the rest from the files) =====\n"
                     + diff[:DIFF_LIMIT])
    else:
        parts.append(f"===== THE DIFF =====\n{diff}")
    return "\n\n".join(parts)


def review(rid: str, text: str, model: str) -> dict:
    key = hashlib.sha256(f"{PROMPT_VERSION}\n{model}\n{text}".encode()).hexdigest()[:20]
    cached = store() / "cache" / f"{key}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    t0 = time.time()
    proc = subprocess.run(
        ["claude", "-p", "--model", model, "--output-format", "json", "--json-schema", json.dumps(SCHEMA),
         "--tools", "Read", "Grep", "Glob", "--allowedTools", "Read", "Grep", "Glob", "--disable-slash-commands",
         "--no-session-persistence", "--strict-mcp-config",
         "Review the change given on standard input, following the instructions at its top."],
        cwd=ROOT, input=text, capture_output=True, text=True, timeout=1800)
    out = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
    report = {"id": rid, "model": model, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "seconds": round(time.time() - t0, 1), "cost_usd": out.get("total_cost_usd"),
              "ok": proc.returncode == 0 and not out.get("is_error", True) and out.get("structured_output") is not None,
              "error": None if proc.returncode == 0 else (proc.stderr or proc.stdout)[-2000:],
              **(out.get("structured_output") or {"summary": "", "findings": []})}
    if report["ok"]:
        cached.parent.mkdir(exist_ok=True)
        cached.write_text(json.dumps(report, indent=1))
    return report


#: an answer to a block finding, in a commit's message: the finding by its commit and its number among that report's blocks
TRAILER = re.compile(r"^Review-(?:Fix|Override): ([0-9a-f]{7,40}):(\d+) (?:\S+(?: \S+){2,})", re.M)
HOOK = "tools/git-hooks/commit-msg"


def patch_ids(shas: list[str]) -> dict[str, str]:
    """Each commit's `git patch-id --stable` of the REVIEWED paths (the generated locks left out) -- its change, whatever
    its parent and whatever a rebase re-resolved, so a rebased commit keeps its review -- remembered under the store's
    `change-of/` (a commit's change never changes); "" for a commit with no change or no longer in the repository. The
    one key of a review by change: the index, the commit hook's open blocks and the push refusal all read it."""
    memo = store() / "change-of"
    memo.mkdir(exist_ok=True)
    out = {sha: (memo / sha).read_text() for sha in shas if (memo / sha).exists()}
    todo = [sha for sha in shas if sha not in out]
    if todo:
        present = [line.split()[0] for line in git("cat-file", "--batch-check", stdin="\n".join(todo) + "\n").splitlines()
                   if line.split()[1:2] == ["commit"]]
        tree = git("diff-tree", "--stdin", "--root", "-p", "--no-color", *REVIEWED, stdin="\n".join(present) + "\n") if present else ""
        found = dict(reversed(line.split()) for line in git("patch-id", "--stable", stdin=tree).splitlines()) if tree else {}
        for sha in todo:
            out[sha] = found.get(sha, "")
            (memo / sha).write_text(out[sha])
    return out


MISSING = "<absent>"


def lock_entries(path: str, text: str) -> dict[str, str]:
    """A resolved lock's entries by key, each value its serialized content: a JSON lock's leaves by their path (the
    references' list by `doc -> target`), `requirements.lock`'s packages by name with their hashes."""
    if not text:
        return {}
    if path.endswith(".lock"):
        blocks: dict[str, str] = {}
        name = ""
        for line in text.splitlines():
            if line.strip() and not line[0].isspace() and not line.startswith("#"):
                name = re.split(r"[=<>~! ;]", line, maxsplit=1)[0]
            if name:
                blocks[name] = blocks.get(name, "") + line + "\n"
        return blocks
    out: dict[str, str] = {}

    def walk(key: str, node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{key}/{k}", v)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(f"{key}/{v['doc']} -> {v['target']}" if isinstance(v, dict) and {"doc", "target"} <= set(v)
                     else f"{key}/{i}", v)
        else:
            out[key] = json.dumps(node)

    walk("", json.loads(text))
    return out


def lock_delta(sha: str, reviewed: str) -> list[str]:
    """What `sha` set in the resolved locks that neither its parent nor the reviewed commit it inherits its review from
    holds, one line each: a NEW resolution or acceptance, a judgment the inherited review never saw. A rebase that
    only merged entries already reviewed (the default branch's, and the commit's own as reviewed) has none."""
    def at(rev: str, path: str) -> dict[str, str]:
        shown = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True)
        return lock_entries(path, shown.stdout if shown.returncode == 0 else "")

    out = []
    for path in EXCLUDED:
        mine, theirs, parent = at(sha, path), at(reviewed, path), at(f"{sha}~1", path)
        for key in sorted(set(mine) | set(theirs) | set(parent)):
            v = mine.get(key, MISSING)
            if v != theirs.get(key, MISSING) and v != parent.get(key, MISSING):
                out.append(f"{path} {key}: {parent.get(key, MISSING)[:200]!r} -> {v[:200]!r} "
                           f"(the reviewed commit had {theirs.get(key, MISSING)[:200]!r})")
    return out


def index(shas: list[str]) -> None:
    """The reviewed commits by their patch ids (the store's `change-id/<id>` names the commit reviewed)."""
    by_patch = store() / "change-id"
    by_patch.mkdir(exist_ok=True)
    for sha, pid in patch_ids(shas).items():
        if pid and not (by_patch / pid).exists():
            (by_patch / pid).write_text(sha)


def reports(shas: list[str]) -> dict[str, dict]:
    """The landed review of each commit that has one, by sha: its own, or -- for a commit with none -- that of the
    reviewed commit with its patch id (a rebase's, a cherry-pick's), whose sha the report's `reviewed` names: a finding
    and its answers follow the change, not the sha. A rebase that put a NEW resolution in a lock (`lock_delta`) inherits
    nothing: that delta is reviewed first (`review_delta`), the report then its own."""
    st = store()
    out = {sha: json.loads((st / f"{sha}.json").read_text()) for sha in shas if (st / f"{sha}.json").exists()}
    missing = [sha for sha in shas if sha not in out]
    if missing:
        index([p.stem for p in st.glob("*.json") if re.fullmatch(r"[0-9a-f]{40}", p.stem)])
        for sha, pid in patch_ids(missing).items():
            if pid and (named := st / "change-id" / pid).exists():
                reviewed = named.read_text().strip()
                if not lock_delta(sha, reviewed):
                    out[sha] = {**json.loads((st / f"{reviewed}.json").read_text()), "reviewed": reviewed}
    return out


def inherited(sha: str) -> str | None:
    """The reviewed commit with `sha`'s patch id, other than `sha`, whose review `sha` would inherit but for a lock delta."""
    st = store()
    index([p.stem for p in st.glob("*.json") if re.fullmatch(r"[0-9a-f]{40}", p.stem)])
    pid = patch_ids([sha])[sha]
    named = st / "change-id" / pid if pid else None
    return named.read_text().strip() if named and named.exists() and named.read_text().strip() != sha else None


def review_delta(sha: str, reviewed: str, delta: list[str], model: str) -> dict:
    """A rebase's review where its only unreviewed part is its lock delta: the reviewer reads the delta and the docs
    it touches, not the commit again; the reviewed commit's findings stand, the delta's added after them."""
    base = json.loads((store() / f"{reviewed}.json").read_text())
    text = (INSTRUCTIONS + "\nTHIS IS A REBASE: the commit's own change was reviewed already (its findings stand). Review "
            "ONLY the lock delta below -- each entry the rebase set that neither the default branch nor the reviewed "
            "commit held: a re-accepted reference (read its document against its target, whether the pinned sentence "
            "still holds) or a re-resolved version.\n\n===== THE LOCK DELTA =====\n" + "\n".join(delta)
            + f"\n\n===== THE CHANGE'S MESSAGE =====\n{git('log', '-1', '--format=%B', sha)}")
    extra = review(sha, text, model)
    return {**extra, "id": sha, "reviewed": reviewed, "ok": extra["ok"] and base.get("ok", False),
            "findings": base.get("findings", []) + extra.get("findings", [])}


def open_blocks(commits: list[tuple[str, str]], reports: dict[str, dict], message: str) -> list[tuple[str, int, dict]]:
    """The block findings nothing answers: `commits` newest first as (sha, message), `reports` the landed reviews by
    sha, `message` the commit being made. A finding is answered by a trailer in any message after its commit, naming
    the commit by its sha or by the sha its review was made of."""
    later, out = message, []
    for sha, body in commits:
        found = reports.get(sha) or {}
        names = {sha, found.get("reviewed") or sha}
        answered = {int(n) for s, n in TRAILER.findall(later) if any(name.startswith(s) for name in names)}
        blocks = [f for f in found.get("findings", []) if f["severity"] == "block"] if found.get("ok") else []
        out += [(sha, i, f) for i, f in enumerate(blocks, 1) if i not in answered]
        later += "\n" + body
    return out


def default_ref(remote: str = "origin") -> str | None:
    """The fetched default branch: `<remote>/HEAD`'s target, else the first of `<remote>/master` and `<remote>/main`
    that exists; None without one. Read as fetched: a commit asks the network nothing."""
    head = subprocess.run(["git", "symbolic-ref", "-q", "--short", f"refs/remotes/{remote}/HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()
    return next((ref for ref in [head, f"{remote}/master", f"{remote}/main"] if ref and resolved(ref)), None)


def log(*revisions: str) -> list[tuple[str, str]]:
    """The commits `revisions` name, newest first, as (sha, message)."""
    out = git("log", "--format=%H%x00%B%x01", *revisions, "--")
    return [tuple(c.strip("\n").split("\x00", 1)) for c in out.split("\x01") if c.strip()]


def unanswered(message: str) -> tuple[list[tuple[str, int, dict]], list[tuple[str, int, dict]]]:
    """The open blocks as (the branch's own, the default branch's), of the commits made since the commit hook entered
    the tree. The branch's own commits are those not on the fetched default branch (`origin/<default>..HEAD`): their
    blocks refuse the commit, a review binding its author's line of work. A block on a commit the default branch holds
    refuses no one's commit: it is an open item until a message answers it. Without a fetched default branch every
    commit is the branch's own."""
    born = git("log", "--diff-filter=A", "--format=%H", "--", HOOK).split()
    if not born:
        return [], []
    floor = [f"^{born[-1]}~1"] if resolved(f"{born[-1]}~1") else []
    ref = default_ref()
    own = log("HEAD", *floor, *([f"^{ref}"] if ref else []))
    landed = log(ref, *floor) if ref else []
    commits = own + landed
    found = open_blocks(commits, reports([sha for sha, _ in commits]),
                        "\n".join(ln for ln in message.splitlines() if not ln.startswith("#")))
    mine = {sha for sha, _ in own}
    return [b for b in found if b[0] in mine], [b for b in found if b[0] not in mine]


def push_refusals(remote: str, remote_ref: str, local_sha: str, remote_sha: str) -> list[str]:
    """Why a push may not update the remote's default branch, one line each (none for another branch): a pushed
    commit with a change and no landed review (its own or its patch id's), or a pushed commit's block that no pushed
    message answers. A remote with no fetched default branch (an empty one, a URL) has either name a default can have,
    `master` and `main`, checked. A new branch's pushed commits are those no remote's fetched default branch holds: a
    commit a default branch took was checked when it was pushed there (a commit on any other branch was not)."""
    ref = default_ref(remote)
    defaults = [f"refs/heads/{ref.split('/', 1)[1]}"] if ref else ["refs/heads/master", "refs/heads/main"]
    if set(local_sha) == {"0"} or remote_ref not in defaults:
        return []
    landed_defaults = [f"^{r}" for name in git("remote").split() if (r := default_ref(name))]
    commits = log(local_sha, *(landed_defaults if set(remote_sha) == {"0"} else [f"^{remote_sha}"]))
    landed = reports([sha for sha, _ in commits])
    out = [f"UNREVIEWED {sha[:10]}: {'its review failed' if sha in landed else 'no landed review'} -- "
           f"`bazel run //tools:review_gate -- {sha[:10]}`, then answer its blocks"
           for sha, _ in commits if not landed.get(sha, {}).get("ok") and commit_diff(sha).strip()]
    return out + [finding("BLOCK", sha, n, f) for sha, n, f in open_blocks(commits, landed, "")]


def finding(kind: str, sha: str, n: int, f: dict) -> str:
    """One open block, by the `<sha>:<n>` its answer names."""
    return f"{kind} {sha[:10]}:{n} {f['rule'][:80]} -- {f['file']}:{f['line']}: {f['claim'][:300]}"


def render(report: dict) -> str:
    head = (f"review {report['id'][:12]} ({report['model']}, {report['seconds']} s, ${report.get('cost_usd') or 0:.2f})"
            f": {'' if report['ok'] else 'FAILED -- '}{report.get('summary', '')}")
    lines = [head]
    for f in sorted(report.get("findings", []), key=lambda f: f["severity"] != "block"):
        lines.append(f"  {f['severity'].upper():5s} {f['rule']} -- {f['file']}:{f['line']}: {f['claim']}")
        lines.append(f"        evidence: {f['evidence'][:300]}")
    if report.get("error"):
        lines.append(f"  error: {report['error'][-500:]}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rev", nargs="?", default="HEAD")
    ap.add_argument("--range")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--show", type=int, metavar="N")
    ap.add_argument("--unanswered", metavar="MESSAGE_FILE",
                    help="refuse while a block on the branch's own commits is unanswered; warn of the default branch's")
    ap.add_argument("--open", action="store_true", help="list every open block, the branch's own and the default's")
    ap.add_argument("--push", nargs=4, metavar=("REMOTE", "REMOTE_REF", "LOCAL_SHA", "REMOTE_SHA"),
                    help="refuse a push to the default branch of an unreviewed commit or an unanswered block")
    args = ap.parse_args()

    if args.push is not None:
        refused = push_refusals(*args.push)
        for text in refused:
            print(text)
        if refused:
            print(f"review gate: refusing the push to {args.push[1]} -- every pushed commit's review landed and each of "
                  "its blocks answered by a pushed message (docs/internals/tools/review_gate.md#pushing)")
        return 1 if refused else 0
    if args.unanswered is not None or args.open:
        own, landed = unanswered(Path(args.unanswered).read_text() if args.unanswered else "")
        for sha, n, f in landed:
            print(finding("WARN ", sha, n, f))
        if landed:
            print(f"review gate: {len(landed)} block(s) above sit on {default_ref()} and refuse nothing -- each is open "
                  "until a commit's trailer answers it; track each as a task until then")
        for sha, n, f in own:
            print(finding("BLOCK", sha, n, f))
        if own and args.unanswered:
            print("review gate: refusing -- answer each BLOCK above in this commit's message, one trailer each: "
                  "`Review-Fix: <sha>:<n> <what the fix is>` or `Review-Override: <sha>:<n> <the rule and why the "
                  "finding is wrong>` (docs/internals/tools/review_gate.md#blocking)")
        return 1 if own and args.unanswered else 0
    if args.show is not None:
        reports = sorted(store().glob("*.json"), key=lambda p: p.stat().st_mtime)[-args.show:]
        for p in reports:
            print(render(json.loads(p.read_text())))
        return 0
    rid, messages, diff = target(args)
    if not (args.staged or args.range) and (prior := inherited(rid)) and (delta := lock_delta(rid, prior)):
        report = review_delta(rid, prior, delta, args.model)
        (store() / f"{rid}.json").write_text(json.dumps(report, indent=1))
        print(render(report))
        return 0
    if not diff.strip():
        print(f"review {rid[:12]}: nothing to review")
        return 0
    report = review(rid, prompt(messages, diff), args.model)
    (store() / f"{rid}.json").write_text(json.dumps(report, indent=1))
    if not (args.staged or args.range):
        index([rid])
    print(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
