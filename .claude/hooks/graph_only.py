#!/usr/bin/env python3
"""Refuse a Bash command that runs a toolchain or install command by hand in a checkout; the build graph runs them
(Blake, 2026-11-21, "what runs outside the graph moves into it"): `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `ncu`, `nsys`,
`compute-sanitizer`, `cmake`, `make`, `ninja`, and `pip install` (also `uv pip install`, `python -m pip install`), as a command
word, by name or by a path ending in one; and `git worktree add|remove`, which the machine's worktree tool does under its cap
(Blake, 2026-11-27); and a cargo build (`cargo build`, `test`, `bench`, `check`, `clippy`, `run`, `doc`, `install`,
`nextest`), heavy work that is no Bazel action, which runs inside the build's slice through fsla-devtools' `bazel
--heavy` (on 2026-11-30 a cargo test build of the NativeLink fork beside the machine's Bazel servers filled its
memory and swap, the router's start hung and every build failed for ~5 minutes; the fork builds outside Bazel). A word
inside a quoted string, a heredoc body or an argument (`git log | grep nvcc`,
`echo "nvcc is a compiler"`) is text, not a command, and a `bazel` command passes whatever its arguments (`bazel run
//measure/lab:x.lab -- sass`). The refusal names the target that does it. Override: `GRAPH_OVERRIDE="<why>"` in the command.
Fired by the repo's dispatcher (`.claude/hooks/repo_hooks.py`); docs: docs/internals/tools/lint.md#action-hooks."""
import json
import re
import sys

#: heredoc bodies are text, not commands
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2(?=\s|$)", re.S)
OVERRIDE = re.compile(r"\bGRAPH_OVERRIDE=\S")
#: a toolchain command word and the graph target that runs it
TOOLS = {
    "nvcc": "`bazel run //:library` (the shipped build; `--//:archs=<arch>` for one architecture) or, for an experiment, "
            "`bazel build //measure/lab:<name>` (its row: `bazel build //measure/lab:<name>.store`)",
    "ptxas": "`bazel run //measure/lab:<name>.lab -- sass` or `bazel build //csrc/fsla:<unit>_sass` (a unit's SASS as text)",
    "cuobjdump": "`bazel run //measure/lab:<name>.lab -- sass [REGEX] [--full]`, `bazel build //csrc/fsla:<unit>_sass` (a unit's SASS as text) "
                 "or `bazel build //:static_manifest` (the library's, every rule's count at every kernel)",
    "nvdisasm": "`bazel run //measure/lab:<name>.lab -- sass [REGEX] [--full]`, `bazel build //csrc/fsla:<unit>_sass` (a unit's SASS as text) "
                 "or `bazel build //:static_manifest` (the library's, every rule's count at every kernel)",
    "ncu": "`bazel build //measure/lab:<name>.counters.store --//measure/lab:metrics=M` (a lab row, a device action)",
    "nsys": "`bazel build //measure/lab:<name>.store` (a lab row, a device action) or `bazel build //measure:session_entmax` (a declared timing)",
    "compute-sanitizer": "`bazel test //tests:sanitizer` (the sanitizer lane, which passes the pinned toolkit's own)",
    "cmake": "`bazel run //:library` (the graph builds the extension)",
    "make": "`bazel run //:library` (the graph builds the extension)",
    "ninja": "`bazel run //:library` (the graph builds the extension)",
}
PIP = "`bazel run //:dev_env` (this checkout's venv, synced from `requirements.lock`)"
WORKTREE = ("`bazel --worktree add <path> <sha>` or `bazel --worktree remove [<path>]` (fsla-devtools' worktree tool, under the "
            "machine's cap on live worktrees; here `bazel run //:worktree -- <name> <sha>` also sets one up)")
CARGO = ("`bazel --heavy -C <its directory> -- cargo ...` (fsla-devtools' front door: the build's slice, the quiet lock "
         "shared, niced; its README.md#the-builds-limit)")
#: the cargo subcommands that compile, and cargo's options that take a value before the subcommand
CARGO_HEAVY = {"build", "b", "test", "t", "bench", "check", "c", "clippy", "run", "r", "doc", "d", "install", "nextest"}
CARGO_VALUED = {"-Z", "--config", "--color", "-C"}
#: words a command may carry before its own word
PREFIX = {"sudo", "env", "time", "nohup", "exec", "command", "nice", "stdbuf", "setsid"}


def commands(text: str) -> list[list[str]]:
    """Each simple command of a shell text as its words: quotes joined, an unquoted `&& || ; | & ( )` or newline ends one."""
    out, words, word, quote, started, i = [], [], "", "", False, 0

    def end_word() -> None:
        nonlocal word, started
        if started:
            words.append(word)
        word, started = "", False

    def end_command() -> None:
        nonlocal words
        end_word()
        if words:
            out.append(words)
        words = []

    while i < len(text):
        c = text[i]
        if quote:
            if c == quote:
                quote = ""
            elif c == "\\" and quote == '"' and i + 1 < len(text):
                i += 1
                word += text[i]
            else:
                word += c
        elif c in "'\"":
            quote, started = c, True
        elif c == "\\" and i + 1 < len(text):
            i += 1
            word, started = word + text[i], True
        elif c in " \t\r":
            end_word()
        elif c in "\n;|&()":
            end_command()
        else:
            word, started = word + c, True
        i += 1
    end_command()
    return out


def base(word: str) -> str:
    return word.rsplit("/", 1)[-1]


def pip_install(words: list[str]) -> bool:
    """`pip install`, `pip3 install`, `uv pip install`, `python -m pip install`, with any options between."""
    name = base(words[0])
    rest = [w for w in words[1:] if not w.startswith("-")]
    if re.fullmatch(r"pip[\d.]*", name):
        return rest[:1] == ["install"]
    if name == "uv":
        return rest[:2] == ["pip", "install"]
    if re.fullmatch(r"python[\d.]*", name) and "-m" in words:
        after = [w for w in words[words.index("-m") + 1:] if not w.startswith("-")]
        return after[:2] == ["pip", "install"]
    return False


def git_worktree(words: list[str]) -> bool:
    """`git worktree add` or `git worktree remove`, with git's own options (`-C DIR`, `-c k=v`) before the subcommand."""
    if base(words[0]) != "git":
        return False
    rest, i = [], 1
    while i < len(words):
        if words[i] in ("-C", "-c"):
            i += 2
            continue
        if not words[i].startswith("-"):
            rest.append(words[i])
        i += 1
    return rest[:1] == ["worktree"] and rest[1:2] in (["add"], ["remove"])


def cargo_build(words: list[str]) -> str | None:
    """A cargo command's subcommand where it compiles: its first word after the toolchain (`+nightly`) and cargo's own
    options; a `systemd-run` into the build's slice is the slice's, and one outside it is looked through."""
    if base(words[0]) == "systemd-run":
        if "--slice=fsla-build.slice" in words or "--" not in words:
            return None
        words = words[words.index("--") + 1:]
    if not words or base(words[0]) != "cargo":
        return None
    i = 1
    while i < len(words):
        w = words[i]
        if w in CARGO_VALUED:
            i += 2
        elif w.startswith(("+", "-")):
            i += 1
        else:
            return w if w in CARGO_HEAVY else None
    return None


def problem(command: str) -> str:
    """The redirect for the first toolchain or install command the text runs, or an empty string."""
    for words in commands(HEREDOC.sub(" ", command)):
        #: an assignment, a prefix word, and a prefix's own options and numbers (`nice -n 5`)
        while words and (re.fullmatch(r"\w+=.*|-\S*|\d+", words[0]) or base(words[0]) in PREFIX
                         or words[0] == "timeout"):
            words = words[2:] if words[0] == "timeout" and len(words) > 1 else words[1:]
        if not words:
            continue
        name = base(words[0])
        if name in ("bazel", "bazelisk"):
            continue
        if name in TOOLS:
            return f"`{name}` runs by hand; run {TOOLS[name]}"
        if pip_install(words):
            return f"an install by hand; run {PIP}"
        if git_worktree(words):
            return f"a worktree made or removed by hand, past the machine's cap; run {WORKTREE}"
        if sub := cargo_build(words):
            return f"`cargo {sub}` runs by hand, outside the build's slice; run {CARGO}"
    return ""


try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
command = (data.get("tool_input") or {}).get("command") or ""
if not OVERRIDE.search(command) and (why := problem(command)):
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": (
            f"The graph runs the toolchain, the installs and the worktrees, never a command typed in a checkout: {why}. A justified "
            "exception (a probe the graph has no target for): put `GRAPH_OVERRIDE=\"<why>\"` in the command."),
    }}))
sys.exit(0)
