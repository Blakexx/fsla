#!/usr/bin/env python3
"""THE FRONT DOOR STUB, every FSLA repository's `bazel/bazel`, a copy of this file: bazelisk runs it (the wrapper the
repository's `.bazeliskrc` names) in place of the Bazel it downloaded, and it runs fsla-devtools' front door
(`fsla_devtools.graph.front_door`) for its checkout from THE fsla-devtools COMMIT THE CHECKOUT PINS -- its
`MODULE.bazel`'s `git_override` of `fsla_devtools` -- checked out once a commit under the machine's build cache
(`host.build_cache`'s `devtools/<commit>`: a shallow fetch of the pin's remote, its files read-only), so a checkout runs
the devtools its lock was written against and a move of fsla-devtools' master changes no other repository's graph. The
dev config's `workspace.devtools` is the explicit override, for developing fsla-devtools itself: the checkout it names
(a worktree of fsla-devtools) runs instead, and the front door hands that checkout to the graph as the module. In
fsla-devtools itself the checkout runs its own front door and nothing overrides it.

`--tripwire ARGS` runs fsla_devtools.tripwire (the hooks') from the same checkout; `python3 bazel/bazel --bootstrap`,
before `bazel` exists, is the machine's one step outside the graph (`fsla_devtools.pinned`). Standard library only: it
runs before any environment exists."""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # the front door runs from the checkout: it leaves no bytecode there
ROOT = Path(__file__).resolve().parents[1]
#: the dev config's directory and the build cache's default, as fsla_devtools.config has them (POINTER, host.build_cache)
POINTER = "FSLA_DEV_CONFIG"
BUILD_CACHE = "~/.cache/fsla/build"
#: a `git_override(...)` call of a module file, as the Starlark layout writes one: its closing paren on a line of its own
OVERRIDE = re.compile(r"^git_override\((?P<body>.*?)^\)", re.DOTALL | re.MULTILINE)


def section(name: str) -> dict:
    """The dev config's section `name` (`<dir>/<name>.json`), or {} where the machine has no file for it."""
    pointer = os.environ.get(POINTER)
    path = (Path(pointer).expanduser() if pointer else Path.home() / ".config" / "fsla") / f"{name}.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def is_devtools(root: Path) -> bool:
    """Whether the checkout at `root` is fsla-devtools itself (its module file declares the module)."""
    module = root / "MODULE.bazel"
    return module.is_file() and re.search(r'^module\(\s*name\s*=\s*"fsla_devtools"', module.read_text(), re.M) is not None


def pin(root: Path) -> tuple[str, str]:
    """(commit, remote): the checkout's pin of fsla-devtools, its module file's `git_override` of `fsla_devtools`."""
    module = root / "MODULE.bazel"
    for call in OVERRIDE.finditer(module.read_text() if module.is_file() else ""):
        body = "\n".join(line.split("#", 1)[0] for line in call.group("body").splitlines())
        if re.search(r'\bmodule_name\s*=\s*"fsla_devtools"', body):
            commit, remote = re.search(r'\bcommit\s*=\s*"([0-9a-f]{40})"', body), re.search(r'\bremote\s*=\s*"([^"]+)"', body)
            if commit and remote:
                return commit.group(1), remote.group(1)
    raise SystemExit(f"bazel/bazel: {module} pins no fsla-devtools commit (a `git_override` of `fsla_devtools` naming "
                     "its commit in full and its remote), so there is no front door to run")


def _git(cwd: Path, *args: str) -> str:
    """git in `cwd`, never in the repository a git hook's environment names (a commit gate runs this stub inside the
    checkout's hook, whose GIT_DIR and GIT_INDEX_FILE would make every command here that repository's)."""
    local = subprocess.run(["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True, check=True)
    env = {k: v for k, v in os.environ.items() if k not in local.stdout.split()}
    done = subprocess.run(["git", "-C", str(cwd), *args], env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"bazel/bazel: `git {' '.join(args)}` in {cwd} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def checkout(commit: str, remote: str) -> Path:
    """The commit's checkout under the build cache (`devtools/<commit>`), fetched once: made whole under a lock beside it
    (two fetches of one commit wait on each other), then its files made read-only and its `.complete` mark written; a
    checkout with no mark is a fetch that died, made again."""
    cache = Path(section("host").get("build_cache") or BUILD_CACHE).expanduser() / "devtools"
    tree, done = cache / commit, cache / f"{commit}.complete"
    if done.is_file():
        return tree
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / f"{commit}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not done.is_file():
            print(f"bazel/bazel: fetching fsla-devtools {commit[:12]} (this checkout's pin) into {tree}", file=sys.stderr)
            shutil.rmtree(tree, ignore_errors=True)
            tree.mkdir()
            _git(tree, "init", "-q")
            _git(tree, "fetch", "-q", "--depth", "1", remote, commit)
            _git(tree, "checkout", "-q", "--detach", "FETCH_HEAD")
            if _git(tree, "rev-parse", "HEAD") != commit:
                raise SystemExit(f"bazel/bazel: {remote} served another commit for {commit}")
            for folder, folders, files in os.walk(tree):
                if Path(folder) == tree:
                    folders.remove(".git")
                for name in files:
                    path = Path(folder) / name
                    if not path.is_symlink():
                        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            done.touch()
    return tree


def devtools(root: Path = ROOT) -> Path:
    """The fsla-devtools checkout the front door of the checkout at `root` runs from: fsla-devtools' own in itself, else
    the dev config's `workspace.devtools` where it names one (the override), else the pinned commit's (`checkout`)."""
    if is_devtools(root):
        return root
    override = section("workspace").get("devtools")
    if override:
        path = Path(override).expanduser()
        if not (path / "fsla_devtools" / "graph" / "front_door.py").is_file():
            raise SystemExit(f"bazel/bazel: workspace.devtools names {path}, which is no fsla-devtools checkout")
        return path
    return checkout(*pin(root))


if __name__ == "__main__":
    sys.path.insert(0, str(devtools()))
    if sys.argv[1:2] == ["--tripwire"]:  # the hooks' content checks (fsla_devtools.tripwire), from the same checkout
        from fsla_devtools import tripwire

        sys.exit(tripwire.main(sys.argv[2:]))
    from fsla_devtools.graph import front_door

    sys.exit(front_door.main(sys.argv[1:], ROOT))
