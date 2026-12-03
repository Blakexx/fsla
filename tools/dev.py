#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DEV ENVIRONMENT (docs/rules/structure/self-contained.md): the commands that set up, check and describe a machine, each
run as the graph's target of the same name (`bazel/defs.bzl`'s `dev_run`), its arguments after `--`:

    python3 bazel/bazel --bootstrap              # the one step outside the graph: the pinned bazelisk and `bazel`
    bazel run //:init [-- --force]               # write this machine's dev config, install the pinned tools, wire hooks and
    the action-hook dispatcher bazel run //:check                           # every value, tool, pin, lock and the build's
    limit this tree depends on; exit 1 on a red bazel run //:dev_slice                       # under machine.build_limit
    "machine": the build's slice, written, reloaded, started bazel run //:show                            # every resolved
    setting and the file it came from bazel run //:get -- <section.key>            # one value, for a person or a shell bazel
    run //:clock -- --mhz 1665             # lock this host's SM clock once, prove the round trip, record it bazel run
    //:dev_env                         # this checkout's venv over the graph's environment, its hooks' venv bazel run
    //:worktree -- <name> <sha>        # a worktree under the machine's cap, its venv and gate, its extension

The settings live in the dev config directory (`tools/dev_config.py`). Docs: docs/guides/tools/dev.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_config  # noqa: E402 -- path insert must precede this import
from fsla_devtools import pinned  # noqa: E402 -- importable once dev_config is
from fsla_devtools.config import OWNERS, SPLIT_DIR  # noqa: E402
from toolchains import BUILT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
#: THE DEVELOPER'S TOOLS outside the graph's environment: a developer's commands, each a pinned release in its own
#: versioned folder under `machine.tools_dir` (fsla-devtools' `pinned.installed`), linked into every checkout's venv
#: (`dev-env`)
#: and found by its pin, never recorded as a machine key -- see docs/guides/setup.md#the-tools
DEV_TOOLS = ("nsight_systems",)
#: THE CUDA TOOLKIT is the graph's (`@cuda_tools`, read by `dev_config.cuda_home`); init fetches none. Its pin is the graph's
#: (fsla-devtools' `pins/cuda_toolkit_pin.json`), which `check` holds the graph's nvcc to -- see docs/guides/setup.md#the-tools
TOOLKIT = "cuda_toolkit"


def _write_section(section: str, values: dict, force: bool) -> None:
    """Merge `values` into the section's file: keys already there are kept unless `force`."""
    #: the machine's own files are one a reader, in `readers/` (fsla-devtools' `config.OWNERS`)
    path = dev_config.directory() / (f"{SPLIT_DIR}/" if section in OWNERS else "") / f"{section}.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged.update({k: v for k, v in values.items() if force or k not in merged})
    if not merged:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=1, sort_keys=True) + "\n")
    dev_config.reload()
    print(f"wrote {path}")


def site_packages(venv: Path) -> Path:
    """A venv's own site-packages, as its interpreter reports it: the Python running this tool may be another version."""
    out = subprocess.run([str(venv / "bin" / "python"), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                         capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"{venv}: no interpreter answers for its site-packages ({out.stderr.strip()[-200:]})")
    return Path(out.stdout.strip())


#: the one-line `.pth` that makes fsla-devtools' `fsla_devtools` importable in a checkout's venv (the store's code among
#: it, `fsla_devtools.results`; the store's data repository is data, which nothing imports), naming `devtools(checkout)`
DEVTOOLS_PTH = "fsla_devtools.pth"


def devtools(checkout: Path) -> Path:
    """The fsla-devtools checkout the front door of `checkout` runs (`bazel/front_door.py`'s `devtools`, read from this
    tree's stub): the commit `checkout`'s MODULE.bazel pins, checked out once under the build cache (fetched here on its
    first use) -- or the dev config's `workspace.devtools` where one is set, the override for developing fsla-devtools.
    So a venv imports the devtools its checkout's graph runs, never a shared checkout that moves under it."""
    spec = importlib.util.spec_from_file_location("fsla_front_door_stub", ROOT / "bazel" / "front_door.py")
    stub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stub)
    return stub.devtools(Path(checkout))


def link_packages() -> list[Path]:
    """`fsla_devtools` importable from every interpreter that runs here, by the `DEVTOOLS_PTH` `.pth` file naming each
    checkout's own devtools (`devtools`) in that checkout's own venv (`checkout_venv`: it names the environment as a
    plain path, which reads none of its .pth files). Never the machine's own python: nothing here runs from it."""
    sites = []
    for checkout in _worktrees():
        venv = checkout_venv(checkout)
        if venv is None:
            continue
        site = site_packages(venv)
        site.mkdir(parents=True, exist_ok=True)
        (site / DEVTOOLS_PTH).write_text(f"{devtools(checkout)}\n")
        sites.append(site)
    return sites


def wire_hooks(checkout: Path) -> None:
    """The commit hooks as a property of the checkout: `core.hooksPath` set per worktree to the tracked hooks (the
    content checks), and `fsla.venv` naming the checkout's own venv, which the graph's
    dev runs read, so no tool reaches the host's python. Refuses a checkout with no venv of its own."""
    venv = checkout_venv(checkout)
    if venv is None:
        raise SystemExit(f"{checkout} has no venv of its own: bazel run //:dev_env in it")
    subprocess.run(["git", "-C", str(checkout), "config", "extensions.worktreeConfig", "true"], check=True)
    subprocess.run(["git", "-C", str(checkout), "config", "--worktree", "core.hooksPath", "tools/git-hooks"], check=True)
    subprocess.run(["git", "-C", str(checkout), "config", "--worktree", "fsla.venv", str(venv)], check=True)


#: the marker of a venv `dev-env` wrote: its `.pth` naming the graph's environment
ENV_PTH = "zz_fsla_env.pth"


def dev_venv(checkout: Path) -> Path:
    """The venv `dev-env` writes for a checkout: `venv-<checkout>` beside it."""
    return checkout.parent / f"venv-{checkout.name}"


def checkout_venv(checkout: Path) -> Path | None:
    """A checkout's own venv, which `dev-env` wrote (its `ENV_PTH`), or None until `bazel run //:dev_env` writes it."""
    own = dev_venv(Path(checkout))
    return own if list(own.glob(f"lib/python*/site-packages/{ENV_PTH}")) else None


#: THE ACTION-HOOK DISPATCHER (an action hook of `.claude/action-hooks.json`): the user-level script that
#: fires the touched checkout's own `.claude/action-hooks.json` from a session started anywhere -- the repo's copy installed
#: as the user's, its PreToolUse entry in their settings, and the roots it may run code under
DISPATCHER = ROOT / ".claude" / "hooks" / "repo_hooks.py"
DISPATCHER_ENTRY = {"matcher": "", "hooks": [
    {"type": "command", "command": 'python3 "$HOME/.claude/hooks/repo_hooks.py"', "timeout": 10}]}
DISPATCHER_ROOTS = "repo_hooks_roots.json"


def dispatcher_state() -> tuple[bool, bool, bool]:
    """(the user's dispatcher is this checkout's, the user's settings run it, a listed root holds this checkout)."""
    home = Path.home() / ".claude"
    installed = home / "hooks" / "repo_hooks.py"
    try:
        settings = json.loads((home / "settings.json").read_text())
    except (OSError, ValueError):
        settings = {}
    wired = any("repo_hooks.py" in hook.get("command", "")
                for group in settings.get("hooks", {}).get("PreToolUse", []) for hook in group.get("hooks", []))
    try:
        roots = [Path(r).resolve() for r in json.loads((home / DISPATCHER_ROOTS).read_text())]
    except (OSError, ValueError, TypeError):
        roots = []
    rooted = any(r == ROOT or r in ROOT.parents for r in roots)
    return installed.is_file() and installed.read_bytes() == DISPATCHER.read_bytes(), wired, rooted


def install_dispatcher() -> None:
    """The dispatcher installed where it differs, its hook entry added where it is absent and the roots file rewritten
    from `workspace.hook_roots` where it differs (the file is derived; the dev config is the one place to edit), on a
    machine where Claude Code keeps a user configuration (`~/.claude`); every other user setting is
    kept, and a settings file that does not parse is refused, never rewritten."""
    home = Path.home() / ".claude"
    if not home.is_dir():
        print("action-hook dispatcher: no Claude Code configuration here, nothing to install")
        return
    path = home / "settings.json"
    try:
        settings = json.loads(path.read_text()) if path.is_file() else {}
    except ValueError as ex:
        raise SystemExit(f"{path} does not parse ({ex}); fix it, then rerun init") from ex
    current, wired, _ = dispatcher_state()
    if not current:
        (home / "hooks").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DISPATCHER, home / "hooks" / "repo_hooks.py")
        print(f"action-hook dispatcher: installed {home / 'hooks' / 'repo_hooks.py'}")
    if not wired:
        settings.setdefault("hooks", {}).setdefault("PreToolUse", []).append(DISPATCHER_ENTRY)
        path.write_text(json.dumps(settings, indent=2) + "\n")
        print(f"action-hook dispatcher: wired into {path}")
    roots = home / DISPATCHER_ROOTS
    listed = dispatcher_roots()
    text = json.dumps(listed, indent=1) + "\n"
    if not roots.is_file() or roots.read_text() != text:
        roots.write_text(text)
        print(f"action-hook dispatcher: wrote {roots} from workspace.hook_roots ({len(listed)} roots)")


def dispatcher_roots() -> list[str]:
    """The folders the dispatcher may run hooks under: `workspace.hook_roots`, else this repository's checkouts and
    `workspace.worktrees`."""
    configured = dev_config.get("workspace.hook_roots")
    if configured is not None:
        return sorted({str(Path(r).expanduser()) for r in configured})
    return sorted({str(c) for c in (*_worktrees(), Path(dev_config.get("workspace.worktrees")))})


def _worktrees() -> list[Path]:
    """Every checkout of this repository: the main one and each linked worktree."""
    listing = subprocess.run(["git", "-C", str(ROOT), "worktree", "list", "--porcelain"], capture_output=True, text=True,
                             check=True).stdout
    return [Path(line.split(" ", 1)[1]) for line in listing.splitlines() if line.startswith("worktree ")]


def _refuse_unwired() -> None:
    """The repository's shared hook refuses: a checkout reaches it only when its own gate is not wired, and a commit
    must never pass unchecked or through a hook that runs the host's python."""
    common = Path(subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                 capture_output=True, text=True, check=True).stdout.strip())
    hook = common / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text("#!/usr/bin/env bash\n# Written by fsla's tools/dev.py init: a checkout reaches this hook only when "
                    "its own commit hooks\n# (core.hooksPath -> tools/git-hooks) are not wired, so it refuses.\n"
                    'echo "pre-commit: refusing -- this checkout\'s commit hooks are not wired: bazel run //:dev_env" >&2\n'
                    "exit 1\n")
    hook.chmod(0o755)


def named_venv(checkout: Path | str) -> str:
    """The venv a checkout's dev runs read (`git config fsla.venv`), or "" when none is named."""
    done = subprocess.run(["git", "-C", str(checkout), "config", "--get", "fsla.venv"], capture_output=True, text=True)
    return done.stdout.strip()


def cmd_init(a) -> int:
    for section, values in dev_config.detect().items():
        _write_section(section, values, a.force)

    for name in DEV_TOOLS:
        pinned.ensure(name)
    for site in link_packages():
        print(f"fsla_devtools: linked into {site}")
    for checkout in _worktrees():
        if not os.access(checkout / "tools" / "git-hooks" / "pre-commit", os.X_OK):
            continue
        if checkout_venv(checkout) is None:
            print(f"{checkout}: no venv of its own, its gate left as it is -- bazel run //:dev_env in it")
        else:
            wire_hooks(checkout)
    _refuse_unwired()
    install_dispatcher()
    if dev_config.get("clock.ghz") is None:
        print("clock: unset -- this host measures UNLOCKED until `bazel run //:clock -- --mhz <MHz>` runs")
    return cmd_check(a)


def _graph_nvcc() -> str:
    """The graph's nvcc, or why there is none."""
    try:
        return dev_config.cuda_bin("nvcc")
    except SystemExit as ex:
        return f"({ex})"


def cmd_check(a) -> int:
    rows: list[tuple[bool, str, str]] = []

    def row(ok: bool, what: str, fix: str = "") -> None:
        rows.append((ok, what, fix))

    try:
        dev_config.load()
        row(True, f"config {dev_config.directory()}")
    except SystemExit as ex:
        row(False, f"config: {ex}", "fix the named file")
        return _report(rows)
    want = pinned.read_pin(TOOLKIT)["version_string"]
    nvcc = _graph_nvcc()
    row(pinned.version(TOOLKIT, nvcc) == want, f"toolchain cuda: the graph's toolkit (@cuda_tools), {nvcc}, is {want}",
        "bazel build @cuda_tools//:toolkit")
    for name in DEV_TOOLS:
        want = pinned.read_pin(name)["version_string"]
        row(pinned.version(name, str(pinned.installed(name))) == want, f"tool {name}: {pinned.installed(name)} is {want}",
            "bazel run //:init")
    bazelisk = pinned.installed("bazelisk")
    pin = pinned.read_pin("bazelisk")["version_string"]
    row(pinned.version("bazelisk", str(bazelisk)) == pin, f"bazelisk: {bazelisk} is {pin}", "python3 bazel/bazel --bootstrap")
    #: bazelisk puts the front door's directory first on PATH for what it runs (`bazel run //:check`): the user's `bazel`
    #: is the first one past it
    front_door = (ROOT / "bazel").resolve()
    on_path = shutil.which("bazel", path=os.pathsep.join(d for d in os.environ.get("PATH", "").split(os.pathsep)
                                                         if d and Path(d).resolve() != front_door))
    row(on_path is not None and Path(on_path).resolve() == bazelisk.resolve(),
        f"`bazel` on PATH is the pinned bazelisk: {on_path}",
        f"python3 bazel/bazel --bootstrap (links front_door.bazel, {dev_config.get('front_door.bazel')}); "
        "its directory on PATH")
    readable = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-dir"], capture_output=True).returncode == 0
    hooks = subprocess.run(["git", "-C", str(ROOT), "config", "--get", "core.hooksPath"], capture_output=True, text=True)
    own = checkout_venv(ROOT)
    row(not readable or (hooks.stdout.strip() == "tools/git-hooks" and own is not None and named_venv(ROOT) == str(own)),
        (f"commit hooks wired in {ROOT.name} (the content checks), its venv {own}" if own
         else f"{ROOT.name} has no venv of its own for its dev runs") if readable else
        f"{ROOT}: no git repository visible here; commits are made where it is",
        "bazel run //:dev_env" if readable and own is None else "bazel run //:init")
    if (Path.home() / ".claude").is_dir():
        current, wired, rooted = dispatcher_state()
        row(
            current and wired and rooted,
            "action-hook dispatcher: "
            + ("installed and current" if current else "missing or stale")
            + ("" if wired else ", not in the user's settings")
            + ("" if rooted else f", no listed root holds {ROOT}"),
            f"bazel run //:init (it rewrites ~/.claude/{DISPATCHER_ROOTS} from workspace.hook_roots; set that key to cover "
            f"{ROOT})",
        )
    else:
        row(True, "action-hook dispatcher: no Claude Code configuration here")
    scratch = Path(dev_config.get("machine.scratch"))
    scratch.mkdir(parents=True, exist_ok=True)
    row(os.access(scratch, os.W_OK), f"machine.scratch writable: {scratch}")
    row(True, f"this checkout's scratch: {dev_config.scratch('cubins').parent}")
    #: the host agent (fsla-devtools' `agent`, `agent.agent_dir`): every lock is its; it answers
    #: (started where none does), what it offers, its installed root copy (fsla-devtools' README.md#the-host-agent)
    from fsla_devtools import agent

    for ok, what, fix in agent.checks():
        row(ok, what, fix)
    #: the build's limit (fsla-devtools' `build_limit`, `machine.build_limit`): under "machine" systemd, the user manager, the
    #: delegated controllers, the slice and every live server inside it (docs/guides/setup.md#the-build-limit)
    from fsla_devtools.graph import build_limit

    for ok, what, fix in build_limit.checks():
        row(ok, what, fix)
    #: the machine's devices (fsla-devtools' `devices`, `machine.devices`): the config's are the driver's, or the line to set
    #: (docs/guides/setup.md#the-devices)
    from fsla_devtools.graph import devices

    for ok, what, fix in devices.checks():
        row(ok, what, fix)
    ghz = dev_config.get("clock.ghz")
    row(True, f"clock: {'locks at ' + str(ghz) + ' GHz' if ghz else 'unlocked (rows carry their measured clock)'}")
    row(Path(dev_config.get("workspace.worktrees")).is_dir(), f"workspace.worktrees: {dev_config.get('workspace.worktrees')}")
    #: the checkout's own venv (its hooks) imports the devtools its front door runs: its pin's checkout
    if readable and own is not None:
        python, pinned_root = own / "bin" / "python", devtools(ROOT)
        found = subprocess.run([str(python), "-c", "import fsla_devtools; print(fsla_devtools.__file__)"],
                               capture_output=True, text=True)
        lines = found.stdout.split()
        row(lines[:1] == [str(pinned_root / "fsla_devtools" / "__init__.py")],
            f"fsla_devtools imports in {python} from the devtools this checkout's front door runs: {pinned_root}",
            "bazel run //:init")
    return _report(rows)


def _report(rows: list[tuple[bool, str, str]]) -> int:
    for ok, what, fix in rows:
        print(f"{'ok ' if ok else 'RED'}  {what}" + ("" if ok or not fix else f"  -- {fix}"))
    red = sum(1 for ok, _, _ in rows if not ok)
    print(f"dev check: {'green' if not red else f'{red} red'}")
    return 1 if red else 0


def cmd_show(_a) -> int:
    for section, keys in dev_config.load().items():
        for name, (value, source) in keys.items():
            print(f"{section}.{name} = {json.dumps(value)}  [{source}]")
    return 0


def cmd_get(a) -> int:
    print(json.dumps(dev_config.get(a.key)).strip('"'))
    return 0


def _windows(rel: str) -> Path:
    tool = dev_config.windows_tool(rel)
    if tool is None or not tool.exists():
        raise SystemExit(f"front_door.windows_system32 does not hold {rel}; bazel run //:init detects it under WSL")
    return tool


def _clock_wsl(mhz: int) -> dict:
    """An elevated scheduled task a non-administrator may start: registered once, one administrator prompt."""
    smi, ps = _windows("nvidia-smi.exe"), _windows("WindowsPowerShell/v1.0/powershell.exe")
    appdata = subprocess.run([str(ps), "-NoProfile", "-Command", "$env:LOCALAPPDATA"],
                             capture_output=True, text=True, check=True).stdout.strip()
    home = Path(f"/mnt/{appdata[0].lower()}{appdata[2:].replace(chr(92), '/')}") / "fsla"
    home.mkdir(parents=True, exist_ok=True)

    def to_windows(path: Path) -> str:
        s = str(path)
        return f"{s[5].upper()}:{s[6:]}".replace("/", "\\")

    lines = ["$ErrorActionPreference = 'Stop'"]
    for name, arg in (("gpu-lock", f"-lgc {mhz},{mhz}"), ("gpu-unlock", "-rgc")):
        vbs = home / f"{name}.vbs"
        #: the launcher exits with nvidia-smi's own code, so the task's last result is the driver's answer
        vbs.write_text(f'WScript.Quit CreateObject("WScript.Shell").Run("C:\\Windows\\System32\\nvidia-smi.exe {arg}", 0, '
                       f'True)\r\n')
        lines.append(
            f"schtasks /create /tn '{name}' /sc once /st 00:00 /rl highest /f /tr 'wscript.exe \"{to_windows(vbs)}\"'"
        )
    script = home / "register-gpu-clock-tasks.ps1"
    script.write_text("\r\n".join(lines) + "\r\n")
    print(f"registering the tasks (one administrator prompt): {to_windows(script)}")
    subprocess.run([str(ps), "-NoProfile", "-Command", f"Start-Process powershell -Verb RunAs -Wait -ArgumentList "
                    f"'-NoProfile -ExecutionPolicy Bypass -File \"{to_windows(script)}\"'"], check=True)
    return {"ghz": mhz / 1000.0, "lock": _task_run(ps, "gpu-lock"), "unlock": _task_run(ps, "gpu-unlock"),
            "read": [str(smi), "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]}


def _task_run(ps: Path, name: str) -> list[str]:
    """Start a scheduled task and return when it has FINISHED, failing with its result: `schtasks /run` returns before the
    task runs, so a lock read at once raced it and one run's unlock could land after the next run's lock."""
    script = (f"$t = '{name}'; Start-ScheduledTask -TaskName $t; $w = [Diagnostics.Stopwatch]::StartNew(); "
              "while ((Get-ScheduledTask -TaskName $t).State -ne 'Running' -and $w.ElapsedMilliseconds -lt 3000) "
              "{ Start-Sleep -Milliseconds 50 }; "
              "while ((Get-ScheduledTask -TaskName $t).State -eq 'Running') { Start-Sleep -Milliseconds 50 }; "
              "$r = (Get-ScheduledTaskInfo -TaskName $t).LastTaskResult; "
              "if ($r -ne 0) { [Console]::Error.WriteLine(\"$t exited $r (nvidia-smi's code)\"); exit 1 }")
    return [str(ps), "-NoProfile", "-NonInteractive", "-Command", script]


def _clock_linux(mhz: int) -> dict:
    """`nvidia-smi -lgc` needs root: the commands run through `sudo -n`, and the sudoers rule is printed."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        raise SystemExit("no nvidia-smi on PATH")
    print(textwrap.dedent(f"""
        the lock runs through sudo without a password; give it the rule (visudo):
            {os.environ.get("USER", "USER")} ALL=(root) NOPASSWD: {smi} -lgc *, {smi} -rgc
        """))
    return {"ghz": mhz / 1000.0, "lock": ["sudo", "-n", smi, "-lgc", f"{mhz},{mhz}"],
            "unlock": ["sudo", "-n", smi, "-rgc"], "read": [smi, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]}


def cmd_clock(a) -> int:
    """Lock the SM clock, read the driver's clock under the lock, unlock: the round trip the harness makes, proven."""
    cfg = _clock_wsl(a.mhz) if dev_config.get("front_door.windows_system32") else _clock_linux(a.mhz)
    subprocess.run(cfg["lock"], check=True, capture_output=True, timeout=60)
    time.sleep(2)
    read = subprocess.run(cfg["read"], capture_output=True, text=True, timeout=60).stdout.strip()
    subprocess.run(cfg["unlock"], check=True, capture_output=True, timeout=60)
    if not read or abs(int(read.split()[0]) - a.mhz) > 0.01 * a.mhz:
        raise SystemExit(f"the lock did not hold: the driver reports {read!r} MHz, wanted {a.mhz}")
    print(f"lock proven: {read} MHz under lock, released")
    _write_section("clock", {k: cfg[k] for k in ("ghz", "lock", "unlock")}, force=True)
    return 0


def cmd_dev_env(a) -> int:
    """THIS CHECKOUT'S VENV OVER THE GRAPH'S ENVIRONMENT (`bazel run //:dev_env`): `venv-<checkout>` beside the checkout
    on the environment's interpreter. Its site names the checkout, the fsla-devtools checkout its front door runs
    (`devtools`) and the environment's packages, in that order, and moves bytecode out of the checkout
    (`sys.pycache_prefix`); the checkout's commit hooks then run from it."""
    checkout = Path(a.checkout).resolve()
    venv = dev_venv(checkout)
    if venv.exists():
        if not list(venv.glob("lib/python*/site-packages/zz_fsla_*.pth")):
            raise SystemExit(f"refusing: {venv} exists and is not a venv this tool wrote")
        shutil.rmtree(venv)
    subprocess.run([a.uv, "venv", "--no-config", "--python", a.python, str(venv)], check=True)
    site = site_packages(venv)
    (site / f"aa_fsla_{checkout.name}.pth").write_text(f"{checkout}\n")
    #: the graph's output beside it: the built `fsla_cu13` (the extension and its record) is found where the build left it,
    #: never copied into the tree (`fsla_cu13/__init__.py` joins the two directories into the one package)
    (site / f"ab_fsla_{checkout.name}_built.pth").write_text(f"{checkout / BUILT}\n")
    (site / DEVTOOLS_PTH).write_text(f"{devtools(checkout)}\n")
    (site / ENV_PTH).write_text(f"{site_packages(Path(a.env))}\n")
    prefix = Path(dev_config.get("machine.build_cache")) / "pycache"
    (site / "zz_fsla_pycache.pth").write_text(f"import sys; sys.pycache_prefix = {str(prefix)!r}\n")

    #: the environment's commands (ruff, pytest, ast-grep, ...) on the venv's own bin, run by its interpreter: a Python
    #: entry script copied with this venv's interpreter on its first line, a native one linked; never pip, which would
    #: install into a venv that holds nothing of its own
    for tool in sorted((Path(a.env) / "bin").iterdir()):
        target = venv / "bin" / tool.name
        if target.exists() or tool.name.startswith("pip") or not tool.is_file():
            continue
        first, _, rest = tool.read_bytes().partition(b"\n")
        if first.startswith(b"#!") and b"python" in first:
            target.write_bytes(f"#!{venv / 'bin' / 'python'}".encode() + b"\n" + rest)
            target.chmod(0o755)
        else:
            target.symlink_to(tool)
    #: and the developer's pinned tools, by their pins' commands
    for name in DEV_TOOLS:
        if not pinned.installed(name).is_file():
            raise SystemExit(f"{venv}: the pinned {name} is not installed at {pinned.installed(name)}: bazel run //:init")
        (venv / "bin" / pinned.read_pin(name)["command"]).symlink_to(pinned.installed(name))

    wire_hooks(checkout)
    found = subprocess.run([str(venv / "bin" / "python"), "-c", "import json, fsla, fsla_devtools, torch; "
                            "print(json.dumps({m.__name__: m.__file__ for m in (fsla, fsla_devtools, torch)}))"],
                           capture_output=True, text=True, cwd=venv.parent)
    if found.returncode:
        raise SystemExit(f"{venv}: its interpreter cannot import the tree's packages:\n{found.stderr[-2000:]}")
    origins = json.loads(found.stdout)
    want = {"fsla": checkout, "fsla_devtools": devtools(checkout),
            "torch": site_packages(Path(a.env))}
    #: a package of the environment is found under its site-packages (a link into its wheel's repository, unresolved)
    wrong = [
        f"{name} from {origins[name]}, not {root}"
        for name, root in want.items()
        if not Path(origins[name]).is_relative_to(root) and not Path(origins[name]).resolve().is_relative_to(root.resolve())
    ]
    if wrong:
        raise SystemExit(f"{venv}: " + "; ".join(wrong))
    print(f"venv {venv}: fsla from {checkout}, the environment {a.env}; the commit hooks run from it")
    return 0


def cmd_worktree(a) -> int:
    """A worktree in `workspace.worktrees` at `sha`, created through fsla-devtools' worktree tool (the machine's cap
    on live worktrees, `fsla_devtools.disk.worktrees`), then its venv and commit hooks (`bazel run //:dev_env`) and its
    extension (`bazel run //:library`) from the graph, which serves a commit's library from its cache when any
    checkout built it."""
    from fsla_devtools.disk import worktrees

    worktree = Path(dev_config.get("workspace.worktrees")) / a.name
    if worktree.exists():
        raise SystemExit(f"refusing: {worktree} already exists")
    worktrees.add(ROOT, worktree, a.sha)
    if not os.access(worktree / "tools" / "git-hooks" / "pre-commit", os.X_OK):
        raise SystemExit(f"refusing: {worktree}/tools/git-hooks/pre-commit is missing or not executable")
    for target in ("//:dev_env", "//:library"):
        subprocess.run(["bazel", "run", target], cwd=worktree, check=True)
    venv = dev_venv(worktree)
    subprocess.run([str(venv / "bin" / "python"), "-c", "import importlib, fsla; from fsla.ops._ext import PLUGIN, extension; "
                    "extension(); print('fsla:', fsla.__file__, 'archs:', "
                    "importlib.import_module(PLUGIN + '._build_config').BUILD_CONFIG['archs'])"], cwd=worktree, check=True)
    print(f"worktree {worktree}  venv {venv}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="write this machine's dev config, install pinned tools, wire hooks, then check")
    p.add_argument("--force", action="store_true", help="overwrite detected values already in the config")
    p.set_defaults(fn=cmd_init)
    sub.add_parser("check", help="verify every setting, tool, pin and lock").set_defaults(fn=cmd_check)
    sub.add_parser("show", help="every resolved setting and its source").set_defaults(fn=cmd_show)
    p = sub.add_parser("get", help="print one value: <section.key>")
    p.add_argument("key")
    p.set_defaults(fn=cmd_get)
    p = sub.add_parser("clock", help="lock this host's SM clock once and record it")
    p.add_argument("--mhz", type=int, required=True, help="a clock the card holds under the kernel's power")
    p.set_defaults(fn=cmd_clock)

    p = sub.add_parser("dev-env", help="this checkout's venv over the graph's environment (`bazel run //:dev_env`)")
    p.add_argument("--checkout", required=True, help="the checkout ($BUILD_WORKSPACE_DIRECTORY)")
    p.add_argument("--env", required=True, help="the graph's environment, its directory in the run's runfiles")
    p.add_argument("--python", required=True, help="the environment's interpreter")
    p.add_argument("--uv", required=True, help="the environment's uv")
    p.set_defaults(fn=cmd_dev_env)
    p = sub.add_parser("worktree", help="a worktree with its venv, commit hooks and extension, from the graph")
    p.add_argument("name")
    p.add_argument("sha")
    p.set_defaults(fn=cmd_worktree)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
