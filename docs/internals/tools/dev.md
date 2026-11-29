# `tools/dev.py` — the dev environment, set up and checked by one command

KERNEL_STANDARDS §23. One command sets up a machine for this tree (a host, or the devbox container), checks it and
describes it. It
replaced tools/build/new_worktree.sh, tools/setup_clock_lock.py and tools/build/build_lock.sh. The
settings it writes and reads are the dev config ([dev_config.md](dev_config.md)).

    python3 bazel/bazel --bootstrap          # the pinned bazelisk and `bazel` (fsla-devtools' bootstrap), before any target
    bazel run //:init [-- --force]
    bazel run //:check
    bazel run //:show
    bazel run //:get -- <section.key>
    bazel run //:clock -- --mhz 1665
    bazel run //:dev_env                     # dev-env, given the checkout and the graph's environment
    bazel run //:worktree -- <name> <sha>
    bazel --worktree remove                  # this worktree, its output base first (fsla-devtools' worktree tool)
    bazel run //:container_check             # the devbox image's clean room
    bazel run //:container_compose           # the devbox image for an editor's dev container

Each target is this file's command of the same name (`bazel/defs.bzl`'s `dev_run`): run in the checkout on the
graph's environment interpreter, its arguments after `--`.

**`init`** writes this machine's config:
- No CUDA toolkit: it is the graph's (`@cuda_tools`, fsla-devtools' `pins/cuda_toolkit_pin.json`), which every compile, disassembly and
  assembler check outside the graph's own rules reads through `dev_config.cuda_home()`; init fetches none and `check` holds
  the graph's nvcc to the pin.
- The pinned devbox tools (`DEV_TOOLS`: Nsight Systems), each where it is missing or does not report its pin's version
  (fsla-devtools' `fsla_devtools.pinned.ensure`); Nsight Compute is the graph's (`@nsight_compute`), which the lab's rows and its
  `ledger` are handed.
- The Windows System32 mount under WSL.
- The action-hook dispatcher, on a machine that has `~/.claude` ([below](#action-hooks)).

A key already in a file is kept unless `--force`. A pinned tool that is missing, or does not report its pin's
version, is installed by fsla-devtools (`fsla_devtools.pinned`, its README's "The bootstrap"; the devbox tools' pins by
init, `pins/bazelisk_pin.json` by the bootstrap): downloaded from the pin's release URL or its `mirror_urls`, asked
again after a server error or a dropped connection (github.com's release downloads returned gateway timeouts from its
own edge for hours on 2026-11-08 while the API served the same assets), its release sha256 verified, which fixes every
byte the release unpacks, and the whole release landed under `host.tools_dir` in its pin's folder, because the layout
is part of the tool. A pinned tool is found by its pin (`pinned.installed`), never recorded in the machine's files --
every checkout loads them, and an older loader refuses a key it does not declare. The bootstrap links `host.bazel`
(`~/.local/bin/bazel`) to the pinned bazelisk -- a link it made to another pinned release is replaced, anything else at
the path refused. `init` wires this checkout's commit gate (the git-config keys `core.hooksPath` per worktree, whose pre-commit hook runs `bazel test //:gate`, and fsla.venv naming the checkout's own `bazel run //:dev_env` venv, which the post-commit review runs from; a checkout with no venv of its own is named and left as it is) in every worktree of the repository that carries the tracked hook, turns the repository's shared hook into a refusal (a checkout reaches it only unwired), and runs `check`. The
clock is not set by `init`, because locking it asks for administrator consent once.

**`check`** prints one row per dependency and exits 1 on any red:
- The config parses.
- The graph's toolkit's nvcc (`@cuda_tools`) reports the toolkit pin's version.
- Each devbox tool reports its pin's version (Nsight Compute among them).
- The commit gate is wired.
- The action-hook dispatcher is installed and current, wired into the user's settings and a listed root holds this checkout (green where there is no `~/.claude`).
- The lock directory (the quiet lock and the named file locks) and the scratch directory are writable.
- The host agent answers (started where none does), with what it offers and whether its installed root copy is current (fsla-devtools' `agent` rows): the GPU lock and the clock lock are its.
- This checkout's own scratch directory (`host.scratch`, one folder a checkout) is printed, green by itself.
- The build's limit holds (fsla-devtools' `build_limit` rows).
- `host.devices` names exactly the devices nvidia-smi names (fsla-devtools' `devices` row, [`setup.md`](../../setup.md#the-devices)); red prints the line to set.
- The clock is set, or the host is marked unlocked.
- The worktrees folder exists; `fsla_devtools` imports in the checkout's own venv from the devtools its front door runs (`devtools`: its pin's
  checkout under the build cache, or the dev config's `workspace.devtools` override).

<a id="action-hooks"></a>
**The action-hook dispatcher** (`.claude/hooks/repo_hooks.py`; KERNEL_STANDARDS `#every-rule-has-a-row`, the `hook` mechanism; the hooks, the manifest and what the dispatcher trusts: [`lint.md`](lint.md#action-hooks)). A rule enforced by a hook holds only in a session that fires it, and a session may start in any checkout, so `init` installs the one generic dispatcher at the user level and `check` has a row that it is current, wired and rooted. The roots it may run code under are the machine-dependent value `workspace.hook_roots` (null: this repository's checkouts and `workspace.worktrees`); `~/.claude/repo_hooks_roots.json` is derived from it on every `init` and never edited (KERNEL_STANDARDS §23.1: one location). `init` does nothing where `~/.claude` is absent (the devbox image).

**`clock --mhz N`** locks the SM clock, reads the driver's clock under the lock, and releases it: the round trip
the harness makes (`fsla_devtools.locks.clock`, [sm_clock.md](../common/sm_clock.md)). Only after the lock is proven
does it write `clock.json`.
- **Under WSL:** it registers two elevated scheduled tasks, `gpu-lock` and `gpu-unlock`. Each runs a hidden
  `wscript` launcher that calls `nvidia-smi.exe` and exits with its code, and registering them asks for administrator
  consent once. The lock and unlock commands start the task and return when it has finished, failing with its result:
  `schtasks /run` returns before the task runs, so a proof read raced the lock, and a driver's refusal read as success.
- **On Linux:** it writes `sudo -n nvidia-smi -lgc` commands and prints the sudoers rule they need.

**`dev-env`** is `bazel run //:dev_env`'s implementation, which passes the checkout and the graph's environment
(its directory in the run's runfiles, the interpreter and uv). It writes the checkout's venv, `venv-<checkout>` beside it, on the environment's
interpreter. Its site holds five `.pth` files, read in name order: the checkout's root (`aa_fsla_<name>.pth`), the
graph's output (`ab_fsla_<name>_built.pth`), the fsla-devtools checkout its front door runs (`fsla_devtools.pth`, `devtools`: the pin's), the environment's site-packages
(`zz_fsla_env.pth`, the venv's marker) and the bytecode prefix (`zz_fsla_pycache.pth`: `sys.pycache_prefix` under
`host.build_cache`, so no `__pycache__` lands in the checkout). An activated venv is a developer's shell, so its bin
carries every command the devbox has: the environment's (ruff, pytest, ast-grep, clangd, py-spy, ...), run by the
venv's interpreter so they import what its site names, and the devbox's pinned tools (ncu, nsys),
linked from their folders under `host.tools_dir`, one install a machine whichever checkout links it. It refuses
until init has installed them. It replaces only a venv it wrote, wires the checkout's commit gate to run from it, and refuses unless `fsla`, `fsla_devtools` and `torch` each import from
where those files say.

**`worktree <name> <sha>`** creates the worktree in `workspace.worktrees` through fsla-devtools' worktree tool
(`fsla_devtools.disk.worktrees`), which refuses past the machine's cap on live worktrees (`host.worktree_cap`, 16,
across every FSLA repository), naming the clean, merged ones to remove; then it runs `bazel run //:dev_env` and
`bazel run //:library` in it: its venv and commit gate, then its extension, which the graph serves from its shared
cache when any checkout built that commit's library. It imports `fsla` and the extension from inside the worktree.
Never a bare `git worktree add`: its commits are refused until `bazel run //:dev_env`, and it bypasses the cap.

A worktree is never made or removed with a `git worktree` typed by hand: the action hook (`.claude/hooks/graph_only.py`) refuses it and names this tool. **Removing a worktree** is the same tool's, through the front door, beside the create: `bazel --worktree remove` run in a
worktree removes that one -- its Bazel output base expunged first (`bazel clean --expunge`), then the checkout
(`git worktree remove`) -- and `bazel --worktree remove <path>` another; it refuses a dirty or unmerged worktree unless
named with `--force`, and never removes a main checkout. It starts no Bazel build, so the free-space floor never refuses
it ([`build-graph.md`](../../build-graph.md#front-door)); `bazel --worktree list` shows every worktree's state. The
worktree's venv (`venv-<name>`) is left beside it; a worktree made again under that name gets it replaced by the
`//:dev_env` that `//:worktree` runs, as any venv that tool wrote.

**`container`** keeps the devbox image a supported environment (§23 (3), `docs/setup.md` §2-3). Each action takes the
image's OCI layout (`//:image`), whose manifest digest is the image's identity, and `check` and `compose` the image as
Docker loads it (`//:image_tarball`), tagged `fsla-devbox:<digest[:12]>`.
- `check` (`bazel run //:container_check`) is the clean room: `CONTAINER_LOOP` run step by step by `docker exec` in a
  container on fresh volumes of its own, which clones this checkout from its git directory mounted read-only
  (at its commit, with its staged change; fsla-devtools is the pin's, fsla-results the graph's data pin and fsla-bench consumes this tree, none
  cloned beside it), each step timed; `COLD_START` names the steps a fresh machine pays
  before it can work. It stores the result through `fsla_devtools.results` at `environment`, one record per image digest, and
  a green check removes its volumes (it needs `store.root`'s checkout to store into, and refuses at its start without one); the digest the tree names is the graph's (`bazel run //:devbox_image_update` writes
  `tools/devbox_image.json`, `//:devbox_image` holds it).
- `compose` (`bazel run //:container_compose`) writes `.devcontainer/compose.local.yaml`: the image's tag, the
  devbox's own volumes and the host's mounts (`_mounts`: the lock directory at the one lock path, the host agent's
  directory, read-only, at its one path, the WSL driver's libraries).
- `gate` is the commit gate's check: a commit changing the name `tools/devbox_image.json` holds has a passing record for the new
  digest (that the name is the image the graph builds is `//:devbox_image`'s). A commit that leaves the image alone needs no
  Docker.

**The measurements store** (`store.root`, a checkout of the data repository, fsla-results, which `init` names: the
sibling `fsla-results`; read, and checked, by the commands that store -- the lab's `run` and `counters`, the container
check -- never by `check`, which reads only what every developer needs) is data, which nothing imports; its code is fsla-devtools' (`fsla_devtools.results`), which
`init` links into each checkout's own venv (it names the environment's site-packages as a plain path, which reads none
of its `.pth` files) by a one-line `fsla_devtools.pth` naming the checkout's own pin's devtools, and `dev-env` links
each venv it writes. The store's own command
line is `bazel run //:results` (`commit -m` commits the records).

`init`, `check`, `show`, `get`, `clock`, `dev-env` and `worktree` run from whichever python starts them (`dev-env`'s is the environment's, through its run target); `container` re-executes itself under the checkout's own venv (`bazel run //:dev_env`), because the container check stores through `fsla_devtools.results`, which it links; the host's own python carries nothing of this project. The sibling repositories gate through their own graphs (`bazel test //:gate`, fsla-devtools' commit gate), from no venv of this tree's.

**`get`** prints one value, for a person or a shell.

**Running a CPU-heavy command as a build runs** is `python -m fsla_devtools.locks.host [--exclusive] -- <cmd>`: under
the quiet lock shared (never beside a measurement), niced per `host.nice`, inside the build's slice under
`host.build_limit` "machine". The graph's front door holds the quiet lock for every build.

**`dev_slice`** (`bazel run //:dev_slice`, fsla-devtools' `build_limit`): under `host.build_limit` "machine", the build's
slice `fsla-build.slice` written from the machine's budget, the user's systemd manager reloaded and the slice started;
`check` holds it ([`setup.md`](../../setup.md#the-build-limit)).
