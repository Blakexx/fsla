# Developer setup

This page is the whole story for a DEVELOPER's machine: someone who is going to
compile the kernels, run the battery, and use the reading/searching/profiling
tools the docs use. It is not for a USER of the package — a user
installs the prebuilt wheel (`README.md`), takes the binary inside it
on faith, and never runs anything in this file.

The closed-world build (`docs/guides/building.md`) is gated on an EXACT `ptxas` string and an exact set of the surrounding
tools the docs name (`clangd`, `ast-grep`, ...). Reproducing that by hand on a new machine is
exactly the kind of silent drift the rest of this repository refuses, so every one of them is a pin the graph or init
installs: a machine supplies only what §1 lists, and an action runs in the one action image, the pinned devbox_base
(fsla-devtools' `pins/devbox_base_pin.json`).

## 0. The dev environment: `tools/dev.py`

Everything this tree needs from a machine -- the CUDA toolkit, Nsight Compute,
the build's limit, the lock files, the SM
clock, the measurements store and the worktrees folder -- is one
directory of JSON files, the dev config (`~/.config/fsla/`,
`docs/guides/tools/dev_config.md`, `docs/rules/structure/self-contained.md`). One command sets a
machine up and checks it (`docs/guides/tools/dev.md`):

Every setup command is a `bazel run` target but one: `python3 bazel/bazel --bootstrap`, by the machine's own python3,
installs the pinned bazelisk and links `bazel` to it, since nothing can `bazel run` before `bazel` exists (fsla-devtools'
bootstrap, run by this tree's front door stub). The bootstrap and the
graph's front door import the dev config's reader (`fsla_devtools.config`, which also holds the machine's locks) from
the fsla-devtools commit `MODULE.bazel` pins, which the stub fetches once under the build cache (`devtools/<commit>`;
the dev config's `workspace.devtools` the explicit override, for developing fsla-devtools): nothing to clone first. The
targets run on the graph environment's interpreter, which carries fsla-devtools from its module (`MODULE.bazel`'s pin, or
the checkout the front door overrides it with). A
fresh machine runs on the reader's defaults until `init` writes its config.

```bash
python3 bazel/bazel --bootstrap         # the one step outside the graph: the pinned bazelisk, `bazel` linked to it
bazel run //:init                       # detect, install pinned tools, wire the commit hooks, check
bazel run //:clock -- --mhz 1665        # once per host: lock the SM clock (one administrator prompt under WSL)
bazel run //:check                      # every dependency, one row each; exit 1 on a red
bazel run //:dev_slice                  # machine.build_limit "machine" only: the build's slice, sized from the machine
bazel run //:dev_env                    # this checkout's venv, which the graph's dev runs read
bazel run //:worktree -- <name> <sha>   # a worktree under the machine's cap, its venv and hooks, its extension
bazel --worktree remove                 # in a worktree: remove it, its Bazel output base first
```

On a machine with a Claude Code configuration (`~/.claude`), `init` also installs the dispatcher that fires the checkout's
tracked action hooks from any session, rooted by `workspace.hook_roots` in the dev config (edit it there, never the derived
`~/.claude/repo_hooks_roots.json`); why and how: [`dev.md`](tools/dev.md#action-hooks).

## 1. Host prerequisites

* **An NVIDIA driver for the toolchain's CUDA major.** The toolchain is `cu13` (CUDA 13.5,
  fsla-devtools' `pins/cuda_toolkit_pin.json`), so any driver >= 580 works. This repo's own dev box runs driver `595.95` against an
  RTX 3080 Ti, which builds, lints and checks SASS but runs no GPU test: master is hopper only, and every GPU test
  runs on a rented H100.
* **Docker**, with the NVIDIA container runtime wired in: every build runs through the router, the one build path, and
  its default dev config is local-only -- no account: the desk's own workers, a long-lived container of the pinned
  devbox_base a worker (the CPU worker and one a GPU), each action under linux-sandbox in it (fsla-devtools'
  README.md#the-one-worker); `router.container_runtime` names the runtime (`docker`, its one implementation). A machine
  with accounts adds its tiers and providers to `router.router` (fsla-devtools' README.md#the-router):
  * **Linux (native):** install `nvidia-container-toolkit`
    (https://github.com/NVIDIA/nvidia-container-toolkit), then
    `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
  * **WSL2 (this box's platform):** install the Windows NVIDIA driver (which
    already carries WSL2 CUDA support — do **not** install a Linux NVIDIA
    driver inside WSL2 itself); install Docker Desktop with the WSL2 backend
    enabled, or Docker Engine directly inside the WSL2 distro; then
    `nvidia-container-toolkit` exactly as the native-Linux step above, run
    from inside the WSL2 distro. Verify with:
    ```bash
    docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu22.04 nvidia-smi
    ```
    A working WSL2 GPU pass-through prints the host's GPU table from inside
    the container. Run it BEFORE anything else on a fresh machine.
* **git**, to clone the repo and (for a developer) create worktrees.

### <a id="the-build-limit"></a>The build's limit: one server, or the machine's slice

How much of the machine the builds take is `machine.build_limit` in the dev config's `readers/machine.json`, chosen there and never
detected (fsla-devtools' README, "The build's limit"). The budget is the machine's: its CPUs less two, memory throttled
past 75 % of it and a process killed only past 87.5 %, the rest kept for the shells and agents.

* **"server"** (the default; a rented box, CI): each Bazel server is told the budget and nothing
  is set up. The front door refuses a command while another server on the machine is building, and names "machine".
* **"machine"** (a desk where several checkouts build at once): every server runs inside the systemd user slice
  `fsla-build.slice`, whose limits are the budget, so the sum over every server is the kernel's to hold. It depends on
  the environment -- cgroup v2 with the memory and cpu controllers delegated to the user's systemd manager -- and its
  one-time setup is root's, both lines read at WSL's next start (`wsl.exe --shutdown` from Windows):

  ```ini
  # /etc/wsl.conf
  [boot]
  systemd=true
  ```

  ```ini
  # /etc/systemd/system/user@.service.d/delegate.conf (systemd 249 delegates only pids and memory to a user)
  [Service]
  Delegate=cpu cpuset io memory pids
  ```

  Then `"build_limit": "machine"` in `readers/machine.json` and `bazel run //:dev_slice`, which writes
  `~/.config/systemd/user/fsla-build.slice` from the machine's budget, reloads the user's manager and starts the slice.
  `bazel run //:check` holds every piece -- systemd running, the user manager answering, the controllers delegated, the
  slice installed with its limits in force, every live Bazel server inside it -- and names the fix of each that is
  missing. The front door starts each workspace's server in a scope of the slice and restarts one it finds outside.
### <a id="the-devices"></a>The machine's devices: chosen, never detected

What every device tier, lane and device instrument run on this machine is keyed on (its execution platform's
`gpu_devices`) is `machine.devices` in the dev config's `readers/machine.json`: each GPU's `name`, `uuid`, `driver`, `compute_cap` and `memory_mib`, as nvidia-smi names them. The graph
never runs nvidia-smi (the front door writes the identity into this machine's platform from the config alone); `bazel run
//:check` holds the config to the driver and, on a mismatch, prints the exact `"devices": [...]` line to set. A desk
sets it once and again when its driver moves; a rented box's image or provisioning writes it from the
instance's GPU. A machine with no GPU leaves it unset, and a device tier there is skipped (refused, asked for by name).

## 2. The linker is the graph's

`mold` is THE extension's linker unconditionally (Blake, 2026-08-28), no fallback to `ld.bfd`/`ld.gold`. The graph
fetches the pinned release itself (`@mold`, by fsla-devtools' `pins/mold_pin.json`'s digest) and links with it, so every
machine links with the byte-identical binary and no machine installs one.

## 3. The checkout's venv: many worktrees on one environment

Each checkout needs its OWN `fsla` (its own library, matching its own commit), but installing the whole
`requirements.lock` for every worktree is minutes of identical bytes. The graph composes the environment from the
lock's wheels, held once in the shared repository cache (docs/guides/build-graph.md#environment), and `bazel run //:dev_env`
writes each checkout a venv over the composed tree in its output base, `venv-<checkout>` beside the checkout ([`internals/tools/dev.md`](tools/dev.md)). It holds the
invariants that make it safe:

- **It is the environment's interpreter**: the venv is made on the environment's Python (rules_python's), so the
  packages it names are the ones that interpreter's ABI selected.
- **The `.pth` order puts the checkout first**: `site.py` reads `.pth` files in filename order, so the checkout's
  `fsla` and the fsla-devtools its front door runs (its pin's checkout under the build cache) resolve before the
  environment's copy of anything with the same name.
- **Nothing is installed into it**: its packages are the environment's, and its bin carries the environment's
  commands, so an activated venv has `ruff`, `pytest` and the rest; the checkout's library is the one
  `bazel run //:library` copies into it.

`bazel run //:worktree -- <name> <sha>` adds the worktree, refused past the machine's cap on live worktrees
(fsla-devtools' worktree tool, [`internals/tools/dev.md`](tools/dev.md)), and runs both targets in it. It verifies from inside the
new worktree: `python -c` puts its own working directory first on `sys.path`, so a check launched from another worktree
imports that worktree's `fsla`.

## 4. First build of the SHIPPED set

```bash
bazel run //:library         # every built architecture, every arm: the shipped build, in .bazel/bin/fsla_cu13/
bazel run //:ratify -- --census    # its registers and spills, read from the build's own compiles
```

The library's gates run on every build (`docs/guides/build-graph.md#gates`): the toolkit's tools the pin's (rule 1), every
architecture a built one (rule 3), the vendored CUTLASS its pin's (rule 5), the SASS gate
and the arm gate. The census is a report on demand (`docs/guides/build-graph.md#census`); it reads the build's own compiles, so
it needs the toolchain and no GPU.

## 5. Run the battery

```bash
bazel test //:lane     # every test tier: cpu, unit_cuda, oracle, integration
```

This is the battery `docs/guides/testing.md` "Running it" names; each device tier's
worker holds the card's GPU lock for it, as on every machine. The wall time is
`docs/guides/testing.md`'s.

## 6. Measure this checkout

```bash
bazel build //measure:store_static_manifest
bazel build //measure:session_entmax
```

The first builds the graph's library (whose build runs the SASS gate) and records its static manifests. The session builds the entmax solve's timing entry on its layer cell
(`measure/BUILD.bazel`) and times it as a device action, its worker holding the card, at the card's own clocks, stored as one sample at its label, `@fsla//measure:session_entmax`. A member
this binary cannot run is recorded as that member's failure in the session's output, not skipped, and a session in
which nothing set up fails -- which is the check this step stands in for: that the graph's build carries the subjects
a session measures.

## <a id="the-tools"></a>The developer's tools, and why

Every tool a developer needs is pinned, and every tool outside the graph is a pin of the dev setup. The developer's own
tools (`tools/dev.py`'s `DEV_TOOLS`) are one pin each, which init installs into its own versioned folder under
`machine.tools_dir`, one copy a machine; each checkout's venv
links them (`bazel run //:dev_env`), so an activated venv has them first on PATH and the system's own tools are
untouched. The environment's developer commands come with
`requirements.lock`, on the same venv's bin. The tree's own code reaches a pinned tool by its pin or recorded path; a
check finds the environment's commands (ast-grep, ruff) on the PATH the graph or the venv sets, which is the
environment's own. THE GAP: the rows sourced from the OS's packages are the host OS's own, which init does not
install.

| Tool | Source | Role |
|---|---|---|
| the CUDA toolkit: `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `cu++filt`, `compute-sanitizer` | fsla-devtools' `pins/cuda_toolkit_pin.json` (NVIDIA's redistributable components, by the manifest's digest), fetched by the graph as `@cuda_tools` and read through `dev_config.cuda_home()`; on no PATH (torch takes its toolkit from the nvcc on PATH without following links) | the ratified toolchain (`docs/guides/building.md` rule 1, `cu13`: CUDA 13.5, V13.5.37) for every tool outside the graph's own rules; the same copy is the test tiers' and the binary gates' |
| `mold` 2.42.0 | fsla-devtools' `pins/mold_pin.json`, the graph's `@mold` | the extension's only linker |
| Nsight Compute 2026.4 | fsla-devtools' `pins/nsight_compute_pin.json` (NVIDIA's redistributable component at the toolkit's manifest, by digest), the graph's `@nsight_compute` | the profiler every profiled run takes: a kernel's `:inspect` |
| Nsight Systems 2026.5 | fsla-devtools' `pins/nsight_systems_pin.json` (NVIDIA's redistributable component at the toolkit's manifest, by digest), init | timelines |
| `ast-grep`, `py-spy`, `clangd` 22, `clang-format` 19.1.7 | `requirements.lock` (the environment) | structural code search; live Python profiling; the editor's language server, at the pinned clang-tidy's LLVM major; the formatter `.clang-format` names |
| `graphviz`, `sqlite3` | a host's own | dependency rendering, the store's record index inspection |
| `universal-ctags` | a host's own | cross-referencing the `csrc/` tree |
| `jq`, `fd` (via `fd-find`) | a host's own | the shell one-liners this repo's own docs use |
| `clang-tools-14` (clang-query) | a host's own | AST queries the lints and an author use; clang-tidy is the graph's pinned one (`@clang_tidy`), run by the unit lints |
| Python 3.11.13, `requirements.lock` | the graph's environment (`@fsla_env`, the lock generated by `uv pip compile`, see `requirements.in`'s header), each checkout's venv over it (`bazel run //:dev_env`) | the tree's one Python environment, the tests' `pytest-timeout` and `hypothesis` among it |
