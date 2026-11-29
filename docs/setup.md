# Developer setup — the dev container

This page is the whole story for a DEVELOPER's machine: someone who is going to
compile the kernels, run the battery, and use the reading/searching/profiling
tools the docs use. It is not for a USER of the package — a user
installs the prebuilt wheel (`README.md`), takes the binary inside it
on faith, and never runs anything in this file.

The closed-world build (`docs/build.md`) is gated on an EXACT `ptxas` string and an exact set of the surrounding
tools the docs name (`clangd`, `ast-grep`, ...). Reproducing that by hand on a new machine is
exactly the kind of silent drift the rest of this repository refuses, so every one of them is a pin the graph or init
installs, on a host and in the devbox container alike (`//:image`, `.devcontainer/`): an isolated, portable machine for
a box with no host of its own to set up, which runs the host's same loop.

## 0. The dev environment: `tools/dev.py`

Everything this tree needs from a machine -- the CUDA toolkit, Nsight Compute,
the build's limit, the lock files, the SM
clock, the measurements store and the worktrees folder -- is one
directory of JSON files, the dev config (`~/.config/fsla/`,
`docs/internals/tools/dev_config.md`, KERNEL_STANDARDS §23). One command sets a
machine up and checks it (`docs/internals/tools/dev.md`):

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
bazel run //:init                       # detect, install pinned tools, wire the commit gate, check
bazel run //:clock -- --mhz 1665        # once per host: lock the SM clock (one administrator prompt under WSL)
bazel run //:check                      # every dependency, one row each; exit 1 on a red
bazel run //:dev_slice                  # host.build_limit "machine" only: the build's slice, sized from the machine
bazel run //:dev_env                    # this checkout's venv, which its commit gate runs from
bazel run //:worktree -- <name> <sha>   # a worktree under the machine's cap, its venv and gate, its extension
bazel --worktree remove                 # in a worktree: remove it, its Bazel output base first
```

On a machine with a Claude Code configuration (`~/.claude`), `init` also installs the dispatcher that fires the checkout's
tracked action hooks from any session, rooted by `workspace.hook_roots` in the dev config (edit it there, never the derived
`~/.claude/repo_hooks_roots.json`); why and how: [`dev.md`](internals/tools/dev.md#action-hooks).

## 1. Host prerequisites

* **An NVIDIA driver for the toolchain's CUDA major.** The toolchain is `cu13` (CUDA 13.5,
  fsla-devtools' `pins/cuda_toolkit_pin.json`), so any driver >= 580 works. This repo's own dev box runs driver `595.95` against an
  RTX 3080 Ti, which builds, lints and checks SASS but runs no GPU test: master is hopper only, and every GPU test
  runs on a rented H100.
* **Docker**, with the NVIDIA container runtime wired in:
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
    the container. Run it BEFORE anything else on a fresh machine;
    `bazel run //:container_check` (step 3) is the whole proof.
* **git**, to clone the repo and (for a developer) create worktrees.

### <a id="the-build-limit"></a>The build's limit: one server, or the machine's slice

How much of the machine the builds take is `host.build_limit` in the dev config's `host.json`, chosen there and never
detected (fsla-devtools' README, "The build's limit"). The budget is the machine's: its CPUs less two, memory throttled
past 75 % of it and a process killed only past 87.5 %, the rest kept for the shells and agents.

* **"server"** (the default; a rented box, CI, the devbox container): each Bazel server is told the budget and nothing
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

  Then `"build_limit": "machine"` in `host.json` and `bazel run //:dev_slice`, which writes
  `~/.config/systemd/user/fsla-build.slice` from the machine's budget, reloads the user's manager and starts the slice.
  `bazel run //:check` holds every piece -- systemd running, the user manager answering, the controllers delegated, the
  slice installed with its limits in force, every live Bazel server inside it -- and names the fix of each that is
  missing. The front door starts each workspace's server in a scope of the slice and restarts one it finds outside.
* **The devbox container** runs "server" (its config's default): one server, on a machine of its own, with no systemd.
  Its group is root's to make, and Docker -- root -- makes it: the launcher (`bazel run //:container_check`,
  `bazel run //:container_compose`, `tools/dev.py`'s `_limits`) starts the container with the host's build budget,
  `--cpus` its CPUs and `--memory` its MemoryMax, so the container's builds are held to what the machine gives
  builds. On a desk the container's group sits beside the slice, not inside it: a container check is run when the
  desk's own builds are quiet.

### <a id="the-devices"></a>The machine's devices: chosen, never detected

What every device tier, lane and device instrument run on this machine is keyed on (its execution platform's
`gpu_devices`) is `host.devices` in the dev config's `host.json`: each GPU's `name`, `uuid`, `driver`, `compute_cap` and `memory_mib`, as nvidia-smi names them. The graph
never runs nvidia-smi (the front door writes the identity into this machine's platform from the config alone); `bazel run
//:check` holds the config to the driver and, on a mismatch, prints the exact `"devices": [...]` line to set. A desk
sets it once and again when its driver moves; a rented box's image or provisioning writes it from the
instance's GPU. A machine with no GPU leaves it unset, and a device tier there is skipped (refused, asked for by name).

## <a id="the-devbox-image"></a>2. The devbox image

The devbox image (`//:image`) is a graph target and a thin wrapper around the bootstrap: what a host supplies itself
before the graph, and nothing the graph or the bootstrap installs. rules_oci writes it as files in the standard image
format, so Docker only runs it; `bazel run //:image_load` hands it to Docker as `fsla-devbox:latest`. Its base is
`buildpack-deps:jammy` by digest (MODULE.bazel's `devbox_base`: a Docker Official Image, Ubuntu 22.04 with git, gcc,
python3 and curl); on it, the OS packages the base lacks (vim, less, jq, fd, ctags, graphviz, sqlite3, clang-query),
pinned: rules_distroless resolves them against Ubuntu's archive snapshot of the base image's day, its indexes' digests
recorded in MODULE.bazel.lock and every package fetched by the digest they list; then the packages' commands under the
names their alternatives give them, and `~/.local/bin` first on PATH, where the bootstrap links `bazel` as on a host.
A package layer carries its whole closure, the base's core packages among them, so `bazel test //:devbox_packages`
holds that every package the base already has is at the base's version (2026-11-08: 182 packages, 130 of them the
base's, none at another version). The base merges /usr (its top-level links into it, read from the base itself:
`/bin`, `/lib`, `/lib32`, `/lib64`, `/libx32`, `/sbin`), and a layer whose directories sit there would replace the
links, so the packages' files go under /usr as dpkg writes them through the links (`tools/usrmerge_layer.py`), and the
check refuses a layer with anything left there. 1.4 GB.

Its identity is its content digest, which the tree names in `tools/devbox_image.json` (a committed file the graph writes:
`bazel run //:devbox_image_update`, [`build-graph.md#committed-files`](build-graph.md#committed-files)). The commit gate builds the
image and refuses a tree whose image is another, and a change to the name without a passing container check for the
new digest (KERNEL_STANDARDS §23 (3)). A commit that leaves the image alone needs no Docker, which a rented box (itself
a container) does not have.

**Published:** after a green check that renames it, `bazel run //:image_push` publishes the image to Docker Hub as
`blakeresearch/fsla-devbox:<the digest's first 12 digits>`, public like the namespace's other images. A rented box
starts from `blakeresearch/fsla-devbox@<the digest tools/devbox_image.json names>` and runs the loop inside (§3).

## 3. Prove it, then open it

```bash
bazel run //:container_check
```

is the clean room: the host's own loop, step by step, in the image on fresh volumes of its own, each step timed. The
container clones this checkout from its git directory, mounted read-only, at its commit with its staged change applied, so its tree is the commit
as git will write it. Inside it then runs `python3 bazel/bazel --bootstrap`, `bazel run //:init`, `bazel run //:dev_env`,
`bazel run //:check` (init's own check runs before the checkout's venv exists, so its gate row is red by design; this
one is the verdict) and the commit gate; then the GPU and a call through torch's flash backend, the host's agent
answering through its mounted socket and a lock the HOST holds seen as held inside (so one set of locks governs host and
container, KERNEL_STANDARDS §14 addendum), and an iteration build of
the library for the device's architecture, imported. The result, each step's time and the cold start (the clone, the
bootstrap, init and the venv: what a fresh machine pays before it can work) are stored through `fsla_devtools.results` at
`environment` under the image's digest. A green
run's volumes go with it; a red run's stay for a look until the next run.

**What a container shares with the host:** the host's lock directory (`host.lock_dir`: the quiet lock and the named
file locks) and the host agent's directory (`host.agent_dir`, its socket inside: the GPU lock and the clock lock),
read-only, each at the one path every machine's config defaults to (`/tmp/fsla-locks`, `/var/tmp/fsla-agent`), so the
container's own default config names the host's locks with nothing to detect (the container check starts the host's
agent first; a long-lived container's command finds none where the host's agent idled out between its own commands:
`bazel --agent start` on the host), and under
WSL the directory above `host.wsl_lib` (`/usr/lib/wsl`) read-only: the image's loader path starts at
`/usr/lib/wsl/lib`, and without the Windows driver's libraries there CUDA fails to initialize inside the container with
error 500 even though `nvidia-smi` works (measured 2026-09-12, Docker Desktop 20.10.17, driver 595.95). The whole
directory, not `lib/` alone: that `libcuda` is a loader that opens the driver store beside it. Nothing else: the
container's checkouts, tools, caches and environment are its own, a second copy of the downloads on Docker's disk.

**VS Code / Claude Code:** "Reopen in Container". `.devcontainer/devcontainer.json` runs `bazel run
//:container_compose` as its `initializeCommand`, which hands the image to Docker and writes
`.devcontainer/compose.local.yaml` (never committed): the image's tag, the devbox's volumes and the mounts above. The
`fsla` service of `.devcontainer/compose.yaml` then runs on the devbox's own volumes, once a machine: `fsla-devbox-home`
at `/root` (the pinned tools, Bazel's caches, the bundles' checkouts) and `fsla-devbox-work` at `/workspace` (the
checkouts). Inside, clone this checkout into `/workspace/fsla` (fsla-devtools is the pin's, fsla-results the graph's data pin and fsla-bench
consumes this tree, none cloned beside it), then run the host's loop there.

**Without an editor:** `bazel run //:container_compose`, then
`docker compose -f .devcontainer/compose.yaml -f .devcontainer/compose.local.yaml run --rm fsla bash`.

Inside, the SM clock is not locked: the lock is a host act (`bazel run //:clock`), and rows measured in the container
record `clock_locked = false`.

## 3b. The linker is the graph's

`mold` is THE extension's linker unconditionally (Blake, 2026-08-28), no fallback to `ld.bfd`/`ld.gold`. The graph
fetches the pinned release itself (`@mold`, by fsla-devtools' `pins/mold_pin.json`'s digest) and links with it, so the container and
the host link with the byte-identical binary and no machine installs one.

## 3c. The checkout's venv: many worktrees on one environment

Each checkout needs its OWN `fsla` (its own library, matching its own commit), but installing the whole
`requirements.lock` for every worktree is minutes of identical bytes. The graph composes the environment from the
lock's wheels, held once in the shared repository cache (docs/build-graph.md#environment), and `bazel run //:dev_env`
writes each checkout a venv over the composed tree in its output base, `venv-<checkout>` beside the checkout ([`internals/tools/dev.md`](internals/tools/dev.md)). It holds the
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
(fsla-devtools' worktree tool, [`internals/tools/dev.md`](internals/tools/dev.md)), and runs both targets in it. It verifies from inside the
new worktree: `python -c` puts its own working directory first on `sys.path`, so a check launched from another worktree
imports that worktree's `fsla`.

## 4. First build of the SHIPPED set

```bash
bazel run //:library         # every built architecture, every arm: the shipped build, in .bazel/bin/fsla_cu13/
bazel run //:ratify -- --census    # its registers and spills, read from the build's own compiles
```

The library's gates run on every build (`docs/build-graph.md#gates`): the toolkit's tools the pin's (rule 1), every
architecture a built one (rule 3), the vendored CUTLASS its pin's (rule 5), the SASS gate
and the arm gate. The census is a report on demand (`docs/build-graph.md#census`); it reads the build's own compiles, so
it needs the toolchain and no GPU.

## 5. Run the battery

```bash
bazel test //:lane     # every test tier: cpu, lab, unit_cuda, oracle, integration
```

This is the battery `docs/testing.md` "Running it" names; the session-scoped
`gpu_lock()` fixture in `tests/conftest.py` serializes GPU-touching runs the
way it does on the bare host — the container adds no scheduling of its own. The wall time is
`docs/testing.md`'s.

## 6. Measure this checkout

```bash
bazel build //measure:store_static_manifest
bazel run //measure:session_entmax
```

The first builds the graph's library (whose build runs the SASS gate) and records its static manifests. The session builds the entmax solve's timing entry on its layer cell
(`measure/BUILD.bazel`) and times it under the GPU and clock locks, stored as one sample at its label, `@fsla//measure:session_entmax`. A member
this binary cannot run is recorded as that member's failure in the session's output, not skipped, and a session in
which nothing set up fails -- which is the check this step stands in for: that the graph's build in the container
carries the subjects a session measures.

## <a id="the-devbox"></a>What's in the image, and why: the devbox

The devbox has every tool a developer needs, each pinned, and every tool outside the graph pinned into the image or the
dev setup. The devbox's own tools (`tools/dev.py`'s `DEV_TOOLS`) are one pin each, which init installs into its own
versioned folder under `host.tools_dir`, one copy a machine (in the container, on its home volume); each checkout's venv
links them (`bazel run //:dev_env`), so an activated venv has them first on PATH and the system's own tools are
untouched. The environment's developer commands come with
`requirements.lock`, on the same venv's bin. The tree's own code reaches a pinned tool by its pin or recorded path; a
check finds the environment's commands (ast-grep, ruff) on the PATH the graph or the venv sets, which is the
environment's own. THE GAP: the rows sourced from the OS's packages are pinned in the image (its package layer) but
on a host they are the host OS's own, which init does not install.

| Tool | Source | Role |
|---|---|---|
| the CUDA toolkit: `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `cu++filt`, `compute-sanitizer` | fsla-devtools' `pins/cuda_toolkit_pin.json` (NVIDIA's redistributable components, by the manifest's digest), fetched by the graph as `@cuda_tools` and read through `dev_config.cuda_home()`; on no PATH (torch takes its toolkit from the nvcc on PATH without following links) | the ratified toolchain (`docs/build.md` rule 1, `cu13`: CUDA 13.5, V13.5.37) for every tool outside the graph's own rules; the same copy is the test tiers' and the binary gates' |
| `mold` 2.42.0 | fsla-devtools' `pins/mold_pin.json`, the graph's `@mold` | the extension's only linker |
| Nsight Compute 2026.4 | fsla-devtools' `pins/nsight_compute_pin.json` (NVIDIA's redistributable component at the toolkit's manifest, by digest), the graph's `@nsight_compute` | the profiler every profiled run takes: the lab's rows and its `ledger`, a perf-cell row |
| Nsight Systems 2026.5 | fsla-devtools' `pins/nsight_systems_pin.json` (NVIDIA's redistributable component at the toolkit's manifest, by digest), init | timelines |
| `ast-grep`, `py-spy`, `clangd` 22, `clang-format` 19.1.7 | `requirements.lock` (the environment) | structural code search; live Python profiling; the editor's language server, at the pinned clang-tidy's LLVM major; the formatter `.clang-format` names |
| `graphviz`, `sqlite3` | the image's package layer; a host's own | dependency rendering, the store's record index inspection |
| `universal-ctags` | the image's package layer; a host's own | cross-referencing the `csrc/` tree |
| `jq`, `fd` (via `fd-find`) | the image's package layer; a host's own | the shell one-liners this repo's own docs use |
| `clang-tools-14` (clang-query) | the image's package layer; a host's own | AST queries the lints and an author use; clang-tidy is the graph's pinned one (`@clang_tidy`), run by the unit lints |
| Python 3.11.13, `requirements.lock` | the graph's environment (`@fsla_env`, the lock generated by `uv pip compile`, see `requirements.in`'s header), each checkout's venv over it (`bazel run //:dev_env`) | the tree's one Python environment, the tests' `pytest-timeout` and `hypothesis` among it |
