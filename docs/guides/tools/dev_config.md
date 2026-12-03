# `tools/dev_config.py` — every machine-dependent value, in one directory

`docs/rules/structure/self-contained.md`. A value that depends on the machine lives in the dev config directory and is read through
this loader. Examples are where the CUDA toolkit is, how many compile slots the host has, how the SM clock is
locked, and where the measurements record is. The tree never reads a setting from the process environment, and
never spells a machine path in a tool.

**The directory** is `~/.config/fsla/`, or the directory the `FSLA_DEV_CONFIG` variable names (a test). It holds one JSON file per section. A missing file or key takes its declared default. An undeclared file
or key is refused, so a typo fails instead of silently taking the default.

**The reader is fsla-devtools'** (`fsla_devtools.config`), and so are the `host` and `clock` sections: the machine's
locks (`fsla_devtools.locks`) read them, for every repository and container on the host. This loader declares fsla's
own sections beside them and, owning the directory, refuses a file no section declares. fsla-devtools is a development
dependency, pinned in `MODULE.bazel` (its module's `git_override`): the graph's environment carries it from the module's
source, and `bazel run //:init` links into each checkout's venv the devtools that checkout's front door runs (its
pin's, under the build cache; `workspace.devtools` overrides it).

| file | keys |
|---|---|
| `toolchain.json` | `cuda_home` (a CUDA toolkit older checkouts' files name; this tree uses the graph's, `@cuda_tools` pinned by fsla-devtools' `pins/cuda_toolkit_pin.json`, `cuda_home()`), `ncu` (a Nsight Compute CLI older checkouts' files name; this tree reads none of it, its profiled runs take the graph's `@nsight_compute`), `mold` (older checkouts' linker; this tree reads none of it, its graph links with its own mold), `clang_tidy` (the host's clang-tidy, which checkouts before the build graph's unit lints install and read; this tree reads none of it) |
| `readers/<reader>.json` (`machine`, `agent`, `front_door`; the router's file is the router's owner's alone, never read here) | `build_limit` ("server" or "machine": the build's limit, [setup](../setup.md#the-build-limit)), `nvcc_threads` (handed to an older commit a bundle builds), `disk_cache_max_gb` and `repo_contents_max_age_days` (Bazel's caches' bounds), `agent_dir` and `agent_idle_secs` (the host agent, which holds every lock: the GPU, quiet and clock locks and the named file locks), `gpu_shared_slots`, `nice`, `locks_trace`, `scratch`, `build_cache` (the build systems' caches: the graph's under `bazel/`), `tools_dir` and `bazel` (the pinned tools' folder and `bazel`'s link, [the bootstrap](#bootstrap)), `repositories`, `worktree_cap` and `bazel_output_roots` (the machine's worktree cap and where a worktree's output base is), `free_floor_gb` and `watched_filesystems` (the free-space floor under every build), `downloads_max_age_days` (the repository cache's download trim) -- the machine's disk, fsla-devtools' (its README's "The machine's disk") -- `windows_system32`, `wsl_lib` |
| `clock.json` | `ghz`, `lock`, `unlock` (null `ghz`: the host measures unlocked) |
| `store.json` | `root` (the measurements store: a checkout of the data repository, fsla-results; fsla-devtools' section, with no default, which `init` writes as the sibling `fsla-results`; read, and checked, by the commands that store, not by `check`) |
| `workspace.json` | `suite` (a fsla-bench checkout older checkouts' files name; this tree reads none of it: fsla-bench consumes this tree, nothing here runs it), `devtools` (the override of every checkout's pinned fsla-devtools, for developing fsla-devtools: unset, each front door runs and each venv links its pin's checkout), `worktrees` (the one folder worktrees live in), `hook_roots` (the folders the action-hook dispatcher may run a checkout's hooks under; null: this repository's checkouts and `worktrees`), `base_venv` (a venv the checkouts on the machine whose hooks run from it read; this tree reads none of it) |

<a id="bootstrap"></a>**Before the reader is importable.** The graph's front door (`bazel/front_door.py`, a stub of the
standard library over `fsla_devtools.graph.front_door`) runs under the machine's `python3`, before any venv exists. It
reads one value the standard-library way -- `workspace.devtools`, from `workspace.json` in the directory the reader's
own rule names, else the fsla-devtools commit `MODULE.bazel` pins, checked out under the build cache -- and imports the
front door, the reader and the locks from that checkout. Run by `python3` (`python3 bazel/bazel --bootstrap`), it is the machine's one step outside
the graph: fsla-devtools' bootstrap (`fsla_devtools.pinned`), the pinned bazelisk and the `bazel` link (`front_door.bazel`),
since nothing can `bazel run` before `bazel` exists; `--bootstrap --bin-dir` prints the link's directory, for a PATH
that lacks it (CI's runner, `.github/actions/graph`, where the stub fetches the pinned commit). Every tool pin, bazelisk's among them, is fsla-devtools' (`pins/`), read and found by its
`fsla_devtools.pinned` (`read_pin`, `installed`); this tree holds none. The sibling checkouts' location (`SIBLINGS`,
what `init` names `store.root`) is defined in `tools/dev_config.py`; the stub
reads no sibling (it runs the pinned commit, or `workspace.devtools` where the dev config sets it).

Each key's type, default and meaning are declared in `SCHEMA`. `bazel run //:show` prints every
resolved value and the file it came from ([dev.md](dev.md)).

**The API.**
- `get("section.key")` returns a value.
- `cuda_home()` and `cuda_bin(tool)` resolve the toolkit: the graph's (`@cuda_tools`, pinned by
  fsla-devtools' `pins/cuda_toolkit_pin.json`) -- in a test tier the copy the tier hands in (`FSLA_CUDA_HOME`), else the graph's repository
  (`bazel query --output=location @cuda_tools//:bin/nvcc`); there is no second install. Every compile, disassembly and assembler check outside the graph's own rules uses them, so
  the ptxas a gate reads is the one the build ran.
- `scratch(name)` returns a tool's scratch directory, this checkout's own: `<machine.scratch>/<digest>/<name>`, where
  `<digest>` is the first 12 hex digits of the SHA-256 of the checkout's absolute root path (`/tmp/fsla/<digest>/cubins`
  for the cubins a tool extracts, by default). Two checkouts of one machine write
  different directories; no environment variable names it. The digest, not a directory inside the checkout, because
  what a run leaves (a record, a dump, the cubins ratify extracts) is bulky, is read back by no one, and `machine.scratch` is
  the one place the machine's config already puts it (`bazel run //:check` prints this checkout's directory). It holds
  no compile: a compile is the graph's action, whose outputs Bazel keeps.
- `windows_tool(rel)` returns a Windows tool under WSL.
- `ncu()` returns the pinned Nsight Compute (fsla-devtools' `pinned.installed`), refusing until init installed it.
- `detect()` returns what `init` writes.
- `reload()` rereads the files, here and in the locks' reader, for a test that points `FSLA_DEV_CONFIG` at a
  temporary directory.

**Environment variables that remain.** One list in the loader names them, and nothing else may read one.
`tools/lint/lint_standards.py` enforces this: it checks Python reads through the syntax tree (constants and
f-string prefixes resolved) and shell expansions.
- `HANDOFFS`: values one of the tree's own processes passes to a child it starts.
  - `FSLA_DEV_CONFIG` itself: a check of the commit sets it from the checkout's `.bazel/dev-config`, the front door's
    link to the directory it ran with, so no test's key carries the machine's config path; a CPU tier sets it to the
    machine's config, an input (the locks' keys of its config); a device tier to its platform's backend's config, an input
    (on this machine the same file, on a remote pool's none: the defaults); neither reads a path of the checkout.
  - The graph's copy of the pinned toolkit a test tier hands its tests (`FSLA_CUDA_HOME`).
  - The root of fsla-devtools' module a test tier hands its tests, whose `pins/` they read (`FSLA_DEVTOOLS`).
  - The directory that holds warpline's Python package, which a `checker_run` target hands its tool and a perf-cell row's
    action carries (`FSLA_WARPLINE_PYTHON`).
  - The directory that holds the library's stamped variant as the plugin's package, which a perf-cell row's action hands
    its stamped task (`bazel/perf_run.bzl`'s `perf_run`, `FSLA_STAMPED_LIBRARY`, [`common/trace.md`](../../specs/measurement/stamps.md)).
  - The pinned C++ toolchain's root, whose `c++filt` a tool that demangles runs (`tools/kernels.py`'s `demangle`), never the
    machine's: the census checks, `ratify_run`, the `checker_run` targets, the demangling lint's fixtures and the CPU test tier hand it
    (`FSLA_HOST_TOOLCHAIN`).
  - pytest-xdist's worker id.
  - The agent harness's campaign directory.
  - The login name printed into the sudoers rule `bazel run //:clock` suggests (`USER`).
  - The search path bazelisk hands what it runs, the front door's directory first (`PATH`; `check` finds the user's
    `bazel` past it).

  The Bazel release bazelisk hands the front door (`BAZEL_REAL`), and the bundle cache (`FSLA_GRAPH_BUNDLES`) and the
  shared store (`FSLA_GRAPH_STORE`) the front door hands the graph's repositories, are fsla-devtools' to read, not this
  tree's.

What one build is, is the graph's settings (`--//:archs` and the arm and part settings, `docs/guides/build-graph.md#compile`),
never an environment variable.

No tool spells a `/usr/local/cuda/bin/...` or `/mnt/c/Windows/...` path
(`tools/lint/lint_standards.py` refuses them).
