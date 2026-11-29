"""FSLA-DEVTOOLS' RULES BOUND TO THIS WORKSPACE (docs/build-graph.md#rules): each handed the environment
(`@fsla_env`), the tracked tree (`@fsla_tree`) and the workspace's own labels."""

load("//bazel:arms.bzl", "ARM_FAMILIES")
load(
    "@fsla_devtools//bazel:defs.bzl",
    _checkout_test = "checkout_test",
    _device_lane = "device_lane",
    _diff_side = "diff_side",
    _docrefs_test = "docrefs_test",
    _hermetic_test = "hermetic_test",
    _instrument = "instrument",
    _interleaved_timing = "interleaved_timing",
    _measure_memory = "measure_memory",
    _pytest_tier = "pytest_tier",
    _results_store = "results_store",
    _timing_bundle = "timing_bundle",
    _timing_entry = "timing_entry",
    _tool_run = "tool_run",
    _tool_test = "tool_test",
    _tree_part = "tree_part",
    _tree_test = "tree_test",
    _workspace_stamp = "workspace_stamp",
)
load("@fsla_env//:flags.bzl", "VENV")
load("@fsla_tree//:tree.bzl", "TRACKED")

#: THE GENERIC RULES are fsla-devtools' (`@fsla_devtools//bazel:defs.bzl`), each handed this workspace's environment:
#: its environment by label (VENV), its interpreter, the tracked tree (TRACKED) and the pinned toolkit; a device step is keyed
#: on its execution platform, never on a devices' identity input

def tree_test(**kwargs):
    """A check over the tree's tracked files, the environment's tools on PATH: one test, cached on what it reads."""
    _tree_test(venv = VENV, **kwargs)

def tool_test(**kwargs):
    """A check that is one run of a tree tool over files the graph names, on the environment's base interpreter."""
    _tool_test(python = Label("@fsla_env//:python"), **kwargs)

def checkout_test(name, cmd, **kwargs):
    """A check of the commit, run in the checkout, outside the sandbox, never cached."""
    _checkout_test(name = name, cmd = cmd, venv = VENV, anchor = Label("//:MODULE.bazel"), **kwargs)

def docrefs_test(**kwargs):
    """The doc references (fsla-devtools' `fsla_devtools.docrefs`), on the environment's interpreter, in the checkout."""
    _docrefs_test(python = Label("@fsla_env//:python"), tool = Label("@docrefs//:docrefs.py"),
                  anchor = Label("//:MODULE.bazel"), **kwargs)

def tool_run(**kwargs):
    """A tree tool run by `bazel run` in the checkout, on its own venv or the environment's interpreter
    (docs/build-graph.md#use): its arguments follow `--`."""
    _tool_run(venv = VENV, **kwargs)

def hermetic_test(**kwargs):
    """THE HERMETIC CHECK (fsla-devtools' `hermetic_test`, docs/build-graph.md#rules): the gate's targets read whole, on
    the environment's interpreter; the tree compiles C++, so its one toolchain is the pinned one."""
    _hermetic_test(venv = VENV, cc = True, **kwargs)

#: THIS TREE'S BUNDLE LAYOUT (docs/measurement.md#entries): the arm tables laid out where `measure/provider.py` reads a
#: tree's (`build/generated`); `fsla` and the extension must load from inside the bundle
_ARM_TABLES = {Label("//csrc/fsla:%s_table" % family): "build/generated/%s_arms.py" % family for family in ARM_FAMILIES}

def timing_bundle(name, **kwargs):
    """A BUNDLE of this tree (docs/measurement.md#entries): the Python its executors import and the library with its
    build record, the arm tables laid out where `measure/provider.py` reads them, on the composed environment."""
    _timing_bundle(name = name, layout = _ARM_TABLES, venv = VENV, python = Label("@fsla_env//:python"), **kwargs)

def timing_entry(name, **kwargs):
    """A timing entry of this tree: an executor of `measure/provider.py` on cells (`@fsla_cells//:<cell>`), or the clock
    reader (`kind = "clock"`), in this tree's bundle (`//measure:bundle`)."""
    _timing_entry(name = name, bundle = Label("//measure:bundle"), **kwargs)

def diff_side(name, **kwargs):
    """A DIFF SIDE of this tree (docs/measurement.md#the-diffs): an executor of `tests/oracle/sides.py` on cells, in the
    sides' bundle (`//measure:side_bundle`)."""
    _diff_side(name = name, bundle = Label("//measure:side_bundle"), **kwargs)

def interleaved_timing(name, **kwargs):
    """An interleaved session over timing entries, or their null gate, stored by `bazel run` at its own label
    (docs/measurement.md#sessions)."""
    _interleaved_timing(name = name, workspace = native.module_name(), venv = VENV, **kwargs)

def measure_memory(name, **kwargs):
    """A memory pass over timing entries, stored by `bazel run` at its own label (docs/measurement.md#sessions)."""
    _measure_memory(name = name, workspace = native.module_name(), venv = VENV, **kwargs)

#: a device step's JIT (Triton's driver, compiled when a kernel first runs) compiles against the pinned interpreter's
#: headers, a device tier's and a device instrument's alike
_DEVICE = {"python_headers": Label("//bazel:python_headers")}

def instrument(name, needs = [], **kwargs):
    """AN INSTRUMENT (docs/measurement.md#instruments): a tool's JSON over the files it reads, on the environment's
    interpreter, a build output; one on the device declares its `needs` (and `timeout_s`) and is a device action, routed
    by them as a device tier is and keyed on the platform it ran on (fsla-devtools' README.md#instruments), its JIT handed
    the graph's compiler and the pinned interpreter's headers as a device tier's is (`_DEVICE`)."""
    _instrument(name = name, venv = VENV, needs = needs, **((_DEVICE if needs else {}) | kwargs))

def results_store(name, **kwargs):
    """A BUILD OUTPUT'S RECORD (docs/measurement.md#instruments): `bazel build` stores each of its files at this target's
    label through the store step (fsla-devtools' README.md#the-store-step), unless the store already holds it; `manual`,
    and compatible only on a machine whose sandbox mounts a store."""
    _results_store(name = name, workspace = native.module_name(), venv = VENV, python = Label("@fsla_env//:python"), **kwargs)

def workspace_stamp(name):
    """The workspace's stamp as `<name>.stamp.json`: the commit a program run by `bazel run` stores what it measured
    against (the lab's runs, `lab_run`)."""
    _workspace_stamp(name = name, python = Label("@fsla_env//:python"))

def tree_part(parts = {}):
    """This package's part of the tree (`git ls-files`, @fsla_tree): `tracked`, `tracked_python` and each of `parts`."""
    _tree_part(TRACKED, parts)

#: THE TEST TIERS (docs/testing.md#running-it): each tier one target, as pytest runs it, on the environment with the
#: pinned toolkit the tests compile with (an input, so a new one reruns them); a tier's dev config is an input, never a path
#: of the checkout: a CPU tier's the machine's (the locks' keys), a device tier's its platform's backend's
#: (fsla-devtools' README.md#the-local-sandbox)
_TIER_TOOLKIT = {
    "nvcc": Label("@cuda_tools//:bin/nvcc"),
    "toolkit": Label("@cuda_tools//:toolkit"),
}

def pytest_tier(name, needs = [], **kwargs):
    """A test tier as one target: it takes the machine's locks itself (tests/conftest.py). A device tier declares what it
    needs of its execution platform (`needs`, fsla-devtools' README.md#gpu-routing), which routes it to the first of the
    machine's platforms that has it and keys its pass on that platform; it takes the server's GPU (`resources:gpu:1`),
    and a machine none of whose platforms has it skips it."""
    _pytest_tier(name = name, venv = VENV, needs = needs, **(_TIER_TOOLKIT | (_DEVICE if needs else {}) | kwargs))

def device_lane(name, cmd, needs, **kwargs):
    """A device lane: a command over the tree and the library on a device, as a device tier runs (routed by its `needs`,
    keyed on its platform), never part of a suite a commit runs (`manual`)."""
    _device_lane(name = name, cmd = cmd, venv = VENV, needs = needs, **(_TIER_TOOLKIT | _DEVICE | kwargs))
