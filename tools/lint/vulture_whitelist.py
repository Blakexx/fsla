#!/usr/bin/env python3
"""VULTURE WHITELIST, read by `tools/lint/run_vulture.sh` (which `tools/lint/ratchet.py vulture` gates).

vulture's own convention: a whitelist is Python source that REFERENCES every
name vulture would otherwise flag, so it disappears from the report; it is
never executed, only parsed. Every entry below is a GENUINE DYNAMIC USE --
a name some FRAMEWORK reads by convention, never by an explicit call vulture's
static analysis can see -- with a one-line reason. Anything
NOT listed here that vulture still flags is a real candidate to delete, never
silenced by omission.

Run `bazel test //:ratchet_vulture`, which owns the scan: the Python packages, the tools, the batteries, the benches
and the graph's action scripts (`bazel/`, CALLERS of the tools' gates), with this file as the last argument.
"""


class _Whitelist:
    """vulture's own idiom (see its README "Handling false positives"): a
    referenced ATTRIBUTE never triggers "unused", so every genuinely-dynamic
    name is listed here as `_.name` -- a bare module-level assignment
    (`pytestmark = None`) does NOT work, it is itself a new "unused variable"
    (measured: tried first, vulture flagged this very file)."""

    # pytest reads a module-level `pytestmark` attribute automatically to apply
    # markers (e.g. `pytest.mark.skipif(...)`) to every test in the file; it is
    # never referenced by name anywhere in the file itself, which is exactly
    # what vulture's "unused variable" heuristic flags. Present in every
    # tests/{oracle,integration,unit}/test_*.py file that needs a module-wide
    # skip or GPU marker (27 files, measured 2026-08-29).
    pytestmark = None

    # pytest HOOKS: a conftest's `pytest_addoption` and `pytest_configure` are called by the framework, found by
    # their names. `tests/conftest.py` registers `--oracle-margins` with them.
    pytest_addoption = None
    pytest_configure = None
    #: and the hooks of `requires_kernel` (the strict xfail on the not-built refusal, its summary line)
    pytest_collection_modifyitems = None
    pytest_pyfunc_call = None
    pytest_terminal_summary = None

    #: PEP 562: the interpreter calls a module's `__getattr__` and `__dir__` for a name it does not hold and for
    #: `dir(module)`; `fsla/__init__.py` gives each public name from them when it is first asked for
    __getattr__ = None
    __dir__ = None

    # THE TIMING ENTRIES' EXECUTORS: an entry's worker calls them from their `module:function` strings in
    # `measure/BUILD.bazel` and `measure/entries.bzl` (`measure/provider.py`'s `timed`, `read_clock`).
    timed = None
    read_clock = None

    # THE DIFF SIDES (`tests/oracle/sides.py`) are executors a `diff_side` names by `module:function` string
    # (`measure/entries.bzl`'s SURFACES), called by the side's program and never by name in code.
    # THE CARRY ORACLE'S GUARDS (`tests/oracle/fixtures.py`): the device-side freshness stamp
    # every carry oracle test asks first (docs/guides/building.md: the extension trap); the tests that call them
    # land with the carry's components, and the guards are kept rather than re-derived then.
    assert_fresh_binary = None

    # torch calls `forward` through `Module.__call__`, never by name: every `nn.Module` in the tree defines one and
    # none of them is called explicitly. 13 sites, measured 2026-09-15 (`fsla/layer.py`, `fsla/routing/`'s decay,
    # producer, side_gain and entmax bodies, and the module stubs three tests define).
    forward = None

    # pytest FIXTURE FUNCTIONS in the root conftest: an `autouse` fixture is called by the framework for every test
    # and never named anywhere, and a non-autouse one is reached through `request.getfixturevalue(NAME)` -- a string.
    poison_torch_memory = None

    # DOCUMENTED PUBLIC SURFACE, read by a user rather than by this tree: `Activation`, the spec-facing
    # type alias (docs/specs/interface/op.md).
    Activation = None

    # PEP 517's BUILD BACKEND HOOKS, which pip calls by name on `pyproject.toml`'s backend
    # (`tools/no_source_build.py`): each refuses a source build.
    build_wheel = None
    build_sdist = None
    build_editable = None

    # zoology's `Hybrid` reads a layer's `state_size(sequence_length=...)` by name when it sizes a model.
    state_size = None
    sequence_length = None

    # `zipfile.ZipInfo` FIELDS ARE READ BY THE WRITER, not by us: `tools/wheels.py` sets `external_attr` (the POSIX
    # mode) and `compress_type` on each member and `zipfile` reads them when it writes the entry.
    external_attr = None
    compress_type = None
    # `shlex.shlex` READS `whitespace_split` and `commenters` when it tokenizes: `tools/lint/graph_only.py` sets them on its
    # lexer.
    whitespace_split = None
    commenters = None
    dont_write_bytecode = None  # sys's flag, set by the front door (bazel/front_door.py): a store vulture reads as unused

    # the routing solve's backward seams (`fsla/routing/entmax/production.py`) keep the signature of the kernel call a later
    # backward design fills, and each refuses by name as not built: their operands are read by that kernel, not here.
    d_output_second = None
    support_words = None

    # THE OPS WHOSE KERNELS ARE NOT BUILT (`fsla.ops._ext.not_built`) keep their interface and refuse by name: the intra's
    # `dependent` launch, and the decode step's operands (`fsla.engine.plan.DecodeOperands`' read and write scales and state
    # plane), are read by the kernel's launch, not here; the decode seam's recorder (`tests/unit/test_decode_seam.py`) is that
    # launch's extension entry, called by attribute, owed with the kernel.
    dependent = None
    read_scale = None
    write_scale = None
    state_plane = None
    fsla_decode_forward = None


_ = _Whitelist()
_referenced = (
    _.pytestmark,
    _.pytest_addoption,
    _.pytest_configure,
    _.pytest_collection_modifyitems,
    _.pytest_pyfunc_call,
    _.pytest_terminal_summary,  # ruff B018: a bare attribute is "useless"
    _.timed,
    _.read_clock,
    _.forward,
    _.poison_torch_memory,
    _.union_table,
    _.v_row_bytes,
    _.y_dtype,
    _.token_bit,
    _.Activation,
    _.state_size,
    _.sequence_length,
    _.external_attr,
    _.compress_type,
    _.whitespace_split,
    _.commenters,
    _.assert_fresh_binary,
    _.d_output_second,
    _.support_words,
    _.dependent,
    _.read_scale,
    _.write_scale,
    _.state_plane,
    _.fsla_decode_forward,
    _.__getattr__,
    _.__dir__,
    _.build_wheel,
    _.build_sdist,
    _.build_editable,
    _.dont_write_bytecode,
)
