"""RATIFY'S RULES: one unit's SASS (`unit_sass`), the census of the library's units (`ratify_census`), a tool on the
census as a test (`census_test`) and ratify's run in the checkout (`ratify_run`)."""

load("//bazel:cuda.bzl", "CudaUnitInfo")
load("@bazel_skylib//lib:shell.bzl", "shell")
load("@fsla_devtools//bazel:defs.bzl", _environment = "environment", _venv_line = "venv_line")
load(":common.bzl", "HOST_TOOLCHAIN_ATTRS", "VENV_ATTRS", "host_toolchain_export", "setting_attrs", "setting_value", "warpline_root")

def _unit_sass_impl(ctx):
    found = [u for u in ctx.attr.library[CudaUnitInfo].units.to_list() if u.source.rsplit("/", 1)[-1].removesuffix(".cu") == ctx.attr.unit]
    if not found:
        fail("%s: %s links no unit named %s" % (ctx.label, ctx.attr.library.label, ctx.attr.unit))
    return [DefaultInfo(files = depset([u.sass for u in found]))]

unit_sass = rule(
    implementation = _unit_sass_impl,
    attrs = {
        "library": attr.label(mandatory = True, providers = [CudaUnitInfo], doc = "the library that links the unit"),
        "unit": attr.string(mandatory = True, doc = "the unit's source, by its name without `.cu`"),
    },
    doc = "One unit's SASS as text, by the graph's own disassembler, for every architecture the build carries: `bazel build //csrc/fsla:<unit>_sass`, " +
          "so a SASS diff never needs a disassembler typed by hand (the file is `_objs/<target>/<unit>.sass` under `.bazel/bin`).",
)

def _census_impl(ctx):
    #: the static manifests of the library's SASS gate, `<stem>.<arch>.manifest.json`: the census reads their figures
    manifests = {f.basename.split(".")[-3]: f for f in ctx.attr.library[OutputGroupInfo].manifest.to_list()}
    tools = {
        "ptxas": ctx.file._ptxas,
        "cuobjdump": ctx.file._cuobjdump,
        "nvdisasm": ctx.file._nvdisasm,
    }
    package, warpline = warpline_root(ctx, ctx.attr._warpline)
    record = ctx.actions.declare_file(ctx.label.name + ".json")
    ctx.actions.write(record, json.encode_indent({
        "manifests": {arch: f.short_path for arch, f in manifests.items()},
        "tools": {name: f.short_path for name, f in tools.items()},
        "toolkit_pin": ctx.file._toolkit_pin.short_path,
        "warpline": package.short_path.rsplit("/", 2)[0],
        "parameters": {"archs": ",".join(setting_value(ctx, "_archs")), "contract": setting_value(ctx, "_contract")},
    }) + "\n")
    files = [record, ctx.file._toolkit_pin] + tools.values() + manifests.values() + warpline
    return [DefaultInfo(files = depset([record]), runfiles = ctx.runfiles(files = files))]

ratify_census = rule(
    implementation = _census_impl,
    attrs = setting_attrs() | {
        "library": attr.label(mandatory = True, providers = [OutputGroupInfo], doc = "the library whose static manifests are read"),
        "_ptxas": attr.label(default = "@cuda_tools//:bin/ptxas", allow_single_file = True),
        "_cuobjdump": attr.label(default = "@cuda_tools//:bin/cuobjdump", allow_single_file = True),
        "_nvdisasm": attr.label(default = "@cuda_tools//:bin/nvdisasm", allow_single_file = True),
        "_toolkit_pin": attr.label(default = "@fsla_devtools//pins:cuda_toolkit_pin.json", allow_single_file = True),
        "_warpline": attr.label(default = "@warpline//:checker"),
    },
    doc = "The census record (tools/ratify.py's `--graph`): the static manifest of each architecture the library's SASS gate " +
          "wrote (warpline's), the graph's assembler and readers, fsla-devtools' toolkit pin that names them, the directory of warpline's package (whose reader of the " +
          "manifest the census uses) and the build's parameters; every path relative to the runfiles' root, which holds them all.",
)

_CENSUS_TEST = """\
#!/bin/bash
# a tool on the graph's census (bazel/defs.bzl's census_test): `tools/{script}` in a copy of the tree, so a tool that
# resolves a path reads the copy (rule 14); the census record's paths are relative to the runfiles
set -euo pipefail
{venv}{toolchain}tree="$TEST_TMPDIR/tree"
cp -rL "$TEST_SRCDIR/_main" "$tree"
rm -f "$tree/$TEST_BINARY"
cd "$tree"
export PATH="$venv/bin:/usr/bin:/bin"
exec python3 tools/{script} --graph {census} --runfiles "$TEST_SRCDIR/_main" {args}
"""

def _census_test_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = _environment(ctx, ctx.attr._venv)
    toolchain, toolchain_files = host_toolchain_export(ctx)
    ctx.actions.write(script, _CENSUS_TEST.format(
        venv = _venv_line(env),
        toolchain = toolchain,
        script = ctx.attr.script,
        census = shell.quote(ctx.file.census.short_path),
        args = " ".join([shell.quote(arg) for arg in ctx.attr.args_]),
    ), is_executable = True)
    runfiles = ctx.runfiles(files = ctx.files.data + toolchain_files).merge_all([env.runfiles, ctx.attr.census[DefaultInfo].default_runfiles])
    return [DefaultInfo(executable = script, runfiles = runfiles)]

census_test = rule(
    implementation = _census_test_impl,
    test = True,
    attrs = VENV_ATTRS | HOST_TOOLCHAIN_ATTRS | {
        "script": attr.string(mandatory = True, doc = "the tool under tools/ that reads the census (`--graph`, `--runfiles`)"),
        "args_": attr.string_list(doc = "its other arguments"),
        "census": attr.label(mandatory = True, allow_single_file = True, doc = "the census record (`ratify_census`)"),
        "data": attr.label_list(allow_files = True, doc = "the tree the tool reads: its sources and tools"),
    },
    doc = "A check over the graph's build: a tool under tools/ run on the census in a copy of the tree, cached on the " +
          "census and the tree.",
)

_RATIFY = """\
#!/bin/bash
# `tools/ratify.py --graph` on the graph's build, in the checkout (bazel/defs.bzl's ratify_run): `--census` reports; the
# census record's paths are relative to the runfiles, where `bazel run` starts
set -euo pipefail
runfiles="$PWD"
{venv}{toolchain}cd "${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
exec "$venv/bin/python3" tools/ratify.py --graph "$runfiles/{census}" --runfiles "$runfiles" "$@"
"""

def _ratify_run_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = _environment(ctx, ctx.attr._venv)
    toolchain, toolchain_files = host_toolchain_export(ctx)
    ctx.actions.write(script, _RATIFY.format(venv = _venv_line(env), toolchain = toolchain, census = ctx.file.census.short_path),
                      is_executable = True)
    runfiles = ctx.runfiles(files = toolchain_files).merge_all([env.runfiles, ctx.attr.census[DefaultInfo].default_runfiles])
    return [DefaultInfo(executable = script, runfiles = runfiles)]

ratify_run = rule(
    implementation = _ratify_run_impl,
    executable = True,
    attrs = VENV_ATTRS | HOST_TOOLCHAIN_ATTRS | {"census": attr.label(mandatory = True, allow_single_file = True, doc = "the census record (`ratify_census`)")},
    doc = "`bazel run` the census on the graph's build in the checkout: its arguments are ratify's (`--census`, `--json PATH`).",
)
