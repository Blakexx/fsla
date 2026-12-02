"""THE WHEELS (`fsla_wheels`): the library packaged, on the environment's interpreter."""

load("@fsla_devtools//bazel:defs.bzl", _environment = "environment", _venv_line = "venv_line")
load(":common.bzl", "VENV_ATTRS")

_WHEELS = """\
#!/bin/bash
# the wheels of the graph's library (bazel/defs.bzl's fsla_wheels): `tools/wheels.py` in the checkout, on a clean
# commit; the library's and the record's paths are relative to the runfiles
set -euo pipefail
runfiles="$PWD"
{venv}cd "${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
exec "$venv/bin/python3" tools/wheels.py --library "$runfiles/{so}" --record "$runfiles/{record}" "$@"
"""

def _wheels_impl(ctx):
    files = ctx.attr.library[DefaultInfo].files.to_list()
    so = [f for f in files if f.basename == "_C.abi3.so"][0]
    record = [f for f in files if f.basename == "_build_config.py"][0]
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = _environment(ctx, ctx.attr._venv)
    ctx.actions.write(script, _WHEELS.format(venv = _venv_line(env), so = so.short_path, record = record.short_path), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = [so, record]).merge(env.runfiles))]

fsla_wheels = rule(
    implementation = _wheels_impl,
    executable = True,
    attrs = VENV_ATTRS | {
        "library": attr.label(mandatory = True, doc = "the extension (`fsla_extension`), its library and record"),
    },
    doc = "`bazel run` the two wheels of the graph's library into the checkout's dist/ (docs/guides/building.md#wheels): a " +
          "clean commit, the record a shippable build's.",
)
