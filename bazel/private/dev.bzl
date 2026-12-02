"""THE CHECKOUT'S RUN TARGETS: a tools/dev.py command (`dev_run`) and a tool that reads compiled code through
warpline (`checker_run`)."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@fsla_devtools//bazel:defs.bzl", _environment = "environment", _venv_line = "venv_line")
load(":common.bzl", "HOST_TOOLCHAIN_ATTRS", "VENV_ATTRS", "host_toolchain_export", "warpline_root")

_DEV_RUN = """\
#!/bin/bash
# a tools/dev.py command as a run target (bazel/defs.bzl's dev_run): in the checkout, on the environment's interpreter,
# the environment's tools named by their resolved paths (the runfiles' links do not outlive the run)
set -euo pipefail
{venv}{resolve}cd "${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
exec "$venv/bin/python3" tools/dev.py {command} "$@"
"""

def _dev_run_impl(ctx):
    resolve, words = [], [shell.quote(w) for w in ctx.attr.command]
    if ctx.attr.checkout:
        words += ["--checkout", '"$BUILD_WORKSPACE_DIRECTORY"']
    if ctx.attr.env:
        words += ["--env", '"$venv"']
    tools = []
    for i, (target, flag) in enumerate(ctx.attr.tools.items()):
        found = target[DefaultInfo].files.to_list()
        if len(found) != 1:
            fail("%s: %s names %d files, not one" % (ctx.label, target.label, len(found)))
        tools += found
        resolve.append('tool%d="$(readlink -f %s)"\n' % (i, shell.quote(found[0].short_path)))
        words += [flag, '"$tool%d"' % i]
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = _environment(ctx, ctx.attr._venv)
    ctx.actions.write(script, _DEV_RUN.format(resolve = "".join(resolve), venv = _venv_line(env), command = " ".join(words)), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = tools).merge(env.runfiles))]

dev_run = rule(
    implementation = _dev_run_impl,
    executable = True,
    attrs = VENV_ATTRS | {
        "command": attr.string_list(mandatory = True, doc = "the dev.py command and its fixed arguments"),
        "checkout": attr.bool(doc = "pass the checkout (`--checkout`, $BUILD_WORKSPACE_DIRECTORY)"),
        "env": attr.bool(doc = "pass the graph's environment, its directory in the runfiles (`--env`)"),
        "tools": attr.label_keyed_string_dict(allow_files = True, doc = "each tool and the flag that names its path"),
    },
    doc = "A tools/dev.py command run by `bazel run` in the checkout (docs/guides/build-graph.md#use): its arguments follow `--`.",
)

_CHECKER_RUN = """\
#!/bin/bash
# a tool that reads compiled code through warpline, as a run target (bazel/defs.bzl's checker_run): {tool} in the checkout, on the
# checkout's own venv, handed the pinned data's root (`FSLA_DATA`, measure/data.py) and the directory that holds the `warpline`
# package (its checker), each by its resolved path (the runfiles' links do not outlive the run)
set -euo pipefail
checkout="${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
data="$(dirname "$(readlink -f {data})")"
{package}{toolchain}venv="$(git -C "$checkout" config --get fsla.venv || true)"
if [ ! -x "$venv/bin/python" ]; then
  echo "$checkout has no venv of its own (git config fsla.venv)" >&2
  exit 1
fi
cd "$checkout"
export FSLA_DATA="$data"
{warpline}exec "$venv/bin/python" {tool} "$@"
"""

def _checker_run_impl(ctx):
    package, files = warpline_root(ctx, ctx.attr.library)
    toolchain, toolchain_files = host_toolchain_export(ctx)
    files = files + toolchain_files
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _CHECKER_RUN.format(
        toolchain = toolchain,
        tool = shell.quote(ctx.attr.tool),
        data = shell.quote(ctx.file.data.short_path),
        package = 'package="$(readlink -f %s)"\n' % shell.quote(package.short_path),
        warpline = 'export FSLA_WARPLINE_PYTHON="$(dirname "$(dirname "$package")")"\n',
    ), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = files + [ctx.file.data]))]

checker_run = rule(
    implementation = _checker_run_impl,
    executable = True,
    attrs = HOST_TOOLCHAIN_ATTRS | {
        "library": attr.label(doc = "warpline's modules the tool reads (`@warpline//:checker`)", mandatory = True),
        "data": attr.label(default = "@fsla_data//:root", allow_single_file = True, doc = "the pinned data, by its root's BUILD file (MODULE.bazel's `environment.data`)"),
        "tool": attr.string(mandatory = True, doc = "the tree's tool that reads compiled code through the checker"),
    },
    doc = "A tree tool that reads compiled code through warpline's checker, run by `bazel run` in the checkout, handed the " +
          "pinned data's root as `FSLA_DATA`, the directory of warpline's `warpline` package as `FSLA_WARPLINE_PYTHON` and " +
          "the pinned toolchain's root (its `c++filt`) as `FSLA_HOST_TOOLCHAIN`: its arguments follow `--`.",
)
