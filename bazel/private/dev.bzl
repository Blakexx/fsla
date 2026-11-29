"""THE CHECKOUT'S RUN TARGETS: a tools/dev.py command (`dev_run`) and a tool that reads compiled code through
warpline or the lab's records (`lab_run`)."""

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
    doc = "A tools/dev.py command run by `bazel run` in the checkout (docs/build-graph.md#use): its arguments follow `--`.",
)

_LAB_RUN = """\
#!/bin/bash
# a tool that reads compiled code through warpline or the lab's records, as a run target (bazel/defs.bzl's lab_run): {tool} in the checkout, on the
# checkout's own venv, handed the pinned data's root (`FSLA_DATA`, measure/data.py), the directory that holds the `warpline` package (the checker, and
# the library that reads the traced rows), for an experiment's run the directory its build lies in and the workspace's stamp, and for a
# stamped run the directory of the library's stamped variant, each by its resolved path (the runfiles' links do not outlive the run)
set -euo pipefail
checkout="${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
data="$(dirname "$(readlink -f {data})")"
{package}{built}{toolchain}venv="$(git -C "$checkout" config --get fsla.venv || true)"
if [ ! -x "$venv/bin/python" ]; then
  echo "$checkout has no venv of its own (git config fsla.venv)" >&2
  exit 1
fi
cd "$checkout"
export FSLA_DATA="$data"
{warpline}{stamped}exec "$venv/bin/python" {tool} {experiment}"$@"
"""

def _lab_run_impl(ctx):
    package, files = warpline_root(ctx, ctx.attr.library) if ctx.attr.library else (None, [])
    experiment, built = "", ""
    if ctx.attr.experiment:
        name = ctx.attr.experiment.label.name
        binary = [f for f in ctx.files.experiment if f.basename.startswith(name + ".") and "." not in f.basename[len(name) + 1:]]
        if len(binary) != 1 or not ctx.file.stamp or not ctx.attr.workspace:
            fail("%s: an experiment's run takes its target (`lab_experiment`, which builds `<name>.<arch>`), the stamp and its workspace" % ctx.label)
        built = 'built="$(dirname "$(readlink -f %s)")"\nstamp="$(readlink -f %s)"\n' % (
            shell.quote(binary[0].short_path),
            shell.quote(ctx.file.stamp.short_path),
        )
        label = "@%s//%s:%s" % (ctx.attr.workspace, ctx.label.package, ctx.label.name)
        experiment = '--built "$built" --stamp "$stamp" --label %s %s ' % (shell.quote(label), shell.quote(name))
        files = files + ctx.files.experiment + [ctx.file.stamp]
    stamped = ""
    if ctx.attr.stamped:
        library = [f for f in ctx.files.stamped if f.basename == "_C.abi3.so"]
        if len(library) != 1:
            fail("%s: `stamped` is the stamped variant's package (`stamped_library`), which holds one `_C.abi3.so`" % ctx.label)
        stamped = 'export FSLA_STAMPED_LIBRARY="$(dirname "$(dirname "$(readlink -f %s)")")"\n' % shell.quote(library[0].short_path)
        files = files + ctx.files.stamped
    toolchain, toolchain_files = host_toolchain_export(ctx)
    files = files + toolchain_files
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _LAB_RUN.format(
        toolchain = toolchain,
        tool = shell.quote(ctx.attr.tool),
        data = shell.quote(ctx.file.data.short_path),
        package = 'package="$(readlink -f %s)"\n' % shell.quote(package.short_path) if package else "",
        warpline = 'export FSLA_WARPLINE_PYTHON="$(dirname "$(dirname "$package")")"\n' if package else "",
        built = built,
        experiment = experiment,
        stamped = stamped,
    ), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = files + [ctx.file.data]))]

lab_run = rule(
    implementation = _lab_run_impl,
    executable = True,
    attrs = HOST_TOOLCHAIN_ATTRS | {
        "library": attr.label(doc = "warpline's modules the tool reads (`@warpline//:recorder`, `@warpline//:checker`, or both: `@warpline//:warpline`); none for a tool that reads records only"),
        "data": attr.label(default = "@fsla_data//:root", allow_single_file = True, doc = "the pinned data, by its root's BUILD file (MODULE.bazel's `environment.data`)"),
        "tool": attr.string(default = "tools/lab.py", doc = "the tree's tool that reads compiled code through the checker, or the lab's records"),
        "experiment": attr.label(doc = "an experiment's target (`lab_experiment`): its build, in the runfiles, is what the lab runs and reads"),
        "stamp": attr.label(allow_single_file = True, doc = "the workspace's stamp (`workspace_stamp`), the commit an experiment's run is stored against"),
        "stamped": attr.label(doc = "the stamped variant's package (`stamped_library`): the directory that holds it is handed in as `FSLA_STAMPED_LIBRARY`, the binary a stamped run's task imports"),
        "workspace": attr.string(doc = "the repository's module name (`native.module_name()`): an experiment's run stores its samples at `@<workspace>//<package>:<name>`, its own label"),
    },
    doc = "The lab (`tools/lab.py`, or `tool`: the floor model) run by `bazel run` in the checkout, handed the " +
          "pinned data's root as `FSLA_DATA`, the directory of warpline's `warpline` package as `FSLA_WARPLINE_PYTHON` and " +
          "the pinned toolchain's root (its `c++filt`) as `FSLA_HOST_TOOLCHAIN`; " +
          "with `experiment`, the experiment's build and the stamp: its arguments follow `--`.",
)
