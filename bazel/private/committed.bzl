"""THE COMMITTED FILES: the lock's update (`lock_update`) and a generated file kept in the tree, its check and its
update (`committed_file`)."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load(":wrappers.bzl", "tool_test")

_LOCK_UPDATE = """\
#!/bin/bash
# requirements.lock from requirements.in, by the graph's pinned uv (bazel/defs.bzl's lock_update): in the checkout, never
# cached, since the compile reads the package indexes
set -euo pipefail
uv="$(readlink -f {uv})"
cd "${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
exec "$uv" pip compile requirements.in --python-version 3.11 --generate-hashes \\
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \\
  --custom-compile-command "bazel run //:lock_update" -o requirements.lock "$@"
"""

def _lock_update_impl(ctx):
    uv = ctx.file._uv
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _LOCK_UPDATE.format(uv = shell.quote(uv.short_path)), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = [uv]))]

lock_update = rule(
    implementation = _lock_update_impl,
    executable = True,
    attrs = {"_uv": attr.label(default = "@uv//:uv", allow_single_file = True, cfg = "exec")},
    doc = "`bazel run` writes requirements.lock from requirements.in with the pinned uv (the environment's lock, " +
          "docs/guides/build-graph.md#environment); a compile reads the package indexes, so it is never a test.",
)

_COMMITTED_UPDATE = """\
#!/bin/bash
# writes a committed file from what the graph wrote (bazel/defs.bzl's committed_file): a copy into the checkout, through a
# temporary file renamed into place
set -euo pipefail
to="${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"/{path}
install -m 0644 {generated} "$to.graph" && mv -f "$to.graph" "$to"
echo "wrote "{path}" from the graph"
"""

def _committed_update_impl(ctx):
    files = ctx.attr.generated[DefaultInfo].files.to_list()
    if len(files) != 1:
        fail("%s: %s names %d files, not one" % (ctx.label, ctx.attr.generated.label, len(files)))
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _COMMITTED_UPDATE.format(path = shell.quote(ctx.attr.path), generated = shell.quote(files[0].short_path)), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = files))]

_committed_update = rule(
    implementation = _committed_update_impl,
    executable = True,
    attrs = {
        "generated": attr.label(mandatory = True, doc = "the target whose one file is what the committed file holds"),
        "path": attr.string(mandatory = True, doc = "the committed file's path in the checkout"),
    },
)

def committed_file(name, committed, generated):
    """A COMMITTED FILE THE GRAPH WRITES (docs/guides/build-graph.md#committed-files): `bazel run :<name>_update` writes the
    committed file `committed` (a label of a file in the checkout) from `generated` (the target of the graph's action whose
    one output is what the file holds), and the test `:<name>` fails when the committed file differs from that output."""
    label = native.package_relative_label(committed)
    _committed_update(
        name = name + "_update",
        generated = generated,
        path = (label.package + "/" if label.package else "") + label.name,
    )
    tool_test(
        name = name,
        size = "small",
        args_ = [
            "--committed",
            "$(rootpath %s)" % committed,
            "--graph",
            "$(rootpath %s)" % generated,
            "--update",
            "//%s:%s_update" % (native.package_name(), name),
        ],
        data = [committed, generated],
        tool = Label("//tools:committed_file.py"),
    )
