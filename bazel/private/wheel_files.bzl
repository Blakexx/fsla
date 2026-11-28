"""TORCH'S FILES FROM ITS WHEEL (`wheel_files`): named files of a wheel repository's installed tree (rules_python's
`pip.parse`), as libraries to link or as a header tree that is a C++ library -- so the extension compiles and links against
the lock's torch, the repositories' files by their execution-root paths."""

load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@fsla_devtools//bazel:defs.bzl", "at_version")

def _in_site(f):
    """A wheel file's path in the wheel's installed tree (its repository's `site-packages/`)."""
    path = f.short_path[3:].partition("/")[2] if f.short_path.startswith("../") else f.short_path
    return path.removeprefix("site-packages/")

def _wheel_files_impl(ctx):
    """Named files of a wheel's installed tree (`site-packages/<path>`)."""
    wanted = {p: True for p in ctx.attr.paths}
    found = {}
    files = depset(transitive = [w[DefaultInfo].default_runfiles.files for w in ctx.attr.wheels] + [w[DefaultInfo].files for w in ctx.attr.wheels])
    for f in files.to_list():
        path = _in_site(f)
        if path in wanted:
            found[path] = f
        elif ctx.attr.under and any([path.startswith(u + "/") for u in ctx.attr.under]):
            found[path] = f
    missing = [p for p in ctx.attr.paths if p not in found]
    if missing:
        fail("%s: %s hold no %s" % (ctx.label, [str(w.label) for w in ctx.attr.wheels], missing))
    files = [found[p] for p in sorted(found)]
    providers = [DefaultInfo(files = depset(files))]
    if ctx.attr.includes:
        #: a header tree as a C++ library: its directories `-isystem` roots, by their execution-root path
        anchor = files[0]
        base = anchor.path[:anchor.path.index("site-packages/") + len("site-packages/")]
        context = cc_common.create_compilation_context(
            headers = depset(files),
            system_includes = depset([base + i for i in ctx.attr.includes]),
        )
        providers.append(CcInfo(compilation_context = context))
    return providers

wheel_files = rule(
    implementation = _wheel_files_impl,
    attrs = {
        "wheels": attr.label_list(mandatory = True, cfg = at_version, doc = "wheels' libraries (`@<hub>//<package>`)"),
        #: the environment's interpreter's version (MODULE.bazel's `fsla_env`), which selects the hub's wheel
        "python_version": attr.string(default = "3.11", doc = "the wheel's Python version"),
        "paths": attr.string_list(doc = "files by their path in site-packages"),
        "under": attr.string_list(doc = "or every file under these directories of site-packages"),
        "includes": attr.string_list(doc = "a header tree's include roots in site-packages: the files then a C++ library"),
    },
    doc = "Files of wheels' installed trees, by path: libraries to link, or headers as a C++ library.",
)
