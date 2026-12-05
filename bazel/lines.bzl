"""A LIBRARY'S LINE LISTING (docs/guides/floors.md#a-kernels-measurements): `nvdisasm -g -c` of every `sm_90a` cubin the built
library embeds (`tools/toolchains.py lines`), each instruction under its source line: what warpline groups a profile's samples
by into a kernel's regions (`warpline run --regions --lines`, a kernel's `:inspect`)."""

load("@fsla_devtools//bazel:defs.bzl", "python_inputs")

def _library_lines_impl(ctx):
    library = [f for f in ctx.files.library if f.basename == "_C.abi3.so"]
    if len(library) != 1:
        fail("%s: the library holds %d `_C.abi3.so`, not one" % (ctx.label, len(library)))
    out = ctx.actions.declare_file(ctx.label.name + ".lines")
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [ctx.file._toolchains.path, "lines", ctx.file._cuobjdump.path, ctx.file._nvdisasm.path, library[0].path, out.path],
        inputs = python_inputs(ctx.attr._python, [library[0], ctx.file._toolchains, ctx.file._cuobjdump, ctx.file._nvdisasm]),
        outputs = [out],
        mnemonic = "CudaLines",
        progress_message = "The line listing of %s" % library[0].short_path,
    )
    return [DefaultInfo(files = depset([out]))]

library_lines = rule(
    implementation = _library_lines_impl,
    attrs = {
        "library": attr.label(mandatory = True, doc = "the built library (`//:library`)"),
        "_toolchains": attr.label(default = "//tools:toolchains.py", allow_single_file = True),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
        "_cuobjdump": attr.label(default = "@cuda_tools//:bin/cuobjdump", allow_single_file = True, cfg = "exec"),
        "_nvdisasm": attr.label(default = "@cuda_tools//:bin/nvdisasm", allow_single_file = True, cfg = "exec"),
    },
)
