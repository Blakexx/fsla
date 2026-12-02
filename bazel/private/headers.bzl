"""THE GENERATED HEADERS AND INCLUDE ROOTS: the headers for a build's parameters (`fsla_headers`), a source tree's
include root (`include_root`) and the pinned toolkit's own (`cuda_root`)."""

load("@fsla_devtools//bazel:defs.bzl", "python_inputs")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load(":common.bzl", "setting_attrs", "setting_value")

#: the header `bazel/headers.py` writes: the builds the binary carries (`hardware/registry.py`'s)
_BUILDS = "builds.inc"

def _headers_impl(ctx):
    builds = ctx.actions.declare_file("generated/" + _BUILDS)
    args = ctx.actions.args()
    args.add(ctx.file._script)
    args.add("--out-dir", builds.dirname)
    args.add("--archs", ",".join(setting_value(ctx, "_archs")))
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [args],
        inputs = python_inputs(ctx.attr._python, ctx.files._sources + [ctx.file._script]),
        outputs = [builds],
        mnemonic = "FslaHeaders",
        progress_message = "Writing the build's carried builds",
    )
    #: each family's selection header and Python table (bazel/arms.bzl's `arm_family`), beside it
    arm_files = [f for target in ctx.attr.arm_families for f in target[DefaultInfo].files.to_list()]
    headers = [builds] + [f for f in arm_files if f.extension == "inc"]
    compilation = cc_common.create_compilation_context(headers = depset(headers), includes = depset([builds.dirname]))
    return [DefaultInfo(files = depset([builds] + arm_files)), CcInfo(compilation_context = compilation)]

fsla_headers = rule(
    implementation = _headers_impl,
    attrs = setting_attrs() | {
        "arm_families": attr.label_list(allow_files = True, doc = "each arm family's selection header and Python table (`arm_selection`, `arm_table`)"),
        "_script": attr.label(default = "//bazel:headers.py", allow_single_file = True),
        "_sources": attr.label(default = "//bazel:generator_sources"),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
    },
    doc = "The carried builds for the build's architectures, and the arm families' selection headers and tables beside them.",
)

def _include_root_impl(ctx):
    roots = ["%s/%s" % (ctx.label.package, root) for root in ctx.attr.roots]
    own = cc_common.create_compilation_context(headers = depset(ctx.files.hdrs), includes = depset(roots))
    return [CcInfo(compilation_context = cc_common.merge_compilation_contexts(
        compilation_contexts = [own] + [dep[CcInfo].compilation_context for dep in ctx.attr.deps],
    ))]

include_root = rule(
    implementation = _include_root_impl,
    attrs = {
        "hdrs": attr.label_list(allow_files = True),
        "roots": attr.string_list(doc = "the include roots, relative to the package"),
        "deps": attr.label_list(providers = [CcInfo], doc = "the generated headers beside them (`common/hardware.cuh`)"),
    },
    doc = "Source headers under `-I` roots, searched before any dependency's (docs/guides/build-graph.md#compile).",
)

#: clang accepts a CUDA root with a `bin/` (a tree artifact keeps no empty directory, so it holds this note)
_CUDA_ROOT_BIN = "A CUDA root for clang's front end (bazel/defs.bzl's cuda_root): the toolkit's tools are the graph's own.\n"

def _cuda_root_impl(ctx):
    cuda_h = [f for f in ctx.attr.cudart[CcInfo].compilation_context.headers.to_list() if f.path.endswith("/include/cuda.h")]
    root = ctx.actions.declare_directory(ctx.label.name)
    note = ctx.actions.declare_file(ctx.label.name + ".bin.txt")
    ctx.actions.write(note, _CUDA_ROOT_BIN)
    ctx.actions.run_shell(
        command = 'mkdir -p "$1/bin" "$1/include" && cp "$2" "$1/bin/README" && shift 2 && cp "$@" "$OUT/include/"',
        arguments = [root.path, note.path] + [f.path for f in cuda_h + ctx.files.curand],
        env = {"OUT": root.path},
        inputs = cuda_h + ctx.files.curand + [note],
        outputs = [root],
        mnemonic = "FslaCudaRoot",
    )
    return [DefaultInfo(files = depset([root]))]

cuda_root = rule(
    implementation = _cuda_root_impl,
    attrs = {
        "cudart": attr.label(mandatory = True, providers = [CcInfo], doc = "the runtime's headers, `cuda.h` among them"),
        "curand": attr.label(mandatory = True, doc = "cuRAND's headers, which clang's CUDA runtime wrapper includes"),
    },
    doc = "A CUDA root clang's front end accepts (`--cuda-path`): `bin/`, `include/cuda.h` for the version, and the " +
          "cuRAND headers clang's runtime wrapper includes; the rest of the toolkit's headers reach the compile through " +
          "its own include roots.",
)
