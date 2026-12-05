"""THE SOURCE DIRECTORIES' MACROS (docs/guides/build-graph.md#compile): each directory of `src/` has its own BUILD file holding its files as
targets (`:sources` every file, `:headers` its headers), its hand units (`cuda_src_units`) and its headers' self-check units
(`header_units`: one unit a header, containing the header twice, tools/header_selfcheck.py)."""

load("//bazel:cuda.bzl", "cuda_unit")
load("//bazel:flags.bzl", "BUILT_ARCHS", "NVCC_FLAGS")

#: the directories of `src/`, each its own package
SRC_DIRS = ["carry", "carry_plan", "common", "common/atoms", "common/plan", "decode", "intra", "produce", "readout"]

#: the directories of `src/` that hold headers, each with its headers' self-check units: a family whose kernel is not built holds its
#: `arms.bzl` alone
HEADER_DIRS = ["carry_plan", "common", "common/atoms", "common/plan"]

#: what every unit of the tree compiles against: the include roots (`//csrc/fsla:headers`, every directory's headers), the planner's headers, the vendored
#: CUTLASS, the generated headers and the interpreters' and torch's headers
UNIT_DEPS = [
    "//csrc/fsla:headers",
    "//csrc/fsla:plan_headers",
    "//csrc/third_party:cutlass",
    "//csrc/fsla:generated",
    "//bazel:python_headers",
    "//bazel:torch_headers",
]

def cuda_src_units(name, srcs, extra_deps = []):
    """The directory's hand units, one action a source (`bazel/cuda.bzl`'s `cuda_unit`)."""
    cuda_unit(
        name = name,
        srcs = srcs,
        copts = NVCC_FLAGS,
        deps = UNIT_DEPS + extra_deps,
    )

def header_units(headers):
    """One self-check unit a header of the directory (`src/<directory>/<header>.cuh` is `<directory>__<header>_selfcheck`), compiled for each built architecture:
    the headers that reach torch need the toolkit's libraries' headers the registration unit gets."""
    package = native.package_name().removeprefix("csrc/fsla/src/")
    sources = {header: "selfcheck/%s__%s_selfcheck.cu" % (package.replace("/", "__"), header.removesuffix(".cuh")) for header in headers}
    native.filegroup(name = "cuh", srcs = headers)
    native.genrule(
        name = "header_selfcheck_sources",
        outs = sources.values(),
        cmd = " && ".join([
            "printf '#include \"%s/%s\"\\n#include \"%s/%s\"\\n' > $(RULEDIR)/%s" % (package, header, package, header, unit)
            for header, unit in sources.items()
        ]),
    )
    cuda_unit(
        name = "header_selfcheck_units",
        srcs = [":header_selfcheck_sources"],
        archs = ["compute_%s:sm_%s" % (arch, arch) for arch in BUILT_ARCHS],
        copts = NVCC_FLAGS,
        deps = UNIT_DEPS + ["//bazel:cuda_headers"],
    )
