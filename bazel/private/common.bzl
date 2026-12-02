"""WHAT FSLA'S RULES SHARE (bazel/private/): the graph's environment by label (`VENV_ATTRS`), the build's parameters
(the root package's settings, `setting_attrs`, `setting_value`, `parameters`), the CUDA settings a transition sets
(`cuda_settings`, the architectures' specs `cuda_specs`), and the directory that holds warpline's package (`warpline_root`)."""

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@fsla_env//:flags.bzl", "VENV")

#: THE GRAPH'S ENVIRONMENT BY LABEL (`@fsla_env//:flags.bzl`'s `VENV`, fsla-devtools' `environment`): what a rule here that
#: runs on the environment takes -- a script its runfiles, an action its launcher as a tool
VENV_ATTRS = {"_venv": attr.label(default = VENV)}

#: the build's parameters (the root package's settings), as every rule here reads them
SETTINGS = {"_archs": "//:archs", "_contract": "//:contract", "_stamped": "//:stamped", "_decode_eight_warps": "//:decode_eight_warps"}

def setting_attrs():
    return {name: attr.label(default = label) for name, label in SETTINGS.items()}

def setting_value(ctx, name):
    return getattr(ctx.attr, name)[BuildSettingInfo].value

def parameters(ctx, args):
    args.add("--archs", ",".join(setting_value(ctx, "_archs")))
    args.add("--contract", setting_value(ctx, "_contract"))
    args.add("--stamped", str(setting_value(ctx, "_stamped")))
    args.add("--decode-eight-warps", str(setting_value(ctx, "_decode_eight_warps")))

#: the build's architectures as the compile's (`//bazel:cuda_archs`): the units carry the runtime's headers alone, the library links
#: the runtime itself, so no unit carries a dynamic library whose search path the link would write into the binary
def cuda_specs(archs):
    """The architectures (`90a`) as the compile's specs: one spec an architecture, each its own virtual one (a comma list
    would compile every card from the first's)."""
    return ";".join(["compute_%s:sm_%s" % (a, a) for a in archs])

def cuda_settings(archs):
    return {str(Label("//bazel:cuda_archs")): cuda_specs(archs)}

def warpline_root(ctx, target):
    """The directory that holds the `warpline` package of `target` (a warpline module's target: the package's `__init__.py` is the
    shared part's, which a module's runfiles carry), as the resolved path `FSLA_WARPLINE_PYTHON` names, and the files it holds."""
    files = target[DefaultInfo].default_runfiles.files.to_list()
    package = [f for f in files if f.path.endswith("/warpline/__init__.py")]
    if len(package) != 1:
        fail("%s: %s names %d `warpline/__init__.py`, not one" % (ctx.label, target.label, len(package)))
    return package[0], files

#: THE PINNED TOOLCHAIN'S ROOT for a tool that demangles (tools/kernels.py's `demangle`: its `c++filt`, never the
#: machine's): a rule takes it as `_host_toolchain`
HOST_TOOLCHAIN_ATTRS = {"_host_toolchain": attr.label(default = "@host_toolchain//:binaries")}

def host_toolchain_export(ctx):
    """The line that exports `FSLA_HOST_TOOLCHAIN`, the pinned toolchain's root by its resolved path (from the runfiles'
    root, where a test and a run start), and the files it holds."""
    files = ctx.files._host_toolchain
    demangler = [f for f in files if f.short_path.endswith("/bin/c++filt") and "/root/" not in f.short_path]
    if len(demangler) != 1:
        fail("%s: @host_toolchain//:binaries holds %d `bin/c++filt`, not one" % (ctx.label, len(demangler)))
    line = 'export FSLA_HOST_TOOLCHAIN="$(dirname "$(dirname "$(readlink -f %s)")")"\n' % demangler[0].short_path
    return line, files
