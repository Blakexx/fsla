"""THE UNIT LINTS: each unit's own compile linted (the `unit_lints` aspect, `unit_lint_test` once a built
architecture) and the editor's compile database (`compile_database`)."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@fsla_devtools//bazel:defs.bzl", "PythonStdlibInfo", "python_inputs")
load("//bazel:flags.bzl", "BUILT_ARCHS")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@rules_cc//cc:find_cc_toolchain.bzl", "find_cc_toolchain", "use_cc_toolchain")
load(":common.bzl", "cuda_settings")

#: THE UNIT LINTS (docs/guides/build-graph.md#checks): clang-tidy's device and host profiles and the host warnings, each read
#: from a unit's own compile action -- its argv and its inputs -- so a lint reads what the build compiled

def _tree(package):
    """The tree whose headers a unit's findings count: the kernel tree's for a unit of any directory of it (`csrc/fsla/src/carry` is `csrc/fsla`), else the unit's own package."""
    return "csrc/fsla" if package.startswith("csrc/fsla/") else package

def _one_arch(arch):
    """A configuration of one architecture: its compiles build for it alone, its generated headers are its own."""
    settings = cuda_settings([arch])
    settings[str(Label("//:archs"))] = [arch]
    return settings

_ARCH_OUTPUTS = [str(Label("//:archs")), str(Label("//bazel:cuda_archs"))]

def _each_built_arch_impl(_settings, _attr):
    return {arch: _one_arch(arch) for arch in BUILT_ARCHS}

#: the lints read each built architecture's compile: an architecture's build set is its own
_each_built_arch = transition(implementation = _each_built_arch_impl, inputs = [], outputs = _ARCH_OUTPUTS)

def _first_built_arch_impl(_settings, _attr):
    return _one_arch(BUILT_ARCHS[0])

#: an editor reads one compile a unit: the first built architecture's
_first_built_arch = transition(implementation = _first_built_arch_impl, inputs = [], outputs = _ARCH_OUTPUTS)

UnitLintInfo = provider(
    doc = "The unit lints' verdicts and clang commands of every unit at or under a target.",
    fields = {
        "device": "depset: the device profile's clang-tidy verdicts",
        "host": "depset: the host profile's clang-tidy verdicts",
        "warnings": "depset: the host warnings' verdicts",
        "commands": "depset: each unit's clang command (the editor's compile database)",
        "inputs": "depset: what the units' compiles read (the generated headers the database names among them)",
    },
)

#: the compiles the library links: the graph's CUDA units' (bazel/cuda.bzl), and rules_cc's
_COMPILES = ("CudaCompile", "CppCompile")

#: the attributes through which a target carries units: the library's and a unit's deps, the carry arm set's units --
#: so the lints read exactly the units the library links
_CARRIERS = ("deps", "units")

def _unit_lints_impl(target, ctx):
    found = {"device": [], "host": [], "warnings": [], "commands": [], "inputs": []}
    #: the configuration's one architecture (`_each_built_arch`, `_first_built_arch`)
    arch = ctx.attr._archs[BuildSettingInfo].value
    if len(arch) != 1:
        fail("the unit lints read one architecture's compiles; %s's configuration has %s" % (target.label, arch))
    arch = arch[0]
    tool = ctx.file._tool
    for action in target.actions:
        objects = [f for f in action.outputs.to_list() if f.basename.endswith(".pic.o")] if action.mnemonic in _COMPILES else []
        if not objects:
            continue
        unit = objects[0].basename.removesuffix(".pic.o")
        #: what the compile reads: a C++ compile's headers join its inputs only when it runs, so the target's own
        #: headers are named too
        reads = depset(transitive = [action.inputs] + ([target[CcInfo].compilation_context.headers] if CcInfo in target else []))
        stem = "unit_lints/sm_%s/%s/%s" % (arch, target.label.name, unit)
        argv = ctx.actions.declare_file(stem + ".argv.json")
        #: a CUDA unit's action runs the graph's compile script, whose own command line follows its separator
        #: (bazel/cuda.bzl)
        compile_argv = action.argv[action.argv.index("--") + 1:] if action.mnemonic == "CudaCompile" else action.argv
        ctx.actions.write(argv, json.encode(compile_argv))
        command = ctx.actions.declare_file(stem + ".command.json")
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [tool.path, "command", "--argv", argv.path, "--arch", arch, "--cuda-root", ctx.file._cuda_root.path, "--out", command.path],
            inputs = python_inputs(ctx.attr._python, [argv, tool]),
            outputs = [command],
            mnemonic = "FslaUnitCommand",
            progress_message = "The clang command of %s (sm_%s)" % (unit, arch),
        )
        device = action.mnemonic == "CudaCompile"
        config = ctx.file._device_config if device else ctx.file._host_config
        verdict = ctx.actions.declare_file(stem + ".tidy.json")
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [tool.path, "tidy", "--command", command.path, "--clang-tidy", ctx.file._clang_tidy.path, "--config", config.path, "--package", _tree(target.label.package), "--out", verdict.path],
            #: clang reads the C and C++ libraries from the pinned toolchain's whole installation (unit_lints.py's
            #: `toolchain_flags`), which a host compile's inputs carry only in part
            inputs = python_inputs(ctx.attr._python, [command, tool, config, ctx.file._clang_tidy, ctx.file._cuda_root] + ctx.files._clang_tidy_resources,
                                   transitive = [reads, find_cc_toolchain(ctx).all_files]),
            outputs = [verdict],
            mnemonic = "FslaClangTidy",
            progress_message = "clang-tidy on %s (sm_%s)" % (unit, arch),
        )
        found["device" if device else "host"].append(depset([verdict]))
        found["commands"].append(depset([command]))
        found["inputs"].append(reads)
        if not device:
            warnings = ctx.actions.declare_file(stem + ".warnings.json")
            ctx.actions.run(
                executable = ctx.file._python,
                arguments = [tool.path, "warnings", "--argv", argv.path, "--arch", arch, "--package", _tree(target.label.package), "--out", warnings.path],
                inputs = python_inputs(ctx.attr._python, [argv, tool], transitive = [reads]),
                outputs = [warnings],
                mnemonic = "FslaHostWarnings",
                progress_message = "The host warnings of %s (sm_%s)" % (unit, arch),
            )
            found["warnings"].append(depset([warnings]))
    #: what carries units: the library's and a unit's deps, the carry arm set's units
    for name in _CARRIERS:
        for dep in getattr(ctx.rule.attr, name, []):
            if UnitLintInfo in dep:
                for field in found:
                    found[field].append(getattr(dep[UnitLintInfo], field))
    return [UnitLintInfo(**{field: depset(transitive = sets) for field, sets in found.items()})]

unit_lints = aspect(
    implementation = _unit_lints_impl,
    attr_aspects = list(_CARRIERS),
    attrs = {
        "_archs": attr.label(default = "//:archs"),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
        "_tool": attr.label(default = "//tools/lint:unit_lints.py", allow_single_file = True),
        "_clang_tidy": attr.label(default = "@clang_tidy//:clang_tidy", allow_single_file = True, cfg = "exec"),
        "_clang_tidy_resources": attr.label(default = "@clang_tidy//:resources", cfg = "exec"),
        "_device_config": attr.label(default = "//tools/lint:clang-tidy-device.yaml", allow_single_file = True),
        "_host_config": attr.label(default = "//:.clang-tidy", allow_single_file = True),
        "_cuda_root": attr.label(default = "//bazel:cuda_root", allow_single_file = True),
        "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
    },
    toolchains = use_cc_toolchain(),
    fragments = ["cpp"],
    doc = "Each compile under a target, linted: a clang-tidy verdict a unit, the host warnings' a host unit, and the " +
          "unit's clang command.",
)

_UNIT_LINT_TEST = """\
#!/bin/bash
# the unit lints' verdicts, each unit's for each built architecture (bazel/defs.bzl's unit_lint_test)
exec {python} {tool} verdicts {expect} {baseline} {verdicts}
"""

def _unit_lint_test_impl(ctx):
    verdicts = depset(transitive = [getattr(unit[UnitLintInfo], ctx.attr.lint) for unit in ctx.attr.units]).to_list()
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    words = [shell.quote(v.short_path) for v in verdicts]
    expect = " ".join(["--expect " + shell.quote(pattern) for pattern in ctx.attr.expect])
    baseline = "--baseline " + shell.quote(ctx.file.baseline.short_path) if ctx.file.baseline else ""
    ctx.actions.write(script, _UNIT_LINT_TEST.format(python = shell.quote(ctx.file._python.short_path), tool = shell.quote(ctx.file._tool.short_path), expect = expect, baseline = baseline, verdicts = " ".join(words)), is_executable = True)
    #: the interpreter's files beside its binary (`interpreter`'s), so the test has them wherever it runs
    runfiles = ctx.runfiles(files = verdicts + [ctx.file._python, ctx.file._tool] + ctx.files.baseline, transitive_files = ctx.attr._python[PythonStdlibInfo].files)
    return [DefaultInfo(executable = script, runfiles = runfiles)]

unit_lint_test = rule(
    implementation = _unit_lint_test_impl,
    test = True,
    attrs = {
        "units": attr.label_list(mandatory = True, cfg = _each_built_arch, aspects = [unit_lints], doc = "the library, or a fixture's unit"),
        "lint": attr.string(mandatory = True, values = ["device", "host", "warnings"], doc = "which verdicts it reads"),
        "expect": attr.string_list(doc = "a fixture's: the findings (patterns) each of its verdicts holds exactly"),
        "baseline": attr.label(allow_single_file = True, doc = "the baseline of the baselined checks' findings (tools/lint/unit_lints.py's BASELINED_CHECKS), which only shrinks"),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, providers = [PythonStdlibInfo]),
        "_tool": attr.label(default = "//tools/lint:unit_lints.py", allow_single_file = True),
    },
    doc = "A unit lint over every unit the library links, for each built architecture: red on any unit's finding " +
          "(a fixture's: on any verdict that does not hold exactly the expected findings).",
)

def _compile_database_impl(ctx):
    infos = [unit[UnitLintInfo] for unit in ctx.attr.units]
    commands = depset(transitive = [info.commands for info in infos]).to_list()
    out = ctx.actions.declare_file("compile_commands.json")
    #: the build makes what the commands name (the generated headers and the CUDA root), and the action reads them where
    #: they are: outside the sandbox, so the paths it writes are the editor's -- which is why its output is never cached.
    #: No hermetic form resolves in clangd (tools/hermetic.json's `file:bazel/private/lints.bzl` holds the finding): its
    #: `directory` and each `file` must be the checkout's absolute path, which a sandboxed or remote action cannot know
    built = depset(ctx.files._cuda_root + [ctx.file._anchor], transitive = [info.inputs for info in infos])
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [ctx.file._tool.path, "database", "--anchor", ctx.file._anchor.path, "--out", out.path] + [c.path for c in commands],
        inputs = python_inputs(ctx.attr._python, commands + [ctx.file._tool], transitive = [built]),
        outputs = [out],
        mnemonic = "FslaCompileDatabase",
        execution_requirements = {"no-sandbox": "1", "no-cache": "1", "no-remote": "1"},
    )
    return [DefaultInfo(files = depset([out]))]

compile_database = rule(
    implementation = _compile_database_impl,
    attrs = {
        "units": attr.label_list(mandatory = True, cfg = _first_built_arch, aspects = [unit_lints]),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
        "_tool": attr.label(default = "//tools/lint:unit_lints.py", allow_single_file = True),
        "_anchor": attr.label(default = "//:MODULE.bazel", allow_single_file = True),
        "_cuda_root": attr.label(default = "//bazel:cuda_root", cfg = _first_built_arch, allow_single_file = True),
    },
    doc = "`bazel build` writes compile_commands.json under .bazel/bin: each unit's clang command, the lints' own, " +
          "every path absolute (the checkout's, the execution root's, the output base's).",
)
