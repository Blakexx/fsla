"""THE LIBRARY: `fsla_cu13/_C.abi3.so` linked by the pinned mold for the architectures `--//:archs` names
(`archs_transition`), beside its build record, SASS-gated (warpline's check, closed-world rule 2) and arm-gated
(`fsla_extension`, docs/guides/build-graph.md#compile)."""

load("//bazel:arms.bzl", "ARM_FAMILIES")
load("//bazel:cuda.bzl", "CudaUnitInfo")
load("@fsla_devtools//bazel:defs.bzl", "python_inputs", _environment = "environment")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@rules_cc//cc:find_cc_toolchain.bzl", "find_cc_toolchain", "use_cc_toolchain")
load("@warpline//:defs.bzl", "WARPLINE_CHECK_ATTRS", "warpline_check_actions")
load(":common.bzl", "VENV_ATTRS", "cuda_settings", "parameters", "setting_attrs", "setting_value")

def _archs_transition_impl(settings, _attr):
    return cuda_settings(settings[str(Label("//:archs"))])

archs_transition = transition(
    implementation = _archs_transition_impl,
    inputs = [str(Label("//:archs"))],
    outputs = [str(Label("//bazel:cuda_archs"))],
)

#: the libraries the extension links by path: torch's two, the CUDA runtime and the driver's stub (the real driver at
#: load); each NEEDED by its soname, and no search path written
_CUDA_LINKED = ("libcudart.so.13", "libcuda.so")

_INSTALL = """\
#!/bin/bash
# the graph's library stays a build output (`.bazel/bin/fsla_cu13/`, which the checkout's venv imports from, and which
# the wheels, the tools and the box's copy read): nothing a commit does not hold is written into the source tree. What
# is written is the build's generated headers, where the tools that compile the tree's units read them (build/generated,
# ignored: tools/life_ranges.py): copies, never links into Bazel's output tree, each through a temporary file renamed
# into place, so a reader never sees half a header
set -euo pipefail
: "${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
generated="$BUILD_WORKSPACE_DIRECTORY/build/generated"
mkdir -p "$generated"
for f in {headers}; do
  to="$generated/$(basename "$f")"
  install -m 0644 "$f" "$to.graph" && mv -f "$to.graph" "$to"
done
echo "the library is .bazel/bin/fsla_cu13/_C.abi3.so; installed the build's generated headers from the graph"
"""

def _link(ctx, so):
    """Link `deps` into the shared library `so`: mold, torch's libraries and the CUDA runtime by path, each NEEDED by
    its soname."""
    cc_toolchain = find_cc_toolchain(ctx)
    features = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    ld = [f for f in ctx.files._linker if f.basename == "ld.mold"][0]
    linked = ctx.files.shared_libraries + [f for f in ctx.files._runtime_libs if f.basename in _CUDA_LINKED]
    if len(linked) != len(ctx.files.shared_libraries) + len(_CUDA_LINKED):
        fail("the CUDA runtime's files lack one of %s" % (_CUDA_LINKED,))
    cc_common.link(
        actions = ctx.actions,
        feature_configuration = features,
        cc_toolchain = cc_toolchain,
        linking_contexts = [dep[CcInfo].linking_context for dep in ctx.attr.deps],
        name = ctx.label.name,
        output_type = "dynamic_library",
        main_output = so,
        user_link_flags = ["-B" + ld.dirname + "/", "-fuse-ld=mold"] + [f.path for f in linked],
        additional_inputs = ctx.files._linker + linked,
    )

def _gated(ctx):
    """What the library's units state for the gate, from `deps`: the ptxas report of every unit it links (the build's notices), and each
    built architecture's declarations file (`bazel/gate_declarations.py`: the declarations beside the kernels, the arm families', each
    arm's pattern and each source kernel as a presence, fsla's notes, strict). A declaration with no
    architecture attaches to every one the build carries."""
    infos = [dep[CudaUnitInfo] for dep in ctx.attr.deps if CudaUnitInfo in dep]
    reports = [unit.report for unit in depset(transitive = [i.units for i in infos]).to_list()]
    archs = ["sm_" + a for a in setting_value(ctx, "_archs")]
    stated = {arch: [] for arch in archs}
    for d in depset(transitive = [i.declarations for i in infos]).to_list():
        for arch in ([d.arch] if d.arch else archs):
            if arch in stated:
                stated[arch].append({"kernel": d.kernel, "rule": d.rule, "allow": d.allow, "reason": d.reason})
    stated_file = ctx.actions.declare_file(ctx.label.name + "_declarations_stated.json")
    ctx.actions.write(stated_file, json.encode_indent({"architectures": stated}) + "\n")
    #: an arm family whose arms the build computes (`arm_declarations`) wrote its declarations and arms as files
    files = depset(transitive = [i.declaration_files for i in infos]).to_list()
    declared = {arch: ctx.actions.declare_file("%s_%s.declarations.json" % (ctx.label.name, arch)) for arch in archs}
    args = ctx.actions.args()
    args.add(ctx.file._gate_declarations)
    args.add("--stated", stated_file)
    args.add_all(files, before_each = "--file")
    args.add("--rules", ctx.file._rules)
    args.add_all(["%s=%s" % (arch, f.path) for arch, f in declared.items()], before_each = "--out")
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [args],
        inputs = python_inputs(ctx.attr._python, [stated_file, ctx.file._gate_declarations, ctx.file._rules] + files + ctx.files._gate_sources),
        outputs = declared.values(),
        mnemonic = "FslaDeclarations",
        progress_message = "Writing the SASS gate's declarations for %{label}",
    )
    return declared, reports

def _sass_gate(ctx, stem):
    """THE SASS GATE (docs/guides/ptxas-signatures.md) on the library's units: warpline's check (`warpline_check_actions`, its manifest
    and its comparison) once a built architecture, on the graph's disassemblers. THE MANIFEST IS READ A UNIT AT A TIME: each unit's
    object is an action of its own (`binaries`, its own ptxas report its notices), the units in parallel and a change to one unit re-reading
    that unit alone; the comparison is the one cheap merge, judging every unit's manifest as one against the architecture's declarations file
    (`_gated`: fsla's declarations, its arms and source kernels as presences, its notes, strict). A refusal fails its action, so the
    library's build. Returns the verdicts (each check's comparison text, `<stem>.<arch>.check.txt`) and the static manifests
    (`<stem>.<arch>.manifest.json`, the units' merged)."""
    declared, _ = _gated(ctx)
    toolkit = [ctx.file._cuobjdump, ctx.file._nvdisasm, ctx.file._cuxxfilt]
    units = depset(transitive = [dep[CudaUnitInfo].units for dep in ctx.attr.deps if CudaUnitInfo in dep]).to_list()
    checks = [warpline_check_actions(
        ctx,
        name = "%s.%s" % (stem, arch),
        binaries = [unit.object for unit in units],
        unit_notices = {unit.object: [unit.report] for unit in units},
        declarations = declared[arch],
        arch = arch,
        toolkit = toolkit,
    ) for arch in sorted(declared)]
    return [c.report for c in checks], [c.manifest for c in checks]

def _units(ctx):
    """The units the library links, each struct(source, report, object, sass) (bazel/cuda.bzl)."""
    return depset(transitive = [dep[CudaUnitInfo].units for dep in ctx.attr.deps if CudaUnitInfo in dep]).to_list()

#: CLOSED-WORLD RULE 2 on one unit's object: no PTX image in it (its verdict is an empty file)
_PTX_UNIT = """\
set -euo pipefail
listed="$("$1" --list-ptx "$2" 2>/dev/null || true)"
if printf '%s\\n' "$listed" | grep '^PTX file'; then
  echo "RED  rule 2: $2 carries the PTX image(s) above -- a binary carries cubins alone (docs/guides/building.md#what-the-build-checks)" >&2
  exit 1
fi
: > "$3"
"""

def _ptx_gate(ctx, stem):
    """CLOSED-WORLD RULE 2 (no PTX image a driver could just-in-time compile for an architecture nobody measured: `cuobjdump --list-ptx` lists none) a unit at a time (each unit's object an action of its own), on every build of the library, either
    variant, and the one cheap merge that is its verdict, `<stem>.ptx.txt`."""
    checked = []
    for unit in _units(ctx):
        out = ctx.actions.declare_file("%s.units/%s.ptx" % (stem, unit.object.basename.rsplit(".", 1)[0]))
        ctx.actions.run_shell(
            inputs = [unit.object, ctx.file._cuobjdump],
            outputs = [out],
            arguments = [ctx.file._cuobjdump.path, unit.object.path, out.path],
            command = _PTX_UNIT,
            mnemonic = "FslaPtxUnit",
            progress_message = "Closed-world rule 2 on %s: no PTX image" % unit.source,
        )
        checked.append(out)
    ptx = ctx.actions.declare_file(stem + ".ptx.txt")
    ctx.actions.run_shell(
        inputs = checked,
        outputs = [ptx],
        arguments = [ptx.path],
        command = 'echo "rule 2: no PTX image in any of the %d units, the binary carries cubins alone" > "$1"' % len(checked),
        mnemonic = "FslaPtxGate",
        progress_message = "Closed-world rule 2 on %{label}'s units",
    )
    return ptx

def _clock_gate(ctx, stem):
    """THE CLOCK GATE (`bazel/clock_gate.py`, docs/specs/measurement/stamps.md) a unit at a time: each unit's object is an action reading its functions'
    clock reads, and the verdict is the one cheap merge of them: the shipped build reads no clock but the clock instrument's, and the
    stamped variant (`--//:stamped`) reads both clocks in each stamped kernel. A refusal fails the merge's action, so the library's
    build. Returns the verdict (`<stem>.txt`)."""
    reads = []
    for unit in _units(ctx):
        out = ctx.actions.declare_file("%s.units/%s.json" % (stem, unit.object.basename.rsplit(".", 1)[0]))
        args = ctx.actions.args()
        args.add(ctx.file._clock_gate)
        args.add("--cuobjdump", ctx.file._cuobjdump)
        args.add("--nvdisasm", ctx.file._nvdisasm)
        args.add("--cuxxfilt", ctx.file._cuxxfilt)
        args.add("--unit", unit.object)
        args.add("--out", out)
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [args],
            inputs = python_inputs(ctx.attr._python, [unit.object, ctx.file._clock_gate] + ctx.files._gate_sources),
            tools = [ctx.file._cuobjdump, ctx.file._nvdisasm, ctx.file._cuxxfilt],
            outputs = [out],
            mnemonic = "FslaClockReads",
            progress_message = "The clock reads of %s" % unit.source,
        )
        reads.append(out)
    verdict = ctx.actions.declare_file(stem + ".txt")
    args = ctx.actions.args()
    args.add(ctx.file._clock_gate)
    args.add("--merge")
    args.add_all(reads)
    args.add("--stamped", str(setting_value(ctx, "_stamped")))
    args.add("--out", verdict)
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [args],
        inputs = python_inputs(ctx.attr._python, reads + [ctx.file._clock_gate] + ctx.files._gate_sources),
        outputs = [verdict],
        mnemonic = "FslaClockGate",
        progress_message = "The clock gate on %{label}'s units",
    )
    return verdict

#: the SASS gate's inputs, every library rule's: warpline's check (`WARPLINE_CHECK_ATTRS`), the graph's disassemblers, and what the
#: declarations are written from
_SASS_GATE_ATTRS = WARPLINE_CHECK_ATTRS | {
    "_gate_declarations": attr.label(default = "//bazel:gate_declarations.py", allow_single_file = True),
    "_gate_sources": attr.label(default = "//bazel:gate_sources"),
    "_rules": attr.label(default = "//bazel:checker_guidance.json", allow_single_file = True),
    "_cuobjdump": attr.label(default = "@cuda_tools//:bin/cuobjdump", allow_single_file = True, cfg = "exec"),
    "_nvdisasm": attr.label(default = "@cuda_tools//:bin/nvdisasm", allow_single_file = True, cfg = "exec"),
    "_cuxxfilt": attr.label(default = "@cuda_tools//:bin/cu++filt", allow_single_file = True, cfg = "exec"),
    "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
}

def _extension_impl(ctx):
    so = ctx.actions.declare_file("fsla_cu13/_C.abi3.so")
    _link(ctx, so)

    #: THE BUILD GATES AND THE RECORD: rules 1, 3 and 5, then the record (bazel/record.py)
    record = ctx.actions.declare_file("fsla_cu13/_build_config.py")
    tables = {f.basename.removesuffix("_arms.py"): f for f in ctx.files._headers if f.basename.endswith("_arms.py")}
    ptxas = ctx.file._ptxas
    args = ctx.actions.args()
    args.add(ctx.file._record)
    args.add("--out", record)
    args.add("--pin", ctx.file._toolkit_pin)
    args.add("--ptxas", ptxas)
    args.add("--cuobjdump", ctx.file._cuobjdump)
    args.add("--nvdisasm", ctx.file._nvdisasm)
    args.add("--torch", ctx.attr.torch)
    args.add("--torch-cuda", ctx.attr.torch_cuda)
    args.add("--cxx11-abi", str(ctx.attr.cxx11_abi))
    for family in ARM_FAMILIES:
        args.add("--table", "%s=%s" % (family, tables[family].path))
    parameters(ctx, args)
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [args],
        inputs = python_inputs(ctx.attr._python, ctx.files._record_sources + ctx.files._sources + tables.values() + [ctx.file._record, ctx.file._toolkit_pin, ptxas, ctx.file._cuobjdump, ctx.file._nvdisasm]),
        outputs = [record],
        mnemonic = "FslaRecord",
        progress_message = "Gating the build (rules 1, 3, 5) and writing its record",
    )

    #: THE BINARY GATES, on the linked library: the SASS gate (with rule 2), and the arm table with its coverage sweep (the binary
    #: asked what it carries)
    #: warpline's check holds both variants, each to its own declarations: the stamped variant's (`--//:stamped`) are the arm families'
    #: `stamped_declarations` in place of the shipped counts its fence moves (docs/specs/measurement/stamps.md)
    sass_verdicts, manifests = _sass_gate(ctx, "fsla_cu13/sass_gate")
    ptx_verdict = _ptx_gate(ctx, "fsla_cu13/sass_gate")
    clock_verdict = _clock_gate(ctx, "fsla_cu13/clock_gate")
    arm_verdict = ctx.actions.declare_file("fsla_cu13/arm_gate.txt")
    headers = {family: [f for f in ctx.files._headers if f.basename == "%s_selection.inc" % family][0] for family in ARM_FAMILIES}
    stub = [f for f in ctx.files._runtime_libs if f.path.endswith("stubs/libcuda.so")][0]
    #: the environment's interpreter: its launcher, a tool of the action, its runfiles staged beside it
    env = _environment(ctx, ctx.attr._venv)
    family_verdicts = []
    for family in ARM_FAMILIES:
        verdict = ctx.actions.declare_file("fsla_cu13/arm_gate.families/%s.txt" % family)
        arm_args = ctx.actions.args()
        arm_args.add(ctx.file._arm_gate)
        arm_args.add("--so", so)
        arm_args.add("--family", family)
        arm_args.add("--header", headers[family])
        arm_args.add("--table", tables[family])
        arm_args.add("--python", env.launcher)
        arm_args.add("--driver-stub", stub)
        arm_args.add("--out", verdict)
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [arm_args],
            inputs = python_inputs(ctx.attr._python, ctx.files._sources + [so, stub, ctx.file._arm_gate, headers[family], tables[family], env.key]),
            tools = [env.tool],
            outputs = [verdict],
            mnemonic = "FslaArmGate",
            progress_message = "The %s arm table and its coverage sweep on %%{label}'s library" % family,
        )
        family_verdicts.append(verdict)

    #: the families' verdicts, the one cheap merge (`arm_gate.txt`), in the families' order
    ctx.actions.run_shell(
        inputs = family_verdicts,
        outputs = [arm_verdict],
        arguments = [arm_verdict.path] + [v.path for v in family_verdicts],
        command = 'out="$1"; shift; cat "$@" > "$out"',
        mnemonic = "FslaArmGateMerge",
        progress_message = "The arm gate's verdicts on %{label}'s library",
    )

    verdicts = sass_verdicts + [ptx_verdict, clock_verdict, arm_verdict]
    install = ctx.actions.declare_file(ctx.label.name + "_install.sh")
    installed = [f for f in ctx.files._headers if f.extension in ("inc", "py")]
    ctx.actions.write(install, _INSTALL.format(headers = " ".join([f.short_path for f in installed])), is_executable = True)
    #: the verdicts are runfiles too: `bazel run` installs nothing a gate has not passed
    return [
        DefaultInfo(files = depset([so, record] + verdicts), executable = install,
                    runfiles = ctx.runfiles(files = [so, record] + verdicts + installed)),
        #: THE STATIC MANIFEST of each built architecture (warpline's, docs/guides/ptxas-signatures.md): `//:static_manifest`
        OutputGroupInfo(manifest = depset(manifests)),
        #: the units it links, for the census (`ratify_census`)
        CudaUnitInfo(
            units = depset(transitive = [dep[CudaUnitInfo].units for dep in ctx.attr.deps if CudaUnitInfo in dep]),
            declarations = depset(transitive = [dep[CudaUnitInfo].declarations for dep in ctx.attr.deps if CudaUnitInfo in dep]),
            declaration_files = depset(transitive = [dep[CudaUnitInfo].declaration_files for dep in ctx.attr.deps if CudaUnitInfo in dep]),
        ),
    ]

fsla_extension = rule(
    implementation = _extension_impl,
    cfg = archs_transition,
    executable = True,
    fragments = ["cpp"],
    toolchains = use_cc_toolchain(),
    attrs = setting_attrs() | _SASS_GATE_ATTRS | VENV_ATTRS | {
        "deps": attr.label_list(providers = [CcInfo], doc = "the units and the arm set"),
        "shared_libraries": attr.label_list(allow_files = [".so"], doc = "torch's libraries the extension links"),
        "torch": attr.string(mandatory = True, doc = "the lock's torch version (the committed bazel/flags.bzl's TORCH)"),
        "torch_cuda": attr.string(mandatory = True, doc = "the CUDA release the environment's torch was built for"),
        "cxx11_abi": attr.bool(mandatory = True, doc = "the environment's torch ABI flag"),
        "_linker": attr.label(default = "@mold//:linker"),
        "_ptxas": attr.label(default = "@cuda_tools//:bin/ptxas", allow_single_file = True),
        "_runtime_libs": attr.label(default = "@cuda_tools//:runtime_libs"),
        "_record": attr.label(default = "//bazel:record.py", allow_single_file = True),
        "_record_sources": attr.label(default = "//bazel:record_sources"),
        #: THE TOOLCHAIN: fsla-devtools' CUDA toolkit pin, whose version texts rule 1 holds the graph's tools to
        "_toolkit_pin": attr.label(default = "@fsla_devtools//pins:cuda_toolkit_pin.json", allow_single_file = True),
        "_sources": attr.label(default = "//bazel:generator_sources"),
        "_arm_gate": attr.label(default = "//bazel:gates.py", allow_single_file = True),
        "_clock_gate": attr.label(default = "//bazel:clock_gate.py", allow_single_file = True),
        "_headers": attr.label(default = "//csrc/fsla:generated"),
        "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
        "_allowlist_function_transition": attr.label(default = "@bazel_tools//tools/allowlists/function_transition_allowlist"),
    },
    doc = "The extension `fsla_cu13/_C.abi3.so` and its build record, left in the graph's output (`.bazel/bin`); `bazel run` copies the generated headers.",
)
