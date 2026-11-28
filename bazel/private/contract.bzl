"""THE FULL CONTRACT: a test that needs the full contract build (`full_contract_test`) and a target built under it
(`with_contract`)."""

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")

def _full_contract_test_impl(ctx):
    contract = ctx.attr._contract[BuildSettingInfo].value
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    if contract == "full":
        body = "#!/bin/bash\necho 'the gate runs against the full contract'\n"
    else:
        body = "#!/bin/bash\necho 'the gate refuses --//:contract=%s: the full contract is enforced in the gate and in releases (a narrowed contract is a development build)' >&2\nexit 1\n" % contract
    ctx.actions.write(script, body, is_executable = True)
    return [DefaultInfo(executable = script)]

full_contract_test = rule(
    implementation = _full_contract_test_impl,
    test = True,
    attrs = {"_contract": attr.label(default = "//:contract", providers = [BuildSettingInfo])},
    doc = "A test that passes under the full contract and fails, naming the narrowed one, under any other `--//:contract`: the gate's refusal of a narrowed build.",
)

def _contract_transition_impl(_settings, attr):
    return {str(Label("//:contract")): attr.contract}

_contract_transition = transition(
    implementation = _contract_transition_impl,
    inputs = [],
    outputs = [str(Label("//:contract"))],
)

def _with_contract_impl(ctx):
    outs = []
    for f in ctx.attr.target[0][DefaultInfo].files.to_list():
        out = ctx.actions.declare_file("%s/%s" % (ctx.label.name, f.basename))
        ctx.actions.run_shell(inputs = [f], outputs = [out], command = "cp -p \"$1\" \"$2\"", arguments = [f.path, out.path], mnemonic = "FslaWithContract")
        outs.append(out)
    return [DefaultInfo(files = depset(outs), runfiles = ctx.runfiles(files = outs))]

with_contract = rule(
    implementation = _with_contract_impl,
    attrs = {
        "target": attr.label(mandatory = True, cfg = _contract_transition),
        "contract": attr.string(mandatory = True, doc = "the narrowed contract (`hardware/kernels/<kernel>/descriptors/dev/<name>.json`) the target is built under"),
    },
    doc = "A target's files as a build under a narrowed contract (`--//:contract=<contract>`) makes them, beside the default build's: the tests' way to read a narrowed build's tools and arm list on CPU.",
)
