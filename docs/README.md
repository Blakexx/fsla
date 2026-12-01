# The documents

Docs are three kinds, and a fact is stated once, by the doc that owns it:

- [`rules/`](rules/) -- what every change in a rule's paths must do: one file a rule, by area, its front matter naming the
  paths it applies to and what enforces it.
- [`specs/`](specs/) -- the final form to build against and Blake's why, by topic: the semantics, the performance
  targets, the platform, the state, the interface, the precision, the kernels, the build. A spec names its paths too.
- [`guides/`](guides/) -- how to do a thing properly, and the facts it rests on.

The edit hook shows an agent every rule and spec whose paths an edit touches. Pages not yet in a kind's folder:
[`build.md`](build.md), [`build-graph.md`](build-graph.md), [`ratification.md`](ratification.md),
[`support.md`](support.md) (generated), [`testing.md`](testing.md), [`measurement.md`](measurement.md),
[`setup.md`](setup.md), [`bringup.md`](bringup.md), [`provenance.md`](provenance.md), [`open-work.md`](open-work.md) and
the per-source pages under [`internals/`](internals/README.md).
