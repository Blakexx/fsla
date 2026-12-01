# The documents

Docs are three kinds, and a fact is stated once, by the doc that owns it:

- [`rules/`](rules/) -- what every change in a rule's paths must do: one file a rule, by area, its front matter naming the
  paths it applies to and what enforces it. The edit hook shows an agent every rule and spec whose paths an edit touches.
- [`guides/`](guides/) -- how to do a thing properly, and the facts it rests on.
- the design and the interface, by topic: [`CONSTITUTION.md`](CONSTITUTION.md) (the owner's standing rulings),
  [`ARCHITECTURE.md`](ARCHITECTURE.md), [`architecture/`](architecture/README.md), [`api.md`](api.md),
  [`build.md`](build.md), [`build-graph.md`](build-graph.md), [`ratification.md`](ratification.md),
  [`support.md`](support.md) (generated), [`testing.md`](testing.md), [`measurement.md`](measurement.md),
  [`setup.md`](setup.md), [`bringup.md`](bringup.md), [`provenance.md`](provenance.md), [`open-work.md`](open-work.md)
  and the per-source pages under [`internals/`](internals/README.md).

What was removed, and why, is in commit messages.
