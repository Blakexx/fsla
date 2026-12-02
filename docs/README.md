# The documents

Docs are three kinds, and a fact is stated once, by the doc that owns it:

- [`rules/`](rules/) -- what every change in a rule's paths must do: one file a rule, by area, its front matter naming the
  paths it applies to and what enforces it.
- [`specs/`](specs/) -- the final form to build against and Blake's why, by topic: the semantics, the performance
  targets, the platform, the state, the interface, the precision, the kernels, the build, the product.
- [`guides/`](guides/) -- how to do a thing properly, and the facts it rests on: setting up a machine, building, testing,
  measuring, the kernel craft, and the tools (`guides/tools/`).

The edit hook shows an agent every rule and spec whose paths an edit touches; `python -m fsla_devtools.rules for PATH`
lists them. What was removed, and why, is in commit messages; what is planned is outside the repository.
