---
id: style/starlark
rule: BUILD and .bzl files keep the standard layout: bazel/defs.bzl re-exports, each rule family is a private file, targets sit beside their code.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: //:starlark_layout
---
Table-driven targets (a list comprehension over the arms or the tests) are allowed.

## Good

bazel/defs.bzl loads a rule from bazel/private/ and re-exports it.

## Bad

A rule implemented inline in bazel/defs.bzl; a test target for csrc/ declared in the root BUILD.bazel.
