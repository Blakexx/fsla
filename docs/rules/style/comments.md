---
id: style/comments
rule: Comments are a file header and one-to-three-line declaration blocks stating what the code cannot say, in the present tense; prose lives in the spec or guide that owns it.
applies-to:
  - "csrc/**"
  - "fsla/**"
  - "tools/**"
  - "measure/**"
  - "hardware/**"
  - "bazel/**"
  - "tests/**"
enforced-by: //:lint_standards (check_comment_density, check_no_long_comment_blocks); review: whether a comment narrates history
---
A comment names the purpose and the one invariant; a derivation or a why-not-the-other-form is a spec's or a guide's, cited by path. No comment states a past form, a stage or a comparison to what was.

## Good

```
//: the image's rows are the fold's leaves; the readout steps it as B (docs/specs/kernels/carry.md)
```

## Bad

```
// We used to stage this through registers, but after the regression we switched to the image
// (see the long derivation below, 40 lines) ...
```
