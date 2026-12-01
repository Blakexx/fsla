---
id: structure/generated-files
rule: A generated file is a build output, never in the source tree, unless committed through committed_file.
applies-to:
  - "**"
enforced-by: the committed_file checks (`//:flags`, `//:readme`, `//:support`)
---
## Good

README.md's supported table, regenerated and checked by `//:readme`.

## Bad

A generated header edited by hand and committed.
