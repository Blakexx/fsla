---
id: testing/stream-discipline
rule: A path that crosses a stream instantiates all four stream checks.
applies-to:
  - "tests/integration/**"
  - "fsla/engine/**"
enforced-by: review: which paths cross a stream
---
## Good

A two-stream path runs under the integration tier's stream-discipline fixture.

## Bad

A new side-stream launch tested only on the default stream.
