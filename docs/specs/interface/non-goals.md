---
id: interface/non-goals
spec: Typed objects only, one fixed recurrence, no fallback path.
applies-to:
  - "fsla/__init__.py"
  - "fsla/interface.py"
---
## What

- No dict or JSON configuration surface: the library type-checks structured objects and parses nothing.
- No pluggable recurrence: the state update is not an extension point.
- No silent second path: every arm is chosen from the configuration or the operands before the call and named in the
  refusal when a configuration cannot run; nothing degrades into anything after a failure.

## Why

Blake (approved 2026-12-01): "Typed objects only, one fixed recurrence, no fallback path."
