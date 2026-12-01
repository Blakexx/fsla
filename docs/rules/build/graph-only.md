---
id: build/graph-only
rule: Every compile, profile, sanitizer run, build, install and worktree runs through the graph, never a command typed in a checkout.
applies-to:
  - "**"
enforced-by: //:graph_only; the action hook `.claude/hooks/graph_only.py`
---
Tracked code runs no toolkit tool, build tool, install or pytest child outside a graph rule, save what these clauses keep outside, each allowlist entry of `tools/lint/graph_only.py` citing its rule or clause: (a) THE SANITIZER LANE'S PAIR: the lane is the graph's target (`//tests:sanitizer`), and `tools/sanitize_oracle.py` runs each (family, tool) pair as its own compute-sanitizer-wrapped pytest process under a kill timeout, the lane's worker holding the card, so one pair's hang cannot block another; (b) WHAT RUNS ON A RENTED BOX: a machine's own provisioning is its bootstrap, and a rental's sessions run there, in the one pinned action image. `GRAPH_OVERRIDE=<why>` on a typed command is the stated exception.

## Good

`bazel build //:library`; `bazel --worktree add <path> <sha>`.

## Bad

`nvcc -c carry.cu`; `pip install -e .`; `git worktree add ../x`.
