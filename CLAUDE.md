# fsla-standalone — session rules

THE REPO IS ONE ATOMIC DESIGN. Its docs are its whole current state and point nowhere outside it; the map is
`docs/README.md`. Docs are three kinds: rules (`docs/rules/`: what every change in their paths must do), specs
(`docs/specs/`: the final form to build against, and Blake's why) and guides (`docs/guides/`: how to do a thing
properly, and the facts it rests on). The rules and specs whose paths an edit touches are put in the agent's context on
its first such edit (`.claude/hooks/rules.py`); `python -m fsla_devtools.rules for PATH...` lists them for a brief.
Before asserting a kernel fact, grep the source in the current worktree; if unchecked say `unverified`; cite a
searchable string, never a line number.

- WHILE A RULE IS STILL BEING DISCUSSED, ANSWER AND DO NOT BUILD (Blake, 2026-11-26: "STOP BUILDING AND ANSWER MY
  QUESTIONS ID DI NOT APPROVE YOUR WORK"). "idk", "i guess", "thoughts?", "is there a better way?" and a sentence that
  ends in a question mean the discussion is open: answer what was asked, fully, and stop. No build, no ruling recorded
  from it; a refinement the agent prefers is a proposal for the owner to accept, never a default to start on.
- Blake designs the kernels: an agent implements the approved design and never makes a design pick
  (`docs/rules/kernels/process.md`).
- Never run unscoped `pytest tests/`. No GPU program runs by hand and none takes a lock: every GPU run is an action
  whose declared needs its worker enforces -- a test tier, a perf-cell row, a session, a sanitizer or trace lane.
- A commit subject states in words what the commit makes true, never a work code.
