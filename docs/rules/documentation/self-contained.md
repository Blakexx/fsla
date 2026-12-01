---
id: documentation/self-contained
rule: Docs reference nothing outside the repository -- no ledger, card, plan, scratch or home path -- save another design cited as the reason ours differs.
applies-to:
  - "docs/**"
  - "README.md"
  - "CLAUDE.md"
  - ".claude/**"
enforced-by: //:lint_standards (check_repo_portability), //:portable_agent_files; review: a plan or tracker named in other words is a reading
---
A doc is the repository's own current state. A reference out of it -- a tracker, a session's notes, a path on one machine -- is unreadable to every other reader and rots unseen; another project's design is cited only as the reason ours differs.

## Good

The carry's readout steps the image as its B operand, as FlashAttention-3 steps P.

## Bad

The carry's readout form is on the card (see the scratch queue's task list).
