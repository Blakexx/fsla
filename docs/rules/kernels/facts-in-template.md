---
id: kernels/facts-in-template
rule: A card's facts reach a kernel as constants of its build and the kernel derives every quantity the card decides; shared memory is the layout's named tiles from the card's whole budget.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_facts_in_template, //csrc/fsla:ast_grep
---
What run-time values decide is a case of the kernel's uniform switch; the host decides none of it. A literal stays only where the hardware fixes it, as the declaration's closed-world bound, or as an encoding.

## Good

A tenant's rows come from the kernel's layout function of the card and the arm, and the launch reads its bytes off the same function.

## Bad

`constexpr int kSmemBytes = 227 * 1024;` in a kernel, or the host computing the grid from its own copy of the rule.
