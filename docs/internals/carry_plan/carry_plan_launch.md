# The planning launch on the host (`csrc/fsla/src/carry_plan/carry_plan_launch.cuh`)

The launch of [the planning launch's kernel](carry_plan_kernel.md#launch), apart from its device code so that a unit that runs the search alone (the
lab's [`carry_carve`](../../lab/carry_carve.md)) instantiates no launch's kernel. `part_bytes<Bt>()` is the search's part on a build -- the card's
shared-memory budget for one CTA less the kernel's own tiles (`Smem<Bt>`'s `Part`, [`smem_layout.md`](../common/smem_layout.md)) -- which the launch's
facts lay the search out over (`args_of`). `launch<Bt>` is the one place the launch's attributes are stated -- cooperative (the writers' wait, [`carry_plan_kernel.md`](carry_plan_kernel.md#wait)),
the part reserved whole -- for the call's level count (a kernel each: a loop over levels holds the call's alone).
