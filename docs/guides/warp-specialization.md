# Warp specialization and occupancy

The trade behind a kernel's launch shape: how many warps and CTAs share an SM, and whether warps take roles. Both are
Blake's design picks, stated in each kernel's spec; this page is what the picks trade.

## Occupancy

Occupancy is the share of an SM's warp slots a launch fills; it is what the CTA's registers, shared memory and threads
admit. NVIDIA's guidance (the CUDA C++ Best Practices Guide's occupancy chapter, and the occupancy calculator): higher
occupancy hides latency by switching warps, until registers or shared memory bind; past the point where latency is
hidden, more occupancy buys nothing, and a kernel that hides its latency within a warp (instruction-level parallelism,
software pipelining) needs fewer warps. Hopper kernels (FlashAttention-3, CUTLASS's warp-specialized mainloops) run several
warpgroups a CTA, one CTA an SM, with producer and consumer roles. Occupancy is read off the build (`ratify --census`
reports registers, stack and residency per arm) and the profiler (`sm__warps_active`), never assumed.

## Specialization as a register economy

FlashAttention-3 gives the producer warpgroup about 24-56 registers and the consumers 160-256 by `setmaxnreg`
(`hopper/flash_fwd_kernel_sm90.h`), the budgets `constexpr` per configuration. Specializing a warp pays where its
registers move with its role -- `setmaxnreg` handing a producer's to the consumers -- and where the accumulator binds: a
producer that holds a consumer's slice and folds nothing is waste.

Outside practice on Hopper makes specialization the default form: a producer warpgroup issues TMA and waits on barriers
while consumer warpgroups issue `wgmma`, and the asynchronous machinery is built for it. The trade:

- for: the producer's latency is hidden behind the consumers' steps by construction; registers concentrate where the
  accumulators are; the roles' code is simpler (no interleaved issue).
- against: role hand-offs cost barriers; a role short of work idles; the CTA's registers are split by whole warpgroups,
  so an uneven split wastes some.

Warp count and the register budget are one knob, swept jointly as a surface, never marginally. A loss read at a register
budget sized for another warp count measures a spill, not the warp count. The mechanics are
[registers](registers.md#moving-registers-between-roles).
