# `launch_gap`

Mirrors `measure/lab/experiments/launch_gap.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

The mask's third form is a planning launch: the carve search once a call, in a kernel of its own that writes the plan
and each range's per-level words, the carry reading them and running no search. Its price beside the per-level form is
one launch more a call, and the desk model priced that launch's gap at an ESTIMATE, 4 us, from the 4 to 8 us gaps
between [`facts_two`](facts_two.md)'s dependent kernels. What gap does the device leave between a planning launch and
the carry-shaped kernel after it, launched one after the other on a stream, captured in a CUDA graph, and with
programmatic dependent launch -- the consumer launched before the producer ends, its prologue overlapping it,
`griddepcontrol.wait` holding its first read of the plan until the producer's grid has ended?

THE FORM. A chain of eight pairs on one stream, as a model's layers call the carry, every kernel one warpgroup a CTA
and a CTA an SM. THE PRODUCER: each CTA first lets its dependents launch (`griddepcontrol.launch_dependents`, which a
launch that is not programmatic ignores); CTA 0 searches -- rounds of 64 dependent steps a thread, a round ended by a
CTA-wide vote folded into every thread's value -- and writes the plan word; every other CTA writes its range's 4 KB of
words. THE CONSUMER: a prologue of 64 or 512 dependent steps (some 1 and 7.7 us here) that reads nothing the producer
writes (the carry's set-up), `griddepcontrol.wait`, its reads of the plan word and of one range's words, a body of
4,096 dependent steps. Each kernel reads `%globaltimer` at a CTA's entry and exit, the consumer also when its wait
returns. The rows: the prologue at 64 and 512 steps and the search at 0, 16 and 128 rounds (some 0.3, 1 and 6.4 us of
the producer's span), each launched four ways -- the consumer by `cudaLaunchKernelEx` in all four, its programmatic
attribute off (plain) or on; the chain launched kernel by kernel (eager) or as one graph. Read, each the median of the
chain's last seven pairs: the consumer's first CTA entry after the producer's last CTA exit (the launch gap; below
zero where the consumer was resident first), its first and last plan read after that exit (the gap the plan's reader
sees), the next producer's first entry after the consumer's last exit, the two kernels' spans, a pair's device span
and its wall time. Checked: every consumer thread read the plan word the host's copy of the search computes and its
range's words, on buffers cleared before each chain, so a read before the producer's writes fails the row.

PREDICTED, before the run: plain launches leave some 1 to 4 us from the producer's exit to the consumer's entry,
eager or in a graph, and the first plan read comes the prologue later; a programmatic consumer is resident before the
producer ends (its entry gap below zero, its prologue hidden), and its first plan read comes under 1 us after the
producer's exit. The search's length moves the producer's span, not the gap.

NOT YET MEASURED: the row's record is owed -- `bazel build //measure/lab:launch_gap.store` stores it, and its
`.store` needs its `.counted`.
