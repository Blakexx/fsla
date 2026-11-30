# The constitution

Blake's standing rulings: stable, changed only by Blake, and above every law. The laws -- the coordinator's procedural
and incident-derived rules -- are `docs/KERNEL_STANDARDS.md`; a law never contradicts a rule here. Each rule is stated
once, with every amendment folded in; the numbers are permanent, so a citation never breaks.

<a id="principles"></a>
## The principles

- CORRECTNESS INSTRUMENTS: the fp64 oracle is the truth, and bit-identity is the refactor instrument
  (`docs/testing.md`).
- EFFICIENCY IS CORRECTNESS: a design is built in its best form, never correct first and fast later.
- QUESTIONS ARE ANSWERED BEFORE ANYTHING IS BUILT (Blake, 2026-11-26: "STOP BUILDING AND ANSWER MY QUESTIONS ID DI NOT
  APPROVE YOUR WORK"): while a rule is still being discussed -- "idk", "i guess", "thoughts?", "is there a better
  way?", a sentence that ends in a question -- an agent answers what was asked, fully, and stops. Nothing is built,
  and nothing is recorded as ruled, until he has said the rule in settled words; a refinement the agent prefers is a
  proposal for him to accept.
- WHAT THE OWNER RULED BINDS; BENEATH IT IS A FREE AXIS (Blake, 2026-11-27: "ultimately what I care
  about the interface and performance ... And of course I still care about genericness, maintainlity, readability,
  simplicity, and the things we made lints for, and it adjusting / scaling based on card budgets properly"): he cares
  about the interface and the performance, and always about genericness, maintainability, readability, simplicity,
  every rule the lints and checkers hold, and a kernel adjusting and scaling to each card's budgets (registers, shared
  memory, SMs). What he ruled with an opinion binds; everything an agent or the coordinator generated beneath it is a
  free axis, chosen by measured performance within those qualities. A faster form that is less generic, harder to read
  or maintain, breaks a lint or checker rule, or holds only on one card's budgets is not a free win: it is reported, as
  crossing a ruling is; R22's smooth degradation and the planner's reading of the device's facts hold for every free
  choice.
- THE PERFORMANCE TARGETS (Blake, 2026-09-30): "at dense we are at the tensor floor, at sparse we are significantly
  below FA, down to basically the overhead floor which is ideally small"; decode the same, "such that our latency
  nearly falls exactly with sparsity"; the intra may be a constant cost at every density, as long as it is low. Every
  kernel is priced against these floors, never against FlashAttention parity.
- PARITY IS A FAILING GRADE (Blake, 2026-08-20): matching FlashAttention at sparse `N = L` while doing many times less
  useful work is a failure, never a result; it is reported as an unexplained loss with a ledger -- each resource's
  floor against its measurement, each loss classified geometry, algorithm or implementation and reconciled to the
  gap. Newer cards' asynchronous machinery is no explanation; the cause is named from receipts.
- LEAN ON EVERY AXIS, ON EVERY CARD: one kernel runs on every card, so nothing is wasted because this card does not bind
  on it -- instructions, each pipe, shared-memory wavefronts and bytes are each kept at what the design needs; a trade
  between them is made only when forced, and priced on every card.
- CLOSED WORLD: only measured binaries run: the declared targets (a kernel's arms in its `arms.bzl`, the built architectures, the pinned toolchain) and the gates every build runs (`docs/ratification.md`, `docs/build-graph.md#arms`).
- HERMETIC (Blake, 2026-11-21: "we want fully hermetic everything, just like rola"; 2026-11-27, on nvcc driving the
  machine's gcc: "Yes, and should we check for any other non hermetic things like this?"): every tool an action runs is
  pinned, the host C++ compiler and its C libraries among them, and the machine gives only what an allowlist names with
  its reason (`docs/build-graph.md#hermetic`).
- ONE FORM PER MECHANISM: no fallbacks, no dead code.
- ONE STRATEGY, APPLIED UNIFORMLY (Blake, 2026-06-26: "we shouldnt be making any 'branching' to avoid edge cases. if we
  have a strategy, we should do it uniformly"): nothing branches the algorithm to dodge one configuration's cost; that
  cost is the configuration's own property, reported so the user can choose another (a cost flat routing pays is why a
  tree or square one exists).
- INTERFACE FIRST: a subsystem's whole interface and primitives land first and every caller moves onto them at once;
  a part not yet built raises a named error, never a silent fallback; no parallel old path is kept beside the new.
- NO WORKAROUNDS: a problem the kernel can solve is solved in the kernel, at its root -- never a band-aid, a capability
  shim, a padding hack or "for now" residue.
- SPARSITY IS THE ACTIVATION'S: a skip is an exact zero the routing activation (entmax, sparsemax) produced, never a
  threshold, an epsilon floor or a straight-through operator.
- BUILD THE WHOLE DESIGN, OR STOP AND NAME THE GAP.
- FOUNDATION, THEN A NEW BODY (Blake, 2026-08-29: "build a generic foundation, then a kernel body"): a new foundation is
  never grafted onto a body that needs replacing; its contracts, derivations and primitives land first, then the body
  is built bottom-up in its final form -- final mechanisms, the pipelined structure from the skeleton -- never as a
  prototype to be fixed later.
- THE ANCESTRAL-CODE STANDARD: code and docs are written for the reader a decade out.
- PORTABILITY: the repository references only itself (`docs/KERNEL_STANDARDS.md#s17`).
- ONE ATOMIC PRODUCT: the repository in published form is one self-contained kernel product, gated holistically at its
  current state; every test lives in one of three tiers, `tests/unit`, `tests/integration`, `tests/oracle`
  (`docs/testing.md`), plus `measure/`; no per-campaign test directories, and no campaign names in the tree -- names
  are roles.
- SELF-DOCUMENTING CODE: code is legible without comments. Comments are sparse -- a file header and one-to-three-line
  declaration blocks naming the purpose and the one invariant -- and state what the code does and why, in the present
  tense, in the library's own terms: never a past state, a superseded mechanism, a stage or campaign identifier, or a
  comparison to what was. Derivations and why-not-the-other-form prose live in `docs/internals/`, which mirrors
  `csrc/`.
- THE REPO IS ONE ATOMIC DESIGN: its docs are its whole current state and reference nothing outside it -- no log, plan
  or tracker -- save another design cited as the reason ours differs.
- DOCS ARE CURRENT TRUTH: a doc states what is; the past appears only as the rationale for the current shape. What was
  removed, and why, lives in commit messages, and nowhere else.

<a id="r8"></a>
## R8. Name the architecture a design rests on; choices stay at the primitive

No mechanism states a form per architecture (Blake, 2026-11-29: the earlier rule, a hopper and a blackwell form for
every mechanism, "degrade[d] into agents inventing things"). A design names, in a line, each architecture-specific
feature or limit it rests on -- the register budget beside the accumulators, `setmaxnreg`, wgmma shapes, TMA, the
shared-memory pipe rate -- and, where the next generation changes that dependency, cites a documented fact (the
specification, a vendor document, a measurement), never an invented design. Architecture choices stay where each
primitive is defined, so porting swaps primitives and the designs above them do not move. A line that only fills an
architecture slot ("the blackwell form is not stated") is not written.

MASTER IS HOPPER ONLY (Blake, 2026-11-09 and 2026-11-20). The ampere family is
the branch `ampere`, the frozen reference, and nothing of it is on master: no ampere card row, no sm_80 or sm_86 build,
no ampere atom, schedule, tool, tolerance or standard ("it may be more simple to just completely delete all ampere and
move to fully hopper, since it seems very cheap adn easy to use an h100 at this point"). Its design is no input to a
hopper design. The development box builds for sm_90a and runs host tests, lints and the SASS and checker gates; every
GPU test runs on a rented H100. Ampere may be finished later, from its branch.

THE SEMANTICS ARE ONE. What the oracle defines is the same on every architecture; a primitive's body may differ by
instruction (an ATOM, where it is defined) or by structure (a family's SCHEDULE), and each is gated against the same
reference.

EVERY KERNEL ADAPTS TO ITS CARD. Every kernel is selected per product, compile-time specialized to it, and takes every
constant the product or the declaration decides from its plan; no kernel hard-codes one. A literal stays only where the
hardware fixes it (an MMA shape, the warp size), as the declaration's closed-world bound (refused by name past it), or
as an encoding.

FACTS IN THE TEMPLATE, DECISIONS IN THE KERNEL (Blake, 2026-11-24). The card's facts reach a kernel as constants of its
build, and the kernel derives from them, at compile time, every quantity the card decides: "all smem layout decisions
are made in the kernel, using the template facts or runtime facts that are able to be uniformly switched on". The
card's shared memory an SM is the fact a kernel's shared memory is serviced from ("it should be smem per sm, and we
service everything from. That, including how many CTAs"), and the budget "can just be the whole card". A layout ADAPTS
across the ranges the descriptors state ("Fail to compile means it couldnt adapt right? Ideally all the layouts adapt
to the template parameters which the descriptor gives the ranges of valid values for"): a build that fails names a
card the layout cannot serve. The rule is general and not shared memory's alone ("it's not just about smem, this is a
general thing"), and it is a rule of WHERE A DECISION'S INPUTS EXIST: "it's not really about facts vs decisions. Its about
dependency availability. Smem lZyout depends on runtime arguments so it needs to be in the kenrel. Things that don't
can be in the template in theory" -- what the card and the call's shape decide may be a template parameter the matcher
picks; what run-time values decide is a case of the kernel's switch, compiled like the rest of the case. The host decides none of it: a launch reads its grid, its threads and its bytes off the same
functions the kernel compiles ([`internals/common/smem_layout.md`](internals/common/smem_layout.md)). What the tree still
writes by hand is the backlog of the lints that refuse it (`tools/lint/facts_in_template.py`).

ONE ENTRY A KERNEL, BLIND TO ITS IMPLEMENTATION. A kernel's caller sees one interface: the entry finds the device's card
from its tensors' device and selects the family's schedule and the atoms' instructions behind it; the caller passes no
hardware fact. HARDWARE FACTS LIVE IN THE KERNEL PATH: Python reads one only for a purpose the C++ path cannot serve (the
fp64 oracle, the measurement tools); shaping or launching a kernel call from a fact in Python moves into the entry.

NO FALLBACKS AT THE ATOM. A primitive may select different native instructions per architecture; it never selects a
wider-type emulation on a target architecture. An operation an architecture lacks is a declared design fact with its
cost on the card, never an `#if` branch. (An fp32 emulation of a bf16 multiply lived behind a passing oracle while the
native instruction existed all along.)

<a id="r9"></a>
## R9. Never branch on a fuzzy threshold

No dispatch, launch policy or in-kernel path keys on a measured statistic (sparsity fraction, density, live count,
"small L"). Branch on STRUCTURE the declaration fixes (tile counts, modes, plan axes); the kernel itself handles any
data distribution. A deterministic cost model per architecture choosing among exact forms is structure -- each form
gated by forcing it; a tuned cutoff that changes results is not. So is a bound the USER declares and the kernel
certifies (a declared precision met per block on published values, the reference modelling the same rule): Blake, "it's
still branching on a threshold either way, in the kind that we allow, which is a user-supplied threshold". A
data-dependent path whose criterion cannot be restated as such a bound stays out.
THE ONE MEASURED STATISTIC A KERNEL KEYS ON is the DENSITY a caller hands the prefill beside the masks: a side's share
of live digit-token pairs on a level, which the library's helpers measure (Blake, 2026-11-24: "The reason I said
declared never detected was cause I couldn't think of a good way to do it. This seems like a good one."; "weights
should be outside the masks ... They need not be coupled, and are independent variables really"; "just density is fine
initially"). It chooses a LAYOUT among forms that are all exact, through `uniform_switch`, once a call ("switching
uniformly to precomputed things defined for those patterns"). It changes no result while the masks keep their
guarantee (R24), and nothing else measured keys a path but THE OUTPUT LINE'S WIDTH: the piece count of the carve
and the call's live digits picks f16 or fp32 for the sum across CTAs (R17; Blake, 2026-11-28: "b seems fine"), a
deterministic count rather than a tuned cutoff on a statistic, both forms inside the family's accepted error class and
each gated by forcing it. A BYTE OF 255 IS THE DENSE FLAG: that level-side is computed with
every digit live and its mask is never read (Blake, 2026-11-24: "a flag that says \"this is all dense\" that we can read
to skip loading those masks for the OR, and also to skip producing those masks"; "It's fine if we mark something as
dense when it's possible it's like 99.99 due to rounding"). Where a level-side's declared activation cannot make exact
zeros the library makes it no mask (Blake, 2026-11-24: "like if it's declared no zeroes, we just don't make the masks"; [`api.md`](api.md)
section 2.6).

A structure branch fails loud at every layer, through one primitive: every CTA-uniform structure branch in device code
is a `uniform_switch<Set>(value, body)` (`common/structure_switch.cuh`), whose contract is the four layers -- a
generated case set with a count assert, compile-time exhaustiveness (the derivation's outputs within the set), the
seam's launch refusal reading the same set, and a `__trap()` default with a post-build coverage sweep. A hand-written
device `switch` on a geometry field is a lint finding.

<a id="r10"></a>
## R10. Design and code for all regimes at once

THE CARRY HAS NO GROUPS ([`architecture/hopper-carry.md`](architecture/hopper-carry.md#no-groups)): a side's density per level is the input every kernel keys on, and each side executes its box by an execution tile (R25). The group size below is no form this tree builds.

Dense, sparse, mixed, clustered, small and large L, small and large N. Never overfit a mechanism, a measurement or a
verdict to one cell: every design states its cost in each regime, every stage is probed at both ends of the
distribution, and a mechanism that wins one regime by losing another is a finding to rule on, not a win. Dense is the
worst case and a test of the kernel, never a regime to concede.
EVERY PATTERN IS PROVIDED; ONE REGIME IS PROMISED (Blake, 2026-11-23: "it can just be something we provide, and we dont
promise it will work amazingly always, because its not the ideal regime"). Each side has a DENSITY on each level (R9), and from it a
GROUP SIZE (Blake, 2026-11-24: "multiply the sparsity by the actual level digits and round that to our allows range"):
1, 2, 4, 8, 16, 32, 64, 128 or 256 digits (8 and 2 joined them, Blake, 2026-11-26: "just add 8 to the list"; "You can add 2 as a group size too"). A level walked whole is one group. A side's set is at least 16 leaves where its box holds as many (Blake, 2026-11-26: "perhaps we should have a minimum leaf group size, such as 16"). A token is in a set where it is live in that
set's group on every level; the digits of a group it is not live on carry zeros. The kernels read group sizes and
nothing about how a level was produced (2026-11-23: "carry doesn't read the metadata, it just reads group size per
legel"). No side needs a level
walked whole: the floor the fp16 family kept under a dense level's zero went with that family (R17;
[`architecture/precision.md`](architecture/precision.md)). The performance targets are stated for the regime the design
is built for; outside it a pattern is correct and its cost is its own.
NOT YET SO: what is built and measured is one listed and one whole level a side at depth two
([`lab/carry_token.md`](lab/carry_token.md)); which patterns have arms is the contract's to state.

<a id="r11"></a>
## R11. The axis law

A compile-time axis is legitimate only as a deterministic function of the declaration the selector can pick;
everything else is derived or a constant. The compiled axes are the carve's plan, per side (the shipped set's key);
per-level widths and the leaf order are runtime addressing; the window and its token grain are constants.

<a id="r12"></a>
## R12. Shape compile-time, addressing runtime

The register shape -- the plan's rows, factors and channels a warp holds -- is compiled, and so is the shared-memory
layout: each branch of a kernel sizes its shared-memory tenants at compile time from the card's budget, through the one
layout ([`internals/common/smem_layout.md`](internals/common/smem_layout.md)), and may hold the whole of what its CTA
can reserve (Blake, 2026-11-24, R8's "facts in the template, decisions in the kernel": "all smem layout decisions are
made in the kernel"; "that smem budget can just be the whole card"). What a CALL needs of a tenant is checked against
the tenant's capacity at the seam, as a refusal; no runtime trip count sits in a register-shaped loop.

<a id="r13"></a>
## R13. The state owns its format

A descriptor (D, per-level widths that are powers of two from 16, the leaf order over the state's level order, the
page rectangle as that order's trailing four bits -- 16 digits of the storage-innermost level -- and DV, d_v rounded up
to the format's 32-channel group and no further) is FIXED WHEN THE STATE IS CONSTRUCTED, from `fsla.Routing` and the
call's shape (the batch, the write heads, the value width) and its device, its plane allocated and zeroed there; a
layer or op whose routing or shape differs refuses it, and every call is checked against it (Blake, 2026-11-28, of
`layer.new_state(batch, device)` as only a convenience: "makes sense, yeah its cool"). THE LEVEL ORDER is set from the routing's static facts, best
effort: the levels ordered by how many parties -- the write side and the G read heads -- read them dense, the fewest
outermost and ties in the declared order, so the innermost is the level the carve keeps wide (R20); the order is
recorded in the format (Blake, 2026-11-28: "the state is laid out in memory from the topology in a best effort way such
that that inner level tends to be what we want to carve anyway"). The oracle and `materialize()` report leaves in the
declared level order, the permutation undone there and nowhere else. THE STORED WIDTH IS DECOUPLED FROM EXECUTION: a
kernel whose tile is wider than DV pads in its registers or shared memory at load and stores back only the stored
channels, so one state serves the prefill and decode. Pages hold each leaf-channel as an s24
at its (leaf, 32-channel group)'s power-of-two exponent and the mass in fp32; a kernel converts at its own boundary
(the fold to fp32 in registers, which the readout reads as its bf16 operand). The warp sub-box's spans are compile-time
from the plan; prefill and decode share one admission law; N is a multiple of 16, and a ragged N is refused, never
padded.

TWO CONTRACTS, ONE TRANSLATOR. The API accepts any shape (any width from 2, any d_v, any L) and serves it by padding;
the kernel accepts only the descriptor's strict shape and its operand formats and refuses the rest -- it never pads or
masks. The seam is the only translator. Both boundaries are tested: API tests prove padded runs bit-identical, and
kernel-boundary tests call the launch surface with unpadded shapes and assert the refusal; a lint to keep logical-width
fields out of every kernel entry signature is OWED (none exists yet).

<a id="r14"></a>
## R14. Ownership grains nest on the page, nothing more

Decode's unit is the atom; prefill's carve owns whole rows; a kernel consumes activity bits at its own grain and the
page table derives its own.

<a id="r15"></a>
## R15. The CTA is the SM

One resident CTA per SM with the warps the register file admits; warps partition the box by role inside it. Latency
hiding is the kernel's job (covers, split-phase edges): exposed latency is a coverage finding, never grounds to split
the CTA. One CTA per SM is the goal, not a measured choice -- a two-CTA launch is only a diagnostic of how far the body
is from the target.

<a id="r16"></a>
## R16. Ship without arm registration

A Python-package user never registers an arm. The shipped set is the arms each family's `arms.bzl` declares (the families of `ARM_FAMILIES`); an unknown declaration is admitted by a refusal-checked derivation, never by enumeration.

<a id="r17"></a>
## R17. One family, one form a component

The choice of the output line on the device, a call at a time, stands ([`architecture/hopper-carry.md`](architecture/hopper-carry.md#output-line)); the piece count `K_max = prod_l B_l / min(g_l, e_l)` below takes a level's group `g_l`, which the carry's design does not have, so the count is to be derived from the box without groups (owed).

Operands are the bf16 family (Blake, 2026-11-09). Every level's rows, either side, dense or sparse, are u8 unit-max
with the row's fp32 scale; THE VALUES ARE RAW BF16, `v_proj`'s output as it is, with no scale a token and no unit-max
normalization (Blake, 2026-11-28: "lets just be simple and use raw bf16"). An MMA's operands are bf16 (a u8
byte is exact in it) and its accumulation fp32 -- the fold, the readout and the den alike -- but for a window's pair
products of rows, which are exact: THE COMPUTE IS NOT TIED TO INTEGER MMAS (Blake, 2026-11-28: "sure, conversion is
cheap"). The u8 digits are the storage on every card, and a kernel's MMA form for them -- an integer MMA, or a bf16 MMA
on the digits widened exactly at staging with fp32 accumulation -- is chosen per card from the device's facts in its
descriptor, by measurement, and selected where the primitive is defined, never by a run-time branch; hopper and B200
build the intra's integer u8 Grams at the full INT8 rate, and a card whose INT8 rate is cut has no form until it is a
target (Blake, 2026-11-28: "defer o1"), its form then widening on chip inside the intra's Gram step only. WITH A
GRADIENT ON, THE PRODUCER'S FORWARD ALSO WRITES A LO PLANE: beside each digit `hi = round(255 p / max)`, the u8 every
reader takes, its signed residual at scale 254, `lo = rint(254 r)` with `r = 255 p / max - hi`, an int8 in -127..127
that always fits (`r` in [-0.5, 0.5]), saved privately by the producer's autograd node, from which the backward rebuilds
`p = (hi + lo / 254) max / 255` with no offset, so an exact zero (hi 0, lo 0) rebuilds to exactly 0 and the backward
reads the support (`p != 0`) from the bytes alone; the op's operands are unchanged (Blake, 2026-11-27: "it can save
its lo for the backward when gradient is on right?"; 2026-11-28: "ok"; the signed form at 254, 2026-11-30: "ok",
replacing the shifted unsigned form, whose +0.5 shift mapped an exact zero to lo 128). The output's sum is
fp32 inside a CTA, and ACROSS CTAS fp32, or f16 -- a CTA adds its own partials in fp32 and issues ONE f16 line a
token, scaled by a power of two from a PER-CHANNEL BOUND, `max|S_entry, ch| + growth[ch]` (Blake, 2026-11-28: "the
form is just max|s| + growth as the bound then?"): `max|S|` carried with the state a (batch, head, channel), kept by
each CTA's per-channel atomic max at write-back, and `growth[ch]` the sum over the segment's tokens of `|v[t, ch]|`
times the token's largest write coefficient, an fp32 `[B, H_w, d_v]` input the producer emits a segment. THE WIDTH IS
CHOSEN ON THE DEVICE A CALL AT A TIME (Blake, 2026-11-28: "b seems fine"): every CTA computes the same piece count
`K_max = prod_l B_l / min(g_l, e_l)` from its carve and the call's live digits and takes f16 where it is at most about
150, fp32 above; the carve writes the choice where the finish reads it, and the host allocates the sum's buffer at fp32
size, so no launch or graph capture depends on a device value. No scale pass, no panel a group and no pass that merges
them, no switch of precision by card; each width a form gated by forcing it. A finish step divides `num` by `den` once
and the op returns `y` in bf16, as FlashAttention does (Blake, 2026-11-28: "it needs to compute that anyway, and hand
back bf16 i guess"). MODELLED on one cell (carry-alt-k4-256x256-T65536; a dense read side and
wider levels are not): one f16 line a CTA of 512 leaves costs 0.083% a token at the median, 0.40% at most,
against the family's own 0.115% (recorded 2026-11-09 and 2026-11-11: the fp64 recurrence on the formatted operands, rounded only where the family's kernels round, the median and the 99th percentile a token). The state reaches the readout through its
IMAGE in shared memory, stored once a window, WHETHER THE TWO SIDES' CARVES DIFFER OR ARE EQUAL (Blake, 2026-11-11;
amended 2026-11-13): laid across the fold's sparse digits
where they differ and along one sparse digit's dense digits where they are equal, the readout the same. A readout
from the fold's own registers is not built until a measurement shows it wins: the image's cost at the equal cell is
the lab's record (`docs/lab/carry_window.md`). Each
component has one form across densities and cards, unless measurements show that no single form wins or ties
everywhere. The family's error is its own class, 0.16 to 0.20% a token against the fp64 oracle on the flagship cells
(measured), accepted on every card and recorded in `docs/architecture/precision.md`.

<a id="r18"></a>
## R18. One body per op family

Dense and sparse are plans of the one body, never a second body.

<a id="r19"></a>
## R19. Laws land with their stage

A ruling that changes a law is written into the standards in the same stage that implements it, never only on a
card; the milestone carries the drift guards (lints, docs).

<a id="r20"></a>
## R20. The ownership unit is the CTA's carve

THE CARVE IS CHOSEN by the carry's one cost model ([`architecture/hopper-carry.md`](architecture/hopper-carry.md#carve)), an exhaustive search over the box shapes that fill the leaf budget (the accumulators over `d_v`), the storage-innermost level at least 16 digits. The 512 leaves as a constant, the apportionment by doublings, the groups' sizes and a set's least below are no form this tree builds: the carry has no groups ([`architecture/hopper-carry.md`](architecture/hopper-carry.md#no-groups)) and the search, not an apportionment, gives the box.

A CTA OWNS ITS CARVE, on hopper 512 leaves, a power-of-two extent a level (Blake, 2026-11-24: "The cta actually owns 512
leaves, not 256, with the exception of scaling down, and we are just partioning them during fold due to register limits.
During readout we don't partition, it's just one by one warpgroup"). THE CARVE IS APPORTIONED across the levels
("like the US Congress apportionment ... each one gets at least one assignment"): every level starts at one digit but the
state's STORAGE-INNERMOST level (R13), which starts at 16 -- THE CARVE GIVES EVERY CTA AT LEAST 16 DIGITS OF IT, so a CTA's
leaves are whole pages (Blake, 2026-11-28: "the inner level must always get at least 16 carve") -- and EACH
DOUBLING GOES TO THE LEVEL THAT SAVES THE MOST FETCHES (Blake, 2026-11-26: "it failed because it was overly biasing one side's
carve evne though it hadnt saturated the other one"; "so you just pick the double the one that has the highest left at each
step"). A side's left is the product of its size over the share on the levels where the size is still the larger; a level's
saving is half of each side's left that still needs it. A tie goes to the smaller share, then to a level the read side needs
("we wanted to bias for the read dense side cause it's better"); no level goes past its own width. The sizes are each level's
from its density (R10); a set's least of 16 leaves raises a group after the carve and never past a share. Two fold warpgroups each hold half of it, split
along one level between them and by values across their warps; one readout warpgroup accumulates from the state both
publish, whether the two sides' layouts differ or are equal (R17). WHICH LEVEL THE TWO FOLDS SPLIT ALONG is decided apart
from the carve (Blake, 2026-11-23: "the cta box decision is decoupled from how we execute it. we know that we want a larger
read dense allocation than fold, but once thats set, we can partition fold how we please"): along a level the write side
walks by groups smaller than the level first, otherwise along one it walks whole ("take any write sparse level first,
otherwise write dense"). A group and the carve nest on every level and a group may be the larger ("the more important thing
is the multiple rule, which we can guarantee via padding"): the CTAs inside one combination of the write side's groups
see one token schedule and are taken together. A smaller carve is the last resort under shared memory ("A box need not be 256 leaves we will scale
them down if we are forced to"). What a split along another level would share, and what uneven halves cost, are not
measured. The carve is one function of the call's densities, the work function's search, run on the device once a call by
the planning launch ([`carry_work.md`](internals/common/plan/carry_work.md), [`carry_plan.md`](internals/carry_plan/carry_plan.md);
the host's half [`prefill_launch.md`](internals/common/plan/prefill_launch.md); the kernels are owed:
[`open-work.md`](open-work.md#the-surface), row A-f). A CTA loads and stores its carve at entry and
exit, so its read-side warps' union and its write-side warps' union are the same leaves; the CTA's carve is the SM's at one
CTA per SM, the goal (R15). Where the accumulator lives (registers, tensor memory) changes how a warp touches its
share, never who owns what.

<a id="r21"></a>
## R21. Every asynchronous operation states two edges

An asynchronous write -- TMA, `cp.async.bulk`, `wgmma`, `cp.async` -- has two hazards, and a wait
covers only one. Its COMPLETION edge (read after write) is the wait or barrier phase behind which the first read of
the new contents stands. Its ISSUE edge (write after read) is the barrier after the last read of the old contents by
any warp: a warp's wait orders that warp against its own copies, never against another warp's reads of the bytes it is
about to overwrite. Every shared tenant an asynchronous operation writes states both edges in its ledger, and a review
refuses a tenant that names only the wait. The two edges are a pipeline stage's empty and full barriers; where a
kernel has no stage ring (per-lane copies behind the CTA's own edges), the issue is placed past the edge that ends the
last read.

<a id="r22"></a>
## R22. Degrade smoothly, scale, partition into independent units

Blake: "my concern is any kernel design that 'spills' at some threshold rather than just cleanly degrading. How things
scale is important too, instead of just designing for one specific point. Kernels should ideally partition atomic,
independent work across ctas that join back together in clean ways. At least, normally unless there is some strong
reason not to. Everything is about tradeoffs"; "It's also ok to join via atomics, I still don't care too much about
determinism".
1. NO THRESHOLD CLIFFS. A kernel's cost rises along a curve with density, width, depth and N. A design that changes
   path or falls off a cliff when the data crosses a capacity (a shared-memory buffer sized for the sparse case, a held
   window that only fits narrow levels) needs a stated strong reason in its design block. A capacity the PLAN fixes (a
   box, a stage, a token block) is structure, not a threshold; a capacity the DATA can overrun is a threshold. Shared
   memory sets how many of a window's phases are co-active: as the area shrinks, fewer phases run at once (a fill
   overlapping only what has freed), then the phases' chunks shrink -- a continuum, never a form that fits or falls
   back (Blake: "as smem decreases, it just means less coactive and eventually smaller individual phases").
2. DESIGN FOR THE SCALING, NOT A POINT. Every mechanism states how its cost grows with N, D, density and the
   architecture; a cache that may or may not hold a working set is priced as if it does not, so the cache is upside,
   never a cliff in the model or the gate.
3. INDEPENDENT UNITS, CLEAN JOINS. Work is partitioned into atomic, independent units across CTAs that join by
   disjoint writes, reductions or atomics (run-to-run bitwise determinism is not required), or a stage boundary
   between kernels. A CTA waiting on another CTA's progress needs a strong reason.
4. EVERYTHING IS A TRADE: a faster form that breaks 1-3 is chosen only with the reason and its numbers written down.

<a id="r23"></a>
## R23. The operands are scaled blocks

Blake: "why cant it just take in keys with their shared scale and per-slot coefficients, queries with per-slot
coefficients and a shared scale too ... and just use them? ... our producers just natively do that form. if someone
doesnt use them, they use our factory which transofrms their input into the form the standard way you do any scaling";
"the gain is a thing the producer is aware of, not something that our formaat knows about ... ultaimtely qkv are stord
in the same scale format, and thats what the op uses".
1. q and k are each SCALED BLOCKS: a level's rows unit-max in its storage FORM, and the row's max its fp32 scale. The
   form is R17's: a level's rows u8 -- every level, dense or sparse, a zero a zero and no floor under it. The values v
   are raw bf16 with no scale (R17). A routing entry is never negative (the den, the liveness words and
   the decay's shares need it); the factory refuses an entry its form does not hold.
2. The op is defined on the blocks' products alone, the same for every consumer and the fp64 oracle. FSLA IS
   NORMALIZED ATTENTION ONLY (Blake, 2026-11-28: "read side can reject non simplex, and we are locked into only
   normalized form"): every activation declares, beside whether it makes exact zeros, whether it is a SIMPLEX, and the
   read side refuses one that is not, so a read row's true values sum to one and a readout is a weighted average of
   state entries. No write level is required to sum to 1, and nothing in the format says whether a level does: the
   declaration is the activation's registry row.
3. A producer's own quantities -- a learned gain, an activation that lands on the simplex -- are folded into the
   blocks by the producer, each block's scale formed inside the one job that holds its row, and are invisible to every
   kernel and to the oracle. A caller's own levels reach the format through the factory, which quantizes each against
   its max and nothing else.
4. A consumer that needs a scale-free quantity (the decay's per-leaf shares) computes it from the rows itself.

<a id="r24"></a>
## R24. The plan says what to do, never what the op is given

The prefill's device plan below names the groups and the fold's split; the carry's design is the box the one cost model picks ([`architecture/hopper-carry.md`](architecture/hopper-carry.md#carve)) and each side's execution tile, with no groups.

The op and every kernel under it execute a PLAN their caller supplies (Blake, 2026-11-11): the carve, each side's
walk of each level -- by its lists, or every digit -- the list groups, the window and the segment, the drain's width
and its scale's form, but the output line's width, which the device chooses a call at a time (R17). A plan field names
an ACTION. It never names a property of the data -- dense, sparse, an
activation, a count of live digits -- and the op's inputs carry none but the
prefill's `density` (R9), which is no plan field and chooses a layout among exact forms: they carry shapes, dtypes,
scales and counts.
A level's sparse MASK is not a plan field but an OPERAND, data as its rows are (Blake, 2026-11-13): the op
reads no row to find what is live. On the prefill a bit of 0 is its supplier's guarantee that the entry's row is zero,
and a 1 guarantees nothing (Blake, 2026-11-24: "if it's zero you are guaranting to use this value is zero. If it's not
zero, you will get a wrong answer. If it's 1, it can be anything"); decode takes no mask: its step ballots the digits it
loads (Blake, 2026-11-27).
The producer knows what it gives, its sparsity too, and owns the rules that turn that into a plan; the layer calls
them, and any other caller supplies whatever valid plan it wants. The op refuses a plan the data's shape cannot
take and derives nothing from how the data was made. A plan is never wrong for the data in a way that changes the
result: a level walked by its lists that turns out dense, or walked whole where it was sparse, costs time and
nothing else. THE PLAN IS A ROLE, NOT AN OBJECT (Blake, 2026-11-22: "data chagnes the mathematics, plan changes the execution of those
mathematics. thats the exact spec we want"). No operator takes a plan object: it takes its data and nothing else -- `op(data...)` -- and the state is its own argument, in and out
(Blake, 2026-11-23: "have each internal call handle its descriptor stuff and not be exposed to the user, and have the public contract carry all
inputs, workpsace is something we build inside just to pass around"). The plan's host half is the descriptor, which each call builds from its inputs: the validated context of the call, every device fact and
every call fact, reusable and hashable; a call fact that states a choice names an action as above (a side of a level
walked by its lists), and everything derived from the facts -- the window, the grid, the segment -- is computed
by the family's one launch function right before the launch and stored nowhere. The plan's device half is what a
kernel decides during the call from the call's own data -- on the prefill the groups, the CTA's carve and the fold's
split, from the call's densities (R20) -- which never changes the result: forcing any of it on the same data matches the
oracle. The one device choice that changes rounding is the output line's width (R17), a count of the carve and the
call's live digits whose two forms both hold the family's accepted error class, each gated by forcing it. Each call builds
its workspace itself, beside its descriptor, and its caller is trusted with the inputs it hands, the masks among them;
the layer takes only model inputs.
NOT YET SO: decode is on this surface, and so is the prefill's op; what a prefill launches is owed -- its launch function
(row A-f), the workspace's layout and builder (A-g) and the contract ranges they fix (A-h) of
[`open-work.md`](open-work.md#the-surface).

<a id="r25"></a>
## R25. Each side executes its box by an execution tile; no step wider than 64 columns

EACH SIDE RE-CARVES THE CTA'S BOX INTO AN EXECUTION TILE -- THE MINOR LOOP -- AND A MAJOR LOOP OVER THE TILES; THERE
ARE NO GROUPS (Blake, 2026-11-29: "we need to drop the concept of groups ... the density tells you the average change
in the number of tensor steps per minor loop ... and cant you apply this same heuristic to reaodut, in terms of
balencing tokens into its M=64 granularity"). The tile grows in the side's density order, from the density tensor
alone, digits' liveness within a level being independent given the density (Blake, 2026-11-29: "yeah this is our
declared assumption, its related to our idea that per level, the sparsity patterns are independent per digit"): FREE
UP TO THE STEP'S GRANULARITY -- the fold's leaves on M to 64, the readout's readers on M to 64, the G read heads of one
write head counted together -- and PAST IT DOUBLED ALONG A LEVEL ONLY WHILE THE BINDING RESOURCE'S TOTAL FALLS, by the
expected union growth of the tile's token list. Skipping happens only in the major loop. The form is
[`architecture/hopper-carry.md`](architecture/hopper-carry.md#the-execution-tile); the rule as priced is the carry's
desk model ([`measure/floors/carry_model/desk.py`](../measure/floors/carry_model/desk.py)). NOT BUILT.
A TENSOR STEP IS NEVER WIDER THAN 64 COLUMNS. MEASURED: a step's own time is 32, 64 and 128 cycles at 64, 128 and 256
columns ([`lab/wgmma_width.md`](lab/wgmma_width.md)): past 64 a wider step buys no tensor time.
THE DEPENDENCY: a wgmma step's shape pins its accumulator's registers, and the 64-column price is an H100 record.
