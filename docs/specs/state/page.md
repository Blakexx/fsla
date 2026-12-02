---
id: state/page
spec: A page is 16 leaves stored as mirrored records then a lo plane: an s24 value a leaf-channel at its 32-channel group's exponent, and the mass in fp32.
applies-to:
  - "csrc/fsla/src/common/state_page.cuh"
  - "fsla/_state.py"
---
## What

The storage granule is the ATOM: 16 consecutive leaves of the state's order, aligned to 16. A page is one atom, stored
as its 16 leaves' RECORDS and then its lo plane ([`format.md`](format.md#value-layout), the mirrored record):

    [16 x record: hi s16 x DV | tail (mass fp32, DV/32 exponent s8, pad)][16 x DV lo u8]

A leaf-channel is the s24 mantissa `hi << 8 | lo` at its (leaf, 32-channel group)'s power-of-two exponent. The fields are
aligned and never packed into 3-byte elements. A hi-only read is the s16 operand `hi 2^(e + 8)`, so a leaf a call only
reads moves its record alone (its hi line and its tail: its exponents and its mass); a written leaf is read in full,
updated in fp32, rounded once to its group's quantum and stored. An all-zero group stores exponent 0, so a zeroed page is
the zero state and an absent atom reads as zeros. One accessor, `csrc/fsla/src/common/state_page.cuh`'s `Geometry`,
computes every offset; a kernel converts at its own boundary. Every grain of work nests on the page.

## Why

No why is stated beyond the what.
