---
id: state/page
spec: A page is 16 leaves stored as aligned planes: an s24 value a leaf-channel at its 32-channel group's exponent, and the mass in fp32.
applies-to:
  - "csrc/fsla/src/common/state_page.cuh"
  - "fsla/_state.py"
---
## What

The storage granule is the ATOM: 16 consecutive leaves of the state's order, aligned to 16. A page is one atom, stored
as planes, never packed rows:

    [16 x DV hi s16][16 x DV lo u8][16 x DV/32 exponent s8][16 mass fp32]

A leaf-channel is the s24 mantissa `hi << 8 | lo` at its (leaf, 32-channel group)'s power-of-two exponent. The planes are
aligned and never packed into 3-byte elements. A hi-only read is the s16 operand `hi 2^(e + 8)`, so a leaf a call only
reads moves its hi plane; a written leaf is read in full, updated in fp32, rounded once to its group's quantum and stored.
An all-zero group stores exponent 0, so a zeroed page is the zero state and an absent atom reads as zeros. A kernel converts
at its own boundary. Every grain of work nests on the page.

## Why

No why is stated beyond the what.
