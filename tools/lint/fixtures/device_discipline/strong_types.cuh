// a fixture of tools/lint/device_discipline.py (strong_types): bare integers where an address and a byte count are meant
#pragma once

using SmemAddr = unsigned int;

//: a byte count and a stride at an atom's interface
__device__ void stage_bytes(SmemAddr dst, const void* src, uint32_t bytes) {}

__device__ unsigned long long operand(SmemAddr a, uint32_t lbo, int count) { return 0; }

struct Tile { uint32_t bytes; };  // a field is not a parameter
