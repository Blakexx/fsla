// a fixture of tools/lint/device_discipline.py (strong_types): the unit-bearing integers are their own types
#pragma once

struct SmemAddr { unsigned value; };
struct Bytes { unsigned value; };

__device__ void stage_bytes(SmemAddr dst, const void* src, Bytes bytes) { const uint32_t local_bytes = 4; }
