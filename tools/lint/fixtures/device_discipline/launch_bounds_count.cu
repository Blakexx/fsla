// a fixture of tools/lint/device_discipline.py (launch_bounds): a kernel that lowers registers states min-blocks
#pragma once

__global__ __launch_bounds__(384, 1) void counted(int* out) { out[0] = 1; }

//: lowers registers and states no min-blocks argument
__global__ __launch_bounds__(384)
void uncounted(int* out) { out[0] = 2; }
