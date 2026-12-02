// a fixture of tools/lint/device_discipline.py (launch_bounds): every kernel states its bounds
#pragma once

template <int N>
__global__ __launch_bounds__(N, 1) void bounded(int* out) { out[0] = N; }

__launch_bounds__(64) __global__ void before(int* out) { out[0] = 1; }
