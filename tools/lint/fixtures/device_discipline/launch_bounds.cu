// a fixture of tools/lint/device_discipline.py (launch_bounds): a kernel with its bounds, and one without
#pragma once

__global__ __launch_bounds__(128, 1) void bounded(int* out) { out[0] = 1; }

__global__ void declared_only(int* out);

//: a kernel with a body and no bounds
__global__ void unbounded(int* out) { out[0] = 2; }
