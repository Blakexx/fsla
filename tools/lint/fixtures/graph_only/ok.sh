#!/bin/bash
# nvcc, ptxas and make named in a comment
echo "nvcc ptxas make"
bazel run //measure/lab:nvcc.lab -- sass
grep nvcc docs.md
bazel --heavy -- cargo build
cargo fmt
echo "cargo test"
