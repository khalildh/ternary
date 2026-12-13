#!/usr/bin/env bash
# Run from the repository root in an activated Tern environment. The .so
# and Tern executable share the same directory. See docs/field_stream.md.
set -eu
out="$(realpath -m "${1:?output directory required}")"
mkdir -p "$out"
dir=scripts/research/field_cpu
export LIBRARY_PATH="$out${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$out${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
gcc -O3 -march=native -Wall -fopenmp -fwrapv -fPIC -shared "$dir/reader.c" -o "$out/libternfield.so"
python -m tern.compiler "$dir/reader.tern" -o "$out/reader"
