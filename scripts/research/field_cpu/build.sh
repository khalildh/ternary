#!/usr/bin/env bash
# Run from the repository root in an activated Tern environment.
set -eu
mkdir -p "${1:?output directory required}"
out="$(cd "$1" && pwd)"
dir=scripts/research/field_cpu
export LIBRARY_PATH="$out${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$out${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
block=${FIELD_BLOCK:-128}
case "$block" in 128|256) ;; *) echo "FIELD_BLOCK must be 128 or 256" >&2; exit 1;; esac
if [ "$(uname -s)" = Darwin ]; then
    xcrun -sdk macosx metal -c "$dir/products.metal" -o "$out/products.air"
    xcrun -sdk macosx metallib "$out/products.air" -o "$out/products.metallib"
    clang -O3 -fwrapv -fPIC -DFIELD_BLOCK="$block" -DFIELD_METAL -Wno-unknown-pragmas \
        -c "$dir/reader.c" -o "$out/reader.o"
    clang -dynamiclib -fobjc-arc -O3 "$dir/metal.m" "$out/reader.o" -framework Metal -framework Foundation \
        -install_name "$out/libternfield.dylib" -o "$out/libternfield.dylib"
else
    gcc -DFIELD_BLOCK="$block" -O3 -march=native -Wall -fopenmp -fwrapv -fPIC -shared \
        "$dir/reader.c" -o "$out/libternfield.so"
fi
python -m tern.compiler "$dir/reader.tern" -o "$out/reader"
python -m tern.compiler "$dir/protected.tern" -o "$out/protected"
python -m tern.compiler "$dir/continual.tern" -o "$out/continual"
