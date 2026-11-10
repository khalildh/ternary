#!/bin/sh
# host.c (+ tfs/packed_reglu_fast.c) -> reglu_wasm.js + reglu_wasm.wasm, for the ternary-reglu Space (docs/hf_space.md, "The
# ReGLU toy"). Needs emscripten: emcc on the PATH, or Docker (the emscripten/emsdk image).
#   sh space/reglu/build_wasm.sh [OUT_DIR]          (default: space/reglu/static)
# Memory: one archive is ~137 MB of packed arrays + ~136 MB of executor state + ~3 MB of state / outputs. The instance
# starts at 320 MB and may grow to 2 GB. int64 is native in wasm; the overflow checks are clang's __builtin_*_overflow,
# as in the native build.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${1:-$HERE/static}
mkdir -p "$OUT"
FLAGS="-O3 -std=c11 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=335544320 -sMAXIMUM_MEMORY=2147483648 \
 -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sEXPORTED_RUNTIME_METHODS=HEAPU8 \
 -sEXPORTED_FUNCTIONS=_h_alloc,_h_dealloc,_h_init,_h_state,_h_out,_h_evaluated,_h_gates,_h_invalidate,_h_tick,_h_free"
if command -v emcc >/dev/null 2>&1; then
    (cd "$HERE" && emcc $FLAGS host.c -o "$OUT/reglu_wasm.js")
else
    docker run --rm -v "$ROOT:/src:ro" -v "$OUT:/out" -u "$(id -u):$(id -g)" -w /src/space/reglu emscripten/emsdk:latest \
        emcc $FLAGS host.c -o /out/reglu_wasm.js
fi
ls -l "$OUT/reglu_wasm.js" "$OUT/reglu_wasm.wasm"
