#!/bin/sh
# decoder.c + tool_nets.c -> decoder.js + decoder.wasm (WebAssembly with SIMD128; docs/hf_space.md "In the browser").
# Needs emscripten: emcc on the PATH, or Docker (the emscripten/emsdk image).
#   sh space/web/build_wasm.sh [OUT_DIR]          (default: space/web/static)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/static}
mkdir -p "$OUT"
FLAGS="-O3 -msimd128 -fwrapv -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=268435456 -sMAXIMUM_MEMORY=4294967296 \
 -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sEXPORTED_RUNTIME_METHODS=HEAPU8 \
 -sEXPORTED_FUNCTIONS=_dec_init,_dec_feed,_dec_sample,_dec_alloc,_dec_keep,_dec_pos,_dec_tmax,_malloc,_free,\
_tn_init,_tn_enable,_tn_enabled,_tn_forced,_tn_err,_tn_reset,_tn_out,_tn_count,_tn_nb"
if command -v emcc >/dev/null 2>&1; then
    emcc $FLAGS "$HERE/decoder.c" "$HERE/tool_nets.c" -o "$OUT/decoder.js"
else
    docker run --rm -v "$HERE:/src:ro" -v "$OUT:/out" -u "$(id -u):$(id -g)" emscripten/emsdk:latest \
        emcc $FLAGS /src/decoder.c /src/tool_nets.c -o /out/decoder.js
fi
ls -l "$OUT/decoder.js" "$OUT/decoder.wasm"
