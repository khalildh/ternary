#!/bin/sh
# host_live.c (space/reglu/host.c + tfs/packed_reglu_fast.c) -> reglu_live.js + reglu_live.wasm, for the live viewer
# (docs/reglu_live_viewer.md). Needs emscripten: emcc on the PATH, or Docker (the emscripten/emsdk image).
#   sh space/reglu_live/build_wasm.sh [OUT_DIR]          (default: space/reglu_live/static)
# The flags are space/reglu/build_wasm.sh's, plus the viewer's exports.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${1:-$HERE/static}
mkdir -p "$OUT"
FLAGS="-O3 -std=c11 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=335544320 -sMAXIMUM_MEMORY=2147483648 \
 -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sEXPORTED_RUNTIME_METHODS=HEAPU8 \
 -sEXPORTED_FUNCTIONS=_h_alloc,_h_dealloc,_h_init,_h_state,_h_out,_h_evaluated,_h_gates,_h_invalidate,_h_tick,_h_free,\
_h_counters,_h_nev,_h_nch,_h_nnz,_h_keep,_h_keep_on,_h_nkeep,_h_nkeepo,_h_nchkeep,_h_live,_h_wires,_h_recount"
if command -v emcc >/dev/null 2>&1; then
    (cd "$HERE" && emcc $FLAGS host_live.c -o "$OUT/reglu_live.js")
else
    docker run --rm -v "$ROOT:/src:ro" -v "$OUT:/out" -u "$(id -u):$(id -g)" -w /src/space/reglu_live emscripten/emsdk:latest \
        emcc $FLAGS host_live.c -o /out/reglu_live.js
fi
ls -l "$OUT/reglu_live.js" "$OUT/reglu_live.wasm"
