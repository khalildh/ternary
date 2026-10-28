#!/usr/bin/env bash
# Depth at matched wall-clock, V=177147, d256 (docs/next_pretraining.md).
#
# The per-token comparison says depth wins; the per-second one at a 1 h budget said it loses. Extrapolating the
# shallow arm's token slope to a 3 h budget said shallow was still ahead -- and was wrong by 0.110. This script
# measures the four depths at the SAME wall-clock instead, ~11400 s each, so nothing is extrapolated.
#
# Token counts come from the measured d256 throughput, s/tok = 1.878e-5 + 8.548e-6 * L (fitted on L4 at
# 18879 tok/s and L16 at 6429 tok/s). L24 rather than L32 because tern/intref_hybrid.py asserts NL <= 31 and
# the reference has to be able to load these checkpoints.
#
#   L4   216.7M tokens   11478 s   5.062167   (clipped against wcap from 61.6M tokens on -- see below)
#   L8   130.8M tokens                          (would also run mostly clipped; not yet taken)
#   L16   73.3M tokens   11402 s   4.977076   (zero clips)
#   L24   51.0M tokens
#
# WARNING: the L4 arm spent its last two thirds pinned against wcap=2^28, where its loss slope drops from 0.126
# to 0.031 per doubling. Any arm here whose token count is past ~60M is measuring the row-scale ceiling as much
# as it is measuring depth. Count the clips (`grep -o 'wcap [0-9]*' RUN.out`) before reading a result.
#
# ~12.7 h on one 8 GB card for all four. Run one arm by passing its name, or nothing for the two unmeasured ones.
set -u
H=${H:-$HOME}
cd "$(dirname "$0")/../.." || exit 1
export TERN_DEVICE=gpu TERN_GPU_RESIDENT=1
BIN=${BIN:-$H/ternrun/hybrid_train_fg}
FW=${FW:-$H/terndata/fineweb-edu}
G=${G:-$H/terndata/next/groups.npy}
R=${R:-$H/ternrun/runs}

run () {   # name layers tokens decay_tokens
  local n=$1 L=$2 T=$3 DK=$4
  rm -rf "$R/$n"
  echo "--- $n (d256 H8 L$L, $T tok) start $(date -u +%H:%M:%S) ---"
  "$BIN" train "$R/$n" vocab=177147 dim=256 heads=8 layers="$L" ffn_dk=8 kvq=4 codeq=45 batch=8 seq=256 \
    head=two groups="$G" data="$FW" wcap=268435456 eval_tokens=204800 ckpt_every=100000000 \
    sched=wsd tokens="$T" decay_tokens="$DK" seed=1 > "$R/$n.out" 2>&1 \
    || { echo "    FAILED: $(tail -2 "$R/$n.out" | head -1)"; return 1; }
  echo "    $(awk '/^val/{v=$4; t=$5} END{printf "%.1fs, val(205k) %.6f", t, v}' "$R/$n/log.txt")"
  local S W
  S=$(ls -d "$R/$n"/step_* | sort | tail -1); W=$H/ternrun/ev_x; rm -rf "$W"; mkdir -p "$W"
  cp "$R/$n"/cfg.npy "$R/$n"/groups.npy "$R/$n"/sched.npy "$W"/ 2>/dev/null
  cp -r "$S" "$W"/
  echo "  val(2M) $("$BIN" eval "$W/$(basename "$S")" data="$FW" valid="$FW/valid.bin" eval_tokens=2000000 \
    2>&1 | awk '/^eval/{print $NF}')"
  rm -rf "$W"
}

case "${1:-rest}" in
  L4)   run WALL-L4   4 216700000 30300000 ;;
  L8)   run WALL-L8   8 130800000 18300000 ;;
  L16)  run WALL-L16 16  73300000 10300000 ;;
  L24)  run WALL-L24 24  51000000  7100000 ;;
  rest) run WALL-L24 24  51000000  7100000; run WALL-L8 8 130800000 18300000 ;;
  all)  for a in 4 8 16 24; do "$0" "L$a"; done ;;
  *)    echo "usage: $0 [L4|L8|L16|L24|rest|all]" >&2; exit 2 ;;
esac
