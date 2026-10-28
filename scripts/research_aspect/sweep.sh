#!/bin/sh
# Aspect ratio at the real vocabulary (docs/next_pretraining.md, "Measured (2026-10-28)").
#
# Every earlier "architecture" number compared models at matched BODY parameters, but the embedding scales with D,
# so the wider model always carried more embedding too. At V=177147 that term is 22.7M / 45.3M / 90.7M against a
# 262,144-unit body, large enough to be the whole effect. These arms separate what can be separated:
#
#   A  d128 L16  body-matched to B, half the embedding   |  A, B, C hold L*D^2 = 262,144 and sweep aspect ratio
#   B  d256 L4   the middle, three seeds                 |  D/L over 16x; B vs A is the confounded comparison
#   C  d512 L1   the wide extreme                        |  that gave 0.188 (97 sd) at d64.
#   D  d256 L16  B's embedding, 4x the body: depth alone, the one term the embedding does not ride along with.
#   B-WALL       B given D's WALL-CLOCK instead of D's token count: the budget question a pretrain actually faces.
#
# Seeds run first: without a noise floor at this scale nothing else is interpretable, and n=2 is not enough (two
# of B's three seeds landed 0.0006 apart against a true sd of 0.0105).
#
# ~7 h on one 8 GB card. Each arm tolerates its own failure so one OOM does not take the chain down.
set -u
H=${HOME}
BIN=${BIN:-$H/ternrun/hybrid_train_fg}
FW=${FW:-$H/terndata/fineweb-edu}
G=${G:-$H/terndata/next/groups.npy}        # the inherited map; a rebuilt one trained ~0.10 worse
R=${R:-$H/ternrun/runs}
TOK=${TOK:-25000000}
DEC=${DEC:-3500000}

arm() {   # name dim heads layers seed tokens decay
  n=$1
  rm -rf "$R/$n"
  echo "--- $n (d$2 H$3 L$4 seed $5, $6 tok) start $(date -u +%H:%M:%S) ---"
  "$BIN" train "$R/$n" vocab=177147 dim=$2 heads=$3 layers=$4 ffn_dk=8 kvq=4 codeq=45 batch=8 seq=256 \
    head=two groups="$G" data="$FW" wcap=268435456 eval_tokens=204800 ckpt_every=100000000 \
    sched=wsd tokens=$6 decay_tokens=$7 seed=$5 > "$R/$n.out" 2>&1 \
    || { echo "    FAILED: $(tail -2 "$R/$n.out" | head -1)"; return 0; }
  # $4 is the loss and $5 the wall-clock in log.txt's val line -- easy to transpose, and a blank is the symptom
  echo "    $(awk '/^val/{v=$4; t=$5} END{printf "%.1fs, val(205k) %.6f", t, v}' "$R/$n/log.txt")"
}

ev() {    # final checkpoint on 2M held-out tokens, the number the docs quote
  d=$R/$1; l=$(ls -d "$d"/step_* 2>/dev/null | sort | tail -1)
  [ -n "$l" ] || { echo "-"; return; }
  w=$H/ternrun/ev_aspect; rm -rf "$w"; mkdir -p "$w"
  cp "$d"/cfg.npy "$d"/groups.npy "$d"/sched.npy "$w"/ 2>/dev/null
  cp -r "$l" "$w"/
  "$BIN" eval "$w/$(basename "$l")" data="$FW" valid="$FW/valid.bin" eval_tokens=2000000 2>&1 \
    | awk '/^eval/{print $NF}'
  rm -rf "$w"
}

echo "########## aspect ratio at V=177147  $(date -u +%H:%M:%S) ##########"
arm AR-B-d256l4-s1 256 8  4  1 "$TOK" "$DEC"
arm AR-B-d256l4-s2 256 8  4  2 "$TOK" "$DEC"
arm AR-B-d256l4-s3 256 8  4  3 "$TOK" "$DEC"
arm AR-D-d256l16   256 8  16 1 "$TOK" "$DEC"
arm AR-A-d128l16   128 4  16 1 "$TOK" "$DEC"
arm AR-C-d512l1    512 16 1  1 "$TOK" "$DEC"
arm AR-B-WALL-73M  256 8  4  1 73300000 10300000     # D's wall-clock, not D's tokens

echo
echo "=== val on 2M held-out tokens ==="
for n in AR-B-d256l4-s1 AR-B-d256l4-s2 AR-B-d256l4-s3 AR-D-d256l16 AR-A-d128l16 AR-C-d512l1 AR-B-WALL-73M; do
  printf "  %-20s %s\n" "$n" "$(ev $n)"
done
echo "DONE $(date -u +%H:%M:%S)"
