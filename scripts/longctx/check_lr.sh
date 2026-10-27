#!/bin/zsh
# The stages' lr against next6's, step for step, by the trainer's own wsd_factor (hybrid_int_train lr): L4's step s
# must have next6's lr of step 293632 + s, L8's step s next6's of step 309503 + 2 s (the first of its two). Reads the
# sched.npy the stages' commands wrote (by default the dry runs': DRY=1 runs/longctx_4k.sh, DRY=1 runs/longctx_8k.sh).
#
#   scripts/longctx/check_lr.sh [L4_SCHED] [L8_SCHED]
R=/Volumes/PRO-G40/Code/ternary
BIN=${BIN:-$R/runs/longctx/bin/hybrid_int_train}
S4=${1:-$R/runs/longctx-dry-4k/sched.npy}
S8=${2:-$R/runs/longctx-dry-8k/sched.npy}
T=$(mktemp -d)
$BIN lr $R/runs/next6/sched.npy 293633 317449 > $T/n6 || exit 1
$BIN lr $S4 1 15872 > $T/l4 || exit 1
$BIN lr $S8 1 3973 > $T/l8 || exit 1
awk 'FNR == NR { lr[$2] = $6; next }
     FILENAME ~ /l4$/ { n4++; if (lr[293632 + $2] != $6) bad4++; if ($2 == 1) a4 = $6; z4 = $6 }
     FILENAME ~ /l8$/ { n8++; if (lr[309503 + 2 * $2] != $6) bad8++; if ($2 == 1) a8 = $6; z8 = $6 }
     END { printf "L4: %d steps, lr %d -> %d, %d differ from next6\n", n4, a4, z4, bad4
           printf "L8: %d steps, lr %d -> %d, %d differ from next6 (its last lr %d)\n", n8, a8, z8, bad8, lr[317449]
           exit (bad4 + bad8 > 0 || n4 != 15872 || n8 != 3973) }' $T/n6 $T/l4 $T/l8
rc=$?
rm -r $T
exit $rc
