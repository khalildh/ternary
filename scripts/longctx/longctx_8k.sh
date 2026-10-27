#!/bin/zsh
# The long-context phase, stage L8 (docs/long_context_phase.md): 8192 x 1 from L4's end (runs/next6-l4/step_15872)
# with next6's decay continued per token to its end (lr 41959 -> 26845, next6's final lr), the per-head W 512 layout
# (also kept in L4's window.npy; given again), block diffusion at dlen T / 2, the window sampler's 8k starts.
# Start it only after L4's go / no-go and the table check (scripts/longctx/gonogo.sh l4; YARN below).
# A copy lives in runs/longctx_8k.sh (runs/ is git-ignored); this file (scripts/longctx/longctx_8k.sh) is the source.
#
#   runs/longctx_8k.sh               the stage (a stop resumes by rerunning it)
#   DRY=1 runs/longctx_8k.sh         4 steps (3 AR + 1 diffusion) into runs/longctx-dry-8k (removed first), capped at
#                                    180 s; before L4 exists: DRY=1 FROM=runs/next6/step_293632 (same shapes)
# Env: BIN, FROM (default runs/next6-l4/step_15872), RUN (default runs/next6-l8), YARN (8192, or 4096 if the table
# check keeps L4's tables).
R=/Volumes/PRO-G40/Code/ternary
export TERN_DEVICE=${TERN_DEVICE:-gpu}
P=$R/data/next-pile
BIN=${BIN:-$R/runs/longctx/bin/hybrid_int_train}
FROM=${FROM:-$R/runs/next6-l4/step_15872}
RUN=${RUN:-$R/runs/next6-l8}
YARN=${YARN:-8192}
HEADS=$R/runs/longctx/window_heads_next6_W512.npy
STARTS=$P/longctx_l8_starts.npy
for f in $BIN $FROM/E.npy $HEADS $STARTS; do [ -e $f ] || { echo "missing: $f"; exit 1; }; done
# The schedule: L8's step s holds next6's steps 309503 + 2 s and 309504 + 2 s (8192 tokens, two of next6's steps) and
# takes the lr of the first (the lr at its first token). In next6's wsd_factor the progress of step j is
# (j - 190469) / 126980 = (s + 59517) / 63490, which a wsd run of 3973 steps with a decay of 63490 steps (= the same
# 520110080 tokens) and no warmup gives exactly: lr 41959 at step 1 -> 26845 at step 3973 (next6's step 317449, its
# last lr). 3973 steps = 32,546,816 tokens (4096 more than next6's remaining 7945 steps, so the stage ends on next6's
# own last lr).
OPTS=(from=$FROM from_opt=1 head=two groups=$R/runs/next6/groups.npy etrit=1 egamma=0.0005 etau=0.05 efrac=5 elr=0
      qlevels=4 data=$P starts=$STARTS seq=8192 batch=1 attn=recompute
      rope=yarn yarn=$YARN yarn_base=1024 window_heads=$HEADS sinks=1
      mixed=4 dlen=4096 dblock=16 mask_id=8
      sched=wsd tokens=32546816 warmup_tokens=0 decay_tokens=520110080 lr=268435 seed=62)
if [ "$DRY" = 1 ]; then
    RUN=$R/runs/longctx-dry-8k
    rm -rf $RUN
    TERN_GC_STATS=1 perl -e 'alarm 180; exec @ARGV' $BIN train $RUN stop=${DRY_STEPS:-4} ckpt_every=${DRY_STEPS:-4} eval_tokens=16384 $OPTS
    exit $?
fi
echo "$(date '+%F %T') longctx_8k start: $RUN (yarn $YARN)" >> $R/runs/night.log
caffeinate -s -i $BIN train $RUN ckpt_every=99 $OPTS >> $R/runs/next6-l8.out 2>&1
rc=$?
echo "$(date '+%F %T') longctx_8k done (exit $rc): $(ls -d $RUN/step_* 2>/dev/null | sort | tail -1)" >> $R/runs/night.log
exit $rc
