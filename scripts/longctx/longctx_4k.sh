#!/bin/zsh
# The long-context phase, stage L4 (docs/long_context_phase.md): 4096 x 1 from runs/next6/step_293632 with next6's
# decay continued lr for lr (warmup_tokens=0, decay_tokens= next6's decay, tokens= next6's remaining tokens; stop= the
# stage's end), the per-head W 512 layout, block diffusion at dlen T / 2, the window sampler's starts.
# A copy lives in runs/longctx_4k.sh (runs/ is git-ignored); this file (scripts/longctx/longctx_4k.sh) is the source.
#
#   runs/longctx_4k.sh               the stage (a stop resumes by rerunning it: resume.npy, every option repeated)
#   DRY=1 runs/longctx_4k.sh         4 steps (3 AR + 1 diffusion) into runs/longctx-dry-4k (removed first), capped at
#                                    180 s: that it starts, its memory and step time; remove the dir afterwards
# Env: BIN (the trainer, default runs/longctx/bin/hybrid_int_train, built from this branch), FROM (default next6's
# step_293632), RUN (default runs/next6-l4).
R=/Volumes/PRO-G40/Code/ternary
export TERN_DEVICE=${TERN_DEVICE:-gpu}
P=$R/data/next-pile
BIN=${BIN:-$R/runs/longctx/bin/hybrid_int_train}
FROM=${FROM:-$R/runs/next6/step_293632}
RUN=${RUN:-$R/runs/next6-l4}
HEADS=$R/runs/longctx/window_heads_next6_W512.npy        # = scripts/longctx/window_heads_next6_W512.npy
STARTS=$P/longctx_l4_starts.npy                          # examples/long_starts.tern (scripts/longctx/make_starts.sh)
for f in $BIN $FROM/E.npy $HEADS $STARTS; do [ -e $f ] || { echo "missing: $f"; exit 1; }; done
# The schedule: next6's sched.npy is [1, 31744, 268435, 6, 126980, 6554, 0, 317449, 0] (wsd, decay over steps
# 190470..317449 to 0.1x). L4's step s is next6's step 293632 + s (4096 tokens a step in both): tokens= next6's
# remaining 23817 steps, decay_tokens= its 126980 decay steps, lr= its peak, lr_min its 6554 (the default; lr_min=0.1
# would be 6553), no warmup, stop= 15872 (= next6's step 309504). lr 72159 at step 1 -> 41963 at step 15872, equal to
# next6's at every step (hybrid_int_train lr; scripts/longctx/check_lr.sh). lr= stays the peak also because trit E's
# eta / gamma scale with lr_step / lr.
OPTS=(from=$FROM from_opt=1 head=two groups=$R/runs/next6/groups.npy etrit=1 egamma=0.0005 etau=0.05 efrac=5 elr=0
      qlevels=4 data=$P starts=$STARTS seq=4096 batch=1 attn=recompute
      rope=yarn yarn=4096 yarn_base=1024 window_heads=$HEADS sinks=1
      mixed=4 dlen=2048 dblock=16 mask_id=8
      sched=wsd tokens=97554432 warmup_tokens=0 decay_tokens=520110080 lr=268435 seed=61)
if [ "$DRY" = 1 ]; then
    RUN=$R/runs/longctx-dry-4k
    rm -rf $RUN
    # (opt() takes the first key=value: the dry run's stop= / ckpt_every= / eval_tokens= go first)
    TERN_GC_STATS=1 perl -e 'alarm 180; exec @ARGV' $BIN train $RUN stop=${DRY_STEPS:-4} ckpt_every=${DRY_STEPS:-4} eval_tokens=8192 $OPTS
    exit $?
fi
echo "$(date '+%F %T') longctx_4k start: $RUN" >> $R/runs/night.log
caffeinate -s -i $BIN train $RUN stop=15872 ckpt_every=397 $OPTS >> $R/runs/next6-l4.out 2>&1
rc=$?
echo "$(date '+%F %T') longctx_4k done (exit $rc): $(ls -d $RUN/step_* 2>/dev/null | sort | tail -1)" >> $R/runs/night.log
exit $rc
