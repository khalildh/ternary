#!/bin/zsh
# Pre-launch A/Bs for the next pretrain (docs/next_pretraining.md "LFM3's per-head gate" and "lr rewarm on
# continuation"). Every arm is the globalheads study's G8a arm (scripts/globalheads/retrofit.sh: from
# runs/next6-l8/step_03973, layout runs/globalheads/layouts/G8a.npy, 512 steps of 8192 x 1 with L8's options and the
# study's data windows) with the arm's options over it, and the study's evaluations (8k / 1k loss, loss by position on
# 8 books, passkey and mqar at 8192).
#
#   scripts/prelaunch/arms.sh check            the new binaries against the study's G8a: 10 training steps, and the
#                                              evaluations of runs/globalheads/G8a/step_00512 (eval/G8a-recheck)
#   scripts/prelaunch/arms.sh train ARM...     train + evaluate (a stop resumes by rerunning)
#
# Arms (options over the study's G8a command):
#   g8a      the study's G8a arm itself (lr=41959 decay=1 lr_min=0.64: lr 41929 -> 26853, trit E at 1.0 -> 0.64 of its
#            eta / gamma, since E's rate scales with lr_step / lr= and lr= is the step-1 lr here)
#   g8a-gate gate=1 (LFM3's per-head output gate, zero-initialized: the retrofit)
#   rw-epk   the study's lr range with lr=268435, next6's peak, as L8 had it: lr 41934 -> 26845 (decay over 8183 steps,
#            lr_min 0.1), so trit E's rate is L8's (0.156 -> 0.100), not 6.4x it
#   rw-end   next6-l8's schedule continued at its end: lr=268435 with next6's decay length (63490 steps of 8192):
#            lr 28794 -> 26845, trit E at L8's rate
#   rw-2x    twice L8's end lr, decayed back to it: lr=268435, decay over 4599 steps: lr 53690 -> 26845, trit E at L8's
#            rate (0.200 -> 0.100)
# Binaries: runs/prelaunch/bin (examples/hybrid_int_train.tern, modelbench_hybrid.tern compiled at this branch).
# Outputs: runs/prelaunch/<arm>, runs/prelaunch/eval/<arm>. GPU: one job at a time under runs/gpu_hold (waits while
# another session holds it, holds it with its own name while it runs).
R=/Volumes/PRO-G40/Code/ternary
G=$R/runs/globalheads
O=$R/runs/prelaunch
P=$R/data/next-pile
BIN=$O/bin
FROM=$R/runs/next6-l8/step_03973
TOKENS=4194304
LIM=99
ME=prelaunch-arms
export TERN_DEVICE=gpu TERN_LINE_BUFFERED=1 TERN_THREADS=${TERN_THREADS:-2}
HOLD=$R/runs/gpu_hold

hold() {            # wait for the GPU, then hold it
    while [ -e $HOLD ] && [ "$(cat $HOLD 2>/dev/null)" != "$ME" ]; do sleep 30; done
    echo $ME > $HOLD
}
release() { [ "$(cat $HOLD 2>/dev/null)" = "$ME" ] && rm -f $HOLD }
trap release EXIT INT TERM

evaluate() {        # evaluate CKPT NAME (retrofit.sh's evaluations, the same options)
    local S=$1 E=$O/eval/$2
    mkdir -p $E
    if [ ! -s $E/eval.txt ]; then
        hold
        {   nice $BIN/hybrid_int_train eval $S data=$P seq=8192 batch=1 attn=recompute eval_tokens=262144 \
                valid=$P/valid.bin,$P/valid_gutenberg.bin,$P/valid_passkey.bin,$P/valid_mqar.bin,$P/valid_bookqa.bin \
                | sed 's/^eval /eval8192 /'
            nice $BIN/hybrid_int_train eval $S data=$P seq=1024 batch=4 eval_tokens=262144 valid=$P/valid.bin \
                | sed 's/^eval /eval1024 /'
        } > $E/eval.tmp && mv $E/eval.tmp $E/eval.txt
        echo "eval $SECONDS" >> $E/times.txt
    fi
    if [ ! -s $E/long.jsonl ]; then
        hold
        nice $BIN/modelbench_hybrid $S --only longctx --data $P/valid.bin --longctx-data $P/valid_gutenberg.bin \
            --longctx-docs 1 --longctx-lens 8192 --longctx-seqs 8 --longctx-modes own --name "$2 long" \
            --out $E/long.tmp > $E/long.out 2>&1 && mv $E/long.tmp $E/long.jsonl
        echo "long $SECONDS" >> $E/times.txt
    fi
    if [ ! -s $E/recall.jsonl ]; then
        hold
        nice $BIN/modelbench_hybrid $S --only tasks --data $P/valid.bin --max-len 8192 \
            --tasks $R/data/tasks/next_recall_passkey_8192.jsonl,$R/data/tasks/next_recall_mqar_8192.jsonl \
            --task-limit $LIM --name "$2 recall" --out $E/recall.tmp > $E/recall.out 2>&1 && mv $E/recall.tmp $E/recall.jsonl
        echo "recall $SECONDS" >> $E/times.txt
    fi
    release
    echo "== $2: $(grep -h 'valid.bin' $E/eval.txt 2>/dev/null | awk '{print $1, $4}' | paste -sd' ' -) ($(date '+%F %T'))"
}

opts() {            # the study's G8a options (retrofit.sh opts G8a), then the arm's schedule and extras
    OPTS=(from=$FROM from_opt=1 head=two groups=$R/runs/next6/groups.npy etrit=1 egamma=0.0005 etau=0.05 efrac=5 elr=0
          qlevels=4 data=$P starts=$G/starts_8k.npy seq=8192 batch=1 attn=recompute
          rope=yarn yarn=8192 yarn_base=1024 window_heads=$G/layouts/G8a.npy sinks=1
          mixed=4 dlen=4096 dblock=16 mask_id=8
          sched=wsd tokens=$TOKENS warmup_tokens=0 seed=63)
    case $1 in
    g8a)      OPTS+=(decay=1 lr_min=0.64 lr=41959) ;;
    g8a-gate) OPTS+=(decay=1 lr_min=0.64 lr=41959 gate=1) ;;
    rw-epk)   OPTS+=(lr=268435 decay_tokens=$((8183 * 8192))) ;;
    rw-end)   OPTS+=(lr=268435 decay_tokens=520110080) ;;
    rw-2x)    OPTS+=(lr=268435 decay_tokens=$((4599 * 8192))) ;;
    *) echo "unknown arm $1"; exit 2 ;;
    esac
}

MODE=$1; shift
mkdir -p $O/eval
case $MODE in
check)
    D=$O/check_g8a; rm -rf $D; opts g8a; hold
    nice perl -e 'alarm 900; exec @ARGV' $BIN/hybrid_int_train train $D stop=10 ckpt_every=1000 eval_tokens=16384 \
        $OPTS > $O/check_g8a.out 2>&1
    release
    echo "new: $(grep -E '^step 10 ' $O/check_g8a.out | paste -sd' ' -)"
    echo "old: $(grep -E '^step 10 ' $G/G8a.out | paste -sd' ' -)"
    evaluate $G/G8a/step_00512 G8a-recheck
    for f in eval.txt; do cmp <(grep '^eval[0-9]' $G/eval/G8a/$f) <(grep '^eval[0-9]' $O/eval/G8a-recheck/$f) \
        && echo "$f: identical to the study's"; done ;;
train)
    for A in $@; do
        D=$O/$A; opts $A
        S=$(ls -d $D/step_* 2>/dev/null | sort | tail -1)
        if [ "$S" != "$D/step_00512" ]; then
            hold
            echo "== $A: train $TOKENS tokens ($(date '+%F %T'))"
            nice $BIN/hybrid_int_train train $D ckpt_every=128 eval_tokens=65536 $OPTS >> $O/$A.out 2>&1 \
                || { echo "$A: train failed"; exit 1; }
            S=$(ls -d $D/step_* | sort | tail -1)
        fi
        evaluate $S $A
    done ;;
*) echo "arms.sh check | train ARM..."; exit 2 ;;
esac
