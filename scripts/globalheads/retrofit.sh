#!/bin/zsh
# How few global heads can the next pretrain keep? (docs/globalheads.md) Every arm starts from the long-context
# stage's end, runs/next6-l8/step_03973 (36 of 96 heads global, the rest W 512, S 1), switches to its layout
# (runs/globalheads/layouts/<arm>.npy, window_heads=) and trains TOKENS more at 8192 x 1 with L8's options and data mix
# (long 55 % / recall 10 % / mix 35 %: runs/globalheads/starts_8k.npy, long_starts seed 63, not L8's windows), its
# optimizer state (from_opt=1) and L8's lr range (41959 -> 26845 linearly, lr_min 0.64); then the evaluations.
#
#   runs/globalheads/retrofit.sh zs ARM...      the zero-shot conversion (no training): evaluations only
#   runs/globalheads/retrofit.sh train ARM...   train + evaluate (a stop resumes by rerunning)
#   runs/globalheads/retrofit.sh pilot ARM      PILOT steps (default 12) into runs/globalheads/pilot_<arm> (removed first)
# Run it under caffeinate -s -i (training and evaluations are long). Env: TOKENS (default 4194304 = 512 steps), EVAL (eval,long,recall), LIM (recall items per file, default 99)
#
# The results per checkpoint: runs/globalheads/eval/<name>/{eval.txt, long.jsonl, recall.jsonl}
R=/Volumes/PRO-G40/Code/ternary
G=$R/runs/globalheads
P=$R/data/next-pile
BIN=$G/bin
FROM=$R/runs/next6-l8/step_03973
TOKENS=${TOKENS:-4194304}
EVAL=${EVAL:-eval,long,recall}
LIM=${LIM:-99}
export TERN_DEVICE=gpu TERN_LINE_BUFFERED=1 TERN_THREADS=${TERN_THREADS:-2}
has() { [[ ",$EVAL," == *",$1,"* ]] }
# the shared GPU's hold gate: before each GPU job wait while runs/gpu_hold exists (another session's timings)
hold() { while [ -e $R/runs/gpu_hold ]; do sleep 30; done }

evaluate() {        # evaluate CKPT NAME
    local S=$1 O=$G/eval/$2
    mkdir -p $O
    if has eval && [ ! -s $O/eval.txt ]; then
        hold
        {   nice $BIN/hybrid_int_train eval $S data=$P seq=8192 batch=1 attn=recompute eval_tokens=262144 \
                valid=$P/valid.bin,$P/valid_gutenberg.bin,$P/valid_passkey.bin,$P/valid_mqar.bin,$P/valid_bookqa.bin \
                | sed 's/^eval /eval8192 /'
            nice $BIN/hybrid_int_train eval $S data=$P seq=1024 batch=4 eval_tokens=262144 valid=$P/valid.bin \
                | sed 's/^eval /eval1024 /'
        } > $O/eval.tmp && mv $O/eval.tmp $O/eval.txt
        echo "eval $SECONDS" >> $O/times.txt
    fi
    if has long && [ ! -s $O/long.jsonl ]; then      # loss by position on single held-out books
        hold
        nice $BIN/modelbench_hybrid $S --only longctx --data $P/valid.bin --longctx-data $P/valid_gutenberg.bin \
            --longctx-docs 1 --longctx-lens 8192 --longctx-seqs 8 --longctx-modes own --name "$2 long" \
            --out $O/long.tmp > $O/long.out 2>&1 && mv $O/long.tmp $O/long.jsonl
        echo "long $SECONDS" >> $O/times.txt
    fi
    if has recall && [ ! -s $O/recall.jsonl ]; then  # passkey and mqar at 8192 (99 items each; depth 10/50/90 %)
        hold
        nice $BIN/modelbench_hybrid $S --only tasks --data $P/valid.bin --max-len 8192 \
            --tasks $R/data/tasks/next_recall_passkey_8192.jsonl,$R/data/tasks/next_recall_mqar_8192.jsonl \
            --task-limit $LIM --name "$2 recall" --out $O/recall.tmp > $O/recall.out 2>&1 && mv $O/recall.tmp $O/recall.jsonl
        echo "recall $SECONDS" >> $O/times.txt
    fi
    echo "== $2: $(grep -h 'valid.bin' $O/eval.txt 2>/dev/null | awk '{print $1, $4}' | paste -sd' ' -) ($(date '+%F %T'))"
}

zeroshot() {        # a run directory with the checkpoint's files and the arm's window.npy
    local A=$1 D=$G/zs/$1
    mkdir -p $D
    for f in cfg.npy rope.npy qlevels.npy groups.npy tokenizer.json diffusion.npy sched.npy; do
        [ -e $R/runs/next6-l8/$f ] && ln -sf $R/runs/next6-l8/$f $D/$f
    done
    cp $G/layouts/$A.npy $D/window.npy
    ln -sfn $FROM $D/step_03973
    evaluate $D/step_03973 zs_$A
}

opts() {
    OPTS=(from=$FROM from_opt=1 head=two groups=$R/runs/next6/groups.npy etrit=1 egamma=0.0005 etau=0.05 efrac=5 elr=0
          qlevels=4 data=$P starts=$G/starts_8k.npy seq=8192 batch=1 attn=recompute
          rope=yarn yarn=8192 yarn_base=1024 window_heads=$G/layouts/$1.npy sinks=1
          mixed=4 dlen=4096 dblock=16 mask_id=8
          sched=wsd tokens=$TOKENS warmup_tokens=0 decay=1 lr_min=0.64 lr=41959 seed=63)
}

MODE=$1; shift
for A in $@; do
    [ -s $G/layouts/$A.npy ] || { echo "missing layout $G/layouts/$A.npy"; exit 1; }
    case $MODE in
    zs) zeroshot $A ;;
    pilot)
        D=$G/pilot_$A; rm -rf $D; opts $A; hold
        nice perl -e 'alarm 900; exec @ARGV' $BIN/hybrid_int_train train $D stop=${PILOT:-12} ckpt_every=1000 \
            eval_tokens=16384 $OPTS 2>&1 | tee $G/pilot_$A.out | grep -E "^(train|dtrain) " | tail -4 ;;
    train)
        D=$G/$A; opts $A
        S=$(ls -d $D/step_* 2>/dev/null | sort | tail -1)
        STEPS=$(( TOKENS / 8192 ))
        if [ "$S" != "$D/step_$(printf %05d $STEPS)" ]; then
            hold
            echo "== $A: train $TOKENS tokens ($(date '+%F %T'))"
            nice $BIN/hybrid_int_train train $D ckpt_every=128 eval_tokens=65536 $OPTS >> $G/$A.out 2>&1 \
                || { echo "$A: train failed"; exit 1; }
            S=$(ls -d $D/step_* | sort | tail -1)
        fi
        evaluate $S $A ;;
    *) echo "retrofit.sh zs|train|pilot ARM..."; exit 2 ;;
    esac
done
