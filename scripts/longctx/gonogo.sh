#!/bin/zsh
# The long-context phase's go / no-go (docs/long_context_phase.md §5): every measurement of a stage's checkpoints, then
# the criteria (examples/longctx_gonogo.tern) on the stage's end against the control at equal tokens.
#
#   scripts/longctx/gonogo.sh l4      before runs/next6/step_293632, after runs/next6-l4/step_15872,
#                                     control runs/next6/step_309504; judged at 4k
#   scripts/longctx/gonogo.sh l8      before runs/next6-l4/step_15872, after runs/next6-l8/step_03973,
#                                     control runs/next6/step_317449; judged at 4k and 8k
#   scripts/longctx/gonogo.sh l4 AFTER   another "after" checkpoint (e.g. an L4 checkpoint during the stage; the
#                                     control stays the stage end's)
#   STEPS=eval,vald,long,bench,chat (the default: all), QUICK=1 (fewer items: --task-limit 33, 4 longctx windows)
#
# Each checkpoint's results go to runs/longctx_eval/<run>_<step>/ (eval.txt, bench_*.jsonl, chat.json) and are reused
# when present (delete a file to remeasure it). GPU, one job at a time (nothing else training): ~1-2 h per checkpoint.
R=/Volumes/PRO-G40/Code/ternary
P=$R/data/next-pile
BIN=${BIN:-$R/runs/longctx/bin}
export TERN_DEVICE=gpu TERN_LINE_BUFFERED=1
ST=${1:-l4}
case $ST in
    l4) BEFORE=$R/runs/next6/step_293632; AFTER=${2:-$R/runs/next6-l4/step_15872}; CONTROL=$R/runs/next6/step_309504 ;;
    l8) BEFORE=$R/runs/next6-l4/step_15872; AFTER=${2:-$R/runs/next6-l8/step_03973}; CONTROL=$R/runs/next6/step_317449 ;;
    *) echo "gonogo.sh l4|l8 [AFTER]"; exit 2 ;;
esac
STEPS=${STEPS:-eval,vald,long,bench,chat}
LIM=(); K=8
[ "$QUICK" = 1 ] && { LIM=(--task-limit 33); K=4; }
V=$P/valid.bin,$P/valid_gutenberg.bin,$P/valid_wikipedia.bin,$P/valid_math.bin,$P/valid_fineweb-edu.bin,$P/valid_python.bin,$P/valid_chat.bin,$P/valid_passkey.bin,$P/valid_mqar.bin,$P/valid_bookqa.bin
TASKS=$(ls $R/data/tasks/*.jsonl | paste -sd, -)
has() { [[ ",$STEPS," == *",$1,"* ]] }

measure() {
    local S=$1
    local O=$R/runs/longctx_eval/$(basename $(dirname $S))_$(basename $S)
    mkdir -p $O
    [ -d $S ] || { echo "missing checkpoint $S"; return 1; }
    echo "== $S -> $O"
    if has eval && [ ! -s $O/eval.txt ]; then
        {   # seq 1024 (short context), 4096 and 8192 with the checkpoint's own tables, 8192 with YaRN 8192 tables
            $BIN/hybrid_int_train eval $S data=$P seq=1024 batch=4 eval_tokens=262144 valid=$V | sed 's/^eval /eval1024 /'
            $BIN/hybrid_int_train eval $S data=$P seq=4096 batch=1 attn=recompute eval_tokens=262144 valid=$V | sed 's/^eval /eval4096 /'
            $BIN/hybrid_int_train eval $S data=$P seq=8192 batch=1 attn=recompute eval_tokens=262144 valid=$V | sed 's/^eval /eval8192 /'
            $BIN/hybrid_int_train eval $S data=$P seq=8192 batch=1 attn=recompute eval_tokens=262144 valid=$V \
                rope=yarn yarn=8192 yarn_base=1024 | sed 's/^eval /eval8192y /'
        } > $O/eval.tmp && mv $O/eval.tmp $O/eval.txt
    fi
    if has vald && [ ! -s $O/vald.txt ]; then      # the block-diffusion bound at next6's dlen 1024 (seed 6, as next6)
        $BIN/hybrid_int_train eval $S data=$P seq=1024 batch=4 mixed=1 dlen=1024 dblock=16 mask_id=8 seed=6 \
            > $O/vald.tmp && mv $O/vald.tmp $O/vald.txt
    fi
    if has long; then                              # loss by position, windows inside single held-out documents
        for D in gutenberg wikipedia math; do
            [ -s $O/bench_long_$D.jsonl ] && continue
            $BIN/modelbench_hybrid $S --only longctx --data $P/valid.bin --longctx-data $P/valid_$D.bin --longctx-docs 1 \
                --longctx-lens 4096,8192 --longctx-seqs $K --longctx-modes own,yarn --name "$(basename $O) longctx $D" \
                --out $O/bench_long_$D.tmp && mv $O/bench_long_$D.tmp $O/bench_long_$D.jsonl
        done
    fi
    if has bench && [ ! -s $O/bench_main.jsonl ]; then   # needle, the recall tasks at 1k-8k, the multiple-choice tasks
        $BIN/modelbench_hybrid $S --only lm,needle,tasks,consistency --data $P/valid.bin --max-len 8192 \
            --needle-lens 1024,4096,8192 --tasks $TASKS $LIM --name "$(basename $O)" --out $O/bench_main.tmp \
            && mv $O/bench_main.tmp $O/bench_main.jsonl
    fi
    if has chat && [ ! -s $O/chat.json ]; then
        (cd $R && uv run python -m bench.chat_checks $S --device gpu --json $O/chat.json > /dev/null)
    fi
    return 0
}

for S in $BEFORE $AFTER $CONTROL; do measure $S || exit 1; done
d() { echo $R/runs/longctx_eval/$(basename $(dirname $1))_$(basename $1); }
$BIN/longctx_gonogo $ST $(d $BEFORE) $(d $AFTER) $(d $CONTROL)
