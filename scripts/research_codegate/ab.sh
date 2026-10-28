#!/bin/zsh
# A/B of the sparse gate on the triadic FFN's codes (docs/next_pretraining.md "Sparse gate on the FFN codes"):
# four small models from scratch on data/next-pile, the same shape, seed, data order and tokens, differing only in
# codegate=:
#
#   base      no gate (today's model)
#   top40     codegate=topk:40              (keep 50% of the 80 coordinates of each half, after the l2norm)
#   top20     codegate=topk:20              (25%, after the l2norm)
#   relupre   codegate=relu codegate_pos=pre (p > 0 kept, before the l2norm: the l2norm over the kept ones)
#   poly      codegate=poly:0.5             (g = p + 0.5 p^2 / s before the l2norm, s the half's RMS: a degree-2
#             polynomial, exact under CKKS; 0.5 the largest a with g monotone down to p = -s, i.e. on all but the
#             lowest ~16% of a Gaussian half; not in the default list: run it by name)
#
# Each arm: train into $OUT/<arm> (d384, 6 layers, 6 heads, F 80, the two-level head of data/next/groups.npy, batch
# 16 x seq 256, cos schedule, seed 1), then the trainer's eval of the last checkpoint (eval.txt: the val loss) and
# the judge-free measures (proxy.json: keep / dead coordinates, raw coordinates vs random directions;
# scripts/research_codegate/proxy.py, CPU). At the end the table: proxy.py --summary $OUT.
#
#   scripts/research_codegate/ab.sh [ARM ...]       default: the first four, one after the other (GPU, one job at a time)
#   TOKENS=60000000 (per arm; the default)  OUT=$R/runs/codegate-ab  DEV=gpu (TERN_DEVICE for train / eval)
#   EVT=2097152 (the eval tokens; runs/codegate-ab used EVT=1048576)
#   SMOKE=1: a tiny CPU run of every arm (dim 64, 2 layers, 20 steps; OUT=$R/runs/codegate-smoke), to show it trains
#   SRC: the checkout with codegate= (this branch, or main once merged); BIN: its compiled trainer (built if missing)
#
# GPU time (an estimate, not measured: the GPU was busy): ~19M multiply-adds per token forward, ~1.8x the d384 L4 F56
# flat-head run that trained at 19.7k tok/s (runs/hybrid-int-kv4-d384-10m), so ~10k tok/s: ~1.7 h per arm at 60M
# tokens, ~7 h for the four; the proxy ~10 min per arm on the CPU (peak RSS < 1.5 GB).
#
# A run that stops resumes where it was (the trainer's resume.npy): rerun the same command. An arm with eval.txt and
# proxy.json is skipped.
R=${R:-/Volumes/PRO-G40/Code/ternary}
WT=$R/.claude/worktrees/agent-aa6998e2072436f9c
SRC=${SRC:-$([ -d $WT ] && echo $WT || echo $R)}
P=${P:-$R/data/next-pile}
GROUPS=${GROUPS:-$R/data/next/groups.npy}
if [ "$SMOKE" = 1 ]; then
    OUT=${OUT:-$R/runs/codegate-smoke}; DEV=cpu
    SHAPE=(vocab=177147 dim=64 layers=2 heads=2 ffn_dk=80 batch=2 seq=64)
    TOKENS=${TOKENS:-2560}; EVT=${EVT:-8192}; PROXY=(--windows 120 --chunk 16)
    export TERN_NO_GPU=1 TERN_THREADS=${TERN_THREADS:-2} OMP_NUM_THREADS=2
else
    OUT=${OUT:-$R/runs/codegate-ab}; DEV=${DEV:-gpu}
    SHAPE=(vocab=177147 dim=384 layers=6 heads=6 ffn_dk=80 batch=16 seq=256)
    TOKENS=${TOKENS:-60000000}; EVT=${EVT:-2097152}; PROXY=(--windows 2000 --chunk 32)
fi
BIN=${BIN:-$OUT/bin/hybrid_int_train}
export TERN_DEVICE=$DEV TERN_LINE_BUFFERED=1
mkdir -p $OUT/bin
if [ ! -x $BIN ]; then
    (cd $SRC && nice uv run python -m tern.compiler examples/hybrid_int_train.tern -o $BIN) || exit 1
fi
ARMS=(base top40 top20 relupre)
(( $# )) && ARMS=($@)
opts() {
    case $1 in
        base) ;;
        top40) echo codegate=topk:40 ;;
        top20) echo codegate=topk:20 ;;
        relupre) echo codegate=relu codegate_pos=pre ;;
        poly) echo codegate=poly:0.5 ;;
        *) echo "unknown arm $1 (base top40 top20 relupre poly)" >&2; return 1 ;;
    esac
}
for A in $ARMS; do
    G=$(opts $A) || exit 2
    D=$OUT/$A
    if [ -s $D/eval.txt ] && [ -s $D/proxy.json ]; then echo "== $A: done"; continue; fi
    echo "== $A: ${G:-no gate}, $TOKENS tokens -> $D ($(date '+%F %T'))"
    nice $BIN train $D head=two groups=$GROUPS data=$P $SHAPE tokens=$TOKENS seed=1 sched=cos \
        eval_tokens=$EVT ${=G} >> $OUT/$A.out 2>&1 || { echo "$A: train failed (see $OUT/$A.out)"; exit 1; }
    S=$(ls -d $D/step_* | sort | tail -1)
    nice $BIN eval $S data=$P eval_tokens=$EVT > $D/eval.tmp && mv $D/eval.tmp $D/eval.txt
    # (the measures run on the CPU: the GPU stays with the next arm's training if one is started meanwhile)
    (cd $SRC && TERN_DEVICE=cpu OMP_NUM_THREADS=2 nice uv run python scripts/research_codegate/proxy.py $S \
        $PROXY --data $P/valid.bin --out $D/proxy.json) >> $OUT/$A.out 2>&1 || echo "$A: proxy failed"
    echo "== $A: $(tail -1 $D/eval.txt) ($(date '+%F %T'))"
done
(cd $SRC && uv run python scripts/research_codegate/proxy.py --summary $OUT)
