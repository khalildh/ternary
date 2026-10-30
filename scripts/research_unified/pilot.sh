#!/bin/sh
# A CPU-sized pilot of unified training (docs/unified_training.md "Pilot"): a tiny integer hybrid trained on puzzle
# traces (sizes 1..3), then rounds of rejection sampling (MaxRL, keep=one) on tasks of sizes 1..4 and training on
# the samples alone (staged) or mixed 1:1 with the traces (unified). Evaluates pass@1 / pass@8 on held-out tasks at
# sizes 1..3 (base) and 4..5 (extended) and the traces' val loss after every round.
#   scripts/research_unified/pilot.sh WORK [rounds=3] [tasks=200] [steps=100]
# Needs build/hybrid_int_train, build/hybrid_int_gen, build/puzzles and WORK/tok.json, WORK/tr (puzzles traces) and
# WORK/m1/step_NNNNN (the base model); shell, not tern: it runs the compiled programs (tern has no process builtin).
set -e
W=$1; R=${2:-3}; NT=${3:-200}; ST=${4:-100}
B=$(cd "$(dirname "$0")/../.." && pwd)/build
BASE=$(ls -d "$W"/m1/step_* | tail -1)
export TERN_DEVICE=${TERN_DEVICE:-cpu}
[ -f "$W/eval_base.tsv" ] || $B/puzzles tasks "$W/eval_base.tsv" n=100 lo=1 hi=3 seed=101 >/dev/null
[ -f "$W/eval_ext.tsv" ] || $B/puzzles tasks "$W/eval_ext.tsv" n=100 lo=4 hi=5 seed=102 >/dev/null
ev() {  # ev ARM ROUND CKPT
    for s in base ext; do
        $B/hybrid_int_gen "$3" tasks="$W/eval_$s.tsv" out="$W/$1/eval_$2_$s" rows=8 n=160 eval=1 seed=7 | grep "^all:" |
            sed "s/^/$1 round $2 $s /"
    done
    $B/hybrid_int_train eval "$3" data="$W/tr" eval_tokens=8192 | grep "^eval " | sed "s/^/$1 round $2 /"
}
for arm in staged unified; do
    mkdir -p "$W/$arm"
    ev $arm 0 "$BASE"
    ck=$BASE
    for r in $(seq 1 "$R"); do
        $B/puzzles tasks "$W/$arm/t$r.tsv" n="$NT" lo=1 hi=4 seed=$((200 + r)) >/dev/null
        $B/hybrid_int_gen "$ck" tasks="$W/$arm/t$r.tsv" out="$W/$arm/rl$r" rows=8 n=160 seed=$((300 + r)) |
            grep "^all:\|^data:" | sed "s/^/$arm round $r sampled /"
        if [ $arm = staged ]; then src="$W/$arm/rl$r:1"; else src="$W/tr:1,$W/$arm/rl$r:1"; fi
        rm -rf "$W/$arm/run$r"
        $B/hybrid_int_train train "$W/$arm/run$r" from="$ck" sources="$src" data="$W/tr" batch=8 seq=128 \
            tokens=$((ST * 1024)) sched=wsd warmup_tokens=0 lr=4294967 eval_tokens=8192 seed=$r >/dev/null
        ck=$(ls -d "$W/$arm/run$r"/step_* | tail -1)
        ev $arm $r "$ck"
    done
done
