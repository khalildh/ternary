#!/bin/zsh
# round 2: next6 continued at its final lr (26844, constant, no warmup) for 5M tokens; arms A (CE), C (alts), Cw
# (alts in the windows where the teacher beats next6), seeds 1 and 2; each scored by modelbench lm (64 windows)
cd /Volumes/PRO-G40/Code/ternary/.claude/worktrees/agent-a814c3e4b77d315e7
S=/private/tmp/claude-501/-Volumes-PRO-G40-Code-ternary/1ce15279-9b35-490e-a73b-09e6524f5f1b/scratchpad
R=/Volumes/PRO-G40/Code/ternary/runs/kd
D=/Volumes/PRO-G40/Code/ternary/data/next-pile
LOG=$R/all.log
say() { echo "$(date '+%T') $*" >> $LOG; }
memok() { until [ "$(memory_pressure | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}')" -ge 45 ]; do sleep 60; done }
if [ ! -f $R/q_next6_2441.npy ]; then
  say "next6 losses on 2441 steps"
  TERN_DEVICE=gpu scripts/research_smol/memguard.sh $R/q_next6.log ./build/hybrid_int_train_ev eval /Volumes/PRO-G40/Code/ternary/runs/next6/step_317449 \
    data=$D valid=$D/train.bin starts=$R/cache_onehot_b2/starts.npy batch=2 seq=1024 eval_tokens=4999168 losses=$R/q_next6_2441.npy
fi
if [ ! -f $R/cache_wgate/step_02441.ts.npy ]; then
  nice uv run python $S/wingate.py $R/cache_alts_b2 $R/q_next6_2441.npy $R/cache_wgate 2441 0.1 >> $LOG
fi
arm() {   # arm NAME CACHE SEED K
  local n=$1
  [ -f $R/$n.bench.jsonl ] && return
  for try in 1 2 3 4; do
    [ -d $R/$n/step_02441 ] && break
    memok
    say "train $n try $try"
    TOK=4999168 LR=26844 SCHED="sched=wsd warmup_tokens=0" CK=1220 KK=$4 $S/kd_arm.sh $n $2 $3
    say "train $n exit $? (try $try)"
    sleep 60
  done
  [ -d $R/$n/step_02441 ] || { say "$n incomplete"; return; }
  memok
  say "bench $n"
  TERN_DEVICE=gpu scripts/research_smol/memguard.sh $R/$n.bench.out perl -e 'alarm 3600; exec @ARGV' ./build/modelbench_hybrid \
    $R/$n/step_02441 --data data/mix-next/valid.bin --only lm --seqs 64 --out $R/$n.bench.jsonl
  say "$n $(grep 'lm.bpb' $R/$n.bench.out)"
}
for seed in 1 2; do
  arm r2A_s$seed $R/cache_onehot_b2 $seed 8
  arm r2C_s$seed $R/cache_alts_b2 $seed 8
  arm r2Cw_s$seed $R/cache_wgate $seed 8
done
say "round2 done"
