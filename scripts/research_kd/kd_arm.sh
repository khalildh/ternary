#!/bin/zsh
# kd_arm.sh NAME CACHE SEED [extra opts]: continue next6 for 10M tokens on the cache's windows (the trainer's
# teacher_cache path; one-hot cache = plain CE), under the memory guard, capped at 3 h
cd /Volumes/PRO-G40/Code/ternary/.claude/worktrees/agent-a814c3e4b77d315e7
R=/Volumes/PRO-G40/Code/ternary/runs
N=$1; C=$2; SEED=$3; shift 3
TERN_DEVICE=gpu scripts/research_smol/memguard.sh $R/kd/$N.log perl -e 'alarm 10800; exec @ARGV' ./build/hybrid_int_train train $R/kd/$N \
  from=$R/next6/step_317449 from_opt=1 etrit=1 data=$R/../data/next-pile seq=1024 batch=2 tokens=${TOK:-9998336} \
  lr=${LR:-134218} seed=$SEED ${=SCHED} starts=$C/starts.npy teacher_cache=$C teacher_topk=${KK:-8} ckpt_every=${CK:-1627} eval_tokens=65536 attn=recompute "$@"
