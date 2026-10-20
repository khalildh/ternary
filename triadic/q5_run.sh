#!/bin/sh
# Q5 CPU scaling check (docs/research_q5_hybrid_pretrain.md): the four arms of the d64 / 4-layer LM, in parallel,
# one process each, WSD budgets 1M / 3M / 10M tokens from one run. J: a python with jax[cpu], numpy, tokenizers.
# usage: J=path/to/python sh triadic/q5_run.sh [budgets] [seed]
B=${1:-1e6,3e6,1e7}
S=${2:-0}
O=runs/q5
mkdir -p $O
C="--corpus pysrc1k --dim 64 --layers 4 --heads 4 --seq-len 128 --batch-size 16 --lr 3e-3 --budgets $B --seed $S --log $O/log.jsonl"
run() { name=$1; shift; nohup timeout 14400 $J -u -m triadic.q5_jax $C --name $name "$@" > $O/$name-s$S.txt 2>&1 & }
run dense24 --ffn-dk 24
run dense29 --ffn-dk 29
run hybrid24 --ffn-dk 24 --sparse 256,8 --sparse-layers 1,2
run sparse256 --ffn-dk 24 --sparse 256,16 --sparse-mode replace --budgets ${SB:-1e6,3e6}   # ~4x slower per step on CPU
