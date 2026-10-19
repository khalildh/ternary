#!/bin/sh
# The sweep of docs/research_q3_third_trit.md: prints one command per run, to run 2 at a time.
# Usage: sh evo/sign_ablation_sweep.sh MNIST_DIR OUT.jsonl > cmds.txt
D=$1; O=$2
P="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 1800 python3 evo/sign_ablation.py --data $D --out $O"
for s in 0 1 2; do
for n in ln rms; do
  for a in float tern tern@0.25 tern@0.5 b01@0.25 b01@0.5 b01c@0.25 b01c@0.5 pm1; do
    echo "$P --trainer ste --alpha $a --hidden 32 --norm $n --seed $s"; done
  for a in float tern tern@0.5 b01@0.5 b01c@0.5 pm1; do
    echo "$P --trainer ste --alpha $a --hidden 128 --norm $n --seed $s"; done
  for h in 32 128; do
    for a in tern b01 b01c pm1; do echo "$P --trainer lf --alpha $a --hidden $h --norm $n --seed $s"; done
    echo "$P --trainer lf --alpha pm1 --tau 0.1 --tag tau0.1 --hidden $h --norm $n --seed $s"
  done
  # matched bits: the 1-bit alphabets with log2(3) = 1.58x the hidden units (32 -> 51, 128 -> 202)
  for a in b01@0.5 b01c@0.5 pm1; do echo "$P --trainer ste --alpha $a --hidden 51 --norm $n --seed $s"; done
  for a in b01c pm1; do echo "$P --trainer lf --alpha $a --hidden 51 --norm $n --seed $s"; done
  for a in b01c@0.5 pm1; do echo "$P --trainer ste --alpha $a --hidden 202 --norm $n --seed $s"; done
  for a in b01c pm1; do echo "$P --trainer lf --alpha $a --hidden 202 --norm $n --seed $s"; done
done
# hidden activation codes: trit vs binary activations on ternary weights (lf, ln)
for act in "trit --act-t 0.5" "bin --act-t 0.5" "bin --act-t -0.3" "relu"; do
  echo "$P --trainer lf --alpha tern --hidden 128 --norm ln --act $act --seed $s --tag act"; done
done
