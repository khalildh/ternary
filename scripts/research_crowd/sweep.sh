#!/bin/sh
# The crowd-training simulation sweep behind docs/crowd_training.md (bash: it only spawns processes).
#   uv run python -m tern.compiler examples/crowd_sim.tern -o build/crowd_sim
#   sh scripts/research_crowd/sweep.sh [seeds] [jobs]      # results: runs/crowd/*.txt
SEEDS=${1:-"1 2 3"}
JOBS=${2:-4}
TOTAL=2400
mkdir -p runs/crowd
{
for s in $SEEDS; do
  for F in 0 5; do
    echo "single 1 1 $F"
    for K in 4 16; do echo "sync $K 1 $F"; done
    for K in 4 16; do
      for mode in lam trit; do
        for H in 1 4 16 64 600; do echo "$mode $K $H $F"; done
      done
    done
  done | sed "s/\$/ $s/"
done
} | xargs -P "$JOBS" -L 1 sh -c '
  m=$0; K=$1; H=$2; F=$3; s=$4
  out=runs/crowd/${m}_K${K}_H${H}_F${F}_s${s}.txt
  [ -s "$out" ] && grep -q RESULT "$out" && exit 0
  TERN_THREADS=1 build/crowd_sim $m $K $H $F '"$TOTAL"' 100 $s 2 128 data/evo_full 4 > "$out"
'
grep -h RESULT runs/crowd/*.txt | wc -l
