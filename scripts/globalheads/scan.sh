#!/bin/zsh
# 32k pass keys per arm (docs/globalheads.md): YaRN 32768 tables, pbits auto on the global heads, 5 depths, through
# hybrid_int_gen scan= (PR #180's scripts/research/ctx256k_gpu.py, from a checkout of branch ctx256k-gpu in W, its
# binary built into runs/globalheads/bin/hybrid_int_gen_scan); waits for queue2.sh to end.
G=/Volumes/PRO-G40/Code/ternary/runs/globalheads
W=${W:-/Volumes/PRO-G40/Code/ternary/.claude/worktrees/globalheads-scan}
while [ ! -s $G/queue2.log ] || ! grep -q "queue2 done" $G/queue2.log; do sleep 60; done
export TERN_DEVICE=gpu TERN_THREADS=2
mkdir -p $G/scan
for A in zs/G36/step_03973 G36/step_00512 G6c/step_00512 G12c/step_00512 G18c/step_00512 L9-10/step_00512 G8a/step_00512 zs/G6c/step_03973 ${=EXTRA}; do
    N=${A%%/step_*}
    N=${N//\//_}
    [ -s $G/scan/$N.json ] && continue
    [ -d $G/$A ] || { echo "missing $G/$A" >> $G/scan.log; continue; }
    while [ -e /Volumes/PRO-G40/Code/ternary/runs/gpu_hold ]; do sleep 30; done     # (the shared GPU's hold gate)
    cd $W
    nice uv run --with pyarrow python scripts/research/ctx256k_gpu.py $G/$A 32768 yarn=32768 pbits=auto depths=10,30,50,70,90 \
        bin=$G/bin/hybrid_int_gen_scan out=$G/scan/$N.json >> $G/scan.log 2>&1
done
echo "scan done $(date '+%F %T')" >> $G/scan.log
