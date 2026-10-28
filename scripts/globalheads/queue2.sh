#!/bin/zsh
# The follow-up arm G8a (the ablation's two extra heads 2.2 and 4.6 with G6c's six; docs/globalheads.md), after
# queue.sh, one GPU job at a time (retrofit.sh's hold gate)
G=/Volumes/PRO-G40/Code/ternary/runs/globalheads
while [ ! -s $G/queue.log ] || ! grep -q "queue done" $G/queue.log; do sleep 60; done
$G/retrofit.sh zs G8a || exit 1
$G/retrofit.sh train G8a || exit 1
echo "queue2 done $(date '+%F %T')"
