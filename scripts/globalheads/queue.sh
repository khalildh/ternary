#!/bin/zsh
# The experiment's GPU queue (docs/globalheads.md), one GPU job at a time: the zero-shot layouts, then the trained
# arms (retrofit.sh waits before each job while runs/gpu_hold exists). Reruns skip finished outputs.
G=/Volumes/PRO-G40/Code/ternary/runs/globalheads
$G/retrofit.sh zs G36 G6c G18c G12c L9-10 || exit 1
$G/retrofit.sh train G36 G6c G12c G18c L9-10 || exit 1
echo "queue done $(date '+%F %T')"
