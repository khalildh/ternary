#!/bin/zsh
# Wait for runs/next6 to end, then start the long-context phase's L4 stage (runs/longctx_4k.sh). Not started by
# anyone automatically: the coordinator runs it (e.g. nohup runs/longctx_after_next6.sh &).
# It starts L4 only if next6 ended with its last checkpoint (step_317449) and its branch point step_293632 is there,
# and no other hybrid_int_train is running (one large GPU job at a time); otherwise it logs why and exits.
R=/Volumes/PRO-G40/Code/ternary
LOG=$R/runs/night.log
say() { echo "$(date '+%F %T') $*" >> $LOG; echo "$*"; }
say "longctx: waiting for next6 to end"
while pgrep -f "hybrid_int_train train $R/runs/next6 " > /dev/null; do sleep 120; done
sleep 60                                                     # (next6.sh's own last lines)
[ -d $R/runs/next6/step_317449 ] || { say "longctx: next6 ended without step_317449: not starting L4"; exit 1; }
[ -d $R/runs/next6/step_293632 ] || { say "longctx: runs/next6/step_293632 is missing: not starting L4"; exit 1; }
if pgrep -f "hybrid_int_train train" > /dev/null; then
    say "longctx: another hybrid_int_train is running: not starting L4"
    pgrep -fl "hybrid_int_train train" | cut -c1-200 >> $LOG
    exit 1
fi
say "longctx: next6 done, starting L4 (runs/longctx_4k.sh)"
exec $R/runs/longctx_4k.sh
