#!/bin/zsh
# Run a command under a memory watchdog: poll memory_pressure every 2 s, kill the command (by its PID only) when the
# system-wide free memory drops below MIN_FREE percent (default 25). Usage: memguard.sh LOG cmd args...
# The machine is shared (24 GB); a stage-1 run plus a concurrent eval once exhausted it and the kernel panicked.
MIN_FREE=${MIN_FREE:-25}
LOG=$1; shift
nice -n 10 "$@" >> "$LOG" 2>&1 &
PID=$!
echo "$(date '+%T') guard: pid $PID: $*" >> "$LOG"
while kill -0 $PID 2>/dev/null; do
  FREE=$(memory_pressure | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}')
  if [ -n "$FREE" ] && [ "$FREE" -lt "$MIN_FREE" ]; then
    echo "$(date '+%T') guard: free memory ${FREE}% < ${MIN_FREE}%: killing $PID" >> "$LOG"
    kill $PID; sleep 2; kill -9 $PID 2>/dev/null
    exit 99
  fi
  sleep 2
done
wait $PID
RC=$?
echo "$(date '+%T') guard: exit $RC" >> "$LOG"
exit $RC
