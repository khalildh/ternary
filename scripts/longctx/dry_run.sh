#!/bin/zsh
# A stage's dry run (DRY=1: 4 steps into runs/longctx-dry-<stage>) with its memory watched: the trainer's footprint
# (top's MEM, the GPU buffers included) and the swap every 2 s, the peaks printed at the end; the run is killed if the
# swap passes 14 GB. Then its step times from the log, and the run dir removed (KEEP=1 keeps it, e.g. for check_lr.sh).
#
#   scripts/longctx/dry_run.sh 4k|8k [ENV=...]        e.g. FROM=runs/next6/step_293632 scripts/longctx/dry_run.sh 8k
R=/Volumes/PRO-G40/Code/ternary
ST=$1
OUT=$R/runs/longctx-dry-$ST.out
swap() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' }
DRY=1 $R/runs/longctx_$ST.sh > $OUT 2>&1 &
pid=$!
peak=0; sw0=$(swap); swpeak=$sw0
while kill -0 $pid 2>/dev/null; do
    t=$(pgrep -f "hybrid_int_train train $R/runs/longctx-dry-$ST" | head -1)
    if [ -n "$t" ]; then
        m=$(top -l 1 -pid $t -stats mem | tail -1 | tr -d ' ')
        mb=$(echo $m | awk '/G/ {sub("G[+-]?",""); print int($0 * 1024); next} /M/ {sub("M[+-]?",""); print int($0); next} {print 0}')
        [ $mb -gt $peak ] && peak=$mb
    fi
    s=$(swap); [ ${s%.*} -gt ${swpeak%.*} ] && swpeak=$s
    if [ ${s%.*} -gt 14336 ]; then echo "swap ${s} MB > 14 GB: killing"; pkill -f "hybrid_int_train train $R/runs/longctx-dry-$ST"; fi
    sleep 2
done
wait $pid
rc=$?
echo "dry run $ST: exit $rc, peak footprint $peak MB, swap $sw0 -> peak $swpeak MB"
grep -E "^(hybrid|attention|mixed|RoPE|two-level|fine-tuning|etrit|queries|step|val|vald|WARNING|note)" $OUT | cut -c1-200
grep "^train\|^dtrain\|^val" $R/runs/longctx-dry-$ST/log.txt 2>/dev/null
[ "$KEEP" = 1 ] || rm -rf $R/runs/longctx-dry-$ST
exit $rc
