#!/bin/sh
# Runs the jobs of a job file (one per line: output name, then the module's arguments) on the CPU cores, each job
# pinned to one core: sh linear/run.sh jobs.txt [module, default linear.mqar]. CORES="1 2" limits the cores.
# Outputs go to linear/results/NAME.txt; finished ones are skipped.
export PYTHONPATH=. XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
mod=${2:-linear.mqar}
cores=${CORES:-$(seq 0 $(($(nproc) - 1)))}
n=$(echo $cores | wc -w)
i=0
for c in $cores; do
    grep -v '^#' "$1" | grep . | awk -v n="$n" -v i="$i" 'NR % n == i' | while read -r out args; do
        grep -q RESULT "linear/results/$out.txt" 2>/dev/null && continue
        taskset -c "$c" .venv/bin/python -m "$mod" $args > "linear/results/$out.txt" 2>&1
    done &
    i=$((i + 1))
done
wait
