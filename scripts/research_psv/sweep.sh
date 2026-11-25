#!/bin/sh
# Logit PSV on the puzzle tasks (docs/logit_psv.md): N members (rows) per run, each a fixed random logit bias, greedy;
# and the TT-MV baseline (unbiased rows sampled at temperature T). Every arm on the val and test task files.
#   scripts/research_psv/sweep.sh WORK CKPT [N=64] [SETS="val test"]
# Shell, not tern: it runs the compiled programs (tern has no process builtin).
set -e
W=$1; CK=$2; N=${3:-64}; SETS=${4:-"val test"}
G=$(cd "$(dirname "$0")/../.." && pwd)/build/hybrid_int_gen
export TERN_DEVICE=${TERN_DEVICE:-cpu}
run() {  # run NAME OPTS...
    name=$1; shift
    for s in $SETS; do
        [ -f "$W/$name/$s/rows.tsv" ] && continue
        mkdir -p "$W/$name"
        $G "$CK" tasks="$W/$s.tsv" out="$W/$name/$s" rows="$N" n=160 eval=1 "$@" | grep "^all:" | sed "s|^|$name $s |"
    done
}
for sg in 0.25 0.5 1.0 2.0; do run "g$sg" temp=0 bias=$sg; done
run trit1.0 temp=0 bias=1.0 bias_dist=trit
for t in 0.3 0.7 1.0; do run "tt$t" temp=$t topk=0 seed=5; done
