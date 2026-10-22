#!/bin/sh
# Experiment 2 in tern (docs/overmann_experiments.md): prepare the facts, write them into layer L's cube with the
# integer trainer (only L.C trains), then evaluate the base model, the cube edit and the tam side memory.
# A shell script because tern has no process builtin.
#
#   scripts/overmann_facts.sh CK DATA OUT [n] [layer] [lr] [epochs]
#
# CK: an integer hybrid checkpoint (RUN/step_NNNNN); DATA: valid.npy + tokenizer.json (data/overmann). Builds
# build/overmann_facts and build/hybrid_int_train when missing. Results: OUT/eval.jsonl.
set -e
CK=$1; DATA=$2; OUT=$3; N=${4:-10}; L=${5:-3}; LR=${6:-0}; EP=${7:-40}
cd "$(dirname "$0")/.."
[ -x build/overmann_facts ] || TERN_PATH=examples uv run python -m tern.compiler examples/overmann_facts.tern -o build/overmann_facts
[ -x build/hybrid_int_train ] || uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
export TERN_DEVICE=${TERN_DEVICE:-cpu}
./build/overmann_facts prep "$CK" "$DATA" "$OUT" n="$N" layer="$L" epochs="$EP"
T=$(cat "$OUT/tokens.txt")
LRARG=""; [ "$LR" != 0 ] && LRARG="lr=$LR"
rm -rf "$OUT/cube"
./build/hybrid_int_train train "$OUT/cube" from="$CK" data="$OUT/train" starts="$OUT/starts.npy" tokens="$T" \
    batch=4 lr_layers="$(cat "$OUT/lr_layers.txt")" lr_E=0 lr_gains=0 eval_tokens="$(cat "$OUT/eval_tokens.txt")" $LRARG > "$OUT/train.log"
LAST=$(ls -d "$OUT"/cube/step_* | sort | tail -1)
./build/overmann_facts eval "$CK" "$DATA" "$OUT" n="$N" layer="$L" edited="$LAST" | tee "$OUT/eval.jsonl"
