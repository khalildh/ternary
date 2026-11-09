#!/bin/sh
# Invoked under an exclusive Stage1 CPU data lease, after native corpus seal.
set -eu
if [ "$#" -ne 5 ]; then
    printf '%s\n' 'usage: run_stage1_quality_windows.sh PYTHON STAGE_ROOT FRESH_CORPUS FRESH_CORPUS_PIN FRESH_OUTPUT' >&2
    exit 2
fi
python_bin=$1
stage_root=$2
fresh=$3
fresh_pin=$4
out=$5
tools_dir="${out}.tools"
test ! -e "$out"
mkdir "$tools_dir"
export TERN_PATH="$PWD/examples" TERN_DEVICE=cpu TERN_NO_GPU=1
"$python_bin" -m tern.compiler examples/build_quality_windows.tern -o "$tools_dir/pack"
"$python_bin" -m tern.compiler examples/build_quality_replay_starts.tern -o "$tools_dir/long"
"$python_bin" scripts/stage1_quality_windows.py "$stage_root/quality_chat_v2" "$stage_root/quality_general_v1" \
    "$stage_root/native_corpus_250k_v1" "$fresh" "$tools_dir/pack" "$tools_dir/long" "$out" "$fresh_pin"
