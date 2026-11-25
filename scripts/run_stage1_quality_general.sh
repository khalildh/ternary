#!/bin/sh
# Invoked under the exclusive, bounded Stage1 CPU data lease.
set -eu
if [ "$#" -ne 4 ]; then
    printf '%s\n' 'usage: run_stage1_quality_general.sh PYTHON NEXT_PILE2C STAGE_ROOT FRESH_OUTPUT' >&2
    exit 2
fi
python_bin=$1
data_root=$2
stage_root=$3
out=$4
tools_dir="${out}.tools"
test ! -e "$out"
mkdir "$tools_dir"
export TERN_PATH="$PWD/examples" TERN_DEVICE=cpu TERN_NO_GPU=1
"$python_bin" -m tern.compiler examples/build_quality_general.tern -o "$tools_dir/general"
"$python_bin" scripts/stage1_quality_general.py "$data_root" "$stage_root/quality_chat_v2" \
    "$stage_root/assistant_replay_v1" "$tools_dir/general" "$out"
