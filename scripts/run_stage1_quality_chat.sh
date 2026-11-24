#!/bin/sh
# Invoked only inside stage1_data_guard.py under the root CPU lease.
set -eu
if [ "$#" -ne 4 ]; then
    printf '%s\n' 'usage: run_stage1_quality_chat.sh PYTHON DATA STAGE_ROOT FRESH_OUTPUT' >&2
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
"$python_bin" -m tern.compiler examples/build_quality_chat.tern -o "$tools_dir/chat"
"$python_bin" -m tern.compiler examples/quality_validation_hashes.tern -o "$tools_dir/validation"
"$python_bin" scripts/stage1_quality_chat.py "$data_root" \
    --retention "$stage_root/retention_v3" \
    --assistant-validation "$stage_root/assistant_validation_v1" \
    --replay "$stage_root/assistant_replay_v1" \
    --out "$out" --builder "$tools_dir/chat" --hashes "$tools_dir/validation" \
    --phrases-sha256 2143dcf207b4e397c8d25a8821c9f3a382e8e04e272592cdf1a4ef4988c1bd5b \
    --lengths-sha256 fd86f0464becb7c062c18a63c2b8019893b10b5d77fab06d3d8b025750a9157a
