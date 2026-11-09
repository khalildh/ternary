#!/bin/sh
# Invoked under the exclusive Stage1 CPU data lease.
set -eu
if [ "$#" -ne 4 ]; then
    printf '%s\n' 'usage: run_stage1_quality_skills.sh PYTHON REPOSITORY STAGE_ROOT FRESH_OUTPUT' >&2
    exit 2
fi
python_bin=$1
repo=$2
stage_root=$3
out=$4
export TERN_PATH="$PWD/examples" TERN_DEVICE=cpu TERN_NO_GPU=1
"$python_bin" scripts/stage1_native_corpus.py "$stage_root/local_native_prepared_v2/step_00224" \
    4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6 \
    "$stage_root/actor_registry_catalog_v1.json" "$stage_root/retention_v3/manifest.json" \
    "$stage_root/assistant_validation_v1/manifest.json" "$stage_root/assistant_replay_v1" \
    "$repo/build/fuzzer_policy_training" "$out" \
    --seed 20261108 --quality-extension-parent "$stage_root/native_corpus_250k_v1"
