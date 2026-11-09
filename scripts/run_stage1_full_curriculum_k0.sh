#!/bin/sh
# Project four verified TRAIN streams into exact K0 source windows.
set -eu
py=$1
stage=$2
template="$stage/ordinary_k0_complete_audit_v2/buckets/language_N109_whole_0/sft_manifest.json"
"$py" -m tfs.curriculum_k0 "$stage/full_skill_curriculum_v1" skill "$template" "$stage/full_skill_k0_v1"
"$py" -m tfs.curriculum_k0 "$stage/quality_chat_v2" chat "$template" "$stage/full_chat_k0_v1"
"$py" -m tfs.curriculum_k0 "$stage/quality_general_v1" general "$template" "$stage/full_general_k0_v1"
"$py" -m tfs.curriculum_k0 "$stage/actor_ask_curriculum_v1" actor "$template" "$stage/full_actor_k0_v1"
