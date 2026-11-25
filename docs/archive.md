# Run archive: what is where (2026-11-15)

`runs/` is local and git-ignored. On 2026-11-15 the external drive was nearly full (`ternary` used 688 GiB), so runs were
archived to Hugging Face where the free account's 100 GB private quota allowed, and the rest was deleted. This page
records where each run's files are now, so a doc's `runs/...` path can be found or rebuilt.

**Archive:** the private dataset `loveofdoing/ternary-runs-archive`. Older runs (archived 2026-10-25 and 2026-11-03)
are at its top level and in the private model repo of the same name (`runs/...`). The runs of this cleanup are under
**`runs-2026-11/<run>/`**, at the same relative paths as in `runs/`. Every file was checked against the archive by
path and size before its local copy was deleted.

```sh
hf download loveofdoing/ternary-runs-archive --repo-type dataset --include "runs-2026-11/tools-unified-m5b/*" --local-dir .
```

## Archived checkpoints (`runs-2026-11/`)

| run | archived | also |
|---|---|---|
| `tools-unified-m5b`, `-m5c`, `-m5`, `-m4` (docs/tools_unified.md) | the final `step_*` and `resume_*` (weights and optimizer state) | `m5/step_07813` (cited by docs) |
| `smol-int` (docs/smollm_conversion.md) | `m4_long/step_18325` (the healed state), `conv_full_rot` (its start), `teacher_int8_rot` | |
| `next6-l4` | the final step and resume | `next6`, `next6-l8`, `pile5`: in `loveofdoing/tern-int-hybrid-114m-mix` |
| `pr289-policy-next6-20261108-capped` | the final step and resume | `step_00224`, `step_01024` (cited) |
| `stage1-local-native-20261108-v3` | the final step and resume | `step_00896` (cited) |
| `globalheads` | `G8a/step_00512`, `bin/` | |
| `prelaunch` | `bin/` | |
| `codegate-ab` | `base/step_14649` | |
| `recgen` | `acts_317449.npz` | |
| `stage1-*` runs cited by docs | the cited step of each (`stage1-local-native-20261108-v2/step_00032`, `stage1-full-curriculum-20261108-v5/step_5936`, `stage1-signed-chain-joint-v1/step_238`, `stage1-dictionary-repair-v1/step_238`, `stage1-call-count-curriculum-v1/step_272`, `stage1-bucket-smoke-20261108-ee9fa2f/step_6`, `stage1-phase-smoke-20261108-4ec605e/step_2`, `stage1-signed-call-diverse-training-v1/step_64`, `stage1-signed-call-seed-pilot-v1/step_2`) | |
| every run | logs, results, configs, scripts and small arrays (text files, and other files under 5 MB outside checkpoints and caches) | removed worktrees' own results: `runs-2026-11/_worktree-*/` (the crowd-GPU dynamics runs' logs; their checkpoints were not kept) |

`fact-edit` was already complete in the model repo's `runs/fact-edit` and was deleted locally after a check.

## Deleted with no copy

Checkpoints of these were deleted to free space and are not archived (the 100 GB quota did not fit them). Their
logs, results and configs are archived (above), and their small files (scripts, start files, layouts, `.cmd` / `.out`
logs) are kept locally, so the launch lines in the docs still find what they read.

| run | what was lost | result written up in |
|---|---|---|
| `kd` (115 GB) | the cross-tokenizer distillation arms' checkpoints and the SmolLM2 teacher caches (rebuild: `scripts/research_smol/kd_cache.py`) | docs/smollm_conversion.md "Distilling SmolLM2 into next6" |
| `dryrun32k` (31 GB) | the 4k-16k dry-run checkpoints | docs/next_pretraining.md "32k dry run" |
| `smol` (21 GB) | the conversion starts (`init_*.safetensors`; rebuild: `scripts/research_smol/init.py`) | docs/smollm_conversion.md |
| `globalheads` (13 GB), `prelaunch` (11 GB) | the study arms' checkpoints, except `G8a/step_00512` | docs/globalheads.md, docs/next_pretraining.md |
| `stage1-*` (about 40 runs) | the pilots' and smoke runs' checkpoints, except the cited steps above | the stage-1 docs |
| `build/stage1` (59 GB) | build outputs of the stage-1 work (rebuildable) | |

Intermediate checkpoints (every step but the last) of `tools-unified-m5b/-m5c/-m5/-m4`, `pr289-policy-next6-20261108-capped`
and `stage1-local-native-20261108-v3` were deleted too; their final states are archived.

## Not touched

`data/` (93 GB of corpora), `smol-int`'s other healing runs, `next6`, the crowd runs, `codegate-*`, `crowd_llm_*`,
`wsp`, `recgen` and the other runs not named above are still local. 92 worktrees whose branches were merged and had no uncommitted
changes were removed (their branches remain); six locked by a running Claude process were left in place.
