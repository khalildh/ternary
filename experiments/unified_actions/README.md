# Unified reason_more/call/ask/result action choice

## Finding and limits
One categorical action head learns to use reason_more and can combine it with delegation and tools; no average accuracy improvement established. Three seeds, undertrained; predefined clause split. fixed_s1 needed the retained evaluation-only patch, so comparisons have this caveat.

Read `unified_actions/RESULTS.md` and the retained raw JSONs for measured values, seeds, budgets, and caveats. Summary files describe historical runs, not checks newly executed for publication.

These are standalone synthetic experiments, not original Tern model/checkpoint integrations. Tool arithmetic (where present) is performed by executor.py, not learned internally. Small frozen registries are hand-compiled fixtures. No production claims, new training, or re-measurement accompanies this publication.

Self-contained package: no other PR or sibling experiment is required. Tiny dependency files are vendored from the same read-only snapshot; their source hashes are recorded. Preserve this internal directory layout. Repeated small dependencies across PRs are intentional to keep each PR independently runnable on main.

Omitted: learned .pt checkpoints, full generated splits, caches, runtime logs, and selective best-of candidate trace dumps over 250 KB. Compact result JSONs, summary tables, and available representative evaluation trees/traces are retained. Regenerate splits before running the original model unit tests; those tests import full split files and require PyTorch. Original checkpoints are not available for immediate reevaluation.

Coverage gap: earlier masked-URL/tfs_bpe experiments were outside the approved home-folder snapshot, with no confirmed box copy. They are not included or recreated here; this package must not be described as publishing those runs.

fixed_s1 is an evaluation-patched result; preserve eval_fixed_s1.py and disclose that asymmetry. It loads the generated fixed-s1 checkpoint after training; do not run it as a checkpoint-free smoke test.

## Environment and safe validation
Python 3.11+; install requirements in an isolated environment if model execution is desired. Original environment is not fully locked; hardware/versions can change outputs. Validation needs only stdlib plus NumPy for packages with a registry.

```sh
python validate_snapshot.py
```

This validates Python syntax, JSONs, snapshot hashes, and (where bundled) all 1024 registry IDs plus 3240 executor input cases. It does not import training modules or train a model. Full model unit checks were not run during packaging because box PyTorch is unavailable.

## Reproduction (training; NOT run during packaging)
Run in a disposable copy: commands overwrite result JSONs/checkpoints. Do not overwrite the archived evidence when comparing reruns. From this package directory:

```sh
export NT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
cd unified_actions
mkdir -p splits
python gen.py
for seed in 0 1 2; do for arm in noreason fixed unified; do python train.py "$arm" "$seed" 4000; done; done
# Original fixed_s1 evaluation required this checkpoint reevaluation:
python eval_fixed_s1.py
```

Generators use their embedded data seeds (20261106 or 20261107 where applicable); model seeds are shown explicitly above. Baseline registry compiler uses seed 7. Training step counts are historical settings, not recommended tuned budgets.

Read retained results without training:
```sh
cd unified_actions
python summarize.py
```

After generating full splits and installing requirements, the original model unit checks are `cd unified_actions && python test_unified.py` (not run at packaging time).

## Portability changes
None to numerical/model/generator source files; documentation and independent snapshot validation added.
