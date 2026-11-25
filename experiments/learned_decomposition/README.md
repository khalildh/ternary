# Learned contiguous-span subproblem delegation pilot

## Finding and limits
Learned span/input selection with parent-plus-child budget accounting. Two seeds; high clause alignment but weak final accuracy. Ask/noask had unequal training-context exposure. Python hash()-dependent trace RNG makes historical training traces not bit-reproducible.

Read `learned_decomposition/RESULTS.md` and the retained raw JSONs for measured values, seeds, budgets, and caveats. Summary files describe historical runs, not checks newly executed for publication.

These are standalone synthetic experiments, not original Tern model/checkpoint integrations. Tool arithmetic (where present) is performed by executor.py, not learned internally. Small frozen registries are hand-compiled fixtures. No production claims, new training, or re-measurement accompanies this publication.

Self-contained package: no other PR or sibling experiment is required. Tiny dependency files are vendored from the same read-only snapshot; their source hashes are recorded. Preserve this internal directory layout. Repeated small dependencies across PRs are intentional to keep each PR independently runnable on main.

Omitted: learned .pt checkpoints, full generated splits, caches, runtime logs, and selective best-of candidate trace dumps over 250 KB. Compact result JSONs, summary tables, and available representative evaluation trees/traces are retained. Regenerate splits before running the original model unit tests; those tests import full split files and require PyTorch. Original checkpoints are not available for immediate reevaluation.

Coverage gap: earlier masked-URL/tfs_bpe experiments were outside the approved home-folder snapshot, with no confirmed box copy. They are not included or recreated here; this package must not be described as publishing those runs.

Historical set/hash-dependent sampling can vary by process/PYTHONHASHSEED. Commands below fix PYTHONHASHSEED=0 for future runs only; they do not reproduce an unknown historical hash seed. Original algorithms/results were not rewritten.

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
cd learned_decomposition
mkdir -p splits
python gen.py
for seed in 0 1; do for arm in ask noask; do PYTHONHASHSEED=0 python lds.py "$arm" "$seed" 2500; done; done
```

Generators use their embedded data seeds (20261106 or 20261107 where applicable); model seeds are shown explicitly above. Baseline registry compiler uses seed 7. Training step counts are historical settings, not recommended tuned budgets.

Read retained results without training:
```sh
cd learned_decomposition
python summarize.py
```

After generating full splits and installing requirements, the original model unit checks are `cd learned_decomposition && python test_lds.py` (not run at packaging time).

## Portability changes
- run_all.sh is sequential and uses ${PYTHON:-python3}; removes Mac-only interpreter and unsupported wait -n. Does not repair historical Python-hash trace sampling.
