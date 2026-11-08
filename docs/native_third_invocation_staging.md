# Explicit third-invocation staging

The completed v3 trajectory has three distinct native invocations:

| Invocation | Actual source | Local updates | Native session total |
| --- | --- | ---: | ---: |
| New objective/data RNG with carried optimizer | raw v2 checkpoint32, inventory118f9… |128|128|
| Exact continuation | preserved resume128 plus RUN metadata, inventoryaeddd… |384|512|
| Exact continuation | preserved resume512 plus RUN metadata, inventorydc75… |512|1024|

The immutable initial native binding4e703… remains the protected/comparison
baseline. It is not substituted for any actual source. The first invocation
does not claim to restore the older pruned v2 data RNG. The following two
continue the same v3 objective, schedule,20/30/50 data mixture and saved RNG.

`tfs.native_continuation_chain` reuses the earlier two-invocation checker without
changing its512-update scope, then validates the separately pinned third
configuration, execution, completion and complete declared snapshot inventory.
It checks the exact prior-execution link,512 additional versus1024 total updates,
numeric/data options, saved driver/RNG/cfg/schedule metadata and independent
small optimizer clock domains. The third source E-U/active C baseline is314245;
the owner completion receipt records314757 at1024, with unused E-SRM still0.

The source snapshot ID covers both `resume_00512/` and `run_metadata/`, not a
bare model-only subset. Its full identity is
`dc75aaa151c8f5ec30ac69a8e024a50bd6cf38530efe0b12a2d9dfd16b7d53b8`.
The actual request is
`verification/native_v3_third_staging_request_20261108.json`, raw SHA
`10e3b9c6ead4cec7cae29c30077c636487d860140894aa43ae76682774121e8b`.
It explicitly references the pinned prior staging request. All receipt/snapshot
paths are operator-supplied; no ambient ancestor lookup is used.

Metadata-only reproduction from this checkout, into a fresh small output:

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu TERN_THREADS=1 /Volumes/PRO-G40/Code/ternary/.venv/bin/python -m tfs.native_continuation_chain docs/verification/native_v3_third_staging_request_20261108.json 10e3b9c6ead4cec7cae29c30077c636487d860140894aa43ae76682774121e8b build/native_lineage/third-review.json
```

No candidate is chosen by default. Only after the model owner fixes its choice
may it supply `--selected-step 640`,768,896 or1024; the invocation-local prefix
then has128,256,384 or512 updates, while the completed native run stays1024.
The checker never reads validation scores to choose a checkpoint.

The actual small-metadata result is preserved separately. All33 old/new observer
fixture cases passed, including rehashed wrong-prior/count/numeric/RNG/source
claims and changed source metadata. Tests reconstruct only small metadata files;
model arrays are absent. Both checker outputs remain
`unqualified-metadata-staging` and are rejected by the archive's native-observation
validator. Full source/candidate bytes, selected state, protected interfaces,
archive materialization and current-model qualification still require their
separate verification and resource gates. No promotion, serving or numerical
training replay is inferred.
