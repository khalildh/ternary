# Two-invocation v3 observer staging

`tfs.native_continuation_observation` checks the small pinned evidence for the
actual v3 trajectory. The first invocation starts a declared new data-RNG
session from raw v2 checkpoint32 while carrying its optimizer. It executes128
updates. The second consumes the preserved resume128/RUN snapshot and executes
384 additional updates to512 total, carrying the exact objective/schedule/RNG.
The earlier raw32 ancestor, immediate resume snapshot and initial protected
baseline remain separate identity domains.

The immediate complete source inventory pin is
`aeddd4911900caea0c4fc738c6d90847cf7ebdb9fa898d74f7c6e1c05d91d0e8`.
Its462 entries preserve the `resume_00128/` and `run_metadata/` namespaces;
this hash must not be relabeled as a bare model-only subset. The checker binds
both native execution receipts and their configuration/plan links, source
inventory, old raw32 witness, immutable baseline4e, frozen20/30/50 data mixture
(including sealed general replay8f987249…), LR67109/Egamma0.000125/Etau0.05,
full cfg, saved schedule, driver/RNG cells, and each small independent optimizer
clock domain. The source E-U/active C counters are313861; unused E-SRM stays0.

The fixed request is
`verification/native_v3_continuation_staging_request_20261108.json`, raw SHA
`c44ebcefc765f6e516a421733068f8ddd45088f07b6e8e3e135dff2b260c60eb`.
The actual metadata-only result is preserved at
`verification/native_v3_continuation_staging_20261108.json`. Seventeen small CPU
fixture cases pass, including rehashed changes to mixture/numeric declarations,
lost-RNG claims, source/count scope, changed source metadata and failed/promoted
execution claims. The fixtures contain receipt/counter metadata, not model arrays
or a rerun of training.

From the adapter checkout, metadata staging into a new small output is:

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu TERN_THREADS=1 /Volumes/PRO-G40/Code/ternary/.venv/bin/python -m tfs.native_continuation_observation docs/verification/native_v3_continuation_staging_request_20261108.json c44ebcefc765f6e516a421733068f8ddd45088f07b6e8e3e135dff2b260c60eb build/native_training_archive/v3-continuation-review.json
```

It defaults to no checkpoint selection. The main owner may explicitly supply
`--selected-step 256`,384 or512 after its unchanged language/VALID gates. The
selected invocation-local delta is then128,256 or384 respectively; the completed
native run total stays512. This code never inspects evaluation scores to choose.

The output is deliberately `unqualified-metadata-staging`. Complete source
model bytes and selected candidate bytes are not checked, and its field set is
refused by the archive's native-observation validator. A later leased actual
observer must validate those complete inventories, current typed state, every
candidate clock against the immediate source, fixed compiled interfaces and
selected prefix. Only then may it construct the normal explicitly pinned
observation/evidence set and invoke archive materialization. This module enables
no current v3 archive, numerical replay certificate, serving or promotion.
