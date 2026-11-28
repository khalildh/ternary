# M5c browser training qualification

The public volunteer launch requested on 2026-11-27 is **not running**. The
full M5c language model completed a browser WebGPU update, but that numerical
probe does not qualify the current bound actor/skill runtime for donation.

The checkpoint was `runs/tools-unified-m5c/step_05860`, D768, 12 layers,
V179334. Native and browser trainers were built from main `ba7b3f58`.
Artifact, data and effective metadata hashes are recorded in
[the numerical receipt](verification/m5c_webgpu_numerical_probe_20261127.json).

## Observed result

A single autoregressive, masked 32-token update, batch 1, seed 1, `etrit=1
mixed=0 lr=67109`, used the checkpoint's saved embedding optimizer settings.
The browser observed 1,074 GPU dispatches after initialization. Training loss
was 0.8954980032784599 and validation loss was 0.01592430701622596, exactly
matching the native Metal run. All 437 NPY output files matched SHA-256.
There were 441 byte-identical files out of 442 total. `native_bundle.json`
differed because it contains the output run's machine-specific path. The
strict harness correctly returned failure for that mismatch.

The browser took 12.86 seconds including loading model state into the trainer,
training, validation and checkpoint writing. This is not steady-state throughput.
The data was a historical skill window, used to test numerical execution, not
an approved current Session2 curriculum. No result was merged or promoted.
This does not establish learning, actor delegation or language retention.

A prior 128-token native probe completed its training step, then the 25%-free
memory guard stopped it before validation/checkpoint completion. Its partial
output was preserved. The 32-token native and browser runs finished.

## Binding and curriculum blockers

The source's `tools.json` now requires `skill-session-v2` and pins
`native_session/`, `native_calls/` and `operator_profile.json`. None of those
paths exists beside this checkpoint or its resolved borrowed tool source.
The 24 raw component directories do exist; their presence is not a complete
bound runtime. The current24 Session2 artifacts are separately available under
`build/stage1/session2_current24_20261116` and need explicit integration, not
substitution under an old binding receipt.

The older full-v1 crowd packager could copy the component directories while
silently omitting required runtime dependencies. It now rejects Session2 metadata
and native binding markers before copying, and rejects rehashed archives with
those unsupported bindings. The versioned bound training adapter described in
[the adapter design](joint_native_binding_adapter_design.md) must be used and
qualified; numerical compatibility does not enable full-v1 admission.

The saved actor artifact at `build/skills_native_next6/actor_artifacts` fails
current verification with `system: wire operands differ from native artifact`.
Attempting to regenerate with the legacy builder fails because it invokes the
legacy token loader against M5c's canonical UTF-8 filesystem. The legacy actor
curriculum also uses that legacy composite specification interface. No new
actor corpus was produced, and these checks were not bypassed.

The run-level and step-level tokenizer maps also differ at 72 IDs. Qualification
uses the checkpoint tokenizer. Historical corpora require explicit used-ID and
runtime-semantic validation before inclusion; vocabulary size alone is inadequate.

## Remaining launch work

1. Materialize a separately identified, complete M5c runtime package with the
   current Session2 and actor bindings and exact protected-asset inventory.
2. Admit its ordinary training-state profile through the browser donor contract,
   serializer and native replay, preserving the binding after an update.
3. Generate compatible actor/skill conversations with forced outputs masked,
   whole-context sampling, language replay and separate behavioral evaluations.
4. Exercise the actual volunteer page, upload, native replay and candidate
   evaluation before starting a public HTTPS tunnel. The existing diagnostic
   page is not a public training coordinator.

Original M5c has no attached latent module. This probe does not add or train
`reason_more`; that feature requires its own compatible profile and data.

## Harness changes and checks

`scripts/webgpu_train/serve.py` now accepts `--seq`, `--seed` and `--opts` and
uses the same `job_args` as native replay. Existing next6 defaults are retained.
The page records comparison failures and training dispatch counts in
`window.result`; the headless runner fails on mismatches, has a bounded timeout,
closes Chrome on errors and writes JSON when `EVIDENCE` is set.

Reproduce the browser comparison after preparing a matching native reference:

```sh
python scripts/webgpu_train/serve.py \
  --build build/webgpu-launch/web \
  --state runs/tools-unified-m5c/step_05860 \
  --job build/webgpu-launch/qualification-job32 \
  --steps 1 --seq 32 --seed 1 --opts 'etrit=1 mixed=0 lr=67109' \
  --ref build/webgpu-launch/qualification-native32/step_00001 --port 8790
EVIDENCE=browser.json node scripts/webgpu_train/headless.js http://127.0.0.1:8790/
```

Focused checks: `pytest -q -n0 tests/test_agent_package.py tests/test_agent_donor.py`
passed 70 tests. The new negative cases reject both missing-dependency schemas
and native binding markers even after the archive's hashes are recomputed.
The complete pre-merge suite was not run.

## Recovery search

A follow-up search on 2026-11-27 found the checkpoint in the private Hugging Face
**dataset** `loveofdoing/ternary-runs-archive`, at
`runs-2026-11/tools-unified-m5c/step_05860`, revision
`db74f874699db2e7175e69c85a3b9599dac853e0`. All 466 archived files, including 454 NPY
files, match the local checkpoint by LFS SHA-256 or Git blob identity. Nothing
needs restoring in the model itself. These source-file counts differ from the
437 output tensors of the numerical training probe.

[The archive record](archive.md) documents deletion of 59 GB of rebuildable
`build/stage1` outputs. A search of 35 archived stage-1 runs (5,753 entries) found
no bound package markers, operator profile or native_session/native_calls
contents. The wider local filesystem search found no complete bound package.
SSH to the configured Framework host was unavailable because key authentication
failed; that host's contents were not inspected.

The newer **local** runtime at `build/stage1/session2_current24_20261116` survives.
Its tokenizer and tool-schema hashes exactly match M5c. Verification passed for
58 Session2 dependencies, five Calls dependencies, four binding dependencies
and ten filesystem dependencies. Session identity was checked against the
previously committed provider-readiness receipt. Calls/binding manifests were
checked for consistency with that session and all their declared dependency
hashes. This establishes current asset integrity, not actor/provider readiness.

The old inherited binding expects tokenizer `01010860…`; M5c's actual tokenizer
is `0166d817…`. Recovering that older package alone would not make its binding
current for M5c. The recovery path is a newly identified binding of the intact
M5c checkpoint to the verified local assets, followed by actor and browser
qualification. There is no need to ask the user to locate another M5c checkpoint.
The [search receipt](verification/m5c_package_recovery_20261127.json) records the
archive revision, full-checkpoint verification and runtime hashes.
