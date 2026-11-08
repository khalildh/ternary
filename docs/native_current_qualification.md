# Current-state native entry-point qualification

The actual checkpoint32 archive passed full integrity verification and unchanged
input replanning. Its ID is
`f58fd0371deea93e62b8d5a64d264319fecc69ffa2d59f37fc9a5e81fa90e363`.
It contains1074 inventoried files (3,071,231,008 bytes, excluding its own
manifest), including631 protected files. The original seal remains provenance.
The actual copy/verification took14.668 seconds, peak522864 KiB group RSS and
minimum free memory55%; the512 MiB cap was respected with little headroom.
The guard reported no stop and no owned leftovers. Exact small receipts are in
`verification/native_step32_archive_20261108/`. This proves current-state
integrity for the local observed run, not native execution or quality promotion.

The actual eight-argument entry point is now qualified for this one local probe.
Host verification passed in2.524 seconds, compilation in3.755 seconds, and the
full native Metal run in9.690 seconds (peak2617472 KiB group RSS,39% minimum free
memory, no leftovers). It completed43 model positions, reporting23 runtime
component slots. Its log records345030 queued kernel entries across59 names,
including model and skill-runtime kernels, on an Apple M4 Pro, with no fallback
mentions. These are log records, not a hardware-dispatch performance estimate.

The main chat independently compared all1376 effective trace cells with the
prior trusted raw-checkpoint run: exact equality. Trailing allocation-only rows
were excluded because the earlier budget was larger. This is one old-checkpoint
entry-point proof; it does not establish all-skill quality. The full source,
binary pins, logs, outputs, three guard receipts and independent comparison are
preserved under `verification/native_current_marker_gpu_20261108/`.

The following commands describe the completed stages. Their exclusive lease is
consumed and released; replay needs a new owner lease, fresh output paths and
the same mechanical guards. The actual bounded commands used
`scripts/native_qualification_guard.py` with `host-check`, `compile` and
`gpu-probe` respectively; direct underlying commands below do not supply guards.

## Host verification stage

Proposed limits:45 seconds,512 MiB group RSS, at least25% free memory, CPU only.
Under its separately authorized guard, from the adapter checkout:

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu TERN_THREADS=1 /Volumes/PRO-G40/Code/ternary/.venv/bin/python scripts/verify_native_training_archive.py docs/verification/native_step32_qualification_request_20261108.json 3ae638d612f98588e29d409135da0130fbe5735c9c0c619343484e6ef640e9d3 build/native_training_archive/step32_qualification_v1/host-verified-inputs.json
```

This separately verifies all current archive bytes and returns the current raw
manifest pin and marker requirement. It executes no model or compiler.

## Compile stage

Proposed limits:60 seconds,1 GiB group RSS, at least25% free memory, CPU only.
From the adapter checkout, after the owner authorizes that exact stage:

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu TERN_THREADS=1 /Volumes/PRO-G40/Code/ternary/.venv/bin/python -m tern.compiler examples/skill_session2_generate.tern -o build/native_training_archive/step32_qualification_v1/skill_session2_generate
```

The executable path must be fresh. Reuse only the owned qualification directory
created by host verification; do not overwrite a prior binary or build output.
Do not use `--run`. Record and independently review the new
executable's raw SHA256 and compile terminal receipt before requesting execution.
The request pins both the generator and typed marker source. Compiler/imported
source identities belong in the compile receipt; a copied older six-argument
binary does not qualify this entry point.

## GPU probe stage

Proposed limits:60 seconds,6 GiB group RSS, at least25% free memory. The exact
request is `verification/native_step32_qualification_request_20261108.json`,
raw SHA `3ae638d612f98588e29d409135da0130fbe5735c9c0c619343484e6ef640e9d3`.
It freezes one VALID prefix (case21),64 generated positions, input file pins,
archive ID and source pins. It does not use TEST or alter the fixed grader.

Under the separately authorized GPU guard, replace the literal binary-pin token
with the independently reviewed compile-receipt SHA:

```sh
TERN_NO_GPU=0 TERN_DEVICE=gpu TERN_THREADS=1 TERN_GPU_LOG=1 TERN_METAL_LOG=1 /Volumes/PRO-G40/Code/ternary/.venv/bin/python scripts/qualify_native_training_archive.py docs/verification/native_step32_qualification_request_20261108.json 3ae638d612f98588e29d409135da0130fbe5735c9c0c619343484e6ef640e9d3 8ca768358926935ea85d2bd019c0e8b90e0c8da7e0be50fb6fb160fc52d70163 build/native_training_archive/step32_qualification_v1/case21.npy build/native_training_archive/step32_qualification_v1/execution.json --execute
```

The existing launcher first verifies every archive file against the independently
trusted current ID, typed native state, executable pin, prompt pins and fresh
output paths. It then supplies the new explicit binding mode plus the raw
manifest pin. The Tern marker checks that pin/profile before model parameters
load; GPU-path assertions remain in the unchanged generation math.

Preserve generated tensors, ledger/progress files, complete Metal logs and the
owned guard's terminal/memory/leftover receipt. The launcher itself records
`gpu_execution_certified=false`: independent inspection of actual native Metal
dispatch evidence is still required. One prefix does not establish broad skill
correctness, numerical training replay, learned peer routing, promotion or serving.
The latest v3 all100VALID evaluation is a separate main-owned job.
