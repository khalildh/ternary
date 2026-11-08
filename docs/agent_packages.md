# Protected agent packages and donor jobs (provisional v1)

`crowd/agent_package.py` is a host boundary around the existing crowd pipeline,
not another trainer or merger. The model job is `hybrid_int_train.tern`; job
windows, format checks and λ/master-space merging are `crowd_llm_tool.tern` via
`crowd.llm_jobs`. JSON manifests, filesystem materialization, NumPy checkpoint
format inspection and process invocation live beside the existing Python crowd
coordinator. No judge, grader or heldout set is changed here.

This contract is provisional until the combined skill/actor model's checkpoint,
runtime and ABI are frozen. The tests use tiny CPU fixtures, a real tiny native
CPU donor/replay/merge over the existing HTTP/shared-JS worker path, and
browser-compatible JavaScript executed in Node.
These establish neither full-model correctness nor actual browser/WebGPU
execution, learned delegation, natural-language retention or a capacity benefit.
Peers on this Mac are **same-host simulations**, not internet/multihost evidence.

## Package identity and file roles

`create_package(checkpoint, out, *, learned, optimizer, capabilities,
replay_pins, evaluation_pins, protected_assets=None)` copies a checkpoint into a
new directory and returns its `agent-package.json`. All weight files are copied,
including symlink targets; package validation rejects remaining symlinks. Run
metadata (including tokenizer and config) is copied into the package itself.
Nothing in a portable package needs a different worktree's weight paths.

The manifest contains:

| Field | Contract |
| --- | --- |
| `format` | `tern-agent-package-v1` |
| `training_state_abi` | `integer-hybrid-full-v1`; unsupported state fails closed |
| `package_id` | SHA-256 of canonical JSON excluding this field |
| `vocab_size` | Exact `cfg.npy` vocabulary size |
| `files[path]` | Relative name, byte size, SHA-256, role |
| `capabilities` | Static versioned ABI, interfaces and graph pins; `abi_version` required |
| `replay_pins` | External pins including `trainer_sha256`, `tool_sha256` for native replay |
| `evaluation_pins` | Root/main-owned frozen judge, heldout and evaluation configuration hashes |

Every file defaults to **protected**. The publisher must explicitly nominate
flat numeric **learned** parameters and **optimizer** state. Known configuration,
vocabulary, group/padding maps, actor schemas, descriptor arrays and all nested
circuit files cannot be nominated as mutable. The full-weight native trainer
requires every hybrid parameter to be learned and its rule state to be optimizer
state; partial training requires a separately supported contract. Fixed compiled
circuits are separate protected assets, never trit-averaged with learned weights.
The allowlist is derived from the versioned hybrid parameter layout, not from a
glob of arbitrary NPY files. Provisional latent-v2 W/scales/gains/U have no donor
serializer in this ABI; actor z/k/ledger are ephemeral runtime state and must not
be nominated as donor-trainable checkpoint tensors. Legacy latent state does not
silently acquire v2 semantics. New state requires a distinct, tested ABI.
The actual `latent/lat.npy`, `lat.e.npy`, `lat.g.npy`, `meta.npy` layout is rejected
for donation and growth under this ABI, including when a caller leaves it marked
protected. Merely freezing or archiving that directory cannot establish continued
learning/preservation of the recurrence and its optimizer. Persisted U state and
the final serializer remain Stage1 integration gates.
Likewise, `lora.npy` is rejected for this ABI's donation and growth even when
marked protected: the native trainer auto-detects it and switches to adapter
training. Adapter parameters, rule state and adapter-aware forward/growth checks
need their own versioned contract. Baking adapters changes quantized behavior
and cannot silently substitute for preserving that state.

`crowd.agent_latent_state.inspect_state(step, dmodel=..., layers=...,
expected_files=...)` provides read-only checks for the separate native-v2
serializer. It requires all eight parameter/optimizer/metadata files, exact
dtypes/shapes/order, bounded sizes and integer ranges, matching counters/seeds
and freeze flags, trit masters, and matching JSON metadata. Development exports
with only eight metadata cells, hidden trailing bytes and ephemeral actor state
are rejected. An independently trusted file inventory can additionally pin every
byte. These checks confer neither a binding to a particular same-width learned
base nor donor admission or model quality. The full-v1 donor/growth rejection
remains in force; the joint phase dataset, continuation counters, base bindings
and native/browser replay/merge contract must be versioned together first.

`tfs.tools.weight_source(step, metadata=None)` resolves `native_bundle.json`
chains using the same schema equality, version and cycle checks as
`Toolset.load`. Packaging uses this resolver without loading circuit arrays,
materializes the tool directories and actor discovery tables, and removes the
runtime borrowing pointer. Historical `native_preparation.source` and artifact
`checkpoint` fields are provenance. Tokenizer strings such as `/` are vocabulary,
not paths. Only schema-defined asset-resolution fields are constrained as paths.

`protected_assets={"artifacts": artifact_directory, ...}` includes additional
compiled artifacts (including safe result-projection graphs), runtime sources or
executables outside the checkpoint. They always remain protected. The publisher
can bind these through `capabilities.asset_paths` (relative files/directories) and
`capabilities.asset_pins` (relative file → SHA-256); validation checks existence,
protection and matching pins. Keep these paths aligned with the native capability
descriptor's artifact/runtime scopes.

Only static capability interfaces and projection/provider/ingress graph pins go
inside the package. Full `native_descriptor` objects, signed advertisements and
checkpoint/package-dependent identities are rejected from capabilities. After
validation, rebuild/reverify the dynamic descriptor from the candidate checkpoint,
then sign the external `{descriptor_id, package_id}` advertisement. It never
describes changed weights under the old signed checkpoint identity.

External actor ABI1 can pin the target spec
`7e5bb3bad20db560170289a8f89761ee4bc7632d2f4a0c3f32684fbc6f6d4555`
through static capability fields. Its Intent32/Result24 int64 buffers remain
binary assets; four uint32 nonce limbs fit safe JSON integers. Larger int64
cells must not be converted to JavaScript Numbers. Hashing, copies, native delta
bundles and validation preserve their raw bytes. A target hash does not certify
the pending compiled controller, suspend/wake path or result admission.

Canonical JSON uses sorted Unicode keys, UTF-8, compact separators and safe
integer values; floats are excluded so Python and JavaScript produce the same
identity. A content hash is not a signature. `check_package(dir, expected_id)`
must receive its expected ID from trusted coordinator state; a donor's freshly
rehashed manifest cannot replace that pin.

## Selected token curricula

`select_curriculum(records, receipts, package, *, verifier_pins,
receipt_verifier, required_languages=())` accepts token conversations, never a
structured actor witness or a transport signature as a substitute. Each record
has `trace_id`, `run_id`, `split` (`train`/`valid`), `language`, `package_id`,
`tokenizer_sha256`, `abi_sha256` (the hash of package capabilities),
`split_provenance_sha256`, `token_ids`, `origins` and `loss_mask`.

Origins are `prompt`, `runtime` or `policy`. The mask is exactly 0 for prompts and
forced/runtime responses, and 1 for policy choices, including coordination
actions. The token IDs must fit the packaged vocabulary. A whole actor run stays
in one original split. Heldout test conversations are rejected from this donor
curriculum; `required_languages` requires training and validation replay for each
named retention language.

Trusted receipts are keyed by the SHA-256 of the complete record and contain
`record_sha256`, `package_id`, `verifier_sha256` and `evidence_class`. The latter
is one of `fixture`, `native-replay`, `browser-webgpu-native-replay`. A pinned
verifier hash alone cannot authenticate a receipt: the external
`receipt_verifier(record, receipt, package)` must return literal `True` after
checking a trusted verification log/signature or deterministic replay. Missing
verification fails closed. Actor `verified=True` fields provide no authority.
No evidence class is automatically upgraded.
Real Stage1 admission must additionally use its pinned
`tfs.skill_data_contract.Ledger` from the verification callback: preserve profile,
source-manifest and semantic DAG/entity holdout annotations, require native-token
replay for actor SFT, and admit natural language only from pinned natural-language
replay. SourceRole.MODEL tokens map to policy targets; forced skills, actor
mail/task/runtime, common-adapter replay and capability-result tokens are masked.
A structured event witness remains ineligible even when its transport is signed.

`prepare_job_data(tool, curriculum, out, *, steps, seq, seed)` serializes through
the existing wide-ID `tfs.data` writers and calls native `crowd_llm_tool jobdata`. Original
train/valid masks follow their selected windows. The selected curriculum and
receipts are included as `curriculum.json`; its hash binds the job to the token
selection. IDs beyond 65535 remain exact: source width is selected from vocabulary
and IDs, and native job windows use uint32 with a checked `meta.json`.

## Donation, verification and version changes

1. `make_job(package_dir, dataset_dir, *, job_id, steps, seq, seed,
   expires_at, curriculum_sha256, opts=...)` binds package, data, curriculum,
   capability/replay/judge pins, exact mutable filenames, budget and expiry. The
   option allowlist excludes paths, shape changes and trainable-state overrides.
2. `validate_job(..., opted_in=True, expected_job_sha256=..., current_package_id=...)`
   is a mandatory preflight. Consent must be an explicit boolean. The worker
   verifies the trusted job identity, complete package/dataset inventories,
   uint32 token data, start offsets and binary loss masks before training.
3. The donor runs the existing trainer and uploads **only** the allowed learned
   and optimizer files plus `update_provenance(...)`. Native trainer-generated
   borrowing sidecars are not uploaded as protected-state changes. The receipt
   binds worker, consent, job, base, data and update hashes. Device/evidence claims
   in that receipt remain descriptive donor claims.
4. `validate_update(...)` rejects missing, additional, protected, corrupt,
   stale/expired or differently shaped/typed updates. `verify_and_merge(...)`
   checks the actual native executable hashes, replays the exact job on CPU,
   compares every allowed result byte, calls native `check`, then calls the
   existing λ-space `merge` with `momentum="zero"`. No averaging of trits is
   introduced. A malicious donor cannot repair a replay mismatch by rehashing
   its own upload.
5. The result is an **unpromoted candidate**. The root/main-owned pinned judge
   evaluates skills, coordination, splits and language retention. A successful
   native replay says nothing about whether a browser or WebGPU was used. Actual
   browser evidence requires a separately observed browser execution plus native
   replay, tied to the same job and update.
6. Root/main chooses and records local version promotion or rejection using the
   frozen evaluation. Before serving/advertising that new version, external
   checkpoint-dependent descriptors and signed advertisements must be reverified
   and reissued. Static ABI, token IDs, circuit graphs and actor interfaces stay
   protected. An old signed checkpoint identity cannot certify new learned state.
7. `snapshot(package_dir, destination)` creates an independently copied rollback
   point. `restore(saved, destination, expected_id=...)` validates the saved
   package before replacing the candidate through a staged directory rename.
   It restores the entire package and manifest byte for byte, including omitted
   or changed schemas and removal of unexpected candidate files. Callers serialize
   serving/promotion around replacement; this is not a concurrent serving switch.

`crowd/static/agent_package.js` provides the matching browser-compatible
`checkPackage`, `validateJob` and `validateUpdate` preflights over file-byte Maps.
It requires explicit opt-in and trusted expected IDs. The validator itself does
not grant consent or produce WebGPU certification.

## Existing coordinator/browser adapter

`crowd.agent_donor.AgentCoordinator` implements one bounded protected round on
the existing `crowd.llm.make_handler` surface and `CrowdLLM.run` client. It uses
the same `/api/llm/job`, `/llm/state`, `/llm/data` and `/api/llm/result` routes,
Web Worker, WebAssembly trainer and native job helpers. Extra job/package routes
serve the pinned contract and nested fixed assets. Full learned/optimizer uploads
carry a provenance entry alongside the existing delta-bundle manifest. Native
metadata emitted by the trainer does not become an allowed protected update.

`/train-agent` requires a separate unchecked compute-donation checkbox before
creating the worker; `?auto=1` cannot grant consent. The shared client requires
the same explicit opt-in in protected mode and validates all package assets,
dataset masks, job identity and training arguments before calling the trainer.
Native Node donation uses an explicit `--agent-opt-in` flag. Ordinary legacy
jobs retain their existing path; a legacy-worker compatibility test exercises it.

The adapter requires an external `evaluator(base, candidate, pins)` and its
source path plus `evaluation_files` mapping for dependencies, configuration and
heldout data. Required pins are `judge_sha256`, `judge_entrypoint_sha256`,
`judge_dependencies_sha256`, `judge_config_sha256`, and `heldout_sha256`.
Entrypoint identity is `digest({module: fn.__module__, qualname: fn.__qualname__})`.
`evaluation_file_pin(path)` hashes a file's bytes or a directory's file inventory;
files are checked before and after evaluation. The receipt must bind the exact
source and candidate package IDs, the complete pins and an explicit decision.
Wrong-candidate scores or changed code/config/heldout inputs cannot promote.
This adapter creates no grader and changes no heldout set. Its CPU tests use an
explicit fixture gate, not a production model-quality judge.

On acceptance it calls mandatory native replay/check/merge, then the evaluator,
and either stages the full candidate into `current/` or restores the full saved
package. The append-only round events bind job, update and package IDs and the
evaluation receipt. Dynamic signed discovery/serving advertisements remain a
separate post-validation handoff. The adapter intentionally supports one job,
serializes verification, caps package/upload bytes, and refuses work below 25%
free memory. It binds to loopback and has no public hosting mode.

The round retains `job.json` and the original `accepted-upload.bundle.gz`,
including after a verified update is rejected by the judge and rolled back.
Unverified uploads do not create an accumulating archive. The received event and
outcome bind the upload hash; the native replay event binds the update hash and
every replayed file's size/hash. These records let an independent audit recover
the actual submitted update after temporary reconstruction files are removed.
The acceptance string and replay boolean alone do not provide that evidence.

An embedding operator can select `verification_schedule="staged"` when creating
`AgentCoordinator`. This schedule is pinned into the job hash. The upload route
only reconstructs and validates the update, retains `staged-upload.bundle.gz`
and `pending.json`, and responds exactly `staged (unverified)`. It performs no
native training replay, merge or evaluation; current package bytes remain
unchanged. Status reports pending verification and never counts it as verified.
One pending upload blocks further jobs or uploads for that round.

After the browser process exits and the resource owner grants a separate native
verification lease, the embedding operator calls `coordinator.verify_staged()`.
This is a private Python entry point, with no HTTP route or automatic scheduler.
It rechecks the pinned pending record, upload, reconstructed update, package,
job, executable and frozen evaluator inputs, then executes the existing native
replay/merge/judge path. The external operator remains responsible for ensuring
exclusive execution; the method does not acquire or prove that lease itself.
Insufficient free memory leaves the update pending for a later attempt. A changed
handoff or failed verification restores the saved package and terminates that
round without promotion. This in-process handoff is not a restart/recovery API;
the trusted pending pin lives in the coordinator instance.

`headless_worker.js --agent-opt-in --stage-only --require-gpu-work` explicitly
permits that exact staged reply only when observed training dispatches match its
job and the reply carries the update hash. Evidence records it under
`submitted_gpu_jobs`, leaves `verified_gpu_jobs` empty and reports
`native_verification_pending=true`. Subsequent native verification evidence must
be joined by the same job, update and upload hashes. Without `--stage-only`, a
staged reply fails the normal verified-result gate. The schedule does not extend
the supported full-v1 training-state ABI to latent recurrence.

The actual staged backend check is recorded in
`docs/verification/agent_browser_staged_20261108.json`, with exact tested runner
and resource-guard source artifacts beside it. Chrome recorded 116 training
dispatches on the tiny V8/D8 fixture, submitted it as unverified, and exited
before native verification started. Replay matched every mutable byte; the
deliberately rejecting fixture evaluator restored the complete saved package.
That receipt establishes this handoff on the browser backend, not admission or
quality of the full joint model.

When `--web` is supplied, browser JS/Wasm (and optional external WGSL) bytes are
served only when they match `browser_js_sha256`, `browser_wasm_sha256`, and
`browser_kernels_sha256` replay pins respectively. The worker records GPU dispatch
counter deltas *after initialization/self-tests* and ties them to the exact job.
`headless_worker.js --agent-opt-in --require-gpu-work` requires a positive training
dispatch counter plus a matching job/update hash and verified native result.
Adapter availability, requested backend and startup self-tests cannot satisfy it.
Raw browser observations can be written through `--evidence`; no full-model or
learned-coordination certificate is manufactured by the client or server.

## Scheduled browser backend check

Do not execute this recipe until the root/main resource owner grants the phase.
The first shape is the tiny CPU-tested fixture: V8, D8, one layer/head, F2, seq4,
one training step. `TERN_DEVICE=gpu` forces the existing GPU trainer path, but the
observer must still see job-bound dispatches. If dispatches are zero, the attempt
fails the evidence gate; choose the smallest eligible shape in a subsequent
scheduled phase and disclose it. This cannot certify the full Stage1 model.

Build from this same checkout, one compiler process and a 128MB GC heap:

```
mkdir -p build/agent-web128
TERN_WASM_JOBS=1 TERN_WASM_HEAP_MB=128 uv run python -m tern.wasm examples/hybrid_int_train.tern --web -o build/agent-web128/hybrid_int_train.js
```

On this Mac, the existing Homebrew toolchain needs per-command overrides for
the Linux defaults: `TERN_EMCC=/opt/homebrew/opt/emscripten/libexec/emcc`,
`TERN_EM_CONFIG=/opt/homebrew/opt/emscripten/libexec/.emscripten`,
`TERN_SIMDE_INCLUDE=/opt/homebrew/opt/simde/include`, and
`EMSDK_PYTHON=/opt/homebrew/opt/python@3.11/bin/python3.11`. Use `TERN_NO_GPU=1`
while building. No system configuration change is required. The recorded build
used Emscripten6.0.13 and SIMDe0.8.2; its JS/Wasm hashes must be pinned when
creating the donor package. A successful build is not browser execution evidence.

For a fixture-only same-host backend check, start the following bounded server.
The fixture evaluator is deliberately rejecting: this observes real browser
learning/replay and bit-exact rollback without claiming model-quality promotion.
Its code, entrypoint, dependency/config and heldout fixtures are pinned by the
same helper used in the CPU lifecycle tests. Native binaries use a private output
directory; no shared main-thread trainer binary is overwritten.

```python
# Run with TERN_NO_GPU=1 uv run python (native coordinator/replay is CPU).
import sys
from pathlib import Path
from http.server import ThreadingHTTPServer
sys.path.insert(0, "tests")
from test_agent_donor import coordinator, reject_fixture
from crowd import llm, llm_jobs as J
from tern.compiler import build

native = Path("build/agent-browser-native")
native.mkdir(parents=True, exist_ok=True)
tools = {}
for name, source in (("trainer", J.TRAINER_SRC), ("tool", J.TOOL_SRC)):
    tools[name] = native / name
    build(source.read_text(), str(tools[name]), source)
co = coordinator(Path("build/agent-browser-fixture"), tools, reject_fixture,
                 web=Path("build/agent-web128"))
print("PACKAGE_ID=" + co.package_id, flush=True)
ThreadingHTTPServer(("127.0.0.1", 8771), llm.make_handler(co)).serve_forever()
```

Use the printed package ID, a locally available Playwright module and Chrome:

```
NODE_PATH=/path/to/existing/node_modules node crowd/headless_worker.js http://127.0.0.1:8771 same-host-browser --agent-opt-in --package-id PACKAGE_ID --require-gpu-work --jobs 1 --threads 1 --timeout 120 --evidence build/agent-browser-observation.json
```

Expected budget: one browser/trainer job, one CPU replay, tiny checkpoint/graph
assets, 128MB collector heap, initial Wasm memory64MB, two-renderer limit and one
training thread. Reserve up to 2GB resident for browser/GPU/native overhead and
120s for the observation (one-time build separately, about 1–2GB working memory
as a conservative estimate). Measure actual memory and stop if free memory drops
below 25%; these are estimates, not measured browser results. No browser build,
dispatch or WebGPU evidence is claimed by the CPU tests.

## Selective growth gate

Use existing `grow.core.grow` only for a selected specialist and carry the full
protected package envelope into the candidate. `validate_growth(source,
candidate, tokens)` checks protected circuit/schema/token/descriptor equality,
versioned capabilities, replay/judge pins, vocabulary and model semantics, and
unchanged unknown config fields. Config shape and attention window layout may
change through supported growth. Source and candidate must have exactly matching
initial integer word logits and, for grouped models, group scores on the supplied
probes through both `grow.core` forward and the independent incremental decoder.
Preserving word logits alone does not preserve the joint token probabilities:
a correctly rehashed change to `grp.npy` must also be rejected. Missing actor metadata fails even when
the candidate's own manifest has been recomputed correctly.

The returned receipt binds both package IDs and probe hash; it explicitly says
`capacity_benefit_measured=False`. Probes are finite evidence, not a proof over all
inputs. Continue learning only after this validation and the appropriate root
evaluation gate. The tiny tests exercise depth, FFN, residual/head and combined
growth and confirm that learning can continue; full combined-model growth is
still pending a scheduled resource slot.

A capacity decision must compare the grown specialist with further training of
its unchanged parent at matched training tokens/steps, source curriculum, seed
and fixed judge/evaluation pins. Record both before/after scores, parameter and
optimizer counts, memory, throughput, tokens and wall time; preserve retention
and exact skill gates. Resource efficiency and seed variation must be reported,
not hidden behind one favorable score. No automatic growth of every specialist,
automatic judge modification or full-model benefit is claimed by this contract.

## Validation

```
TERN_NO_GPU=1 uv run pytest -n0 -q tests/test_agent_package.py tests/test_agent_donor.py tests/test_tfs_checkpoint.py::test_native_metadata_survives_training_checkpoint tests/test_crowd_llm.py::test_end_to_end_full
```

The suite includes full-package byte rollback, artifact tamper and metadata loss,
wrong role assignment, two-hop borrowed assets, schema/version/cycle rejection,
tokenizer slash values, split/force-mask/receipt/consent checks, cross-language
contract hashing, tiny actual native replay/merge and malicious replay rejection.
A [tiny real browser round](verification/agent_browser_backend_20261108.json)
separately exercised 116 WebGPU training dispatches, exact native replay, merge
and fixture-judge rejection with exact rollback. The combined checkpoint's
complete skill/actor lifecycle, joint base/latent donation, pinned quality-judge
promotion and matched-budget selective growth remain integration evidence gaps.
