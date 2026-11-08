# Protected agent packages and donor jobs (provisional v1)

`crowd/agent_package.py` is a host boundary around the existing crowd pipeline,
not another trainer or merger. The model job is `hybrid_int_train.tern`; job
windows, format checks and λ/master-space merging are `crowd_llm_tool.tern` via
`crowd.llm_jobs`. JSON manifests, filesystem materialization, NumPy checkpoint
format inspection and process invocation live beside the existing Python crowd
coordinator. No judge, grader or heldout set is changed here.

This contract is provisional until the combined skill/actor model's checkpoint,
runtime and ABI are frozen. The tests use tiny CPU fixtures, a real tiny native
CPU donor/replay/merge, and browser-compatible JavaScript executed in Node.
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
| `capabilities` | Versioned ABI, interfaces and advertisements; `abi_version` required |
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

`prepare_job_data(tool, curriculum, out, *, steps, seq, seed)` serializes through
the existing SFT writer and calls native `crowd_llm_tool jobdata`. Original
train/valid masks follow their selected windows. The selected curriculum and
receipts are included as `curriculum.json`; its hash binds the job to the token
selection. The existing SFT writer currently rejects IDs above 65535; this path
fails explicitly instead of truncating them. The native job windows themselves
use uint32 and a checked `meta.json`.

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
6. Before promotion, checkpoint-dependent capability descriptor pins and signed
   advertisements must be reverified/rebound to the candidate. Static ABI,
   token IDs, circuit graphs and actor interfaces stay protected. A descriptor
   pinned to the old checkpoint cannot certify the new learned state. Root/main
   chooses and records version promotion or rejection.
7. `snapshot(package_dir, destination)` creates an independently copied rollback
   point. `restore(saved, destination, expected_id=...)` validates the saved
   package before replacing the candidate through a staged directory rename.
   It restores the entire package and manifest byte for byte, including omitted
   or changed schemas and removal of unexpected candidate files. Callers serialize
   serving/promotion around replacement; this is not a concurrent serving switch.

`crowd/static/agent_package.js` provides the matching browser-compatible
`checkPackage`, `validateJob` and `validateUpdate` preflights over file-byte Maps.
It requires explicit opt-in and trusted expected IDs. It does not start training,
grant consent, or produce WebGPU certification. Integrating it with live donor
delivery is a separate scheduled phase; legacy crowd routes do not silently
become protected-agent routes by loading this module.

## Selective growth gate

Use existing `grow.core.grow` only for a selected specialist and carry the full
protected package envelope into the candidate. `validate_growth(source,
candidate, tokens)` checks protected circuit/schema/token/descriptor equality,
versioned capabilities, replay/judge pins, vocabulary and model semantics, and
unchanged unknown config fields. Config shape and attention window layout may
change through supported growth. Source and candidate must have exactly matching
initial integer logits on the supplied probes through both `grow.core` forward
and the independent incremental decoder. Missing actor metadata fails even when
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
TERN_NO_GPU=1 uv run pytest -n0 -q tests/test_agent_package.py
```

The suite includes full-package byte rollback, artifact tamper and metadata loss,
wrong role assignment, two-hop borrowed assets, schema/version/cycle rejection,
tokenizer slash values, split/force-mask/receipt/consent checks, cross-language
contract hashing, tiny actual native replay/merge and malicious replay rejection.
Live browser donation, the combined checkpoint's complete skill/actor lifecycle,
pinned-judge promotion and matched-budget selective growth remain explicit
integration evidence gaps.
