# M5c browser training qualification

Mobile status: the [memory32/Asyncify compatibility build](m5c_webgpu_mobile.md)
passes full-model numerical parity on desktop. It is not yet qualified on iPhone
or deployed to the public campaign below.

The public volunteer launch requested on 2026-11-27 is **qualified and live at the recorded launch check**. The
rebuilt full M5c package completed a real browser donation, native replay,
merge and pinned heldout evaluation, including a complete cycle through public
HTTPS. A longer 314-token whole-example cycle also passed, and a mixed
workflow/actor/language curriculum is materialized. A continuing public round
has passed native replay and the frozen promotion gate correctly rejected its
language regression. Restart and partial-upload lease recovery also passed.
The revised candidate passed all 11 heldout families and was promoted. The
continuing service runs from a relocated deployment copy; the complete transfer
archive and startup checks are recorded below.
The initial numerical probe below is separate from
[the complete local cycle](verification/m5c_webgpu_donor_cycle_20261127.json) and
[the public HTTPS cycle](verification/m5c_webgpu_public_cycle_20261127.json).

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

## Initial binding and curriculum failures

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

## Launch qualification coverage

1. **Done:** materialize a separately identified M5c training package with the
   current Session2 and actor bindings and exact protected-asset inventory.
2. **Done for local and public HTTPS qualification cycles:** admit its ordinary training state
   through the browser donor contract, serializer and native replay, preserving
   the binding after an update.
3. **Done for transcript training:** 2,624 compatible examples with forced outputs
   masked, whole-context sampling and language replay. Generated behavioral
   evaluation remains separate from the frozen heldout loss gate.
4. **Done:** the actual volunteer page, chunk upload, exact native replay and
   candidate evaluation ran through HTTPS. Continuing rounds, checkpoint
   promotion, service restart and partial-upload lease recovery passed.

Original M5c has no attached latent module. This probe does not add or train
`reason_more`; that feature requires its own compatible profile and data.

## Rebuilt package and real donor integration

The current package has now been rebuilt under the separately identified
`tern-agent-session2-package-v1` / `integer-hybrid-session2-full-v1` profile.
It contains 1,528 files (3,607,860,658 bytes), including the current Session2,
Calls, binding adapter, canonical filesystem, raw skill sources and newly
compiled ABI3 actor controls. All 127 learned and 308 optimizer tensors are
byte-identical to the starting M5c checkpoint. Relocation verification passed.
The source schema and export hashes are retained as provenance; stale runtime
pointers are replaced with protected relative paths and independently checked
asset identities. This is a training binding, not a serving qualification.

The browser downloads the numerical state and authenticated runtime
declarations: 455 files, 1,067,645,936 bytes. Fixed runtime operands remain in
the coordinator's fully verified package. The browser does not execute those
circuits during transcript training, and its reduced training view does not
claim to have independently read every fixed operand byte.

`crowd_llm_tool jobcontexts` samples complete conversations from explicit
boundaries, rejects contexts too large for the chosen bucket, and pads only
with zero-loss positions. It never cuts a tool request away from its response.
Compiled and interpreter outputs match. The coordinator can pin native Metal
replay in the job contract, then perform it after Chrome has closed.

The first actual donor-page attempt was stopped below 25% free memory. A retry
completed WebGPU training and staged a 146,624,336-byte update. All mutable
tensor hashes matched native replay, but the subsequent native checker exposed
a missing protected `E.tset.txt` in the deliberately mutable-only upload.
The verifier now checks and merges the matching native replay output, which
contains the settings inherited from the pinned base. Donors still cannot
upload protected settings. A real ternary-embedding regression test covers this
path. The focused suite passed 87 tests; the complete pre-merge suite was not run.

After that fix, the complete local cycle passed. The real browser consent page
performed 1,074 training GPU dispatches, uploaded 146,624,482 bytes, and closed
before native Metal replay. All 435 mutable tensor files matched exactly.
The candidate retained the complete protected inventory. Training loss was
4.600275039672852 and donor-validation loss 4.301837921142578. A separate native
holdout evaluation measured 5.301082611083984 for the base and 5.203304290771484
for the merged candidate. This is one short calculator example per split,
not evidence of broad learning. The pinned qualification judge deliberately
rejected promotion, and rollback restored the original package. The browser
trainer interval was 10.42 seconds including load, train, validation and save;
the guarded complete process took 132.6 seconds including coordinator setup,
download, upload, replay, merge and evaluation. These are not throughput claims.

Reproducible qualification helpers:

- `scripts/rebuild_m5c_actor_controls.py` compiles the current actor controls.
- `python -m crowd.agent_session2` builds or verifies the explicit bound package.
- `python -m scripts.webgpu_train.prepare_cycle` verifies fresh teacher traces
  against the exported circuits and prepares a small transport experiment.
- `python -m scripts.webgpu_train.donor_cycle` uses the real consent page,
  closes Chrome, and performs native replay, merge and pinned heldout evaluation.
- `python -m scripts.webgpu_train.actor_conformance` stages/checks supplied
  spawn/wait/answer actions with the existing full-model native runner.

The cycle's loss judge deliberately rejects promotion: its tiny calculator
holdout is not an actor, all-skills or language-retention benchmark. It must not
be substituted for the public campaign's curriculum or promotion policy.

The rebuilt actor controls also passed a separate full-M5c native Metal
conformance run: 24 supplied actions, two participating actors and one completed
calculator call. Spawn, wait, child answer, parent resumption, forced result,
final arenas, positions, authority and call ledger matched the independent
fixture. Every captured control, gate, authority and mask transition matched
its compiled source graph. The process exited successfully in 6.0 guarded
seconds. This verifies this integration path, not learned coordination or all
actor operations. No latent module or external provider was enabled. See
[the actor receipt](verification/m5c_actor_conformance_20261127.json).

## Website transfer preparation

The model/runtime package is self-contained and relocation-checked. A website
deployment must transfer that package, the approved curriculum and heldout data,
the pinned evaluator and dependencies, browser JS/WASM, coordinator source, and
native trainer/merger binaries. The current native binaries target Apple Silicon;
another server architecture needs rebuilt binaries and a new exact-replay
qualification. Keep round directories and receipts on persistent storage.

Serve the volunteer page, workers and WASM from one HTTPS origin, preserving
`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`. The coordinator binds to loopback;
a reverse proxy or tunnel supplies HTTPS. The user's requested temporary Mac
hosting is authorized; `cloudflared` is installed, but no public tunnel is live.

The update exceeds Cloudflare's documented 100 MB Free/Pro request limit.
The transport now uses bounded 8 MiB chunk uploads, with an upload ticket,
per-chunk hashes, idempotent retries, full reassembly hash and the existing
exact replay checks. Each request remains below that limit. See
[Cloudflare's upload-limit documentation](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/4xx-client-error/error-413/).
The existing one-round qualification coordinator still needs campaign lifecycle,
lease recovery and the broader actor/skill curriculum before it is a useful
public volunteer campaign. These remain work items, not completed deployment.

## Public HTTPS cycle and bounded readback

Three earlier HTTPS attempts were terminal: two stopped at the memory floor,
and one failed during temporary-domain DNS readiness. The runner now retries
page readiness within a bounded interval. Changing GC/residency settings alone
did not solve the memory peak.

`tern/wasm_webgpu.js` previously allocated readback staging for every dirty
tensor at once. It now packs their copies into one reusable staging buffer,
64 MiB by default, splitting individual large tensors across waves. Kernel
math, host byte layout and numerical updates are unchanged. Scratch buffers
are released or pooled after queued kernels finish, before data readback.
The interpreter-differential batch test also forces a 32-byte budget, covering
multi-wave tensors, odd-offset views, host read/write barriers, packed bindings
and resident/non-resident batches.

The rebuilt trainer then completed the actual consent-page cycle through a
Cloudflare temporary HTTPS tunnel. Download was 468.9 MB in 100.6 seconds.
Training and validation completed with the same losses as the local cycle:
4.600275039672852 and 4.301837921142578. It executed 1,074 training dispatches,
using 61 data-readback waves with a 67,108,864-byte staging peak. This peak is
only staging memory, not the model's total memory footprint.

The 146,624,458-byte update arrived in 18 chunks. Chrome closed before native
replay. All 435 learned/optimizer tensors matched native Metal replay exactly;
the full-update SHA-256 remained
`87fa6c1052e742579230d451a3d9e686f581ee6eb8df8524ed253ede5838d78b`.
All 1,093 protected file entries remained unchanged in the merged candidate.
Heldout loss was again 5.301082611083984 → 5.203304290771484. The pinned
qualification judge deliberately rolled back this one-example update.

The guarded process exited 0 in 302.1 seconds, with minimum free memory 32%,
peak process-tree RSS 5,546,624 KiB, and no leftover owned processes. RSS excludes
some shared/device memory; the free-memory floor is the separate system guard.
This demonstrates this full-model short-context public transport path, not
longer-context memory qualification, broad skill learning or campaign readiness.
After the public run, the coordinator upload limits were tightened separately:
compressed requests are capped at 512 MiB, and expanded requests at the
mutable inventory plus 8 MiB of metadata allowance. Fixed circuits no longer
inflate the upload budget. The captured real update fits both limits.
The focused suite passed 113 tests, with one optional Node/WASM test skipped
(`TERN_CROWD_LLM_WASM` unset); the follow-up upload-budget suite passed 19.
The full pre-merge suite was not run, as requested.
The temporary qualification tunnel was closed. See
[the full receipt](verification/m5c_webgpu_public_cycle_20261127.json).

The build used `TERN_WASM_HEAP_MB=12288` and
`python -m tern.wasm examples/hybrid_int_train.tern --web -o WEB/hybrid_int_train.js`.
Create `WEB` first and configure Emscripten/SIMDe as described in `docs/wasm.md`.
`prepare_cycle --web WEB` pins the rebuilt browser artifacts. Then run the
freshly prepared experiment with:

```sh
python scripts/webgpu_train/guard.py GUARD_OUTPUT -- \
  python -m scripts.webgpu_train.donor_cycle CAMPAIGN --web WEB --chunk-mb 8 --tunnel
```

`GUARD_OUTPUT` and the experiment's round directory must be fresh. The runner
closes the test tunnel on completion; it does not leave a volunteer campaign live.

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

## Broader workflow corpus prepared

A separate workflow-compatible package now retains the exact runtime identities
used by the existing compiled-proof corpus: Session2
`f8be525ba5ed8a7d3a2ffc7458f33b0d3e0464e90ffd26d5a4e638fbed6e7f8a`,
with its corresponding Calls and binding adapter and the rebuilt actor controls.
This is the existing history-8192 runtime; numerical learned/optimizer tensors
are identical to the public-cycle base. It does not inherit that cycle's
qualification for its changed binding or longer contexts.

`scripts/webgpu_train/workflow_data.py` imported the operator-pinned proof files
only after checking their candidate/manifest hashes, exact runtime identities,
tokenizer, per-case compiled verification, masks/counts and cross-split plan
isolation. It preserves offline teacher evidence as `fixture`; these are not
model-selected successes. The importer tests passed 8 cases, including wrong
runtime/source/proof rejection, mask changes and heldout plan leakage.

The materialized corpus has 1,792 training examples (227,459 tokens, complete
contexts of 46–314 tokens), 32 validation examples and 32 heldout examples.
Heldout records are separate and absent from the donor curriculum. Four SHA
stress cases in each evaluation split have contexts above 512 tokens, up to
4,636; those need their own evaluation path and must not force ordinary short
jobs to use that window or be silently truncated.

At that point actor records and language replay remained to add. The following
section records their addition and longer-context qualification. See
[the import receipt](verification/m5c_webgpu_workflow_import_20261127.json).

## Mixed curriculum and whole-example GPU qualification

The combined corpus now contains 2,624 training examples: 1,792 workflow
examples, 320 private actor histories, and 512 language windows. It has 144
validation and 144 separate heldout records. Training totals 306,122 tokens,
143,283 supervised; the longest training context is 314 tokens. These counts
describe materialized data, not examples already trained by a public campaign.

Actors use two- and three-actor delegation, with each actor's private history
kept separate. Policy actions receive loss; copied mailbox text and forced
calculator outputs do not. All histories from one scenario stay in the same
split. Eight representative full-M5c Metal supplied-action cases (four calculator
operations at two delegation depths) passed native trace, arena, ledger, mask and
compiled-controller checks. The 192 generated scenarios use the graph/reference
fixture; the eight native checks do not certify model-selected coordination.

Language windows come from the existing next-pile corpus through native Tern
`jobdata`. Used token IDs retain identical meanings in the M5c tokenizer, original
loss masks are retained, and validation/heldout windows use disjoint halves of
the corpus validation stream. All imported examples remain fixture evidence.
See [the mixed-curriculum receipt](verification/m5c_webgpu_mixed_curriculum_20261127.json).

The first 314-token browser attempt hit the 25%-free memory floor. Adding a
mid-batch WebGPU working-set flush alone still hit it. The passing run also used
the existing exact `attn=recompute attn_chunk=32 layer_recompute=1` trainer modes.
The Python and JavaScript job validators now admit these typed, pinned options.
The GPU batch budget triggers readback/release between launches; it is not a hard
cap on a single kernel's required buffers. Actual peak device working set was
3,326,169,488 bytes with a 1 GiB flush trigger, plus separate bounded readback/pool
storage. No tokens were truncated to fit the test.

The successful local Chrome Metal cycle completed 2,976 training GPU launches,
nine memory-triggered flushes, and 84 readback waves (64 MiB maximum staging).
The trainer reported 37 tokens/s for its single training step; this is not
end-to-end campaign throughput. The complete guarded cycle took 137.26 seconds,
with at least 27% system memory free and no surviving owned processes. All 435
mutable output files matched native Metal replay exactly. Training loss was
3.2504492095, validation loss 2.0461861747; the separate diagnostic heldout loss
changed from 3.0801816073 to 3.0768033114. The pinned diagnostic judge deliberately
rolled back. This is numerical/memory evidence, not broad learning or approval
to promote a checkpoint. See [the cycle receipt](verification/m5c_webgpu_long_context_cycle_20261127.json).

The longest heldout SHA record (4,626 tokens; 226 supervised targets) subsequently
passed complete native Metal evaluation with the same recomputation options:
loss 5.5093273737, 4.39 seconds, at least 60% system memory free. This is native
evaluation, not WebGPU training at that length or model-generated SHA success.
See [the SHA evaluation receipt](verification/m5c_webgpu_long_sha_eval_20261127.json).

The subsequent continuing-campaign work is recorded below. This package does not contain the latent `reason_more` module;
the curriculum is not a claim of training every compiled component.

## Relocatable transfer payload

`scripts/webgpu_train/transfer.py` builds an immutable, externally pinned payload
with the bound package, native tools, browser JS/WASM, mixed curriculum, heldout
records, diagnostic job/evaluator and its transitive source dependencies.
Dependencies use logical `source/` and `campaign/` roots; they no longer depend
on an absolute Mac checkout path. The verifier rejects content changes and
symlinks escaping dependency roots.

The prepared `build/webgpu-launch/website-transfer-m5c` payload contains 1,958
files totaling 3,648,461,880 bytes. It passed verification after relocation with
ambient `PYTHONPATH` and `TERNARY_MAIN` removed, using the copied source; a modified
file was rejected, and the restored payload passed again. Its external manifest
SHA-256 is `91a79d47548dcd62d72bba3a203fe7cabc136e9bb9d771c7e64c5a869051f014`.
See [the transfer receipt](verification/m5c_webgpu_transfer_20261127.json).

This artifact is a diagnostic deployment assembly, explicitly `campaign_ready=false`:
it does not yet contain the continuing campaign controller or a promotion-enabled
campaign configuration. It must be regenerated with those once qualified. Native
tools target Darwin arm64. The README records dependencies, the verification
command, HTTPS isolation headers, chunked-upload proxy needs and persistent-state
requirements; another server architecture requires new native replay qualification.

## Frozen campaign loss gate

`scripts/webgpu_train/campaign_judge.py` now packs complete heldout contexts by
family, preserving masks and private actor histories. Every document begins at
its own evaluation-window boundary. Padding and cross-document first-token
targets have zero loss. Long SHA contexts get their own window length; they do
not increase the actor/language windows. Native evaluation must report exactly
the expected supervised and total token counts before a score is accepted.

The initial frozen rule permits no increase in any family's mean masked loss
and requires at least 0.01% improvement in the equal-family mean. Comparisons
use integer Q16 sums and rational arithmetic. This is a conservative policy-loss
gate, not a generated actor/tool benchmark. Its entry point can supply the
existing protected coordinator's promotion receipt. The continuing campaign
below installs this same rule without loosening its thresholds.

The full diagnostic comparison evaluated all 144 heldout records in 11 families
(7,505 supervised targets) for both the original and browser-trained candidate.
It completed in 31.61 seconds, with at least 60% system memory free. The candidate
passed the macro-average improvement threshold but was rejected because
`actor.delegate.depth2`, `big_text_filesystem`, `filesystem_varied` and
`json_varied` regressed. The single-example heldout improvement above therefore
does not justify promoting this checkpoint. Language replay loss was
3.7851019739 → 3.7846657615; this is teacher-forced likelihood on these windows,
not an evaluation of generated language quality. See
[the complete gate receipt](verification/m5c_webgpu_campaign_gate_20261127.json).

The gate's window-boundary and per-family rejection tests passed. An initial
native attempt caught a missing uint32 corpus metadata file before scoring;
the corrected writer emits it explicitly, and the complete native run checked
the actual target counts for every family.


## Continuing campaign and recovery

`campaign_round.py` prepares a content-addressed campaign and serializes whole
contexts selected by the native Tern window tool. `campaign_server.py` keeps a
stable loopback front end while guarded child processes prepare and verify
successive donations. A round that passes exact replay advances the curriculum;
only a candidate accepted by the frozen family gate changes the checkpoint.
The current campaign admits one donor round at a time. Other visitors wait;
this is not a benchmark of simultaneous crowd aggregation.

The first public continuing round contained 11 updates. All 435 mutable files
matched native replay. It improved the actor and skill families, but language
loss rose from 3.7851019739 to 3.7860497830. The unchanged gate rejected it, kept
the original checkpoint and automatically prepared the next round. See
[the first-round receipt](verification/m5c_webgpu_campaign_first_round_20261127.json).
The revised schedule pairs each of nine skill/actor examples with a distinct
language window: 18 updates, alternating work and language. It uses the same
heldout examples and promotion thresholds.

The recovery qualification claimed a real HTTP job and uploaded its first
8 MiB chunk, restarted the front end, and confirmed the same assigned job
remained attached to its live guard. With the test lease shortened to 60 seconds,
the abandoned upload expired, its attempt directory was removed, and a fresh
job reused the original checkpoint and curriculum position. No unverified
checkpoint was promoted. This exercised actual processes, HTTP and filesystem
state; see [the recovery receipt](verification/m5c_webgpu_campaign_recovery_20261127.json).

The parent journals approved checkpoints and round receipts before advancing.
PID records include process birth time; stop/restart operations target only the
campaign's owned processes. Browser and native model computation run serially
on this Mac. The native guard retains the 25% free-memory floor and 16 GiB
process-tree RSS limit. Each donor lease is 30 minutes; a lost lease requeues
without advancing the curriculum. A memory-floor failure cannot promote a
checkpoint even if a child wrote an apparent success result.

### Operating and moving the campaign

Use `python -m scripts.webgpu_train.campaign_control status STATE` to inspect
owned processes and durable counters; `stop STATE` stops the front end,
guarded round and recorded tunnel. Restart `campaign_server` with the same
campaign ID and runtime directory to preserve approved state. Keep the Mac
online and the tunnel running for a temporary public link.

The final transfer builder accepts an externally pinned qualification receipt
and a runtime directory. It copies only the approved checkpoint/curriculum
cursor into `runtime-seed`, never a partial donor upload. Its payload includes
source, native tools, fixed circuits, browser trainer, curriculum and frozen
evaluator. Verify the external manifest SHA before launch. The generated
README includes exact commands, Python/NumPy dependencies, COOP/COEP headers,
8 MiB upload-chunk requirements and persistent-storage instructions.

For a website/domain move, proxy the website's HTTPS origin to this guarded
Mac backend. A different server architecture needs new native binaries and
fresh exact-replay qualification; these binaries target Darwin arm64. Stop the
old campaign before starting a copied runtime so two hosts cannot independently
advance the same campaign. Serve only the coordinator's routes, never the
payload directory itself.


## Qualified public campaign result

The revised 18-update round completed through the public HTTPS consent page on
Chrome/Metal. It performed 30,438 training GPU launches, 145 working-set flushes
and 1,103 readback waves, with a 64 MiB maximum readback staging buffer. The
trainer interval was 90.73 seconds; the guarded browser process including
setup, download and submission took 381.20 seconds. The last step reported
31 tokens/s, not end-to-end throughput. The submitted update was 212,826,359
bytes. System memory remained at least 26% free.

All 435 mutable files matched native Metal replay exactly. The unchanged gate
evaluated all 144 heldout records across 11 families and approved the candidate:
all family losses improved, including language (3.785102 → 3.775953), actor
depth 1 (5.164107 → 4.968280), and actor depth 2 (4.470790 → 4.200775).
The service durably promoted package
`4bf383167248d990b5c9ce1a7a1c963d936e3b5a0e8c66394a76e1cadbbd31ac`
and advanced to the next round. This is one teacher-forced loss result, not a
claim of improved generated conversations or learned autonomous coordination.
See [the public campaign receipt](verification/m5c_webgpu_campaign_launch_20261127.json).

The frozen campaign ID is
`f18749d0ca7ab3a49d7ff2ef1478f71718fb50d232f2372e8ba7473a37ad00e7`.
The 18 focused campaign, gate and dependency tests passed. The donor worker
also rejects unsupported CPU fallback before claiming the single campaign job;
its admission check passed a Node harness. The complete pre-merge check was
omitted at the user's instruction; the actual GPU/replay/recovery runs above
are the relevant integration evidence.


## Complete campaign transfer and live deployment

The final `build/webgpu-launch/website-campaign-m5c-v2` payload supersedes the
earlier diagnostic bundle. It is `campaign_ready=true`, contains 3,517 files
(7,286,086,686 bytes), and includes the original bound package plus the approved
checkpoint and round-1 runtime seed. Its external manifest SHA-256 is
`c116dcde2859d84504f0669c57ccd5694fc7cb368cc6f61fe11aa7e3193d3a3b`.

The directory passed full verification after relocation, using only its copied
source with ambient source-path overrides removed. A modified README was
rejected; restoration passed. The public service then started from that copied
source and prepared its next native-selected dataset while preserving the
approved checkpoint. The unused job from before cutover was requeued. A real
Chrome visit through HTTPS confirmed the ready page and rejected an explicitly
selected CPU device before it could claim a job.

The transferable archive is `build/webgpu-launch/website-campaign-m5c-v2.tar.gz`,
1,012,653,393 bytes, SHA-256
`1df54b1b6f751f85690d0fd08d99320974599412ee578aee40d344c2c14c78fd`.
The adjacent `.sha256` file and `payload/README.txt` contain integrity and
installation details. See [the final transfer receipt](verification/m5c_webgpu_campaign_transfer_20261127.json).

At verification, the temporary public link was
<https://further-derek-leadership-conservative.trycloudflare.com>.
It depends on this Mac and its tunnel remaining online. The campaign is an
experimental, serial volunteer-training pilot; browser qualification used
Chrome/Metal on the 24 GB M4 Pro, not a broad device compatibility survey.

## Selecting the storage-backed browser worker

A newly prepared campaign may select `--browser-profile portable-paged` on
`scripts.webgpu_train.campaign_round prepare`. The profile is part of the pinned
campaign configuration. Its generated training link includes `storage=1`, selects
the OPFS donor introduced in PR469, and displays its browser-storage requirement.
Existing configurations without a profile continue to select the desktop path;
unknown profiles fail validation. Changing the profile requires a new campaign
identity rather than silently changing an existing campaign's execution mode.

This selection requires the separately pinned 32-bit Asyncify paged trainer and
an actual browser qualification with that build. It does not certify a phone,
change the model, omit curriculum families, or relax native replay and the fixed
skills/actors/language promotion gate. The public campaign is not repinned by
this code change. Fourteen focused campaign, scheduling, judge, lifecycle and
profile-routing tests pass, including rejection of an unpinned profile change.
