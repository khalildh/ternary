# Public M5c training pilot

Target: a public HTTPS donation link that works without the owner's Mac running.
Browser donors train the existing full M5c checkpoint with skills and actors.
Remote native replay, merge and the existing per-family quality gate remain
required before promotion. A successful replay is not evidence of model improvement.

## Current deployment status

The service is deployed at https://khalildh--tern-m5c-public-pilot-web.us-east.modal.run.
The previous temporary Mac-hosted link is not this deployment. The first two-donor public round completed exact replay, merge and quality
validation entirely on Modal. The revised startup/progress flow also completed a second public round,
including an actual HTTP coordinator restart after both uploads.
On December 1, 2026, the signed-in Modal workspace showed $30 in free credits
and its net spend limit was set to $0. The full-model qualification passed as
`ap-cJHYvJJJn9Ih0CZJD6DfFl` on a Tesla T4. No persistent
Modal volume was created (volume storage is excluded from its spend cap).
The local resumable launch record is `build/public-gpu-pilot/launch.json`.

Sites hosting cannot directly execute the current Python coordinator or native
CUDA verifier: its server runtime is a Cloudflare Worker. Keep the native
verification path on a GPU host rather than substituting a static showcase.

## First qualification

`scripts/webgpu_train/modal_qualification.py prepare` copies the inputs from an
existing recorded native training command. It checks the browser reference
against that recorded native checkpoint, then pins all input files and expected
native outputs. This includes actor/tool/configuration companions as well as the
435 files in the browser comparison. Local preparation performs no training.

Example, from a checkout with the original qualification artifacts available:

```sh
python -m scripts.webgpu_train.modal_qualification prepare \
  /absolute/native-reference-guard/command.json \
  /absolute/browser-reference \
  /absolute/fresh-qualification-bundle
```

After confirming free credits and configuring the workspace's net spend limit
to zero, run the hash printed by `prepare`:

```sh
TERN_MODAL_BUNDLE=/absolute/fresh-qualification-bundle modal run \
  scripts/webgpu_train/modal_gpu.py \
  --manifest-sha256 PREPARED_MANIFEST_SHA256 \
  --output /absolute/modal-qualification-result.json
```

The remote T4 worker compiles Tern's NVIDIA backend for the actual GPU, runs the
full recorded training job, and requires both CUDA launch evidence and exact
output hashes. It has one container, no automatic retries, a 35-minute function
timeout, a 20-minute training limit, 32 GiB requested RAM, a 20 GiB child RSS cap,
and the existing 25% free-memory floor. Compilation and logs are remote too.
The result includes failures; a mismatch never authorizes deployment/promotion.

### Observed remote result (December 1)

The recorded batch-one, 313-token full M5c update and validation completed on
CUDA with 2,976 logged GPU launches. All 435 browser-reference files and six
additional schema/configuration files matched byte-for-byte. The remaining
`native_bundle.json` embeds an absolute path: its exact checkpoint → run →
pinned-input-state reference chain was verified instead of comparing a Mac
path with a Linux path. Tensor or optimizer mismatches are never exempted.

The final run took 16.69 seconds inside the native resource guard, with a
3,816,820 KiB observed peak process-group RSS and no guard stop or surviving
owned processes. Including compilation, it took 72.38 seconds. The trainer
reported loss 3.250449209502249 and validation loss 2.0461861746651784,
matching the recorded reference. See `public_gpu_qualification.json`.

This proves one recorded full-model training replay on a remote NVIDIA GPU.
The separate public-round evidence below covers upload, merge and the family gate.
The initial attempts found a relocated-module import issue and missing SIMDe
headers; both are fixed in the Modal image. Frozen source staging prevents
ongoing checkout edits from invalidating an image build.

### Cloud persistence preparation

`cloud_artifacts.py` stores bounded files in 4 MiB content-addressed chunks,
publishing a pinned manifest only after the chunks are durable. It rejects
corrupt chunks, traversal, links and oversize inventories. Its private Modal
Dict backend has seven-day inactivity expiration, so it is suitable for the
temporary pilot, not permanent archival storage. There is no public storage route. A private Dict stores the journal, upload
chunks and verifier receipts; no persistent Volume is used.

`cloud_receiver.py` snapshots explicit receiver fields and acknowledged upload
chunks without pickle. Recovery rechecks package, executable, evaluator, job
and spool hashes. These transport tests are CPU fixtures, separate from the
full-model CUDA evidence above.

`cloud_campaign.py` stages the current campaign's learned weights, original
teacher binding, heldout arrays and mobile browser build. It rebuilds the two
native executables on Linux, then generates new replay, evaluator, package and
campaign identities without modifying the original campaign. The gate
thresholds and training data remain unchanged.

The first Linux campaign build and its immutable validation also completed:
Modal app `ap-c9SOjJJbPUuDQX56OvkPkB`, image `im-is9XDfFbDaWksZrdKfjWVl`,
campaign `266d8bbc8ea024e762e5178b7dbf0165ea402345f97d972f496e03bacf6384b1`.
It contains 1,528 package files totaling 3,610,740,437 bytes (before download
compression). Its curriculum and heldout hashes match the source campaign.
This image predates integration of the cloud receiver and is a build proof,
not a public donation endpoint.

Linux guards observe `/proc/meminfo` and visible cgroup v1/v2 limits, including
ancestor limits, rather than assuming that the host's total RAM is available to
the container. Invalid readings fail closed. The macOS pressure check is retained.

## Launch validation

1. Completed: recorded full-model GPU qualification and exact result inspection.
2. Completed: first fresh Linux campaign binaries and regenerated campaign,
   replay and evaluator pins. Original Mac campaign files were not modified.
3. Completed: durable coordinator and authenticated remote verifier. Keep uploads,
   receipts, budget exhaustion, and restart recovery durable across workers.
4. Completed: a two-shard browser donation through public HTTPS, remote replay,
   one merge, and the unchanged held-out quality gate. Test interrupted uploads
   and duplicate verifier delivery without duplicate promotion.
5. Completed: final Chrome donation flow, progress/ETA, internal navigation,
   durable restart and public completed-round history. The portable mobile
   trainer is retained, but this new cloud endpoint was not tested on a physical
   phone during this launch. Do not claim universal phone compatibility.

The first full-model replay is a prerequisite, not completion of these gates.
If free compute runs out, the service must retain submissions and show that
verification is waiting; it must not charge, promote unchecked updates, or
silently fall back to the owner's Mac.

## Public service and operation

`modal_public.py` deploys one CPU HTTP receiver and one private T4 verifier.
The receiver acknowledges job/upload mutations only after saving a pinned
transport snapshot. It closes on persistence failure. The verifier accepts
only an authenticated private request pin, atomically claims it, and runs the
existing `verify_shared` replay/merge/gate under the native resource guard.
Only the verifier can publish receipts or candidate checkpoint artifacts.
The public routes cannot submit verification decisions or promote a model.

The initial eight-round, twelve-attempt and three-day campaign cutoffs were
removed at the owner's request on December 1. Training is ongoing, subject to
available free credits; the paid-spend cap remains zero. Per-job expiry,
resource guards, replay checks and quality gates still apply.
A failed or unavailable verifier retains the submissions and does not
fallback to the owner's Mac. Dict artifacts expire after seven inactive
days; this is a short-lived pilot, not permanent checkpoint archival.

Freeze source before building: model inputs and the compiler/evaluator
dependencies are pinned. Deploy from the frozen directory using the same
`TERN_MODAL_SOURCE`, `TERN_MODAL_CAMPAIGN_INPUTS`, and
`TERN_MODAL_CAMPAIGN_PIN` variables as `modal_campaign.py`. Stop the old
HTTP deployment before replacing it; overlapping writers are unsupported.

A code rebuild creates new campaign/package identities even if learned
weights are unchanged. `model_content_pin` compares all model content and
runtime metadata independently of replay/evaluator identities.
`rebind_idle_journal` permits an operator to retain completed history only
when no jobs, verification, or promoted checkpoint are pending and all
model bytes, curriculum, heldout data and quality policy are unchanged.
Archive the original journal before applying it. Never use it to discard
a promoted checkpoint or active submissions.

Round preparation happens in a background thread; status and waiting-job
responses remain responsive while model files are checked and downloads are
built. The download response carries `X-Tern-Body-Bytes`, letting browser
progress retain percentages and ETA when a reverse proxy changes standard
HTTP length headers. Internal dashboard navigation preserves the training
worker. Completed-round rows distinguish exact replay from quality approval.

## First public round (December 1)

Two Chrome WebGPU clients on one Mac each completed nine updates through the
public HTTPS endpoint. Both uploaded their updates. The private Modal T4
verifier matched all 435 mutable files from each client exactly, merged once,
and evaluated the unchanged eleven-family heldout gate. There were 146,881
CUDA kernel launches across two training replays and 22 evaluations. The
guard finished successfully in 719.54 seconds, peaking at 3,904,416 KiB
process-group RSS, with no guard stop or surviving owned process. No replay
or quality evaluation ran on the donor Mac. See `public_gpu_round.json`.

The mean family loss improved from 3.088648 to 3.041219 nats/token, but
`dictionary_varied` and `language.replay` regressed. The gate rejected the
candidate and retained the previous checkpoint. This demonstrates the
training/verification service; it does not demonstrate an approved model
improvement or a generated tool-chain success rate.

After verification, the old deployment was stopped. A checked journal rebind
preserved round 0, all receipts, the unchanged model contents and the original
pilot limits across the UI/receiver update. The public dashboard displays
round 1 separately from completed round 0. Model content pin:
`f18c409b6b5826bdf5bc6125f1b3db963265e9bbce702d1c3f9b28e5ff009dd4`.

For presentation-only HTML changes, `TERN_MODAL_CAMPAIGN_IMAGE` can reference
the already pinned campaign image. The allowlist overlays `public.html`,
`llm.html`, and `train_llm.html` in `crowd/static`. The deployment entrypoint
serves the landing HTML at `/`; all other routes keep the qualified handler.
This does not rebuild or replace binaries, Python service code, external
trainer JS/Wasm, model files or gate inputs, and does not change campaign identity.
Preserve the existing inline training logic when editing presentation HTML.

## Final deployment round and restart

The final deployment completed another two-donor round with 435 exact output
files per donor, 145,468 CUDA launches, and all eleven quality families. The
native guard completed in 716.25 seconds with no stop or remaining child
process. Average family loss changed from 3.088648 to
3.024332; `language.replay` regressed, so the candidate was not
promoted. The site advanced to round 2 with two verified historical rounds
and the unchanged active model. See `public_gpu_final_round.json`.

During this final test, the CPU coordinator was stopped after both uploads
were durably acknowledged. Its replacement restored the submissions, prior
round history and same private verification call; the GPU worker continued
independently. No duplicate verification or promotion occurred.
`public_gpu_restart.json` records the observed identities. This live test
covers post-upload restart; the partial-upload recovery test uses a CPU fixture.

Both final browser clients saw preparation updates throughout the 121.73-second
job setup, completed downloads with percentages and time estimates, trained
nine steps, uploaded, and stopped automatically. Seventeen focused tests cover
transport persistence/recovery, guarded result admission, preserved history
and responsive preparation. Download-stream checks cover proxy-encoded lengths
and corrupt manifests in memory and browser-storage modes.

Deployment: `ap-9vpzceeEmsdaympKqNRdP9`, campaign image
`im-KnJ2TAPItCjvWd0XDBaGSS`, dashboard overlay image
`im-sLVOQNYaan09Z0FvIWochd`. The paid-spend cap remains zero; no persistent
Modal Volume was created. The two donor pairs were Chrome tabs on one Mac,
not four independent hardware devices.

The campaign-limit change preserves model contents and completed-round history.
Old journals may contain an obsolete campaign `expires_at`; admission no longer
consults it. Job-level expiry still prevents stale assignments from being reused.

### Ongoing deployment (December 1 follow-up)

At the owner's request, round-count, campaign-age and attempt-count cutoffs
are removed. The public API reports `rounds: ongoing`, `done: false`, round 2
and both completed verification receipts. The obsolete campaign expiry was
removed from the live journal, whose previous version was archived. Model
contents, curriculum and quality policy remain unchanged. The $0 paid-spend
cap was not modified.

Active deployment: `ap-oVncL3jpQTIIBNy6cgt4qA`, image
`im-FEztVWSj0BE4ruSboJzROz`, campaign
`25fcf9f8d0df7aa429c10ccc850fec6655b70a8a08707492c7ffddfaf963c929`.
Twenty focused tests pass, including job admission past the former cutoffs
and recovery of reused artifact chunks after an eight-day simulated idle
period. In-process chunk deduplication now refreshes hourly so a long-lived
receiver does not permanently assume old store entries still exist.

### Public site design

The landing page, network dashboard and contribution workspace share a light
visual identity with a copper accent, a static SVG triadic illustration,
responsive typography and accessible focus states. No external font, animation
framework or extra GPU rendering is loaded. Landing counters come from the
campaign API; unavailable status clears the counters instead of inventing data.
The page distinguishes verification from checkpoint approval and states device
requirements before contribution.

The training header uses the existing persistent information-view shell, so
network navigation does not recreate a training worker. Existing inline trainer
and dashboard scripts were verified unchanged; navigation is a separate script.
Browser checks covered desktop and 390px layouts, live status, contribution
links and local fixture progress surviving a round trip to the dashboard with
exactly one worker. The fixture used no real training or public job assignment.
Twenty-four backend tests and download integrity/progress checks passed. This
is presentation validation, not a new physical-iPhone training qualification.

The redesign is deployed on the same public URL. Its presentation image is
`im-z0Imf3Vz31LW4sMah03og8`, based on the qualified ongoing campaign image
`im-FEztVWSj0BE4ruSboJzROz`. Post-deployment checks confirmed the same package
identity, round 2, two verified rounds, zero promotions, and byte-equivalent
JSON for both completed-round records. The $0 spend policy was not changed.


## December 3: selected configuration and first approved public round

The full-model Mac Metal study selected 40 updates per donor, the original
learning rate, and 1:1 skill/language replay after adding separately generated
SHA coverage. Shorter rounds still regressed some families; a second 160-update
round also regressed. Two consecutive 40-update native rounds passed all eleven
families without weakening the gate. See [the configuration study](webgpu_launch_tuning.md).

Two concurrent Mac WebGPU donors then completed the exact public round 2 jobs,
using final candidate browser assets through a local diagnostic proxy. Actual
jobs, data, uploads, replay, merge, and evaluation used the cloud service. Both
40-update donors finished, with approximately 15 minutes of trainer time each.
Their actual uploads matched all **435 mutable files per donor** under native
T4 replay. The merged checkpoint passed all eleven heldout families: mean
family loss fell **16.496%**, from **3.088648 to 2.579137 nats/token**. Cloud
verification recorded 276,520 CUDA launches and an 843.7-second guarded run.
These are teacher-forced losses, not generated tool-use success rates.

The browser fix pages compact embedding gradients to OPFS during layer
backward and releases them after embedding update. The 768 MiB heap limit is
unchanged; the website requests 4 GB of available browser storage for scratch
files. Earlier heap-fragmentation failures and the insufficient saturation-only
fix remain in [the browser report](reports/webgpu_launch_browser_20261203.json).
No physical iPhone was retested with this final build.

The approved 3.6 GB checkpoint was durably saved. An idle runtime metadata
upgrade preserved all **1,528 checkpoint files** byte-for-byte, all three round
records, and the approved model. It changed only the authenticated execution
and evaluator identities. The two earlier quality rejections remain visible.
The final qualified image is `im-OjhByLLY1rfpMrRIVjPc28`; the public HTML overlay
is `im-FI9I2o7uL4rumTbjIWJCCO`. Startup allows ten minutes to restore a complete
approved checkpoint. The paid-spend cap, ongoing-round policy, and seven-day
inactive artifact retention are unchanged.

The new public container restored the approved checkpoint in **216.88 seconds**,
then reported round 3 ready, three verified rounds, and one promotion. Served
JS/Wasm hashes matched the qualified build and the paging glue matched the
source byte-for-byte. The live dashboard showed the approved round separately
from the two earlier rejections. The runtime upgrade’s dry run also caught and
fixed remote environment setup and operational-journal float hashing before
any mutation; the subsequent commit and readback succeeded.

The next two donor jobs were prepared from the promoted checkpoint and reported
ready with no assigned workers. No additional donation was started to obtain
this readiness check.

## December 7 startup recovery

The HTTP receiver now opens its port before restoring cloud state. The public
homepage, dashboard and training UI remain available while `/api/campaign`
reports recovery progress. `/healthz` distinguishes HTTP readiness from a
constructed training service. Jobs receive wait replies during recovery;
uploads receive 503 and are never acknowledged before durable state is ready.

The HTTP-only `cloud_restore.py` adapter restores up to eight files concurrently,
using at most one 4 MiB chunk per worker and retaining manifest, chunk and whole-file
hash checks. `cloud_serving.py` subclasses the frozen coordinator for construction
and lease recovery. The existing `cloud_service.py`, `cloud_artifacts.py`, trainer,
model and verifier files remain unchanged: they are in the qualified dependency
inventory. The private verifier continues using its original qualified image.

When a partial round's unfinished shard expires, the receiver archives the old
snapshot and issues a new contract for that shard with the same model, dataset,
steps, sequence length, seed and optimizer settings. Already admitted submissions
retain their original contract and provenance. Their expired admission deadline
does not invalidate replay at the recorded admission time. No quality gate is
relaxed and no submitted update is discarded to reopen training.

Deploy from the recovery checkout using the qualified image:

```sh
TERN_MODAL_CAMPAIGN_IMAGE=QUALIFIED_IMAGE_ID \
TERN_MODAL_SOURCE="$PWD" TERN_MODAL_SERVING_SOURCE="$PWD" \
modal deploy scripts/webgpu_train/modal_public.py
```

Back up the cloud journal and stop the previous deployment with `modal app stop
APP_ID --yes` before deploying; the receiver still has exactly one writer.
The recovery overlay does not change the $0 net paid spend cap or add a Volume.

The December 7 live recovery reopened the existing public domain and retained
the approved checkpoint and the first donor's admitted upload. The renewed
second contract preserved the dataset, curriculum, seed, optimizer options and
all replay/evaluation pins. A real WebGPU browser then completed all 40 updates
in 682.9 seconds and durably submitted 181,785,223 bytes through the public
domain. Its temporary browser files were removed after completion. The cloud
verifier replayed both submissions exactly (435 files per donor), merged them
and approved the candidate under the unchanged gate. Mean held-out family loss
fell from 2.579137 to 2.265187 (12.173%); no family failed its regression limit.
The guarded verification finished in 841.68 seconds with 264,208 GPU kernel
launches. The checkpoint was durably saved, activated, and round 4 reopened.
The public dashboard showed completed round 3 separately from ready round 4.
These are held-out teacher-forced losses, not generated tool-use success rates.
See [the recovery evidence](reports/public_startup_recovery_20261207.json).

Validation: 26 focused Python tests and four native CPU receiver/replay tests
passed. The live browser test is separate full-model evidence; no physical phone
was rerun for this recovery.
