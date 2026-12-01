# Public M5c training pilot

Target: a public HTTPS donation link that works without the owner's Mac running.
Browser donors train the existing full M5c checkpoint with skills and actors.
Remote native replay, merge and the existing per-family quality gate remain
required before promotion. A successful replay is not evidence of model improvement.

## Current deployment status

Not deployed. The previous temporary Mac-hosted link is not the new deployment.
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
It does not yet prove the new public campaign's upload, merge or family gate.
The initial attempts found a relocated-module import issue and missing SIMDe
headers; both are fixed in the Modal image. Frozen source staging prevents
ongoing checkout edits from invalidating an image build.

### Cloud persistence preparation

`cloud_artifacts.py` stores bounded files in 4 MiB content-addressed chunks,
publishing a pinned manifest only after the chunks are durable. It rejects
corrupt chunks, traversal, links and oversize inventories. Its planned Modal
Dict backend has seven-day inactivity expiration, so it is suitable for the
temporary pilot, not permanent archival storage. No public storage route or
private Dict has been deployed yet.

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

## Remaining launch gates

1. Completed: recorded full-model GPU qualification and exact result inspection.
2. Completed: first fresh Linux campaign binaries and regenerated campaign,
   replay and evaluator pins. Original Mac campaign files were not modified.
3. Deploy a durable coordinator and authenticated remote verifier. Keep uploads,
   receipts, budget exhaustion, and restart recovery durable across workers.
4. Complete a two-shard browser donation through public HTTPS, remote replay,
   one merge, and the unchanged held-out quality gate. Test interrupted uploads
   and duplicate verifier delivery without duplicate promotion.
5. Verify desktop and mobile navigation/progress/storage controls, publish the
   share link, and describe the demonstrated result accurately for Twitter.

The first full-model replay is a prerequisite, not completion of these gates.
If free compute runs out, the service must retain submissions and show that
verification is waiting; it must not charge, promote unchecked updates, or
silently fall back to the owner's Mac.
