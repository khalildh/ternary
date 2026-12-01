# Public M5c training pilot

Target: a public HTTPS donation link that works without the owner's Mac running.
Browser donors train the existing full M5c checkpoint with skills and actors.
Remote native replay, merge and the existing per-family quality gate remain
required before promotion. A successful replay is not evidence of model improvement.

## Current deployment status

Not deployed. The previous temporary Mac-hosted link is not the new deployment.
On December 1, 2026, the signed-in Modal workspace showed $30 in free credits
and its net spend limit was set to $0. The first qualification was launched as
`ap-yDCZtgIlK00TyLK3u29WWH`; its result is not yet established. No persistent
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

Linux guards observe `/proc/meminfo` and visible cgroup v1/v2 limits, including
ancestor limits, rather than assuming that the host's total RAM is available to
the container. Invalid readings fail closed. The macOS pressure check is retained.

## Remaining launch gates

1. Run the prepared full-model GPU qualification and inspect exact results.
2. Build fresh Linux campaign binaries and regenerate all campaign, replay and
   evaluator pins. Do not replace binaries inside an already pinned Mac campaign.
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
