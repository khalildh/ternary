# M5c memory32 WebGPU qualification

**Latest status, 2026-11-29: physical iPhone full-model training and checkpoint
verification passed (435/435 files).** See [the physical-phone result](#physical-iphone-completion)
and its pinned receipt. Desktop HTTPS donation, exact native replay and restart recovery also passed.
The new update was rejected by the language-retention gate; the prior approved
checkpoint remains active. The physical iPhone also completed an 18-update public
donation, exact native replay and the retention gate; see the final phone result below.

The sections below record the earlier experiments in chronological order.
Their provisional phone-status statements describe the evidence available at that
stage; the successful physical-phone result supersedes those interruptions.
The original phone error, `Memory64 is not enabled`, occurs before model execution.
The new opt-in memory32/Asyncify build removes that requirement and native JSPI's
requirement. It does not remove the model's RAM or GPU-buffer requirements.

## Full-model result, 2026-11-28

On an M4 Pro with Chrome 158 / Metal, the full D768, 12-layer, V179334 M5c trainer
completed one 313-token update, validation and checkpoint save. All **435 mutable
weight and optimizer files** match a fresh native update by SHA-256. The
[receipt](verification/m5c_webgpu_memory32_20261128.json) records the source package,
dataset, build hashes and each reference file hash.

| Measurement | Result |
|---|---:|
| Training loss | 3.250449209502249 |
| Validation loss | 2.0461861746651784 |
| GPU dispatches after initialization | 2,976 |
| Trainer call including load, validation and save | 11.03 s |
| WebAssembly buffer length | 4,189,454,336 bytes |
| GPU working-buffer high-water mark | 3,326,169,488 bytes |
| GPU readback staging peak | 67,108,864 bytes |
| Exact saved files | 435 / 435 |

WASM length is virtual linear-memory capacity, not process RSS. The GPU figure
counts runtime device buffers, not all browser allocations. Neither is a phone
RAM qualification. The machine guard's minimum free-memory reading was 27%, above
its 25% stop threshold. No other heavy experiment ran concurrently.

The first comparison incorrectly used the coordinator's merged candidate: all
weights matched, but 74 momentum files differed because the merge resets momentum.
The final comparison uses a fresh, unmerged native update from the pinned original
trainer, with the same state, data, seed and arguments. No comparison exception
was added and no mismatching optimizer files were excluded.

This is numerical training qualification. It does not execute compiled actors or
skills during the training step, demonstrate skill learning, or establish sustained
mobile training. The existing protected actor/skill assets remain coordinator-owned.

## Memory changes

`TERN_H2_LOW_MEMORY=1` opts the gathered GPU head into two changes:

* Reuse generic embedding half buffers for the gathered head's halves. Raw-order
  writers invalidate the gathered copy; the next use restores member order.
  Borrowed inference-context storage is not replaced.
* Scatter raw head gradients directly into the final token-order gradient buffer,
  then convert each element in place. This avoids a second V-by-D int32 gradient.
  The old path remains the default.

Additionally, ternary-weight validation fuses its membership predicate into a
reduction; optimizer construction can take dimensions without packing the weight
matrix; and packing already-ternary contiguous int8 data avoids a saturation copy.
The packed result still owns its bytes, and non-ternary/strided inputs use the
existing conversion path. Native multi-step tests check both integer and trit
update rules, clipping, lazy rows, CPU trit steps and GPU trit steps against the
reference. The simulator checks the in-place kernels too.

The qualification worker stages inputs in browser-private OPFS storage and maps
them through a bounded libc adapter rather than retaining MEMFS copies. Outputs
also go to OPFS. `opfs.js` contains only host file I/O; Tern still performs the
numerical operations. Successful completion closes handles and removes the run's UUID directory. Failed attempts retain inputs for verified resume (see below). Browser crashes can leave that directory behind; this
diagnostic is not a production campaign storage manager.

## Reproduction

Use the normal Emscripten/SIMDe/Node configuration from [wasm.md](wasm.md).

```sh
TERN_WASM_ASYNC=asyncify TERN_WASM_HEAP_MB=3584 TERN_WASM_MAX_MB=4096 \
  python -m tern.wasm examples/hybrid_int_train.tern --wasm32 --web \
  -o build/mobile/hybrid_int_train.js

python scripts/webgpu_train/serve.py --build build/mobile \
  --state CHECKPOINT --job JOB_DATA --ref RAW_NATIVE_MUTABLE_FILES \
  --steps 1 --seq 313 --seed 1 \
  --opts 'etrit=1 mixed=0 lr=67109 attn=recompute attn_chunk=32 layer_recompute=1' \
  --port 8782 --resident 0 --gc-max-mb 128 --gpu-batch-mb 256 \
  --gpu-pool-mb 32 --low-memory
```

Open `/opfs_check.html`, or use `scripts/webgpu_train/headless.js` with that URL.
For an automated run, `PERSISTENT_PROFILE` may name a dedicated test-owned Chrome
profile; private/incognito profiles have lower storage quotas. A private-profile
run completed the numerical step but failed while saving its checkpoint with
`QuotaExceededError`. `EVIDENCE` names the output JSON receipt. Use the process
guard as in the other M5c qualifications; do not run beside another heavy job.

`tests/test_wasm_mobile.py` covers repeated async returns, real GPU batches with
native JSPI disabled, high-address threading, the full trainer's error path, packed
bytes and the OPFS libc round trip. The full-trainer error regression is necessary:
without link-time Asyncify optimization, V8 exhausted its compiler arena even on
that path, while tiny programs still passed.

## Phone gate

`mobile_probe.py` serves an explicitly started, small compatibility check. It
reports the browser version, cross-origin isolation, GPU limits/subgroups, exact
GPU self-test and repeated Asyncify returns. It downloads no model. Receipts from
a desktop are not evidence about an iPhone.

The real iPhone basic probe passed (receipt `a5f422b00a8049cdb3ee0af45cf2404d`):
GPU self-test and memory32/Asyncify work, JSPI and subgroups are absent, and
the storage-buffer limit is 1 GiB. Full-model phone memory behavior remains unverified.
The current public campaign has not been repinned to this build. Mobile launch
still needs device evidence, a fitting memory profile, production storage/cleanup,
and a complete protected-donation/replay/promotion cycle with the new artifact pins.


## Portable path for the observed phone capabilities

`--portable --no-subgroups --max-buffer-mb 1024 --low-memory` selects the
Tern tensor trainer (`TERN_DEVICE=cpu`) while its large integer matrix products
still execute through the initialized WebGPU tensor bridge. It does not use the
explicit subgroup-dependent training kernels. Other calculations run in WASM on
CPU. The feature restriction is applied at `requestDevice`, not just hidden in
reporting.

The full M5c one-step run on the Mac passed with these restrictions:

| Measurement | Portable result |
|---|---:|
| Saved files matching raw native reference | 435 / 435 |
| Training / validation loss | 3.250449209502249 / 2.0461861746651784 |
| Actual GPU matrix products after initialization | 298 |
| Explicit subgroup training kernel dispatches | 0 |
| Trainer call including load, validation and save | 13.78 s |
| Matrix-product GPU buffer peak (including readback) | 82,930,720 bytes |
| WebAssembly buffer length | 4,189,454,336 bytes |
| Tern heap | 3584 MiB |

The [portable receipt](verification/m5c_webgpu_portable_20261128.json) includes build
hashes, the phone probe, and reference provenance. This is not phone emulation:
the Mac still has its own CPU, GPU and RAM. The guard's minimum system free-memory
reading was 43%; its process-group RSS misses browser subprocesses, so it is not
a total memory measurement.

The opt-in low-memory CPU path computes gathered-head gradients group by group,
sums input-embedding gradients only for encountered token rows, rescales linear
weight gradients in 32-row groups, scales int32 gradients inside the fused trit
update, and refreshes embedding copies directly in their destination buffers.
Momentum temporaries also use 32-row groups while retaining the original whole
matrix hash stream. Tests compare rounding, state, random streams, lazy rows,
both momentum rules and row-boundary behavior against the original path.
A 3072 MiB heap still exhausted during optimization; this is recorded as a failure,
not qualified as a smaller-memory build.

Build as above with a 3584 MiB Tern heap and add the portable flags to the server
command. Optionally add `--reports build/phone-receipts` to accept diagnostic
receipts. `/mobile_training_check.html` (also `/` in portable mode) requires an
explicit click before downloading roughly 1.1 GB. It needs roughly 2.4 GB of free
browser storage, has stop/cleanup controls and a ten-minute timeout, and reports
all-file parity plus actual GPU work. Receipt contents are diagnostic client
reports, not trusted campaign donations. It does not change the live campaign.
The public volunteer launch still requires a successful full phone test followed
by the protected donation/replay/promotion qualification.


## Interrupted physical-phone attempt and simulator follow-up

The user reported that the physical phone downloaded the checkpoint, then showed
"A previous test left files in this tab." No final phone receipt reached the
server. That message was produced on page initialization when a session marker
survived; it is evidence of an unfinished attempt, not a completed training result
or proof of its cause. Memory pressure is a hypothesis, not a measured diagnosis.

The phone page now preserves the last progress stage and explains interrupted
attempts on reload. The worker sends bounded, best-effort diagnostic receipts
before WASM initialization, GPU initialization, file mapping, trainer execution,
and checkpoint comparison. These are progress observations, never accepted as
training updates. Older attempts have no saved stage and are labeled unknown.
`test_mobile_recovery.js` exercises a simulated allocation failure, receipt order,
reload recovery, the legacy marker, cleanup, and absence of automatic restart.

A real run in the installed **iPhone 17 Pro / iOS 26.2 simulator** downloaded all
459 files and initialized the module, then returned `Error: no WebGPU adapter`.
It did not train. See [the simulator receipt](verification/m5c_ios_simulator_20261128.json).
That simulator session cannot qualify GPU training or reproduce the physical
phone's memory limit. The real phone's earlier GPU self-test did pass.


## Verified, resumable downloads

The next physical-phone attempt returned `TypeError: Load failed` during download
(receipt `780e2ea9a94b4dffaffd3dc40658bc2f`). The tunnel log records a matching
`timeout: no recent network activity` at 14:08:34 UTC while serving `E.tacc.npy`,
then reconnection one second later. This attempt never reached model loading or
training. It does not diagnose the earlier interrupted attempt.

The server now streams HTTP byte ranges and includes a SHA-256 for each 4 MiB
input chunk in its manifest. The worker retries a failed chunk up to four times,
with a 45-second deadline per attempt and exponential backoff. It verifies each
chunk's length and hash before flushing it to browser-private storage. Resume
rehashes cached chunks against the current manifest and fetches missing or
corrupt chunks; a complete file is not trusted merely because its size matches.

Failed attempts and the ten-minute pause retain inputs, and the page offers
**Resume download and test**, including after reload. Partial outputs are removed
before reuse. **Stop and clear test files** explicitly discards this test's files;
successful validation also removes them. The previous worker deleted the phone's
failed download, so that particular attempt cannot be recovered retroactively.

Validation: real HTTP range and manifest-hash tests; injected transport and hash
failures; real browser Worker/OPFS retention and resume fetching only missing
ranges; reload/cleanup UI regression; public HTTPS 206 response and chunk hash.
The full desktop trainer still performed 298 GPU matrix products and matched all
435 native-reference files. The [receipt](verification/m5c_resumable_downloads_20261128.json)
records the failed phone attempt and successful desktop comparison. No numerical
trainer code changed, and physical-phone training remains unqualified.

Reproduce the transport regressions with:

```sh
python -m pytest -q tests/test_webgpu_downloads.py -n0
node scripts/webgpu_train/test_download_resume.js
# Existing qualification server; NODE_PATH points to installed Playwright:
node scripts/webgpu_train/test_download_browser.js http://127.0.0.1:8782
node scripts/webgpu_train/test_mobile_recovery.js http://127.0.0.1:8782
```

## Safari output handles and physical memory

Physical-phone progress receipts now reach `trainer`; the user reports an
automatic page reload there. No matching phone crash report was retrieved.
Memory pressure is the leading explanation, not a confirmed crash diagnosis.
Do not ask the user to repeatedly download and retry this build as if it were
qualified for mobile training.

Mac Safari 26.1 first exposed a separate failure: opening 435 simultaneous OPFS
output handles returned `UnknownError: Invalid platform file handle` during
`storage-mapping`. Outputs now use bounded slices of one backing file and one
handle. Each slice has its own logical length, checks its reference capacity,
and zero-fills growth and write gaps. All 435 output hashes still match the
native checkpoint. This host-storage change does not alter model arithmetic.

The full update's 82,930,720-byte GPU matrix-buffer peak badly understates its
browser footprint. On this 24 GB M4 Pro Mac, sampled process physical memory
(including compressed/swapped memory) was:

| Experimental build | Training peak | Verification peak | Native parity |
| --- | ---: | ---: | ---: |
| One prestarted pthread worker | 10.64 GiB | 11.87 GiB | 435/435 |
| No WASM pthreads, `TERN_THREADS=1` | 6.46 GiB | 7.92 GiB | 435/435 |

Both ran 298 GPU matrix products; the trainer call took 25.63 and 26.07 seconds
respectively. Peaks are 250 ms samples aligned with progress receipts, not
repeated-run statistics or exact maxima. These runs reused a Safari process,
so its lifetime high-water counter is not used for this comparison. A separate
function-padding compiler experiment also preserved parity but did not remove
the memory spike. Neither padding nor pool-size modification is promoted.
See the [sanitized evidence](verification/m5c_safari_memory_20261128.json).

An opt-in unthreaded build is now reproducible with `TERN_WASM_PTHREADS=0` in
addition to the existing memory32/Asyncify build settings. Serve it with
`--threads 1`. This removes WASM pthreads and shared linear memory; the dedicated
JavaScript worker and WebGPU remain. It is for programs that do not spawn native
tasks, with CPU parallel work configured to one thread. The default threaded
build is unchanged. This experiment does not execute compiled actors/tools in
the training forward pass or establish their browser qualification.

**Physical-iPhone training is still unqualified.** Even the reduced footprint
remains several GiB; further reduction must address the trainer's working set
and verification overlap. Downloads remain resumable. The successful desktop
update is not evidence that a phone can sustain that working set.

## Bounded output verification and renewed phone qualification

Output verification now reads at most 4 MiB into one reusable buffer instead of
reading each complete output file while the WASM model is still resident. The
server derives reference chunk hashes from the same native checkpoint. Both
file length and every chunk hash must match; missing, extra, truncated, or
corrupted output bytes fail the comparison. The GPU device is destroyed after
the trainer returns, before verification. The trainer's WASM memory still
exists during verification; this is not a claim to have eliminated that working
set or qualified the phone.

Explicit diagnostic runs send a progress receipt after each 64 completed GPU
matrix products, in addition to the allocation-stage receipts. This allows a
phone interruption during execution to be distinguished from one before the
first recorded group of operations. Failed attempts still retain verified
downloads and remove partial output files.

The unthreaded full model passed a fresh Chrome run with 298 matrix products,
all 435 outputs matching the original reference, and progress receipts at
64/128/192/256. See [the evidence](verification/m5c_chunk_verification_20261128.json).
Focused tests cover corruption, truncation, extra bytes, short reads, malformed
chunk metadata, empty output, storage isolation, and the existing download and
page-recovery behavior. Native Safari sessions during this follow-up were
interrupted or suspended; they are not counted as successful new runs. PR460
contains the successful native Safari check of this numerical unthreaded build.

The next phone candidate uses `portable32-nothreads` with `--threads 1` and this
bounded verification, retaining the original per-file input loader and its
2.4 GB storage estimate. It is a qualification candidate, not a public campaign
update or a declaration that iPhone training works. Existing verified input
chunks remain reusable at the same HTTPS origin.

## Streaming checkpoint load (follow-up to phone startup interruptions)

The phone stopped after its attention configuration message, before a final
result. This does not establish a crash cause. Low-memory runs now print context,
backward-buffer and per-matrix loading milestones; diagnostic browser runs also
send those lines and WASM memory capacity to the server.

`--low-memory` enables `TERN_TENSOR_STREAM_LOAD=1`: exact-dtype standalone NPY
files load directly into the final tensor with reads bounded to 1 MiB. This avoids
the file-sized WASM mmap copy. Conversion and archive paths retain the existing
loader. Resumed matrices use loaded momentum directly, avoiding a zero momentum
tensor plus a full duplicate loaded for copying. Optimizer values are unchanged.

With `TERN_WASM_HEAP_MB=3072`, `TERN_WASM_MAX_MB=4096`,
`TERN_WASM_PTHREADS=0`, `TERN_WASM_ASYNC=asyncify`, and `--wasm32 --web`,
the full M5c GPU update passed all 435 native-reference output comparisons in
19.30 seconds, completing 298 matrix products. WASM linear-memory capacity was
3,366,387,712 bytes (3.14 GiB), down from 4,180,213,760 bytes (3.89 GiB).
This is not a measurement of total browser physical memory.

A 2560 MiB heap reached 223 GPU products but failed allocation during the
parameter update; it is not the published candidate. The selected 3072 MiB
build still needs a successful physical-iPhone run. Checkpoint input hashes,
numerical settings and the original reference remain unchanged, so existing
verified downloads are reusable. See [sanitized evidence](verification/m5c_stream_load_20261128.json).

## Bounded JavaScript buffer lifetime during training

A subsequent physical-phone run finished checkpoint loading and recorded 64 GPU
products before interruption. No final result or matching new crash report was
available; this does not establish memory pressure as the cause.

The unthreaded portable matmul path now uploads views of WASM memory directly
through `writeBuffer` (which snapshots input synchronously), and copies mapped
GPU results straight into the current WASM buffer before unmapping. Shared WASM
retains its compatible input-copy path. The GPU self-test still owns a copied
result for its CPU comparison. Input storage detaches each temporary
FileReaderSync chunk with `transfer(0)` after copying it into WASM, when the API
is available. Neither WASM memory nor reusable writable staging is detached.

The same full M5c update passed all 435 native-reference comparisons with 298
GPU products in both Chrome (18.38 s) and native Mac Safari 26.1 (38.85 s). These
are individual runs, not a speed benchmark. WASM capacity remains 3.14 GiB.
Safari's WebContent process reached a sampled physical footprint of 4.45 GiB;
this excludes its separate GPU process and is not a controlled before/after
comparison. The phone remains unqualified. See [evidence](verification/m5c_browser_buffers_20261128.json).

Diagnostic GPU receipts now occur every 16 successful portable products, so an
interrupted phone run can be localized more closely. Model/data/reference and
optimizer settings are unchanged; verified downloads remain reusable.

Focused ownership tests run with `node scripts/webgpu_train/test_buffer_lifetimes.js`.
They cover shared/unshared upload handling, WASM growth while awaiting readback,
mapping/copy failures, storage EOF, chunk detachment, the missing-transfer
fallback, and reusable writable staging. Existing output-slice tests also pass.

## Zero-valued checkpoint and gradient storage

A fresh phone attempt on PR463 recorded products 16/32/48/64 and then no final
result. A desktop shape trace places products 62–73 in the final transformer
layers, 74–75 in the output head, and 76 onward in backward computation. Thus
the 64 marker does not identify an exact failing operation.

The opt-in streaming loader now reads through one reusable buffer of at most
1 MiB into a zero-initialized destination, copying only chunks containing a
nonzero byte. The M5c embedding momentum file has 275,457,024 bytes of all-zero
payload. This preserves fresh zero pages rather than writing the entire file
into the destination. Recycled GC storage is still initialized correctly.
The low-memory gathered-head backward scans gradient row extrema and clears
only nonzero rows instead of blindly writing zero across all 550,914,048 bytes.
It does not rely on potentially stale per-context dirty-row metadata.

Both baseline and candidate full Chrome GPU updates match 435/435 original
native-reference files and complete 298 GPU products. Candidate training took
18.03 s versus 17.29 s for the baseline (single runs). Sampled renderer physical
footprint changed from 2.00 to 1.72 GiB at product 64, 2.60 to 2.40 GiB at
product 80, and 3.65 to 3.58 GiB at peak. The avoided-write sizes must **not** be
reported as equivalent RAM savings. The dense table and later temporaries
still keep the peak high. See [evidence](verification/m5c_zero_pages_20261128.json).

Six multi-step portable training parity tests and six streaming-loader tests
pass. Loader coverage includes all-zero chunks, nonzero bytes late in a chunk,
partial final chunks, signed/float storage bits, conversions, and GC stress.
Physical iPhone completion remains unqualified. Safari was in use on this Mac
during the follow-up, so no new Safari measurement is claimed.

## Compact vocabulary gradients (portable trit training)

Start/end receipts for products 60–84 narrowed the next phone interruption to
after product 75 (the output head), before product 76 (its first GPU gradient
product). The interruption's cause remains unconfirmed.

`--compact-gradient --low-memory --portable` enables `TERN_H2_COMPACT_GRAD=1`.
The gathered trit embedding/head gradient stores each row touched by input tokens
or target-group members once, plus one zero sentinel. The mapping is rebuilt for
every backward pass. The resumed loader initially allocates only one gradient
row, avoiding the full 550,914,048-byte gradient before the batch is known.

This changes gradient storage, not the optimizer: every vocabulary weight and
accumulator still updates, including zero-gradient rows. Bounded 256-row blocks
preserve the original row-major random draws, full-vocabulary normalizer,
clipping, row-scale gradients, global step and flip counts. Checkpoint format,
weights, input files, loss masks and reference outputs are unchanged.

For the qualification batch, 5,863 of 179,334 rows are stored, plus the zero row:
18,014,208 gradient bytes and 1,434,672 mapping bytes. A 2304 MiB heap now completes
the full update with 298 GPU products and **435/435 exact checkpoint matches**.
Twelve focused regression tests pass, covering multi-step training, clipping,
row-scale updates, all-masked targets, interpreter/native parity and GC stress.

Compared with PR464's desktop Chrome run, sampled renderer footprint falls from
2.40 to 1.83 GiB near product 80 and from 3.58 to 2.93 GiB at peak. WASM capacity
falls from 3.14 to 2.38 GiB. Candidate training took 16.75 s versus 18.03 s; these
are single runs, not a speed benchmark. See [evidence](verification/m5c_compact_gradient_20261128.json).

Savings depend on how many vocabulary rows the batch touches. This does not yet
qualify physical-iPhone training, larger batches, or execution of compiled actor
and skill circuits. No new native Safari result is claimed. The same public
origin and unchanged input hashes allow verified downloads to be reused.

## Streamed embedding checkpoints and bounded backward/update work

The physical phone reached product 80 with PR465 but still did not finish.
The follow-up bounds the weight-gradient products themselves to 32 output rows,
and processes the expanded code-backward reductions eight tokens at a time.
Each output still sums over the complete reduction dimension, with identical
quantization and random draws. More GPU dispatches are expected.

`--stream-embedding --compact-gradient --low-memory --portable` additionally
sets `TERN_H2_STREAM_E=1`. In resumed `train` mode, it validates a canonical
int16 trit checkpoint, loads its int8 working weights in chunks, and omits the
redundant in-memory int16 master and unused SRM momentum. For M5c each omitted
tensor is 275,457,024 bytes. The trit optimizer still trains every embedding
weight using its packed weights and accumulators. Checkpoint writes reconstruct
the int16 master in chunks and copy unchanged SRM momentum from its source file,
including nonzero momentum. This is storage management, not freezing or LoRA.
Other modes and default runs keep their existing representation.

The int16 matrix optimizer now finishes each 32-row block before moving on,
bounding its hash, normalized-gradient, momentum and stochastic-rounding
temporaries. Per-row normalizers, original full-matrix random indices, scalar
step counts and clipping totals are preserved. Testing exposed an existing
native `assign()` bug for int128 tensors: the ordinary copy path treated wide
values as narrow values. Wide copies now use the existing int128 conversion
path, matching the interpreter for strided views, overlap and broadcasting.

Focused tests cover full-state stop/resume parity, nonzero legacy momentum,
serialization across chunk boundaries, rejection of non-ternary masters,
partial backward/optimizer blocks, both optimizer hash layouts, SRM and Lion,
and wide-copy interpreter/native parity with GC stress.

The complete M5c Chrome run passes **435/435 original checkpoint comparisons**
with a 1792 MiB heap and 1,780 tiled GPU products. Sampled renderer peak falls
from PR465's 2.93 to 2.18 GiB; WASM capacity falls from 2.38 to 1.88 GiB.
Runtime increases from 16.75 to 29.69 seconds in these single runs. Nineteen
focused tests pass. Intermediate smaller-heap attempts exposed allocation
failures in attention backward and optimizer hashing; neither was published.
See [sanitized evidence](verification/m5c_stream_embedding_20261129.json).

Physical-iPhone completion and a new native Safari run remain pending. GPU
product counts now differ because products are tiled; the same counter value
does not generally identify the same amount of work across versions. Input
files and native reference hashes are unchanged, preserving cached downloads.

## Layer-paged full training (2026-11-29)

The PR466 phone run was interrupted after 96 GPU products, without a final
result. The next candidate changes the lifetime of the entire training state:
`TERN_H2_PAGED=1` retains the embedding and one layer's matrix payloads, rather
than every layer's masters, working weights, momentum and gradients. Residual
boundaries stay resident; layer-local activations share one workspace and are
recomputed during backward. Replay preserves saturation counters and uses the
same integer calculations. Stateful latent hooks are rejected because their
replay semantics are not implemented.

Backward writes each completed matrix gradient to storage and retains its exact
contribution to the global clipping norm. Only after the complete backward pass
does the unchanged optimizer update each matrix. Updated masters and momentum
return to storage; scales and scalar rule state remain resident. Embedding
weights still receive the full trit update, including rows with zero gradient.
Checkpoint save and resume preserve the original file format and bytes.

The qualification server's `--paged-training` option maps 150 scratch files to
bounded slices of the same OPFS output handle: 716,397,312 bytes of additional
disk capacity, not MEMFS buffers. It requires `--stream-embedding`, which also
requires the compact-gradient/low-memory portable configuration. Paged mode is
opt-in and currently excludes experts, teacher/cache, mixed objectives, adapters,
freezing and non-embedding trit updates. Default and native GPU paths are unchanged.

The initial 768 MiB build failed from heap fragmentation: 74 MiB remained free,
but no free run could satisfy a 15 MiB tensor allocation. The allocator now
chooses the smallest sufficient free run within its catch-all large-page bucket,
preserving larger workspaces. An allocator regression constructs the bounded
fragmented layout and verifies both medium and large tensors fit. Failure
diagnostics now report live bytes, free bytes and the largest free run.

With this allocation policy, the **full M5c browser step, validation and checkpoint
verification pass all 435 original file comparisons** at a 768 MiB heap. The
sampled Chrome renderer peak is **1.27 GiB**, down from PR466's **2.18 GiB**;
WASM capacity is 900.8 MiB. The checked run takes 36.77 seconds versus 29.69
seconds, with 1,852 GPU matrix products (including recomputation). These are
single runs. Native tests also compare every checkpoint file over three steps,
including stop/resume and nonzero preserved embedding momentum.

See [sanitized evidence](verification/m5c_paged_training_20261129.json). Native
Safari was playing video and was left undisturbed. Physical-phone completion is
still required, followed by mobile donation/replay/promotion qualification before
repinning the public volunteer campaign. Numerical training does not execute
the protected compiled actor/skill circuits inside its forward pass.

## Storage-backed package validation (2026-11-29)

The volunteer worker still needs storage integration beyond the paged numerical
trainer. Its package validator now accepts immutable `Blob`/`File` snapshots as
well as the original `Uint8Array` values. Package inventories, consent, job and
dataset hashes, Session2 actor/skill declarations, mutable allowlists and update
tensor formats retain their existing checks. Hashes are recomputed from file
bytes, not trusted from cached metadata.

`crowd/static/byte_sources.js` hashes stored files in 4 MiB slices and limits
metadata reads to 16 MiB. Numpy format checks read only a bounded header (64 KiB
maximum) and validate its declared payload against the full file size. The
streaming SHA-256 implementation is the vendored MIT-licensed
[hash-wasm 4.12.0](https://github.com/Daninet/hash-wasm), with npm tarball integrity,
file hashes and license retained under `crowd/static/vendor/hash-wasm/`. Donors
load it from the coordinator's origin; no third-party request is made. Static
route allowlists and transfer packaging include the required scripts.

Validation against the real M5c training view checks **455 files / 1,067,649,311
bytes**, plus the 435-file saved update. Its update digest matches an independent
Python calculation. The Node run uses disk-backed Blob snapshots, prohibits
whole-file reads, has a largest read of 4 MiB and a sampled RSS peak of 253,152,024
bytes. This is validator evidence, not a browser training result. A real Chrome
Worker/OPFS check also hashes a file across multiple chunk boundaries while
whole-file reads are prohibited. The existing contract and Session2 tamper tests
run against both memory and Blob inputs; 97 focused tests pass.

Reproduce with:

```sh
node scripts/webgpu_train/validate_storage_package.js PACKAGE UPDATE_DIRECTORY
node scripts/webgpu_train/test_storage_validation_browser.js
```

See [the validation receipt](verification/m5c_storage_validation_20261129.json).
The volunteer job loop, streaming transfer/delta operations and trainer handoff
still need to use storage-backed files before mobile donation is qualified.
The public phone numerical test remains pinned to PR467 during this work.

## OPFS donor transport and trainer handoff (2026-11-29)

The full-weight donor can now keep immutable checkpoint files in OPFS throughout
state download, delta application, package validation, training, output hashing,
compression and chunked upload. `storage_transport.js` retains the existing raw,
`same`, d8/d16/d32/d64 wire format and wrapping arithmetic. Reads and writes are
bounded to 4 MiB. `opfs_store.js` writes replacements to fresh physical files;
previous-round snapshots stay readable until the new state is committed. Web
Locks protect active donor directories while allowing abandoned sessions to be
reclaimed. Qualification downloads live in a separate directory namespace.

The optional `storage=1&campaign=1` protected donor page requires the pinned
32-bit portable/paged build. It probes WebGPU before claiming a job. This is
full-weight gathered-head training with the same supported paging restrictions,
not a CPU fallback or adapter-only update. Plain desktop jobs retain the existing
in-memory path; the Node worker can select the shared streaming transport with
`--storage-transport` for native protocol qualification.

`llm_trainer.js` maps immutable input snapshots and bounded writable output/scratch
slots. It returns file offsets and sizes, closes its storage handle, and is
terminated before validation or upload reads the saved checkpoint. The phone
qualification now uses this same trainer worker and performs reference comparison
in its lightweight parent after releasing the WASM heap. `storage_fs.js` contains
the shared host I/O adapter (served as `/opfs.js` by the qualification server).

A full M5c Chrome donation completed 1,852 GPU products, saved the original 435
mutable files, and uploaded 149,055,283 compressed bytes. Native replay verified
all 435 files with update SHA-256
`063df4c43c06f299aa55e78310e52c7108683beb7d0269e32cde0286eca9276a`.
The numerical run took 31.367 seconds in this single measurement. The pinned
transport-only evaluator correctly rolled it back; this is not promotion or a
behavioral skill benchmark. A separate run of the updated phone qualification
worker passed 435/435 original reference comparisons in 31.113 seconds.

The physical iPhone running the prior candidate reached
`val 1 | tokens 313 | 2.0461861746651784 | 36.77116s`, matching the desktop loss,
but reloaded before a trainer-return or verification receipt. Checkpoint saving
follows that validation line. Its exact interruption cause remains unknown;
there is no final phone pass. The new handoff is desktop-qualified and adds
checkpoint-file progress receipts. Public mobile donation and campaign repinning
remain blocked on actual phone completion and campaign qualification.

Validation also covers 97 focused pytest cases (including two-round HTTP delta
reuse and native replay), real Worker/OPFS replacement and cleanup, corrupted
streams, exact wrapped integer deltas, libc storage I/O, and reload recovery.

See [the sanitized evidence](verification/m5c_stored_donor_20261129.json).

## Primitive-only training-worker messages

The PR469 phone run downloaded and staged all 459 files but failed at the new
worker handoff with `DataCloneError: The object can not be cloned.` It retained
its verified inputs. The error does not identify which of the transferred
browser objects Safari refused.

The storage-backed protocol now sends only directory/file names, virtual paths,
offsets and lengths. The child reopens the OPFS files and loads the pinned WASM
module itself. No compiled module, directory handle, or File/Blob instance crosses
that worker boundary. The desktop in-memory worker keeps its existing module and
buffer transfers. Storage inventory validation rejects traversal, duplicate paths
and ranges exceeding a backing file. Numerical code and WASM bytes are unchanged.

A real nested-worker OPFS test verifies that reopened file bytes match the parent,
and that malformed references are rejected. Reload recovery also passes. The full
M5c Chrome training and verification run passes **435/435** original files with
1,852 GPU products in 32.164 seconds. Physical-phone completion remains pending;
reload and Resume in the existing tab preserves the retained downloads.
See [the handoff receipt](verification/m5c_plain_worker_handoff_20261129.json).


## Bounded embedding-gradient blocks

A private 18-step campaign using the latest approved full M5c checkpoint failed
at step six. Its next compact embedding gradient needed 85,312 KiB in one
allocation; the 768 MiB collector had 144,608 KiB free but its largest free run
was only 62,352 KiB. Releasing the previous gradient after its update did not
resolve the fragmentation by itself.

Paged training now stores that gradient in blocks of at most 256 rows (768 KiB
per block for M5c). Its vocabulary map still assigns untouched rows to a zero
row. Clipping sums the blocks in int128 before applying the original division;
the trit update retains one global normalization/EMA and the original row-major
random counters, including decay for untouched weights. All gradient blocks are
released after the update. Checkpoint formats and the complete optimizer remain
unchanged.

The browser Asyncify wrapper also preserves exit status after an asynchronous
suspension. Previously, an `exit(1)` could resolve to `undefined`, which the
trainer worker treated as success; the later upload check then reported missing
checkpoint files instead of the runtime error. Both ordinary return statuses
and explicit exits are covered by a real browser regression.

A physical iPhone run of PR471 passed the plain-reference handoff, reached
validation (`2.0461861746651784`) and began saving `E.m.npy`, then disappeared
before a final result. Its periodic 1,852-product counter overwrote the displayed
saving stage. The qualification worker now retains the checkpoint stage. No
matching device crash report was retrieved, so the cause of the phone reload
remains unconfirmed. Desktop campaign and WebKit validation do not establish
physical-phone completion.

`BROWSER_ENGINE=webkit` selects the independently installed Playwright WebKit
engine for `scripts/webgpu_train/headless.js`; Chromium remains the default.
This tests the same full-model OPFS qualification page without controlling the
user's Safari session. `PERSISTENT_PROFILE` supplies a test-owned storage profile.

The private full-model campaign completed all 18 steps (2,304 training tokens),
9,720 GPU products and checkpoint saving in 293.644 seconds, then uploaded
144,439,526 compressed bytes. Native replay matched all **435/435** mutable files
with update SHA-256
`fc5f1dd3f262f8f4d2c629774a1540193f001ef8b4b7b410a09bed2c36f0f6eb`.
This proves update parity, not improved task performance or iPhone reliability.
See [the evidence](verification/m5c_blocked_gradient_20261129.json).

The private campaign's pinned frozen-heldout policy-loss gate approved this
update, with no regressed families, and promoted it in the private campaign
state. These are teacher-forced loss checks, not generated tool-use success
rates. The public volunteer campaign was not repinned by this qualification.


## Release the trainer before checkpoint copies

The full-model desktop WebKit run passed 435/435 native reference files but
peaked at 1,857 MiB physical process footprint during checkpoint saving. Bounded
input handles and yields during writes did not reduce that peak and were not
retained. Separate diagnostic runs suppressing save-time reads or writes
implicated both I/O paths; those diagnostic runs deliberately failed parity.
They do not identify the exact cause of the physical iPhone termination.

In storage mode the worker now enables the internal `TERN_H2_DEFER_COPY=1`
contract. The compiled trainer saves newly computed tensors normally, and records
exact file copies as `.tern-copy` descriptors. This is for one-shot paged browser
jobs, not a standalone complete checkpoint: the host must finish assembly. The
worker validates each source against its opened input inventory or bounded
scratch slices and each destination against the output inventory. It returns
plain descriptors and closes the backing handle. The parent terminates that
worker before copying bytes in bounded 1 MiB buffers, then moves small metadata
down and truncates scratch. No optimizer state, copied file, or numerical update
is omitted. Both qualification and campaign workers use the same assembly path.

The new full-model WebKit run matched **435/435** files after 1,852 GPU products.
Trainer time was 31.219 seconds; subsequent file assembly took about 1.066 seconds.
Overall sampled peak dropped from 1,857 to 1,477 MiB (about 20%); the save-phase
peak dropped to 1,365 MiB. The new overall peak occurred during training, before
saving. These are single-run macOS WebKit process measurements, sampled every
250 ms, not an iOS memory guarantee. Physical-phone completion remains pending.

Chrome also matches all 435 files with this assembly path (29.359 seconds in the
trainer, 1,852 GPU products). A separate native one-shot regression checks deferred
copy descriptors against direct checkpoint saving, and a bounded-storage test
covers partial writes, range errors, metadata relocation and handle cleanup.


## Download progress budgets and compressed chunks

The next physical-phone attempt stopped at 716 MiB with `timedOut: true` and
`retainedInputs: true`, before training. The page's fixed ten-minute timer covered
both downloading and training, so it terminated a transfer still making progress.
Zero reused bytes meant this run was fetching the full checkpoint again.

Downloads now have a five-minute **no verified progress** budget, refreshed after
each successfully checked chunk; they have no ten-minute total limit. The separate
ten-minute training/verification budget starts after download. Timeout receipts
include the phase and byte counters. Progress receipts arrive during downloading,
and human visits to `/opfs_check.html` use the resumable phone UI (`?auto` retains
the automated harness). Existing raw cached chunks keep their names and hashes.

The server serves each original 4 MiB chunk as a complete URL resource with
standard HTTP `Content-Encoding: gzip`. The browser networking stack decompresses
it; JavaScript verifies the original length and SHA-256, then stores the
original bytes. Existing manifests without compression retain the raw range path.
The full checkpoint is 1,064,117,892 bytes; gzip level 1 chunks total 468,804,259
bytes, a 55.94% payload reduction. This is a byte count, not a promise of a
particular phone download speed. Chunk URLs avoid combining HTTP byte ranges
with content coding. Raw cache identities and index order are unchanged.

Application-level decompression and an extra download worker were evaluated and
rejected because their full-run WebKit memory peaks were higher. The selected
implementation keeps the existing OPFS downloader and browser-native response
buffering. There is no application gzip decoder or additional worker boundary.

The selected HTTP-gzip implementation matched **435/435** reference files after
1,852 GPU products (32.171 seconds in the trainer). The comparison baseline also
matched all files (32.290 seconds). Sampled WebContent peak was 1,728 MiB versus
1,841 MiB for that baseline run. Earlier baseline measurements were lower, so
these single-run figures do not establish an iPhone memory guarantee. Local gzip
staging took 19.142 seconds; the intended network benefit is fewer transferred
bytes, not faster localhost staging. See
[the evidence](verification/m5c_download_progress_20261129.json). Physical-phone
completion remains pending.

## Public HTTPS donation and verifier handoff

The portable campaign completed an 18-update Chrome donation through a public
HTTPS tunnel: 2,304 tokens, 9,720 GPU products, 284.684 seconds in the training
worker and a 144,439,597-byte staged upload. Total browser qualification time was
509.232 seconds. Its original coordinator hit the shared Mac's 25% free-memory
floor during native verification and did not promote the update.

A separate replay of that exact job, with GPU residency disabled and 256 MiB batch /
32 MiB pool limits, reproduced the browser's complete 435-file update digest:
`fc5f1dd3f262f8f4d2c629774a1540193f001ef8b4b7b410a09bed2c36f0f6eb`.
The guarded replay completed with 28% minimum free memory and about 2,657 MiB
peak process-tree RSS. This establishes update equality, not held-out improvement.

The campaign now writes a pinned staged-verification handoff, closes its HTTP
receiver, and replaces that process before native replay. The new process rechecks
the package, job, pending receipt, mutable update, native executables and evaluator
pins. Replay and the held-out gate are still mandatory. The smaller GPU limits
apply to native replay and evaluation, without changing signed training options.

If a resource guard interrupts verification, the controller retains that one
staged donation, waits for 45% free memory, and retries up to three times. An
outcome written before a failed guard is kept with the failed guard log and must
be replayed again; it cannot authorize promotion. Further interruption stops
advancement while retaining the donation. No unverified update advances the
checkpoint. The full WebKit campaign qualification passed: 18 updates / 2,304 tokens /
9,720 GPU products, a 149,720,216-byte HTTPS upload, and exact native replay of all
435 files. The held-out masked-loss gate approved promotion with no regressed
families. The durable guard finished normally with a 25% minimum free-memory
reading. This is teacher-forced loss evidence, not generated tool-chain accuracy.

WebKit process peak was about 2,342 MiB. The physical iPhone subsequently
completed a training update and validation but still interrupted near saving; a
second resumed attempt interrupted late in validation. Its full saved result
remains unverified. Browser memory reduction is still required before claiming
mobile readiness.

[Evidence](verification/m5c_mobile_https_handoff_20261129.json).

### Browser compiler memory

Process samples on November 29 found WebKit's optimizing WebAssembly compiler
active at the memory peak. Trainer-worker teardown was waiting in
`Wasm::Worklist::stopAllPlansForContext` while the parent assembled the checkpoint.
Calling `terminate()` therefore did not establish immediate memory release.
Disabling the optimizing tier in a test-owned desktop browser reduced memory but
slowed training. This was a diagnostic, not a phone setting or a deployed fix.

The optional `TERN_WASM_SPLIT_BYTES=32768` build splits large translated functions
at labels, carries condition flags across local transitions, and uses compact
resume lookup tables. The largest function in the full trainer shrank from
329,161 to 30,107 WebAssembly bytes. Normal browser optimization stays enabled.

| Full model, one update / 313 tokens | Trainer seconds | Peak WebContent MiB | Native checkpoint match |
|---|---:|---:|---:|
| Current deployment baseline | 32.04 | 1,520 | 435/435 |
| Optimizing compiler disabled (diagnostic) | 48.73 | 1,191 | 435/435 |
| Split generated functions | 33.42 | 1,242 | 435/435 |

These are single runs on desktop WebKit 27.2, and process peaks vary. The split
run executed all 1,852 GPU products. Eleven focused tests cover control-flow
edges, branch flags, resume-table holes, recursion, callbacks, GC stress, tensors,
and GPU suspension. The full 18-update / 2,304-token qualification also matched
all 435 native files, with 9,720 GPU products, 276.07 seconds of training, and a
1,523 MiB WebContent peak. That run checks training and checkpoint serialization;
it does not repeat the HTTPS donation or held-out promotion. A matched run of the
previous binary through the same local OPFS flow also reproduced all 435 files:
313.02 seconds and a 1,929 MiB peak. The split build used 21% less peak memory and
trained 12% faster in this single paired comparison. Both performed 9,720 GPU
products. Physical iPhone completion is still required.

[Evidence](verification/m5c_mobile_wasm_split_20261129.json).

### Physical iPhone completion

The physical iPhone completed the smaller-function build on November 29. The
server received a successful result for run
`tern-mobile-qualification-87548ce4-648e-48d0-825b-3f9514e5bb08`:

- Full 12-layer model, one 313-token update, followed by validation and saving.
- 1,852 GPU matrix multiplications; trainer returned zero in 27.470 seconds.
- All 435 saved weight and optimizer files matched the native reference by size
  and chunk SHA-256, with no differing files.
- Training loss 3.250449209502249; validation loss 2.0461861746651784.
- The initial download transferred 468,804,259 compressed bytes in 441.002 seconds.

This supersedes the earlier interrupted phone attempts for this build. It proves
one full phone training/checkpoint run, not a sustained campaign or general iOS
compatibility. The compiled actor/tool circuits are preserved in the model
package; training does not execute those circuits. The WebAssembly heap was
944,701,440 bytes; total phone process memory was not measured. Public donation,
native replay, the held-out gate and recovery are qualified separately.

[Physical-phone receipt and build pins](verification/m5c_mobile_iphone_pass_20261129.json).

### Public donation with the split build

Desktop WebKit completed a real HTTPS donation with the deployed split trainer:
18 updates at sequence length 157 (2,826 token positions), 9,713 GPU matrix
multiplications, and a 159,661,442-byte upload. Trainer time was 311.517 seconds;
the browser flow took 712.505 seconds, including download, validation, compression,
and upload. Peak WebContent footprint was 1,778 MiB. This is a different job from
the matched sequence-128 speed comparison above.

Native replay reproduced all 435 mutable files and the uploaded update digest
`3f1bc01a2f1cd86e29ff5230744cbc7ae302128881d1c852a0549540d8ea064a`.
The fixed held-out gate rejected promotion: all ten other measured families
improved, but language replay loss rose by about 0.121%. The controller retained
the prior approved weights and advanced to the next curriculum round. Exact
replay establishes numerical correctness; it does not imply a quality gain or
permission to bypass the retention gate.

The campaign restart test also passed. Restart preserved an assigned live job and
its 8 MiB partial upload. Expiry removed the partial upload, requeued the job, and
left the checkpoint unpromoted. Browser and native guards exited normally; their
minimum free-memory observations were 42% and 25%, respectively.

The first donation qualification exceeded the harness's fixed 540-second browser
wait after saving its checkpoint, before upload. The retry used
`DONOR_TIMEOUT_MS=900000` and `guard.py --seconds 960`; model, checkpoint, job and
training settings were unchanged. These optional test limits are bounded at
30 minutes, with existing defaults and memory limits preserved. The round
supervisor's lifetime includes both attempts and is not a native-compute timing.

This qualifies the desktop public donation/replay/gate path and separately the
phone's one-update checkpoint path. The phone donation flow still needs its own
submission result. The gate measures teacher-forced masked loss, not generated
agent task accuracy.

[Campaign evidence](verification/m5c_mobile_campaign_split_20261129.json) and
[restart recovery](verification/m5c_mobile_campaign_recovery_20261129.json).

### Transferable release

`build/webgpu-mobile/mobile-release-pr476` contains a verified Darwin arm64
campaign bundle (1,998 files, 3,675,481,559 bytes). Verification also passed when
run from the bundle's copied source. Its externally recorded manifest SHA-256 is
`2649713d2faeef8b080a4ad5a92aa3d510949352c3fd3993797a4e5d937657e3`.
The runtime seed resumes curriculum round 1 from the retained approved starting
checkpoint, with no active or partially submitted job. Do not run the transferred
runtime alongside the original campaign: that would create two training branches.
The bundle's `campaign_ready` flag covers its documented desktop donation,
native replay and recovery qualification; it does not certify sustained phone
donation or every mobile browser.

[Release inventory and seed evidence](verification/m5c_mobile_release_20261129.json).

### Download status in the donor page

The donor page reports received MiB and elapsed time during the checkpoint
stream. It includes a total when the response provides a usable content length;
otherwise it shows bytes received without an invented total. After streaming to
browser storage it reports file-verification progress separately. The observer
forwards the same chunks without retaining a second checkpoint. State hashes
remain mandatory before training. Focused transport tests cover both storage
modes, absent or encoded content lengths, exact bytes and corrupt manifests.

### Physical phone public donation

The user’s phone submitted job
`e257d06d208e4a0c39f28fed2b5c795a03068aa8257d2b12e72689d44e505587`
as `love-phone`: 18 updates at sequence length 128, seed 2, and a 151,940,099-byte
HTTPS upload. Native GPU replay matched all 435 mutable files and update digest
`89012684ea969d63587c48f0097024cb7bae684c80889467a090d3bde40d4e0e`.
The held-out gate rejected this candidate’s small language-loss increase despite
improvement in all ten other measured families. The durable journal advanced to
round 2 with two verified donations and kept the approved starting checkpoint.

Host verification first hit the 25% free-memory floor. The uploaded update and
handoff remained intact through the failed guards. After retiring unused test
services and the idle older campaign, enabling native `TERN_H2_LOW_MEMORY=1`, and
separating verifier execution from controller startup, the full guarded replay,
merge and held-out evaluation completed in 139.523 seconds with 30% minimum free
memory. No check or memory floor was bypassed. The successful configuration is
qualified as a whole; these runs do not isolate which change caused each memory
improvement. The portable release launch command now includes native low-memory
loading, alongside the existing bounded GPU residency/batch/pool settings.

The phone donation used the pre-progress UI. The subsequent progress-only change
has separate exact-stream and corrupt-manifest tests; model and checkpoint bytes
are unchanged. [Phone donation and recovery evidence](verification/m5c_phone_donation_20261129.json).

### Final phone-qualified release

The updated `build/webgpu-mobile/mobile-release-pr478` bundle verified both during
construction and from its own copied source: 1,998 files, 3,675,492,105 bytes,
manifest SHA-256
`837a42d1037a511df8de6ae5cab51643f487ed8ee5d7c297c78ecf252d426d59`.
Its runtime seed resumes round 2 with two verified donations and no active job.
The launch instructions preserve `TERN_H2_LOW_MEMORY=1` for the native host.
The live public origin serves the download-progress code and the same qualified
WebAssembly trainer. The fixed actor/skill assets remain protected; this is a
training qualification, not browser execution of those tools.

[Final release and live asset pins](verification/m5c_phone_release_20261129.json).
