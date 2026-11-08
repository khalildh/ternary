# Fresh ordinary K0 pilot on provisional raw step896

This staged local research job uses the root-selected raw step896 from
`runs/stage1-local-native-20261108-v3`. It is provisional, with no best/final or
serving promotion. Base and embedding U clocks start314629; embedding SRM is0.
Raw step896 has no preserved ordinary data-resume RNG, so this is an explicit
new joint objective/session with data cursors0, not exact ordinary-RNG resume.
The staged preparation and actual16-update native numerical pilot have now passed, as
recorded below. This does not promote the source or resulting checkpoint.

The model's actual RUN cfg bytes remain unchanged: V179334/D768/L12/H8/F80,
KVQ4/B4/T512/CQ45/DI768/D0768/NG246. Fixed query levels4, integer RoPE1,
trained T01024 and YaRN8192 are retained. The runtime context is separately
declared B1/exact N; no tokens are padded to512. Existing E settings carry
egamma0.000125/etau0.05/fraction5/frozen row scales. Proposed new joint base
learning rate67109 is explicit in the fresh initialization request.

## Data and real loader requirements

The complete independently audited ordinary source has237 buckets,4,552 source
documents,15,677 non-all-masked windows,1,744,800 unique policy positions and0
uncovered positions. Its content pin is
`0404973938ff1d58d05c02fb07927d086c560b8fa975b291d9c4ef7c7fdf9e5b`;
producer-audit receipt raw SHA is
`9341c0fa5c45173ecd5169992cc3cdd655da849314a9a4ce2772b75d84ce995d`.
The source receipt's `trusted_admission:false` is not a numeric loader failure
or a requirement to qualify a portable archive before trusted local research.
Root independently reviewed the producer/source audit. Native schema/byte checks
still run; later serving/archive authority remains separate.

The existing PR321 loader supports ordinary K0/N1..512/implicit_zero. It checks
exact array types/shapes/vocabulary, absent dense actor state, train-only masks
and next-target alignment, no added THINK178363, positive target mass, exact
per-bucket content pins, actual decoder options and raw profile/schedule pins.
All237 buckets fit the256-bucket limit; the largest observed bucket member is
1,672,301 bytes, below the8MiB/file limit. Logical metadata caps at1MiB. No new
accepted schema is needed for this pilot. No actor phase is admitted.

The five data-profile pins identify the fixed capture baseline4e7036, runtime,
operator semantics, tokenizer and rendering reference. They are deliberately
not replaced with the newly trained learner's inventory. The model input has
its own independently recorded raw STEP/RUN and combined-view inventory domains.

Six original, unmodified buckets are selected:

| Index | Bucket | N | Class |
| --- | --- | ---: | --- |
| 0 | skill_N20_whole_0 | 20 | skill |
| 1 | skill_N25_whole_0 | 25 | skill |
| 2 | skill_N32_whole_0 | 32 | skill |
| 3 | skill_N40_whole_0 | 40 | skill |
| 4 | language_N256_end_0 | 256 | language |
| 5 | language_N512_end_0 | 512 | language |

The first N25 rows include genuine TRAIN `spell.spell`; N20 begins spell.rev,
N32 spell.len, and N40 dictionary examples. The pinned8-slot order
`[1,4,0,5,2,1,4,3]` repeats twice for16 updates. Final class visit counts are
`[6 language,10 skill,0 actor]`; independent bucket cursors are `[2,4,2,2,4,2]`
and schedule position returns0. Target mass is1,918 language versus122 skill
targets, about94% language. This is a bounded integration pilot, not a claim of
balanced objective mass or full-data training.

Data-only logical3 SHA:
`adbafc8aa25b9bfcd11df24cd11266a998957a1f414acd91147a5e81131abd45`.
Separate mapping1 SHA:
`2377c803f27505da079f921cf20335af33bf077894ab07ff098753c89fb760a1`.
Data profile SHA:
`bb8ea309b391b963d0ca6f34287b67c6d952cb97549de1ebfad93f348c6fc8f6`.
Selected-source pilot descriptor SHA:
`1d00068f4f18006267e55e1d11612a5c5801cdac5e18eb5264a5a774118de68b`.

## Explicit unbound input construction

`stage1_mixed_input_view.py base` is a later leased streaming-hash/hardlink job.
It inventories every raw STEP member plus the chosen immutable RUN cfg/fixed
metadata. Existing STEP bytes win; fixed NPY values must match RUN, allowing
only equivalent dtype/shape/data with different header alignment. It links all
learned/optimizer payloads into a fresh input directory. It never chmods or
writes linked members. The consumer writes only to a separate fresh output.
Hardlinks change link counts/ctime; source data, sizes, mtime and inode identity
remain unchanged. The complete source and active-input inventories make every
member's origin explicit.

Old BOUND/native_binding/current serving authority is not copied. An old
`native_bundle.json` is inventoried but replaced with a newly written functional
locator to the fixed, schema-matched compiled circuits in the original baseline.
That locator imports no learned latent state or current model authority.
Historical tool/actor/preparation metadata remains protected provenance, with
an explicit `LOCAL_UNBOUND_INPUT.json` marker. No public actor/common/latent
executor is enabled and no serving binding is created.

The mapping requires job-relative descendants, so the same leased preparation
also hardlinks the six audited data directories under `JOB/data`. No symlinks,
dot-segment relocation, bucket rewriting or fake producer receipt is used.
The logical bytes/pins stay unchanged. The mapping is a separately pinned
physical job-root locator; checkpoint copies retain its provenance bytes rather
than silently rewriting paths.

The native initializer reads the **pre-latent base inventory** and emits only a
fresh delta: zero layer6/kmax2 trit matrix/master/U/EMA/counters/history, fixed
Q32 scale1<<24 and Q16 gain1<<16, seeds `[20261108,0]`, new G/class/cursors0.
It reuses the tested native writer binaryc259d001… rather than any old v6 donor.
The separately leased `join` phase overlays those newly generated files in the
new view and records a **final combined input inventory**. Training receives
that final inventory pin, while the initializer receipt retains the pre-latent
parent pin. The two identities must not be substituted for one another.

## Execution and evidence boundaries

The unchanged experimental mixed runner uses direct ordinary HM K0 forward/
backward/base updates, never `LT.update` or a zero steering hook. Its existing
class rule gives G16/language6/skill10/actor0 and latent U0. Every one of the
eight latent files must remain byte-identical on each visit and final save.
Base/gain SRM and E-U continue from their own offsets; unused E-SRM remains0.
The new `65*G` backward quantization stream and separate latent seed0 are explicit.

Sparse cadence100 saves only the final step16 checkpoint. Existing one-context
rebuild logic reconciles gathered E/member-order state and trit optimizer state
before exact-N transitions. GPU settings are `attn=recompute attn_chunk=128
layer_recompute=1`, heap512MiB/four threads/free25% and an8GiB group ceiling.
The proposed16-update phase cap is120s; the measured N256/N512 resource path
peaked below5GiB, but the measured floor remains authoritative.

Each base/init/join/compiler/train phase is separately guarded and queued.
No failed job authorizes an automatic retry. Source hashes and hardlink origins,
fresh initialization receipt, final combined inventory, binary/source pins,
per-class target/loss metrics, counters, effective/master parameter changes and
all8 unchanged latent-file pins are retained. Full saved-state scans and fixed
language/skill evaluations follow under their own resource slots. A successful
pilot is numeric integration evidence, not learned actor coordination or quality.

## Actual bounded pilot result

All separately leased phases passed: base inventory/view1.585s/25,520KiB,
fresh native initializer0.269s/32,960KiB, joined full inventory1.315s/29,440KiB,
and compilation4.973s/969,472KiB. Minimum free memory was60% in these phases.
The actual full-model compiled Tern16-update numerical run passed in14.893s, peak
5,990,976KiB/about5.71GiB and minimum free30%, with no time/memory stop.
There were15 exact-N context rebuilds, and only the final step16 checkpoint was
saved. No old model authority or learned latent donor was imported.

An independent2.002s verification rehashed every original raw STEP file, every
selected fixed RUN member and every combined input-view member. All443 original
STEP hashes and all fixed/combined input hashes remain unchanged. Original cfg
bytes remain4x512. All76 base/gain SRM clock domains were checked, with active
domains314629→314645; embedding U314629→314645, unused embedding SRM0→0.
Final meta4 is `[4,16,0,0,67109,0,20261108,6,10,0]`, cursors
`[2,4,2,2,4,2]` and seeds `[20261108,0]`. Latent U remains0 and every one of
the8 serialized latent files is byte-identical to the fresh input.

Actual numeric changes include304 changed root NPY members and a changed final
embedding master. The existing native embedding update recorded139 trit flips
across the16 updates; a distinct final changed-trit count was not separately
measured. Per-class loss totals are6,299,043 Q16 over122 skill policy targets
and243,470,067 Q16 over1,918 language policy targets. These are training-visit
metrics, not held-out quality results or evidence of learned THINK selection.

The original443-file RAW896 inventory pin is
`ebe6bde427dd2c21a4f654b6e54451028efe4284d203d7b32f66748b238b2c7e`.
Fixed RUN inventory pin:
`c0906e54822a5a4d96b6ba8f8128e648ea2bf1e727ce47fceb8b33e8bb337ea3`.
Pre-latent base input inventory:
`9430d021141a91ce7ce1ff0fadf8963883db80f4367188f3c61656584b9f5234`.
Final combined input inventory used by training:
`c73d2cf3dc0d47f87d86aa19d33b9f142f11b0f3e5efa0d6ffc1f3102ba039b2`.
Fresh initializer receipt raw SHA:
`f6651282c55ad71f985051c539097ceca8632e1f6eb55c02afc572da946fb534`.
Unchanged native PR321 trainer source SHA:
`69af504bffd898fd727a02cc37144322b513cee4cf19435df4ef882739360422`.
Compiled binary SHA:
`5a8fd92cb1b22913d5961931ba656b2b9badeb0306c195ff5190c67de3985943`.

Complete small evidence, per-visit metrics, command lines and terminal resource
telemetry are committed in `verification/fresh_mixed_896_pilot_20261108.json`.
Raw artifacts and the unbound checkpoint remain at ignored
`build/mixed_896_v1/train/step_16`. Quality evaluation and any later actor-phase
capture use their own fixed-source/gate decisions and resource slots.

## Hardware-evidence and guard review

The v1 run passed numerical/source/counter checks, but its retained log contains
no authoritative Metal-readiness or kernel-dispatch trace, and its guard did
not record the inherited TERN_NO_GPU value. Direct Metal execution is therefore
unconfirmed for v1. Source inspection shows that HT.GPU is true under DEVICEgpu
and the mandatory GPU-kernel API errors without a Metal device; this supports
a source-backed inference consistent with Metal, rather than a CPU claim. A
The successful v3 trace-backed replay below now reproduces all numerical state.
The original evidence bytes are
preserved separately at `verification/fresh_mixed_896_pilot_v1_original_20261108.json`
with raw SHA4bcd46f5…; the current evidence file qualifies the hardware scope.

The revised guard uses the active sys.executable, explicit NO_GPU0/DEVICEgpu
for training and NO_GPU1/DEVICEcpu otherwise. Training captures both GPU_LOG
and METAL_LOG and requires readiness plus actual named kernel-dispatch lines.
Source authentication and native execution share one monitored child process
group via exec, so streaming the existing c73d input is included in the phase
time/memory bound. Input, binary and all logical/mapping/profile pins are
checked; no base/init/compiler rerun is needed for the same immutable input.
Observers have2s timeouts. Finally cleanup sends TERM then KILL, checks owned
PID identities and remaining groups, preserves errors and handles empty sample
receipts. All present FIXED RUN metadata members are included in stat coverage.
New attempt/output/log names preserve every v1 artifact.

Delta joining now accepts exactly23 uniquely declared regular outputs plus the
receipt, rejects duplicates, symlinks, inode/path aliases, undeclared members
and invalid relative paths, and verifies the canonical inventory digest. A
small inspection confirms the existing v1 delta already meets that exact24-file
rule; its numerical proof need not be discarded. Small synthetic guard/delta
fixtures run without a compiler, model or GPU. Model replay uses a separate
resource lease, as recorded next.

The separately granted `metal_v2` attempt then authenticated all473 existing
c73d input members, recorded NO_GPU0/DEVICEgpu and both log controls, and
reached actual Metal execution on Apple M4 Pro. The retained same-child log
contains readiness and217 named kernel dispatch records, with no CPU fallback.
It subsequently hit the25% free-memory guard at24% free and stopped in6.832s
with SIGTERM, zero remaining owned/group processes and no cleanup errors. It
completed no optimizer update and wrote no final checkpoint. Thus it provides
direct hardware evidence for the partial first forward, not a successful
16-update replay or numerical comparison against v1. No automatic retry ran.

The failed attempt's complete small native log, telemetry and input-auth receipt
are committed under `verification/fresh_mixed_896_metal_v2_stop_20261108`.
The log raw SHA is
`b91076154dcfe7fd52200a2965d090e2103850326607a383a8f63c73c459cf2f`;
telemetry raw SHA
`262c54aa61d18bd615ec0678d7ee6c646803dc7f542cec30e1e511cf43a3f48b`.
All v1 artifacts remain intact. The separately authorized v3 replay below
completed after a stable prelaunch memory-headroom check.


## Complete trace-backed Metal replay (v3)

The root explicitly authorized one fresh retry after three bounded immediate
prechecks measured62%,62%,61% free memory over2.018s. The c73d473-file input,
logical/mapping/profile bytes,5a8fd native binary and GC512 settings were
unchanged. The new output is `build/mixed_896_v1/train_metal_v3/step_16`;
v1 and the resource-stopped v2 are preserved.

The same monitored/authenticating child completed all16 native updates in
14.5728s with NO_GPU0/DEVICEgpu and both trace controls explicitly recorded.
Its log contains `tern: metal ready on Apple M4 Pro` plus21,770 named GPU
kernel-dispatch records, with no CPU-fallback record. Minimum free memory was
25%, peak process-group RSS5,990,048KiB/about5.71GiB; the25% floor held.
Exit code was0, with no cleanup errors or remaining owned/group processes.

An independent2.777s streaming comparison rehashed all443 original raw STEP
files, every present fixed RUN member and all473 input members: every hash
remained unchanged. **All470 saved checkpoint files are byte-identical to v1**,
including every numerical parameter, optimizer member, latent file, seed,
class/cursor counter and metadata file. Per-visit metrics are byte-identical
too. All8 latent files remain byte-identical to fresh input/U0. Base/E-U clocks
end314645, unused E-SRM remains0, classes are `[6,10,0]`, and cursors are
`[2,4,2,2,4,2]`. Thus this complete direct-Metal execution independently
reproduces the earlier numerical result without retroactively inventing
missing v1 trace evidence.

The complete native trace is stored losslessly as `native.log.gz` alongside
telemetry, input authentication, prelaunch checks and independent comparison
in `verification/fresh_mixed_896_metal_v3_20261108`. The raw trace SHA256 is
`a39ee0cb4168115ccf6ff671275903c6298cbf88a86af74c2112dc2b619eed6b`. The saved checkpoint inventory digest is
`f553cc2d0c390506e7bfce11b005e820d1ceaf2621f1b25c0708523faf6edebd`.
The pilot proves native mixed ordinary-K0 execution/state continuity across
N20/25/32/40/256/512; it makes no held-out quality, actor, autonomous THINK,
portable-admission or serving-promotion claim.
