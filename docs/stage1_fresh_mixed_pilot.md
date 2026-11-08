# Fresh ordinary K0 pilot on provisional raw step896

This staged local research job uses the root-selected raw step896 from
`runs/stage1-local-native-20261108-v3`. It is provisional, with no best/final or
serving promotion. Base and embedding U clocks start314629; embedding SRM is0.
Raw step896 has no preserved ordinary data-resume RNG, so this is an explicit
new joint objective/session with data cursors0, not exact ordinary-RNG resume.
No model input view, full inventory hash, initializer, compiler or GPU pilot has
yet been executed by this branch.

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
