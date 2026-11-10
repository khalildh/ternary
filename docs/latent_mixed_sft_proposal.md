# Mixed ordinary SFT and actor phases: numeric audit and proposal

Status: design only, not an accepted data/job/training ABI. PR314's ready head
`2372e8c75162548b925381791816b28acba6f403` is unchanged. Audit used that tree's
`latent_train`, `latent_policy`, `latent_bucket_schedule`,
`latent_schedule_portable`, `latent_phase_state`, and existing HM/HT mask/update
paths. No production changes, training, GPU work or actor-owned edits were made.

## What can already be reused

`LT.create` accepts max K0, `LT.forward` accepts targets `[1,N]`, and
`LT.backward_policy` visits phase0 once then stops before recurrence backward.
Its phase0 forward correctly retains earlier committed ledger rows and always
replaces only the current last row with `initial_z`, including when nonzero z0
differs from `ledger[last]`. Earlier committed steering is a constant boundary.
Thus the numeric unroll supports K0 with nonzero history; the schedule/data/CLI
currently prohibit K0. Existing nonzero-history proofs cover the phase0 forward
of positive-K runs, not a mixed K0 optimizer contract.

Two changes are essential before ordinary SFT can use the same schedule:

1. `LP.update` always calls `LT.update`. Zero latent gradients are insufficient:
   the U rule can still alter accumulators/EMA, advance its step and random
   stream, and rewrite latent metadata. Ordinary updates must never call it.
2. An installed zero steering hook is not identical to having no hook in
   backward. `HM.latent_forward` records a strict clamp-interior mask. At exactly
   plus/minus HI32, a zero shift leaves forward unchanged but its hook masks the
   backward gradient. Ordinary zero-state SFT must use `HM.clear_latent`, with
   no DXIN injection. This saturation boundary needs an explicit regression.

For ordinary examples, prefer direct existing `HM.forward`/`HM.backward` plus
the current base/head update, rather than running an unnecessary checkpoint
recomputation through LT. Factor LP's existing gradient collection and base-only
update into shared helpers; retain its gathered-E row masking/union and aggregate
statistics handling. Positive-K LP continues the same math and then calls LT
update. No new optimizer or gradient quantization scheme is needed.

An ordinary context may initially reuse the bounded LT-created context/storage
after clearing the latent hook. This saves a second model implementation. A
later allocation optimization can omit unused LT scratch; it is not required to
avoid the large on-disk zero ledgers. Restore actor hooks only on an explicitly
constructed positive-K context, never via residual ambient flags.

## Small versioned data extension

Propose logical schedule **v3**, a new mixed bucket manifest/pin kind, and native
bucket meta **v4**. Names/version assignment need external owner agreement.
Preserve v1/v2 schedule loading, their old pins/bounds, and meta v2/v3 behavior.
Do not extend an existing schema in place to accept new classes or absent files.

Each new logical entry explicitly carries:

- `class`: `language_sft`, `skill_sft`, or `actor_phase`.
- Existing explicit ID, N/K/S and a versioned bucket content pin.
- `state_encoding`: `implicit_zero` or `dense_committed`.

Initial supported profiles:

| Class | K | Exact N | State |
| --- | --- | --- | --- |
| language_sft | 0 | 1..512, with 256 then512 separately proved | implicit_zero only |
| skill_sft | 0 | 1..512, same bounded proof | implicit_zero only |
| actor_phase | 1 or2 | existing 1..64 | existing certified dense committed state |

The same separately pinned mapping format from PR314 resolves explicit IDs.
Logical v3 gets a new raw identity; a changed curriculum is not the existing
identity-preserving v1-to-v2 portability transition.

Ordinary data keep `tokens.npy int64[S,N]` and
`targets.npy int64[S,1,N]`. Targets are next-token IDs or -1, with the existing
HM meaning: zero CE and zero direct readout gradient for masked positions. A
prompt token can still receive contextual gradient from a later unmasked answer;
masking is not detaching its representation. No extra phase row or THINK target
is fabricated. Exact N is preserved, without padding to a maximum context size.
Reject examples with zero supervised targets in this initial profile, so a
zero-loss example cannot silently advance weight decay/optimizer state.

Implicit-zero buckets have **no** `ledger.npy` or `initial_z.npy`. The new bucket
pin inventories both as explicitly absent and binds the state declaration and
manifest bytes. Reject dense/implicit mixed files instead of silently ignoring
them. At runtime zero state is a declared context mode, not a decoded per-example
ND tensor. At D768/N512, one dense int32 ledger costs 1,572,864 bytes per example;
the two ordinary arrays together cost 8,192 bytes per example before headers.
Keeping a single device scratch ledger, if needed by context allocation, does
not multiply dataset storage by S.

The ordinary manifest must bind source renderer/tokenizer/vocabulary/profile,
loss-mask origin and per-example document/episode boundaries and hashes. A
trusted producer certifies that each example starts without committed latent
history and contains no successful latent steps. Do not infer that from absent
files. The first profile should exclude the added latent THINK control token
from ordinary inputs/targets; a later explicit refusal-transcript profile could
permit its documented committed-THINK-plus-ERR behavior. Base-vocabulary legacy
tokens such as closing-think remain ordinary committable tokens when the source
contains them. Never rewrite a successful latent step as an input token.

For skill SFT, retain the existing source/role ledger and mask externally forced
tool responses, opaque runtime fields and other non-policy targets according to
the pinned dataset producer. A skill sample with prior nonzero latent history
cannot declare implicit zero. It needs a future explicit dense-state K0 profile
and capture certification, even though LT already supports that phase0 math.
No changes to the existing actor record/authorization producers are proposed.

Keep the existing 8 MiB per-file pin bound by sharding S. New implicit inventories
avoid hashing dense zero files entirely. Tokens/targets must still be validated
for exact shape, integer dtype and vocabulary bounds. Larger N is an explicit
profile change, not removal of resource guards. First B1 only, existing model
query/RoPE/YaRN/grouping/masks, one live context, no extra caches or KV positions.

## Update and counter contract

On an ordinary visit: clear latent hook and DXIN; run one ordinary causal
forward/backward; apply existing base/head/gain/E update once; do not run latent
norm/recurrence/backward/update at all. All eight latent-v2 serialized files,
parameters/scales/gains, U accumulators/EMA/normalizer/seed/steps/flips and last
eta/gamma must remain exactly unchanged across ordinary-only updates and saves.
Reuse/copy the original immutable latent payload on an ordinary-only save when
necessary to retain byte identity; do not regenerate a different description
and call it unchanged. If earlier positive steps in the same run changed that
payload, serialize that current state once and keep its identity thereafter.

On an actor visit: run the existing authorized K1/2 phase targets, base/head
aggregate update once, latent U update once. K2 means two successful recurrence
steps but **one optimizer update**, not two latent optimizer counter increments.
Skip-state guarantees do not apply to positive actor training.

Proposed mixed `bucket.meta.npy int64[10]`:

```text
[4, G, next_schedule_position, latent_seed, lr, latent_offset, base_seed,
 language_updates, skill_updates, actor_updates]
```

Enforce `G = language_updates + skill_updates + actor_updates` and
`latent_U_steps = latent_offset + actor_updates`. Ordinary updates increment G
and their own class count only; actor updates increment G and actor count. Per
bucket record cursors and global schedule cursor advance on every valid visit.
Keep base optimizer-family offsets independent: E SRM ct0 can stay0 while E-U
advances, and frozen/unused gain or matrix families follow their existing rules.
Do not require all family counters to equal G or each other.

For an explicitly audited all-positive legacy schedule, a curriculum transition
can carry old G into actor_updates, set language/skill counts0 and preserve the
old numeric latent offset. It must preserve every learned/U/SRM value and seed.
This is an explicit new-objective transition with a pinned source inventory and
mapping of unchanged bucket IDs/pins/cursors. New bucket cursors and the new
order's initial slot must be explicitly declared in that receipt, not silently
reset. Old logical bytes and origin are retained as history. Unknown old class
history cannot be guessed. Old readers must reject mixed meta v4.

## Seed streams and normalization

Pin a gradient-counter profile: retain the current joint convention
`counter = 65 * (G + 1) + phase` for HM backward and positive recurrence backward,
using existing separated base and latent seeds. Ordinary has phase0 only. Latent
U's own random counter still advances only on actor updates. No entropy is
consumed by a mutable global PRNG; explicit counters and seed domains select the
existing streams. Persist them with source offsets and class counts.

This makes a K0 update comparable to ordinary HM SFT with that same explicit
backward counter, mask, state and optimizer options. It does not imply bitwise
equivalence to the standard SFT CLI's differently numbered steps. Alternating
ordinary examples also changes later global backward counters; that is the
declared mixed profile, not an exact replay of actor-only training.

Keep existing integer gradient aggregation, clipping and update scaling. Do not
introduce a silent per-class loss average, new learning rate or rescaling. The
existing update/clipping logic depends on context length as well as gradients;
512-token and short actor visits are not equal objective mass. Log supervised
target counts, phase counts, class loss, gradient/clipping statistics and visits.
Pin deterministic class ratios/order in the logical schedule. Choose ratios
using supervised language/skill/actor target mass and measured retention, not
one visit equals one unit of language. Additional weighting would need a
separately specified numerical profile and reference proof.

## Required staged evidence

1. Read-only schema/pin tests: absent state accepted only with certified ordinary
   declaration; extra files, invalid mask, wrong split/profile/shape, all-masked
   examples, unsupported K/class/encoding and changed mask/sidecar bytes rejected.
   Existing v1/v2 fixtures must retain exact acceptance, pins and numeric results.
2. Tiny CPU ordinary K0 versus direct HM SFT under identical explicit counters:
   hidden/readout/loss, full gradients including gathered E and gains, one and
   multiple base/U updates, masked assistant and forced-skill targets. Include
   saturated plus/minus HI32 zero-hook control; bypass must match ordinary HM.
3. Initialize latent state with nonzero weights, accumulators, EMA, counters and
   recorded eta/gamma, then prove every latent file byte-identical after K0-only
   updates, sparse saves, context changes and separate-process resume. Show base
   effective/quantized updates are nonzero; zero gradients cannot substitute for
   the skip-update proof. Actor update afterward must resume the preserved U.
4. LT dense K0 numeric control with nonzero initial z and earlier committed rows:
   h0/base gradients match direct steered HM, no recurrence gradient/update. This
   does not admit nonzero state under the ordinary implicit-zero data profile.
5. Tiny mixed `language0 -> actor1 -> skill0 -> actor2 -> language0` proof versus
   explicit save/resume every visit, sparse cadence and CPU/GPU reference. Check
   every family state, each class count, all cursors, both seeds, offset relation,
   preserved latent bytes on individual K0 visits and source immutability.
6. Tiny N256 then512 CPU/GPU resource/parity tests. Only then request one bounded
   full-model mixed probe, measuring peak memory and enforcing the 25% free
   floor. One-context reuse is a plan, not an established full-model N512 bound.
7. Quality-bearing run remains gated by frozen ordinary/assistant-language
   retention, skill correctness and heldout actor benefit plus matched K0 and
   extra-pass controls. K0 support prevents forced reasoning on replay but cannot
   guarantee absence of shared-base forgetting. Preserve weak-language prompt
   regressions and stop/reject candidates that fail the existing quality gates.

The external package owner must agree a new mixed job/inventory/profile before
enablement. Their current positive-K joint contract must keep rejecting this
profile until it validates class-specific update allowlists, latent unchanged
on K0, independent counters/cursors and exact single-donor native replay. No
blending, optimizer reset or relaxed old offset/pin checks are proposed.
