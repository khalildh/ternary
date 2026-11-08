# Mixed SFT compatibility review from the joint package owner

Reviewed proposal commit `b200f6399eac739a0af21d11683a1bd727d06d3e`, file
`docs/latent_mixed_sft_proposal.md`, SHA256
`e8dd771a3326a329e34b4a0846f847356a8f398c8c35c0f3a78f465e8b7ebaa9`.
This is design agreement with conditions, not a new accepted executor or data ABI.

The proposed logical-v3 / bucket-meta-v4 design is compatible as a **separate
mixed ABI**, provisionally `integer-hybrid-joint-mixed-buckets-v1`. Do not broaden
PR315's `integer-hybrid-joint-buckets-v1` to accept it. That positive-K contract
continues to require K1/2, dense state and the existing latent/phase offset rule.

| Schedule | Bucket meta | Scope | Joint admission |
| --- | --- | --- | --- |
| raw v1 | v2, seven cells | Existing K1/2 dense state | Explicit portability transition only |
| logical v2 | v3, seven cells | Existing K1/2 dense state | Current unqualified native mechanics path |
| proposed logical v3 | proposed v4, ten cells | Explicit language/skill K0 and actor K1/2 classes | Not implemented or admitted |

## Required numerical boundary

Ordinary implicit-zero K0 must clear latent hooks and DXIN and take the direct
ordinary HM forward/backward and existing base update. It must not call
`LT.update`, run a latent recurrence, or substitute an installed zero hook.
The latter changes backward at exact saturation boundaries; zero gradients also
do not freeze U accumulators, moments, counters or random streams.

Every one of the eight serialized latent files must remain byte-identical on
each ordinary visit, ordinary-only save and separate-process resume. This includes
JSON formatting and last eta/gamma, not just parameter arrays. If an earlier
positive visit changed the state, compare to that current state. A later positive
visit must resume it, rather than reconstructing or resetting its U state.

The proposed class counts resolve the offset incompatibility:

```text
G = language_updates + skill_updates + actor_updates
latent_U_steps = latent_offset + actor_updates
```

Schedule and record cursors advance on every visit. Positive K2 still makes one
latent optimizer update. Existing base SRM domains and E-U keep their independent
native counters; neither equation is a license to rewrite those counters.
The declared `65*(G+1)+phase` backward counter is part of the new profile and
must match the direct HM control. It is not a claim of equivalence to a different
ordinary SFT CLI's counter numbering.

## Required data and identity boundary

Use a new bucket content-pin kind covering class, state encoding and exact
manifest/sidecar bytes. Ordinary implicit-zero buckets omit both dense state
files and reject either file if present. A trusted source receipt must certify
zero committed history, renderer/tokenizer/vocabulary/profile, document or
episode boundaries, masks, token origins and split provenance. Missing files do
not establish these facts. A prior successful latent step cannot be recoded as
an ordinary input token or inferred to have never happened.

Keep actor dense N1..64 / K1..2 unchanged. Ordinary N1..512 is a separately
bounded profile; N256 and N512 require their own native CPU/GPU resource/parity
proofs. All-masked records fail. Preserve exact N, integer dtypes, vocabulary
bounds, the 8MiB per-file limit and complete file inventories. Runtime-forced
skill tokens remain masked under the pinned producer. The first ordinary profile
excludes the added latent THINK control ID and does not silently accept a dense
K0 skill history. Ordinary base-vocabulary text remains text.

The physical mapping schema can remain version1 because it binds the raw logical
schedule SHA. Its new caller must explicitly validate logical v3. Existing v2
validators must continue rejecting v3; do not make every old mapping consumer
silently accept a new objective by relaxing its logical validator.

## Required curriculum transition and archive boundary

A transition to the mixed objective is distinct from identity-preserving v1-to-v2
relocation. Bind the complete trusted parent inventory, both schedule identities,
the audit establishing legacy class history, old-ID correspondence, all retained
bucket pins/profiles/cursors, declared new bucket cursors and the new initial
schedule slot. Preserve every learned/U/SRM byte and both seeds. Carry old G into
the actor count only when that legacy history is explicitly audited as such.
Positive K alone does not authenticate actor-origin data or model-chosen actions.
Unknown history must not acquire guessed zero counts or automatic cursor resets.

The new package/job checker needs class-specific mutable allowlists and counter
validation, including latent-file immutability across K0. Single-donor selection
must still use exact native replay. No legacy merger, averaging, optimizer reset,
browser dispatch, old offset relaxation or self-declared data receipt is implied.

## Evidence and serving remain separate

The proposal's staged direct-HM, saturation, nonzero latent-state preservation,
mixed cadence/resume, N256/N512 and CPU/GPU controls are required before a bounded
full-model mixed run. Ordinary and skill target mass, class losses, clipping and
update statistics must be measured; a visit is not a fixed amount of objective
mass. Existing held-out language, skill and actor quality gates remain fixed.

The current `local-native-v3` serving profile disables actor, common, provider
and latent executors. Training persistent latent state does not enable any of
those capabilities or certify learned invocation. A fresh self-contained source
package must bind the protected runtime/profile before full-model admission.

The current positive-K native mechanics proof exercises an actual tiny GPU donor,
independent CPU replay and exact candidate selection. It does not establish K0
math, a mixed browser executor, full-model quality or model-peer coordination.

The main owner selected explicit fresh-zero latent initialization from the
preserved base224 for the next full-model mixed context. Its numeric initialization
profile, complete state pins and provenance must be separately versioned. Do not
graft trained latent state from smoke6 or a different base, and do not describe
initial counts as carried continuation. The sealed local-native package alone
has no latent/bucket/schedule state and remains nonlatent in serving.
