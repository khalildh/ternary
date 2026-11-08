# Ordinary K0 numeric foundation

This adds numerical helpers only. Existing fixed/bucket schedule validators,
data pins, metadata versions, actor authorization and external donor profiles
remain unchanged. No mixed dataset/job ABI is enabled. The proposed separate
mixed profile still needs its own explicit loader, pins, counters and admission
tests; K0 does not become accepted by an old K1/2 profile.

`LP.ordinary_forward(policy, tokens[N], targets[N])` uses the existing causal HM
forward with the latent hook removed and DXIN disabled. Targets retain existing
negative-one loss masking. `LP.ordinary_backward(policy, tokens, counter)` calls
existing HM backward with the supplied counter and the policy's existing base
seed, then collects matrix/gain gradients with the shared policy helpers.
`LP.update_base(policy, lr, clip)` runs the existing aggregate statistics/base
update path without invoking LT update. The caller owns valid supervision,
counter choice, checkpoint lineage and update scheduling; these functions do not
certify data or interpret an actor transcript.

Positive-K `LP.backward` uses the same factored reset/collect/finalize code.
`LP.update` still calls the base update followed by exactly one latent update,
preserving its prior numerical behavior. Every explicit `LT.forward` reinstalls
its own steering hook, so positive recurrence or dense K0 history after an
ordinary visit cannot silently use an unsteered context. Dense-history K0 still
uses its actual ledger with the current row overridden by initial z; it is a
different mode from an ordinary example that declares no latent history.

Clearing the hook is essential. An installed zero shift has the same forward
value, but at exactly plus/minus HI32 its strict clamp-interior derivative is
zero. The ordinary path bypasses that additional derivative. Passing zero
latent gradients or eta0 to LT update would also be insufficient: a U update
could change its counters, EMA/accumulator or random stream. The ordinary base
helper never calls it.

`LT.save_unchanged(train, source_step, output_step)` compares all current exported
latent parameter/gain/scale, effective/master agreement, accumulator, U metadata
and training metadata to the source's integer arrays. A mismatch refuses copying.
After those comparisons it stream-copies the eight original latent-v2 files
into a fresh payload directory. This retains valid source JSON/NPY formatting,
which regeneration with `LT.save` could change even when numeric state is equal.
The incoming payload must already have the serializer/schema and source
inventory validation supplied by the trusted parent package; this helper is not
donor admission or a new provenance/certificate validator. After a positive
update use the normal serializer for the new state, rather than copying stale
source bytes.

Five tiny native CPU checks passed in 4.85 seconds. They establish:

- Ordinary policy versus direct HM hidden states, grouped readout/loss, every
  matrix/gain gradient and four real base updates, under matched explicit
  backward counters and separated base seed123/latent seed0, with both SRM and trit E.
- Masked positions have zero direct readout gradients/loss; base/head master and
  effective quantized weights actually change. Latent weights, accumulated U
  state, EMA/normalizer and counters start nonzero through two real native warmup
  updates, with their recorded eta/gamma, then all eight files stay byte-identical at every
  ordinary visit/save, sparse versus dense checkpointing and split-process resume.
- Correct dense-history K0 forward/gradients after ordinary mode, no recurrence
  gradients, and an explicit plus/minus HI32 control demonstrating why retaining
  a zero hook would differ from ordinary backward.
- Source JSON reformatted with whitespace and a semantically identical NPY
  header remain byte-identical through resume. A changed U accumulator refuses
  the unchanged-state serializer before creating an invalid payload.

Six existing positive-K policy/backward regressions passed in 7.62 seconds with
two GPU skips, including joint updates/resume, sparse cadence, tiny same-position
policy fitting and h0 THINK gradient contribution. No full-model K0, N256/512
resource proof, new mixed counters/schedule, donor acceptance or quality benefit
is claimed by this foundation.

The staged tiny native Metal proof passed on
`ceebdbe3dd02f0f6b7ab37087b46f0366306c8ba`: pytest 7.37 seconds, guarded whole
process 8.002 seconds, minimum 51% free memory, sampled process-group peak
944,240 KiB below 1 GiB, no stop/cap. It repeats direct-HM parity, canonical
fast-head gradients (scratch outside current RF is not gradient state), real
base updates, all 98 serialized numeric arrays equal between CPU/GPU, all eight
latent files byte-preserved, dense/sparse and separate-process resume, formatting
preservation, U-mismatch refusal and saturation controls. Latent U stays at its
two warmup updates while ordinary E-U reaches4 and E SRM stays `[0,0]`.
Source pins and telemetry/log are retained under ignored
`build/k0_gpu_telemetry.json`, `build/k0_gpu.log`, `build/k0_gpu_evidence.json`
and the complete `build/k0_gpu_case` fixtures.
