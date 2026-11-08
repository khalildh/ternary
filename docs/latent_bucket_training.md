# Exact-N/K phase bucket scheduling

`examples/latent_bucket_train.tern` trains the same-position phase policy over
several causal-prefix lengths and latent budgets, without padding tokens or
inventing extra latent phases. It shares base parameters, existing base/E U
state, latent U state and gradient accumulators. Only one Policy context is in
the active descriptor list. On a shape transition it reconciles old SRM state,
materializes canonical trit E master from current E.W, drops the old descriptor,
then packs a fresh context from canonical weights. Old member-order E views
never supply the new parameters. Conservative GC/Metal allocation still needs
the external memory floor; this is not a claim of immediate OS page release.

The CLI is:

```text
latent_bucket_train latent-buckets BASE_STEP LATENT_STEP SCHEDULE.json NEW_OUT STEPS \
    from_opt=1 etrit=1 base_seed=20261108 seed=0 ckpt_every=100
```

The JSON schedule is pinned byte-for-byte and has this versioned schema:

```json
{
  "version": 1,
  "kind": "exact-phase-schedule",
  "buckets": [
    {"path": "data/train_N21_K1", "N": 21, "K": 1, "S": 1, "pin": "bucket SHA256"},
    {"path": "data/train_N35_K2", "N": 35, "K": 2, "S": 1, "pin": "bucket SHA256"}
  ],
  "order": [0, 1, 0, 1]
}
```

Paths are relative to the JSON file or explicit absolute paths. Bucket pins use
the exact fixed-bucket inventory from `latent_phase_io.tern`: four file hashes
with dtypes/shapes/lengths, then authorization and manifest sidecars. Every
actual file is checked before training. Limits remain N<=64, K1/2, 256 buckets,
4096 ordered visits and 8MiB per file. A bucket can contain S examples and owns
its own cyclic example cursor; the independent global schedule cursor advances
after every update. Changed schedule/order/profile/content is refused on resume.

The default accepts only version2 certified **train** actor manifests with
authorization, source-profile hidden parity and complete OTHER-buffer parity.
Its decoder profile must match configured query quantization/RoPE and Q15
probabilities. `allow_synthetic=1` is an explicit fixture override, not
certification. Validation buckets must remain outside the training schedule.

Checkpoints include the ordinary complete model/optimizer state and:

| File | Contents |
|---|---|
| bucket.meta.npy | int64[7]: version2, global phase step, next schedule position, latent seed, lr, latent-step offset, base seed |
| bucket.cursors.npy | int64[B], independent next example per bucket |
| bucket.profiles.npy | int64[B,3], exact N/K/S |
| bucket.order.npy | int64[M], immutable ordered bucket IDs |
| schedule.pin / schedule.json | Manifest SHA256 and exact bytes |
| policy.seeds.npy | base rule/gradient seed and latent U/recurrence seed |
| latent_origin.json | Initial latent source/class/steps/flips; no inferred quality certification |

`from_fixed=1` explicitly migrates a carried fixed-bucket policy checkpoint,
preserving its global phase step and latent offset while starting the new
schedule's independent cursors at zero. Without that flag the trainer refuses
this profile transition. Existing bucket resumes retain every cursor.
`ckpt_every` and always-final behavior match the fixed-bucket trainer;
per-update losses/counts/bucket/record/rebuild information live in run-level
metrics.jsonl, outside checkpoint model inventory.

Initial latent provenance is preserved verbatim across resumes independently
of whether the base optimizer is carried. Fresh-zero declarations require
zero effective weights and zero prior optimizer steps. Carried structural
pilots default to unreviewed, and an existing origin cannot be relabeled on
resume. A trained flag or fitting loss never establishes learned actor
coordination or held-out benefit; final quality selection needs separate evidence.

CPU proof uses exact N6/K1/S2 and N8/K2/S3 buckets. Six uninterrupted updates
with five context transitions match dense checkpoint cadence, a completely
separate save/resume process after every update, and a three-plus-three resume,
for both SRM E and trit E. All numeric model/optimizer files and independent
cursors match. Combined fixed/bucket CPU tests passed12 cases in9.18s. The two
actual Metal transition cases also passed in9.08s (whole guarded process9.75s,
minimum free64%, peak child RSS about786MiB), matching CPU and every explicit
save/resume array.

The full D768/L12/V179334 mechanics probe also passed four certified train
buckets N21/K1→N35/K2→N32/K1→N30/K2, with three context rebuilds and one final
checkpoint. It took10.84s, minimum free32%, peak child RSS about5.45GiB under
the25% floor and8GiB RSS guards. Carried E/group/gain rules advanced313703 to
313707; latent U advanced4 to8, matching global phase6 plus offset2. Schedule
position and all four S1 cursors returned to zero. The source donor is explicitly
`carried_synthetic_run3_and_actor_smoke_unreviewed`, certificate_verified=false,
benefit=unestablished. This measures full-model execution/state/memory; it is not
quality evidence or a promoted actor model.
