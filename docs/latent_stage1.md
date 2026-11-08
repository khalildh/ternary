# Stage 1 native latent recurrence and unrolled training

Experimental implementation, not a demonstrated reasoning improvement. Native
compiled CPU/tiny Metal exactness and a full-model frozen-base update/resume
pilot pass; joint-policy GPU update/resume checks and a genuine-prefix
full-model two-update smoke also pass. Matched held-out controls remain pending.
Production arithmetic is Tern; Python files are exact
references, initialization/export glue and tests.

## Quantization and compatibility

Version 1 remains the PR284 dense int16-master/int8-W8 contract, including its
old e=1 zero-output parity fixture. The new runtime can import it; the old serve
wrapper still has its documented limitations until separately migrated.

Version 2 is explicitly **trit-native**: effective W is -1/0/+1 and the stored
int16 master is exactly W<<8. Row scales are Q32; norm gains are Q16. Zero-output
initialization uses a meaningful nonzero row scale, independent of the old parity
fixture. The first training profile freezes row scales and norm gains but
computes/checks their gradients. No new optimizer is invented: W uses the
existing U trit rule, with K.etrit_row on subsequent GPU steps. The documented
first-step statistics/update and normalizer/EMA control path is Tern host code,
not Python. All optimizer accumulators, EMA limbs, seeds and counters persist.
Metadata records the freeze profile, effective flips and optimization steps;
trained=true requires actual nonzero effective weights and updates. It does not
mean held-out benefit has been established.

## Runtime contract

`examples/latent_runtime.tern` exposes `load`, `load_training`, `new_state`,
`capture_commit`, `reason_step`, `reset`, `save_state`, and `restore_state`.
Shared parameters are immutable within a live session; each actor has private
z/h, committed token, cache binding, controller metadata and steering ledger.
`st.valid` and `st.committed_position` are int64[1] device witnesses written
in the same capture kernel as h/token. Compiled authorization must require
valid=1 and exact current position before spending a latent budget; fresh epoch
uses a new private decoder/numeric state. Snapshot position is reconstructed
from existing validated cache metadata, so the state serializer is compatible.
Norm/matvec/update/capture use GPU kernels on the GPU route. Metadata dispatch
checks may synchronize a control scalar; no host tensor norm/matmul updates z.

The controller owns action sampling, k/actor-total/run-total budgets, refusal
framing and work accounting. It passes an int64 control vector:

`[allow, actor_id, error, k_after, actor_total_after, run_total_after, revision, source]`.

allow=false is a strict state/cache no-op. A successful step uses the separately
stored committed token, never the sampler's proposed THINK in Dec.TOK. It
re-encodes the existing last position, rewrites only that slot's upper-layer K/V,
and leaves position/context length unchanged. Resident final hidden and QW/QA
remain usable by the existing grouped `Dec.skill_sample`, preserving its joint
probabilities, padding, compiled forcing and permission masks. No separate halt
head or flattened grouped-logit argmax is introduced.

The actor owner wraps re-encoding as LATENT_REENCODE so tools/parsers/logical
clocks do not advance. Successful THINK consumes the existing PR285 work unit;
refusal may commit THINK then ERR under the existing protocol, without counting
a successful latent step. `reset` preserves committed hidden/history as legacy
latent_reset does, while resetting working z; whole-actor reset uses a new state.

## Training API

```text
import latent_runtime as Lat
import latent_train as LT
lp = Lat.load_training(STEP, c)
tr = LT.create(c, baseParams, lp, gpu, max_k, seed)
tape = LT.forward(tr, tokens, phase_targets, committed_ledger, initial_z)
LT.backward(tr, tape, optimizer_step)
flips = LT.update(tr, eta, gamma)
# or LT.step(tr,tokens,phase_targets,ledger,z0,eta,gamma)
LT.save(tr, NEW_STEP)
LT.restore_optimizer(tr, PREVIOUS_STEP)
```

Initial profile: one causal prefix (B=1,T=N), targets `(K+1,N)` int64, token
inputs `(N,)` int64, committed ledger `(N,D)` int32 and initial z `(1,D)` int32.
Each target is the original vocabulary token, -1 where unsupervised: h0 can
target THINK, intermediate phases THINK, and final phase a real action. THINK
is never appended to input/context. Every phase uses the original grouped CE.

Earlier positions keep their own committed/final steering. **The current last
row always uses initial_z at phase0, and z_k at phase k**; ledger[last] is not
allowed to silently override initial_z. A legacy reset snapshot with cached h
encoded under an older z must first be materialized into a coherent training
state. The trainer stores O(KD) recurrence tape and recomputes one model context
at a time. `HM.X[NL]` is the pre-final-norm h. Reverse mode includes both the
accumulated-z identity path and h-through-re-encoding path. Gradients truncate
across earlier commits, not between steps of the current recurrence.

Quantized operators use the repository's STE gradient contract. Clamp gradients
are zero at saturation/boundaries. This is not the literal derivative of discrete
rounding. The latent backward PRNG stream is 7000; phase index is step*65+phase,
and error quantization retains the logical last-row index N-1.

`tr.grad` is Q20 D×D; `tr.gain_grad` is Q24 1×D. Frozen latent-only backward does
not teach h0 to choose THINK. To train policy jointly:

`LT.backward_policy(tr,tape,step,train_base,phase_callback)`

runs the existing HM backward at every phase, including phase0, and invokes
`phase_callback(ctx,baseParams,phase)` **before scratch reuse**. The callback
must copy/accumulate gradients before returning, never retain mutable scratch
views, and never update weights during the reverse unroll. GPU callbacks own
and close their own GPU batch. Update parameters only after all phases finish;
if accumulating raw gradients, refresh the optimizer's aggregate statistics as
the existing trainer requires.

With train_base=true, ordinary head/base gradient buffers must exist. A full
V×D head gradient is expensive at the real vocabulary. Existing HM LoRA paths
can instead accumulate adapter gradients while base matrices remain frozen;
head-only/LoRA dispatch, optimizer application and memory preflight belong to
the root trainer integration. No encoded-THINK SFT approximation substitutes
for this same-position phase loss.

## Evidence so far

- Four legacy/trit × zero/random compiled CPU recurrence cases match the exact
  grouped reference, including private token identity, history/KV preservation,
  zero-module/base parity, strict refused-control no-op and restored continuation.
- Exact compiled CPU unroll, dW/dg, trit/master updates and optimizer resume match
  the independent integer reference after weights become nonzero. Tests include
  nonuniform committed history and initial_z/ledger-last mismatch.
- Independent smooth-shadow finite differences check the K-step grouped-CE
  recurrence, including h feedback and the z identity path. Integer gradient
  quantizer results are averaged for that surrogate comparison.
- Explicit policy test: h0 THINK CE produces a nonzero grouped-head gradient;
  final-only supervision produces zero phase0 head gradient. Phase accumulation
  differs and input/context length does not change.
- Tiny D32/L2 Metal: recurrence/capture/grouped scores/state restoration and
  unrolled backward, dW/dg, phase h/z/loss, master/effective trit updates and
  optimizer state match the reference exactly across three updates. Two GPU
  tests passed in 10.21s (whole guarded process 10.41s), using the explicit
  single-job lease. This is numeric correctness, not a full-model result.
- Latest focused CPU run: 13 passed, 2 GPU-lease-gated tests skipped in 7.96s;
  the two gated tests were run separately under the lease and passed.
- The first full D768/L12/V179334, N8/K2 Metal pilot loaded the frozen
  checkpoint and passed K0/K1/K2 zero-update hidden/grouped-loss parity, then
  failed with division by zero during its first backward. No update or trained
  checkpoint was accepted. It exited after 5.08s with at least 62% free memory;
  an instrumented repeat identified the latent trainer's freeze-mode mismatch:
  mode1 trains an image projector, and the real checkpoint has DI768. The
  frozen projector has no gradient storage. Explicit mode2 now freezes all base
  parameters while preserving mode1's projector-only behavior. Tiny compiled CPU
  regressions with DI0 and DI32 match reference gradients/masters over two
  latent updates.
- Corrected full-model Metal pilot **passed** at a15f43a: D768/L12/V179334,
  NG246, DI768, B1/N8/K2, layer6, frozen base. K0/K1/K2 zero-module hidden/loss
  controls, complete backward, two actual latent updates, changed upper output,
  unchanged K0 base and exact restored step1-to-step2 continuation all passed.
  The whole guarded process took 4.10s, minimum free memory57%, peak child RSS
  about561MiB (Metal shared-memory allocations are also covered by free-memory
  monitoring). Gradients had507648/546811 nonzero entries; the updates flipped
  6165/11644 trits, leaving17497 effective nonzeros. Final-target training CE
  changed295455 to57996 Q16; h0 THINK CE remained918019 because base was frozen.
  This single prefix measures mechanics and fitting, not held-out benefit.
  The separate same-position policy trainer has CPU evidence above; it was not
  used in this frozen-base full-model run.

Full-model autonomous THINK selection, matched held-out reasoning benefit and
retained-language results remain required. The structural full-model pilot
does not establish these outcomes.

## Same-position policy training pilot

`latent_policy.tern` accumulates every phase's existing HM matrix/gain gradient
before a single parameter update; device additions saturate symmetrically to
the existing int32 gradient range. It refreshes `HM.gsq` from the aggregate and
uses `HM.update`, then the existing latent trit update. No weight changes during
the reverse unroll. This initial profile trains the full base/head and requires
their ordinary master/gradient/momentum storage plus one gradient accumulator;
it is considerably larger than frozen latent-only training. A full-model run
still needs a separate resource lease and estimate. LoRA/head-only dispatch is
not implemented by this module.
The gathered GPU head's off-row gradients are stale by design. Phase
accumulation masks those reads by each phase's RF, preserves the union of rows,
and recomputes aggregate E row statistics before the optimizer. Its dedicated
CPU/GPU/resume parity cases passed under a separate small GPU lease: both SRM E
and trit E match every saved numeric parameter/optimizer array after two
updates, and GPU split continuation is exact. Together with the new readiness
runtime GPU case, three tests passed in10.49s (whole guarded process10.78s,
minimum free memory67%). This is D32/L2 evidence, separate from the frozen-base
full-model pilot.

The new standalone CLI is:

```text
latent_policy_train latent-policy BASE_STEP LATENT_STEP DATA OUT STEPS \
    from_opt=1 lr=... etrit=1 ckpt_every=100
```

The explicit `latent-policy` first argument avoids the imported existing
trainer's other command modes. Importing that trainer also sets TERN_DEVICE to
auto and TERN_GPU_BATCH_MB when absent; set the desired environment explicitly.
Production forward/backward/update arithmetic remains Tern. The data files are
`tokens.npy` int64[S,N], `targets.npy` int64[S,K+1,N], `ledger.npy` int32[S,N,D],
and `initial_z.npy` int32[S,D]. The initial CLI accepts N<=64,K1/2, B1 and cycles
S examples. Controller source/permission/budget authorization and held-out split
IDs must accompany real actor data in its independently checked metadata; these
raw arrays alone do not establish that a successful THINK was authorized.

`OUT` must be a new directory with an existing parent. Existing directories,
symlink aliases and descendants of base/latent/data inputs are refused before
metadata writes. Each checkpoint directory is exclusively reserved before its
first write. Resume always writes to a fresh run; it never rewrites its source.
`ckpt_every=100` saves at global step multiples of100 and always at the final
step of this invocation; `0` saves only the last. Per-step phase losses/counts,
record/next cursor and update counters append to run-level `metrics.jsonl`,
outside each immutable checkpoint's model inventory.

Fixed-bucket dataset pinning uses canonical ordering of the four array files,
binding declared exact dtype/shape, byte length and actual SHA256 file bytes.
Optional `phase_metadata.jsonl` and `phase_manifest.json` are included, with
absence bound explicitly for synthetic fixtures. `dataset.pin` is the SHA256
of the resulting versioned inventory, saved with the run and checkpoint;
changed arrays/authorization metadata or an unpinned legacy policy resume are
refused. Hashing uses the existing Tern SHA implementation with an8MiB per-file
limit for this bounded pilot, avoiding a giant byte-to-integer allocation for
future dense ledgers. Larger datasets require streamed/sharded input handling.

`from_opt=1` carries existing base optimizer state. Explicit `from_opt=0`
restarts that optimizer and is recorded as such; it does not erase a loaded
latent optimizer. Ternary E requires `etrit=1` when its prior U state exists;
the existing trainer saves/restores that state and its settings. Checkpoints
contain full base parameters/rules, latent parameters/U state, model cfg,
tokenizer/feature metadata, original native metadata source reference,
`dataset.pin` and `policy.meta.npy` int64[8]:
`[1,policy_steps,data_cursor,seed,lr,N,K,latent_step_offset]`.
The offset supports starting policy training from a separately trained latent
module; resumed latent_steps must equal policy_steps+offset. The surrounding
integration must bind source/dataset/component hashes in the final manifest.

`seed` owns latent U and latent recurrence quantization. `base_seed` (default
`seed`) independently owns base rule-state reconstruction/E U and the HM
backward gradient quantizer. `policy.seeds.npy` int64[2] persists both values and
resume validates them. Generic LT defaults retain their prior coupled behavior;
the joint wrapper explicitly sets `LT.set_base_backward_seed`. The preserved
PR289 base uses20261108 while the structural latent module uses0, so its joint
pilot must pass `base_seed=20261108 seed=0`. No state is restarted to resolve
that mismatch. Joint phase quantization uses its own global step*65+phase
counter; this new phase objective does not reproduce an ordinary SFT step.

Tiny CPU fitting establishes a concrete training path: 20 same-position
updates changed a D32/L2 fixture's exact grouped choices from its initial
non-THINK choice to [THINK,THINK,action], with no position advance. These are
synthetic fixture IDs. Two-update continuation is exact across every saved
numeric parameter/optimizer array for both SRM E and trit E profiles. This
does not establish generalization, real actor autonomy or full-model benefit.

Sparse-cadence CPU checks compare four uninterrupted updates with a save every
step versus only the final save, and against a two-plus-resumed-two split, for
SRM E and trit E. Every model/optimizer array matches; the independent
three-example cursor and phase metrics match. Source/alias preservation,
wrong dtype and changed-data/authorization resume rejection also pass. The
corresponding GPU sparse-cadence tests passed under a separate lease: two
SRM/trit-E cases in6.31s (whole guarded process6.68s, minimum free64%). Every
numeric parameter/optimizer file agrees with CPU, dense cadence and resumed
execution after four unsaved updates, including distinct base123/latent0 seeds.

Optional `capture_h=FILE` compares the first forward's complete phase hidden
tape against a certified decoder capture before any backward/update. A mismatch
stops with evidence; a match writes its SHA256 to run-level capture_match.txt.
The CPU reference match/tamper rejection test passes. This permits a full-model
smoke to verify the exact actor context instead of padding or changing data.
Actual phase hidden/z tapes are saved outside checkpoint inventory even on
mismatch. The first genuine N21/K1 full joint smoke stopped at this assertion
before any update: the capture driver had called Dec.new after setting HM
globals, which left its explicit decoder options at plain RoPE/querylevels0,
while the checkpoint requires YaRN[1024,8192]/querylevels4. Inputs and failed
evidence were preserved for corrected decoder capture. No trained checkpoint
was produced by that attempt (8.25s, minimum free44%, peak RSS about2.57GiB).
Corrected capture dataset `bb270c0324e87f894e66b2986edf7876723468d2d6aca596aa4b1e5bf67f76a5`
uses explicit querylevels4/trainedT01024/YaRN8192, and all eight phase tapes
match independent training forward passes before certification. The corrected
full D768/L12/V179334 N21/K1 joint smoke passed its independent pre-update
capture guard and performed two base/head+latent updates from carried optimizer
state, with one final checkpoint. It took6.71s, minimum free34%, peak child
RSS about4.17GiB. Inspection found59,615,809 changed masters and501,783 changed
effective W8 entries (including744 group-head entries and2 actual E trits),
5,392 changed gain entries, and17,639 changed latent trits. Source E/group/gain
rule steps313701 advanced to313703; latent steps2 advanced to4, preserving
base20261108/latent0 streams. These counts include the existing optimizer's
momentum/decay behavior, not only newly supervised gradient contributions.
The per-phase fitting losses were h0THINK1044230→1043626 and final-action
990638→921312 Q16. This is mechanics/fitting evidence; full-model autonomous
THINK choice, held-out reasoning and retained-language benefit remain unproven.

The next variable-bucket dispatcher will preserve exact N/K, use an immutable
ordered schedule plus a pin per bucket, and checkpoint global schedule position
and independent bucket cursors/profiles. It must reconcile authoritative GPU
model/member-order E/U state before replacing the one active model context.
The fixed-bucket trainer does not yet switch profiles on resume.

## Checkpoint serializer schema (native version2)

All arrays are ordinary NumPy files with explicit integer dtypes, no pickles.
The trained native serializer `LT.save` writes the following under STEP/latent/:

| File | dtype / shape | Meaning |
|---|---|---|
| meta.npy | int64[10] | version2, layer, kmax, trained0/1, D, weight_kind1=trit, optimizer_steps, cumulative_effective_flips, gains_frozen1, scales_frozen1 |
| lat.npy | int16[D,D] | exact master W<<8; every entry -256/0/+256 |
| lat.e.npy | int64[D] | row scales Q32; 0<e<2^29, frozen in this profile |
| lat.g.npy | int64[D] | norm gains Q16; absolute value<=2^31-1, frozen in this profile |
| trit.acc.npy | int8[D,D] | existing U accumulators; frac5 in this profile, bounds -128..127 |
| trit.meta.npy | int64[10] | t, cumulative_flips, rms_q, K, S, c, frac, seed, r2_hi, r2_lo |
| train.meta.npy | int64[8] | serializer2, optimizer_steps, seed, last_eta, last_gamma, gain_lr0, gains_frozen1, scales_frozen1 |
| latent.json | UTF-8 JSON | kind=latent, version2, layer/kmax/D/trained, quantization=trit, training_steps/effective_updates, gains_frozen/scales_frozen=true, backward=unrolled_ste_reencode, truncation=prior_commits, benefit=unestablished |

The U running mean square is exactly `r2_hi * 2^62 + r2_lo`, with
0<=r2_lo<2^62. The bias-correction c, normalizer K/S/rms_q, fractional
accumulators, seed and step t are all required for exact resumed updates.
`optimizer_steps` must equal trit.meta.t; cumulative flips must agree in both
metadata arrays. Native restore checks version, seed, freeze flags and those
counts before accepting rule state. Gains/scales have no active optimizer state
in this frozen profile; there is no omitted gain momentum.

Development initialization/weights-only export may have an eight-entry meta.npy
(the first eight fields); the runtime extends it with frozen flags in memory.
A trained distributable native checkpoint should use the full ten-field schema
and include the rule files above. Legacy version1 is distinct: five-field
meta.npy and dense int16 masters with int8 W8, not trit-native.

A package must verify layer within model NL, D matches model D, kmax1..64,
metadata agreement, master trit values, scale/gain ranges and all array shapes.
trained=true additionally requires positive steps/flips and nonzero effective
weights. It is an optimization-history statement, not a quality certificate.
The outer combined-checkpoint manifest must bind these files to the matching
base model/token-map/component hashes; shape compatibility alone does not
establish that a latent module was trained for a different same-width model.

Actor state snapshots are separately cache-bound: `.latent_meta.npy` int64[3]
contains state_version2, committed_position and caller-supplied cache identity;
`.latent_z.npy` and `.latent_h.npy` are int32[1,D], `.latent_token.npy` int64[1],
`.latent_valid.npy` int64[1], `.latent_control.npy` int64[8], and
`.latent_ledger.npy` int32[position,D]. Actor controller budgets remain the
controller's authoritative state and must be saved with the actor/cache bundle.
