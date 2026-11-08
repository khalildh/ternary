# Stage 1 native latent recurrence and unrolled training

Experimental implementation, not a demonstrated reasoning improvement. Native
compiled CPU and tiny Metal exactness tests pass; full-model measurements and
matched held-out controls remain pending. Production arithmetic is Tern; Python files are exact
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

Native full-model correctness, actual training benefit, matched K=0 and
zero-update extra-pass controls, autonomous THINK selection and retained-language
results are still required. A tiny fitting fixture is not a full-model result.
