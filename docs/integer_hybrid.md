# The integer-only hybrid trainer

The recommended hybrid of triadic/README.md section 36 (attention whose keys and values are ternary, trained
straight-through, plus triadic FFNs) trained with **integers only**: every value of a training step (forward,
backward, parameter update, optimizer state) is an integer in a fixed-point format below; no float is computed
after initialization. The float32 trainer (examples/hybrid_train.tern, triadic/README.md section 52) is the model it
reproduces; this one answers whether the hybrid trains without floats, and how close it gets.

| part | file |
|---|---|
| the spec (numpy, exact) | `tern/intref_hybrid.py` (formats, ops, `Trainer`; CLI `steps`); the rule: `tern/intref_params.py` (`srm`) |
| tern: the model, tensor code (CPU path) and the GPU path's host code | `examples/hybrid_int_model.tern` |
| tern: gpu kernels (GPU path) | `examples/hybrid_int_kernels.tern` (36 kernels; 3 more for decoding) |
| tern: the rule | `examples/int_params.tern` (`embed16m`, `update_m`) |
| tern: driver (steps / train, checkpoints, resume) | `examples/hybrid_int_train.tern` |
| one-step gradient comparison with MLX | `triadic/hybrid_int_compare.py` |
| tests | `tests/test_hybrid_int.py`, `tests/test_hybrid_sft.py` (loss masks, SFT data), `tests/test_hybrid_e_rows.py` (E's per-step work on the touched rows, `elazy`) |
| activation dumps and the spliced LM loss for sparse autoencoders (`acts`, `splice`: [sae.md](sae.md)) | `examples/hybrid_int_train.tern`; `sae/`; `tests/test_sae.py` |
| images: the projector `proj` (cfg DI), `freeze=1`, data dirs with `train.img.bin` ([vlm.md](vlm.md)) | `tern/intref_hybrid.py`, `examples/hybrid_int_model.tern`, `examples/hybrid_int_train.tern`; `phase0/vlm_data.py`; `tests/test_vlm.py` |
| mixed AR / block-diffusion training (`mixed=`, attention masks; [diffusion.md](diffusion.md)) | `tern/intref_hybrid.py`, `examples/hybrid_int_model.tern`, `examples/hybrid_int_kernels.tern`, `examples/hybrid_int_train.tern`; `tests/test_hybrid_mixed.py`, `tests/test_hybrid_bd3.py` |
| decoding: incremental, ternary K / V cache, integer sampler ([below](#decoding)) | `examples/hybrid_int_decode.tern`, `examples/hybrid_int_gen.tern`; spec `tern/intref_hybrid_decode.py`; `tests/test_hybrid_decode.py` |
| LFM3's options: the global heads' RoPE (`rope_glob=`), a per-head output gate (`gate=1`) ([below](#lfm3s-options-positions-on-the-global-heads-a-per-head-output-gate)) | `tern/intref_hybrid.py` (`glob_tables`, `gate_mul`), `tern/intref_rope.py` / `tern/std/ropeint.tern` (`base=`, `nrot=`), the tern model / kernels / decoders; `tests/test_lfm3_arch.py` |

```sh
uv run python -m tern.compiler examples/hybrid_int_train.tern
# MLX's seed-0 initialization (quantized at load) and train_memory.py's windows, as the float runs:
./examples/hybrid_int_train train runs/hybrid-int-d192-10m init=runs/hybrid-tern-init-d192 \
    starts=runs/hybrid-tern-init-d192/starts_10m.npy tokens=10000000
./examples/hybrid_int_train train runs/my-run dim=192 tokens=2000000 seed=1      # tern's own initialization
uv run python -m triadic.hybrid_int_compare runs/hybrid-tern-init-d192 --batch 2 --seeds 4   # gradients vs MLX
```

A 1024-token window and a 32768-token vocabulary at d768 (12 layers, 8 heads, F 80; 4 × 1024 = 4096 tokens per step):

```sh
./examples/hybrid_int_train train runs/NAME dim=768 layers=12 heads=8 ffn_dk=80 vocab=32768 seq=1024 batch=4 \
    tokens=64000000 seed=1 data=data/fineweb-edu
```

The attention keeps B·H·T² Q15 probabilities per layer (128 MB per layer at batch 4) plus the scores and their
gradients: peak footprint 7-10 GB at batch 4 (10.4 GB over a 2M-token run with 10 checkpoints); batch 8 would add
~4 GB. Speed (M4 Pro, shared with other GPU work): 2.1-2.7k tokens/s, ~0.85× the per-token speed at seq 256 with the same
vocabulary; attention is ~30% of the step (`attn_r`, the backward's int64 sums, is the largest part), the cube's GEMMs
most of the rest. On an idle GPU (codeq 45, fine-tuning on data/sft-mix): 4.2k tokens/s, `freeze=1` 5.8k (4.1k / 5.3k
before one batch per step and the attention-backward / RoPE kernel changes); the per-kernel profile, how to take it
(`TERN_GPU_BATCH_PROF=3`) and the remaining opportunities: [gpu_training.md](gpu_training.md) "Profiling the hybrid
trainer".

### A base model over many sessions: warmup-stable-decay

`sched=wsd` replaces the cosine with warmup (10% of the first session's `tokens=`, or `warmup_tokens=`), then a
constant lr; `decay_tokens=N` (or `decay=F`, a fraction of `tokens=`) decays it to `lr_min` (a fraction of lr,
default 0.1; `decay_shape=linear`, the default, or `cos`) over the last N tokens. The schedule is kept in
`RUN/sched.npy`. Without a decay the run stays in the stable phase, so it can be extended and branched:

```sh
B=./examples/hybrid_int_train
$B train runs/base sched=wsd dim=384 ffn_dk=56 tokens=100000000     # night 1: stable to 100M (stop / rerun: resumes)
$B train runs/base tokens=200000000                                # night 2: continues, stable to 200M
# a usable model from any stable checkpoint (here 100M): a 10M-token decay in its own run dir
$B train runs/base-100m-d10m branch=runs/base/step_48829 decay_tokens=10000000
$B eval runs/base-100m-d10m/step_53712                             # its last step: 48829 + 10M / 2048
```

Extending equals a run started with the larger `tokens=` (bit for bit: the stable steps do not depend on it); a
branch (`branch=RUN/step_NNNNN` or `RUN/resume_NNNNN`, into a new run dir; the parent is only read) continues the
parent's data order and step count and ends where the parent would with `tokens` = its step's tokens + N and that
decay (bit for bit, `tests/test_hybrid_int.py`); pass the parent's `data=` (and `starts=`) again. A resume that
changes a decay already under way prints a note. The default `sched=cos` is unchanged (and its runs have no
`sched.npy`).

A branch keeps the parent's batch shape. To continue a parent's decay at another shape (a long-context stage: 4096 × 1
from a 1024 × 4 run), start a `from=STATE from_opt=1` run whose decay is the parent's own and began before its step 1:
`lr=` the parent's peak, `decay_tokens=` the parent's decay tokens, `tokens=` the parent's remaining tokens (rounded up
to whole steps of the new shape), `warmup_tokens=0` (no warmup: step 1 at the schedule's factor; any other value warms
up for at least one step), and `stop=` where the stage ends. `hybrid_int_train lr SCHED FROM TO` prints the lr of
those steps of a `sched.npy` (or a run dir) by the trainer's own `wsd_factor`, to check one schedule against another
(docs/long_context_phase.md "Step 0"; `tests/test_longctx_schedule.py`).

### No weight decay on the gains; resetting a gain

The decoupled weight decay (lr/10) applies to the matrices only. Until 2026-10 it applied to the RMSNorm gains (`ga`,
`gm`, `gf`) too, as MLX's AdamW does. The `gm` gains are scale-free for the loss (the FFN's codes are normalized), so
their gradient averages out and the decay alone drove every layer's `gm` down in lockstep: 1.0 → 0.40 at 150M tokens
in `runs/mix-d768-l12`, exactly exp(−Σ lr/10). `gain_wd=1` restores the old rule (to reproduce an old run bit for bit;
`Trainer(gain_wd=1)` in the spec). A wsd run records it in `sched.npy` (entry 8); a `sched.npy` from before (8
entries) resumes with the new default and a note; a cos run needs `gain_wd=1` on every resume.

`set_gain=NAME:VALUE[,NAME:VALUE...]` sets every entry of a gain vector (`L.ga`, `L.gm`, `gf`) to VALUE (Q16:
round(VALUE·2^16)) with a fresh optimizer state (momentum 0, normalizer and step count 0) at the start of this session
(give it once; a later resume without it continues from the saved state; `Trainer.set_gain` in the spec).

Layer 0's attention gain `0.ga` in that run (0.02; layers 1–11: 0.26–0.71) is not a decay artifact: it fell ~0.65×
per 15M tokens, far faster than the decay, and at 0.02 the decay is negligible. 1M-token arms from step 36622
(val on 262144 tokens): old rule 3.3993, no gain decay 3.3990, no gain decay + `set_gain=0.ga:0.25` 3.4586 (train loss
7.0 for the first ~400k tokens, then recovering; `0.ga` drifting back to 0.236), `set_gain=0.ga:0.05` 3.4013 (`0.ga`
back to 0.043). The gradient keeps layer 0's attention small, so continuing a run needs no reset:

```sh
mkdir runs/mix-d768-l12-v2
cp -R runs/mix-d768-l12/{cfg.npy,sched.npy,resume.npy,tokenizer.json,resume_36622} runs/mix-d768-l12-v2/
$B train runs/mix-d768-l12-v2 data=data/mix tokens=450000000      # (+ set_gain=0.ga:0.25 to force it; costs loss)
```

### Per-layer learning rates (`lr_layers=`, `lr_E=`, `lr_grp=`, `lr_proj=`, `lr_gains=`)

The lr can be scaled per tensor, for the "inspect during training, adjust rates" loop (`scripts/inspect_ckpt.py`
reports what each layer does to the probes between two checkpoints and flags suggestions; nothing is applied
automatically):

- `lr_layers=KEY:F[,KEY:F...]`: KEY a layer `L` (all of its tensors: `L.qkv L.o L.xy L.C L.ga L.gm`) or one tensor
  (`10.C`, `11.gm`, `gf`); e.g. `lr_layers=10:0.5,11:0.5`;
- `lr_E=F`: the embedding / tied head E (the srm rule's lr; with `etrit=1` the trit update's eta, gamma and row-scale
  step, which otherwise follow only the schedule's factor: a smaller `lr=` on a resume does **not** slow trit E, since
  its peak scales too, while `lr_E=` does);
- `lr_grp=F`: the two-level head's group scorer; `lr_proj=F`: the image projector;
- `lr_gains=F`: every RMSNorm gain (`gf` too).

F (a float ≥ 0) becomes q = round(F·2^16). A tensor's multiplier m (Q16) is the product of the factors naming it,
folded from 2^16 as m = ⌊m·q / 2^16⌋ in the order `lr_layers` (items in order), `lr_E`, `lr_grp`, `lr_proj`,
`lr_gains`. In the update (CPU and GPU, every rule: srm on the matrices and gains, the trit update of trit E) tensor
k's lr of a step is ⌊lr_s·m_k / 2^16⌋ (lr_s the scheduled lr) and its weight decay ⌊that / 10⌋; trit E's eta, gamma
and escale are scaled by that lr / the peak lr. All multipliers 1 (the default, or given as `1`) are today's
integers bit for bit, so a run resumed by a rebuilt trainer without the options continues exactly as before. The
spec: `tern/intref_hybrid.py` `lr_mults(cfg, layers=, E=, grp=, proj=, gains=)`, `Trainer(lr_mult=)`; the trainer:
`HM.LRM` / `HM.lr_of` in `examples/hybrid_int_model.tern`, the options in `examples/hybrid_int_train.tern`
(`steps` mode takes them too).

A train run keeps them in `RUN/lr_mult.txt` (one `KEY=VALUE` line per option in force). A resume keeps each unless it
is given again (`lr_layers=` replaces the whole list; `lr_E=1` or `lr_layers=none` clears one); a `branch=` starts
from its parent run's. A change is printed (`lr_mult: from step S: ...`, and the non-1 multipliers as `lr multipliers
(Q16, x lr): 10.qkv 32768, ...`) and logged in `RUN/log.txt` as `lr_mult S SPEC` (S: the first step it applies to;
`none` when cleared). Tests: `tests/test_hybrid_lr_mult.py` (1 = the default; a multiplier changes only the tensors
it names; spec = interpreter (CPU, simulated GPU) = compiled CPU / Metal with srm, trit E and the group scorer; a
resume with a new multiplier is deterministic, kept by later resumes).

```sh
# halve the last two layers' rates from the next resume on (kept by later resumes; lr_layers=none to undo)
$B train runs/next6 lr_layers=10:0.5,11:0.5 ...the run's other options...
```

### Low-rank adapters (`lora=R`)

`lora=R [lora_sites=qkv,o,xy,C] [lr_lora=F]` trains rank-R adapters on a frozen base (with `from=`; both paths),
and `bake STATE OUT` merges them into the base's int16 masters: [lora.md](lora.md).

### Checkpoint inspection (`scripts/inspect_ckpt.py`)

`uv run python scripts/inspect_ckpt.py RUN/step_N [--prev RUN/step_M] [--out DIR]` writes `DIR/step_N.md` and
`.json` (default `RUN/inspect/`): per-source validation loss (the trainer's `eval` on each `valid_<source>.bin` of
the run's data dir, capped at `--eval-tokens`, 24576 by default, through symlinked data dirs as
`data/next-pile-vs/`), a rotating set of fact / skill probes (capitals, simple facts, German / Spanish, arithmetic,
code) scored through the lens's CPU spec path (the target's log-prob and rank, the per-layer direct logit
attribution of attention and FFN), the residual stream's numerics headroom and clipping, all with the change vs
`--prev`, and a summary of what improved / regressed with suggestions (e.g. `lr_layers=10:0.5,11:0.5` when the late
layers' FFN / attention DLA on the fact probes falls) that are only flagged, never applied. Python because the lens
(the two-level model's spec forward, DLA, numerics) is Python; the evals run the compiled trainer (`build/`).

### Fine-tuning with a loss mask (SFT)

A data dir may hold **loss masks** next to its tokens: `train.mask.bin` / `valid.mask.bin`, one byte per token of
`train.bin` / `valid.bin` (same length), `mask[j] = 1` when token j is a trained target (the loss of predicting it
from the tokens before it counts), 0 when not. A masked target enters the model as −1 (`intref_hybrid.IGNORE`): its
loss is 0 and its dlogits row is 0 (the spec's `masked_loss`, the tensor code's `xent`, the `xent` kernel), so the
gradients are those of the sum loss over the trained targets only. Without mask files every result is unchanged bit
for bit. The train and val lines (and `eval`, which then also prints `masked N of M`) report the mean loss over the
unmasked targets. Windows are drawn as in pretraining.

Normalization: the gradients stay **sum-loss** gradients over the trained targets, and clipping keeps its threshold
in units of the full N = B·T tokens, i.e. the loss is normalized by the full token count, not by the batch's count of
trained targets. The rule divides every row by its running RMS, so a constant factor does not matter, and this keeps
the integer step exactly as it is (no per-step integer rescale of every gradient); a batch with few trained targets
moves the weights in proportion, instead of having its noisy gradient scaled up to a full batch's. A batch with no
trained target (loss 0, every gradient 0) is an ordinary step: momentum, weight decay and the normalizer's decay.

`from=STATE` fine-tunes a checkpoint: its cfg (shape options, `kvq=`, `codeq=` are ignored), its parameters, and a
**fresh optimizer** (momentum 0, new rule states, as a new run; `from_opt=1` keeps the checkpoint's momentum and
rule states); `tokens=`, `lr=`, `sched=`, `data=` are the new run's.

The SFT data (`phase0/sft_data.py`, the mixed corpus's tokenizer): the conversations of
`data/mix/text/chat.train.txt` (`<|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|>…<|endoftext|>`, ids 1-4
and 0) with mask 1 on each assistant reply from the token after `<|assistant|>` through its `<|end|>` (0 on system /
user turns, on the `<|assistant|>` marker, which the chat prompt supplies, and on `<|endoftext|>`), shuffled with
whole documents of `data/mix/train.bin` (10% of the tokens, `--pretrain`, mask 1) against forgetting; valid is the
held-out conversations (`chat.sft_heldout.txt`), chat only. `tests/test_hybrid_sft.py`: the mask semantics in the spec
(an all-ones mask == no mask, bit for bit), reference == interpreter (tensor code, kernels' simulation) == compiled CPU
== GPU on masked batches (one with no trained target), `train` / `eval` with masks, `from=`, the builder.

```sh
uv run python -m phase0.sft_data --out data/sft-mix            # ~73M chat + ~8M pretraining tokens; --chat-tokens 2M: a sample
./examples/hybrid_int_train train runs/sft-mix-d768 from=runs/mix-d768-l12/step_03662 data=data/sft-mix \
    tokens=20000000 lr=268435 sched=wsd decay=0.2 seed=2
./examples/hybrid_int_train eval runs/sft-mix-d768/step_04883 data=data/sft-mix    # the masked val loss
```

New runs use the two-trit K / V cache (cfg KVQ = 4, values −4..4: 0.12 nats better than ternary at d384 10M,
2.079 vs 2.200 val), also over an `init=` dir's cfg; `kvq=1` trains the ternary cache. A resumed run, the decoder and
the chat read KVQ from the checkpoint's `cfg.npy`, so ternary checkpoints keep working.

`TERN_DEVICE=auto` (the default) or `gpu` runs the step's gpu kernels, one GPU batch per step; `cpu` runs the tensor
code. Every path computes the same integers.


Mixing data dirs (static corpora, SFT data, rejection-sampled RL data) by scheduled shares, each window with its
source's mask: `sources=` ([unified_training.md](unified_training.md)).

### Long windows: `attn=recompute`, `rope=yarn`

Windows up to T = 32768 train exactly (N = B·T ≤ 32768, and for the flat head N·V ≤ 2^31; until 2026-10-30 T ≤ 8192,
N ≤ 16384; the bounds below: dK̂'s column sums are the one integer that needed a change, exact blocks of 1024 queries). Two options make them practical, both off by default (the default
step is unchanged bit for bit):

- `attn=recompute` (GPU; `attn_chunk=N`, a multiple of 32 up to 1024, default: the largest that keeps the chunk's
  scratch at 2^25 elements): no T × T tensor is kept between the forward and the backward. The forward runs the
  attention by chunks of TC query rows (rows r0 .. r0 + TC − 1 against keys ≤ r0 + TC − 1: `attn_s`, `softmax`,
  `attn_v`, the stored kernels with a row offset) and keeps only each row's maximum m and sum Ss (`softmax` mode 1:
  16 bytes per row and head per layer). The backward, per chunk: the scores again (`attn_s`), P from the kept m and Ss
  in one pass (`softmax` mode 2: ((iexp(S − m) << 15) + Ss/2) // Ss, the forward's integers), dP (`attn_s` mode 1),
  rd and dS' (`dsoft`), the chunk's rows of dQ (`attn_r` mode 1, complete: a row's keys are all in the chunk's
  columns), and the chunk's parts of dK̂ and dV̂ (`attn_r` modes 2 / 3 with `accm` = 1: hi = sum >> sh and lo = sum &
  (2^sh − 1) added into int64 buffers), rounded and saturated once by `attn_fin`. The integers are the stored
  attention's (S is the same expression, P is computed from the same m and Ss, every sum is exact and order-free; the
  spec's `Trainer(attn="recompute")` and `attn_bwd_recompute`). Cost: one more score pass and one softmax pass per
  layer. Memory: B·H·TC·T·24 bytes of scratch (S, P, dP, dS' of one chunk; ≤ 805 MB with the default chunk) plus 32·N·D
  bytes for the dK̂ / dV̂ parts, instead of B·H·T²·4 bytes of P per layer plus B·H·T²·20 of scratch (at d768 B 4 T 1024:
  2.3 GB → 0.9 GB; at T 4096 B 1 9 GB → 0.9 GB). The CPU path (tensor code) always stores P (same integers) when
  training. Forward-only contexts (`inference_only` / `infer_ctx` / `teacher_ctx`) take `set_infer_attn(1, chunk)`
  instead (`set_attn` does not apply to them): the GPU's chunked forward above with nothing kept for a backward, or on
  the CPU `attend_rows` (the scores, softmax and P·v̂ of one chunk of query rows at a time); `modelbench_hybrid --attn`.
- `rope=yarn [yarn=L] [yarn_base=T0]`: YaRN's RoPE tables for the target length L (default: the window `seq`) of a
  model trained on T0 positions (default: the `from=` checkpoint's window), the decoder's tables bit for bit
  (`tern/intref_hybrid.py` `rope_tables`, `examples/hybrid_int_model.tern` `rope_for`; [long_context.md](long_context.md)):
  q's table (the angles with the attention temperature (0.1 ln s + 1)²) rotates q in the forward and dq in the
  backward (`rope_bwd`'s `tabq`), k's (plain magnitude) k and dk. The run keeps [T0, L] in `RUN/rope.npy`: a resume,
  `eval` and the decoder (`hybrid_int_gen` reads the checkpoint's or its run's `rope.npy`: YaRN for L over T0 by
  default, `rope=plain` to override) use the same tables; `rope=plain` on a resume drops it.
- `layer_recompute=1` (GPU, 2026-10-30; off by default): the layers' activations are not kept for the backward. One
  set of per-layer buffers (XM, HA, QKV, the codes, the half copies AH, K / V's levels, the kept m and Ss, ...) serves
  every layer, and the backward reruns layer l's forward (`gpu_layer`, from its input X[l], which every layer still
  keeps) before layer l's backward; the top layer's are still there. The forward is deterministic, so the backward
  reads the same integers; the recomputed forward's saturation counts are taken back (`CKSAT`), so the step lines and
  every state are the ones without it. It saves ~22 KB per row and layer, all but one layer's (d768 L12: 240 of ~455 KB
  per row, 7.9 GB at 32768 × 1), for one more forward of NL − 1 layers. Not with experts or adapters. Tests: the
  compiled GPU trainer against the spec (3 layers, stored and recomputed attention, `tests/test_hybrid_long.py`), the
  kernels' simulation with mixed= / gate / windows (`tests/test_lfm3_arch.py`).

`eval STATE seq=T batch=B` evaluates other windows (with `rope=yarn`: YaRN over the checkpoint's window). Tests
(`tests/test_hybrid_long.py`): the bounds and `rshr_sum` (a column sum past 2^63, exact); `Trainer(attn="recompute")` ==
stored over 3 steps (every state array; chunks of 16-256 rows, T 40, 100, 1100); `attn_bwd_recompute` == `attn_bwd` on
random rows (chunks of 1-256); the trainer's YaRN tables == the decoder's; in the interpreter (the kernels' simulation:
races, divergent barriers, the matrix units' exactness) recompute in 2-4 chunks, YaRN on both paths, T 1100 stored (the
folds) and recomputed; compiled CPU and GPU == the spec (chunks of 32, auto, T 1100 stored / recomputed / CPU, DH 96 at
T 2048 with YaRN for 8192 over 1024, YaRN on the CPU); `train` with `from=` + `seq=64 rope=yarn attn=recompute`
stopped and resumed == not stopped (checkpoints byte for byte), `eval` == the logged val loss, and the decoder on the
fine-tuned checkpoint (its `rope.npy`) == the reference decoder with `yarn_t0` == the trainer's forward. By hand on
`runs/mix-d768-l12-v3-decay100m/step_268556`: 2 steps at T 1024 (B 1), stored vs recompute in 4 chunks: all 419
checkpoint files byte for byte.

Speed and memory (d768 L12 from `runs/mix-d768-l12-v3-decay100m/step_268556`, `from=` with `lr=268435 sched=wsd
decay=0.2`, 400k tokens on `data/longdoc` (books); M4 Pro, every timed interval with no other GPU job bracketed in
runs/night.log, the median of the 10-step intervals without a checkpoint; memory: the GC heap's high-water mark
(`TERN_GC_STATS=1`, every tensor, the GPU's buffers included), the process's own footprint adds ~1-3 GB; val: the first
65536 tokens of `data/longdoc/valid.bin` in windows of T, at the run's middle and end, and of the base checkpoint
without training (plain RoPE at 1024, YaRN for T over 1024 past it)):

| T × B | attention, RoPE | tokens/s | heap high-water | val: base → step 49 → step 98 |
|---|---|---|---|---|
| 1024 × 4 | stored, plain | 4154 | 6.7 GB | 3.746 → 3.783 → 3.776 |
| 1024 × 4 | recompute (one chunk of 1024), plain | 3946 (−5 %) | 5.4 GB | the same, bit for bit |
| 2048 × 2 | recompute, YaRN 2048 | 2917 | 5.5 GB | 3.733 → 3.761 → 3.759 |
| 4096 × 1 | recompute, YaRN 4096 | 1921 | 5.8 GB | 3.761 → 3.759 → 3.749 |
| 4096 × 1 | the same with `from_opt=1` (the checkpoint's momentum and normalizers) | 1917 | 5.8 GB | 3.761 → **3.731 → 3.721** |
| 4096 × 2 | recompute, YaRN 4096 (2 steps) | — | 8.2 GB | — |
| 8192 × 1 | recompute, YaRN 8192 (49 steps of 8192) | 1132 | 8.5 GB | 3.844 → 3.746 (step 25) → 3.741 |

The stored attention at 4096 × 1 would hold ~9 GB more (P 6.4 GB, scratch 2.7 GB; not run), at 4096 × 4 ~36 GB more.
Per token the attention grows with T (the causal triangle), the rest of the step does not: 4096 runs at 0.46× the speed
of 1024, 8192 at 0.27×. A fresh optimizer (`from=` alone) first costs loss (every run's step-49 val is above the
base's at T ≤ 2048); `from_opt=1` keeps the checkpoint's optimizer state and the loss goes down from the start. At 8192
YaRN without training costs 0.1 nat at these lengths and 400k tokens recover it.

## Formats

Notation: Qf = value · 2^f; `rshr(v, s)` = (v + 2^(s−1)) >> s (floor shift, ties up); satc = symmetric saturation to
±(2^31 − 1), counted; N = B·T token rows. "SR" = stochastic rounding from the counter-based PRNG.

| tensor | format | how |
|---|---|---|
| matrices E (V, D, tied head), per layer W_qkv (3D, D), W_o (D, D), W_xy (2F, D), Cᵀ (D, F²) | **int16 master** P, \|P\| ≤ 32512, and a **per-row scale** e (Q32, < 2^29): real = P·e/2^40 | the cube stored transposed: one row (and one scale) per output column |
| what the products read | the **int8 copy** W8 = rshr(P, 8) (\|W8\| ≤ 127, real = W8·e/2^32) | updated with P |
| gains (attn_norm, mlp_norm, final norm) | int32 Q16 | |
| momentum (every parameter) | int16 Q11, units of the normalized gradient | the `srm` rule |
| rule state per row (per tensor for gains) | running mean square r2 (int128, Q8), bias weight c, step t | `tern/intref_params.py` Normalizer |
| residual stream x, x_m | int32 Q16 | embedding: rshr(E8[tok]·e, 16) |
| norm outputs h, h_m, h_f | int8 per row (absmax) + unit a (Q24) | `intref_train.inorm` (isqrt RMS, ε = 1e-5) |
| q, k, v | int32 **Q12**, clamped to ±(2^20 − 1) (±256) | rshr(acc·rshr(a·e, 24), 20), acc = h8·W8ᵀ (int8 × int8, exact) |
| RoPE | Q14 cos / sin table (T, DH/2, 2), MLX's halves; integer ("Integer RoPE tables"; `rope_int=0`: libm's, machine-dependent) | rshr(x1 c − x2 s, 14), clamped ±(2^20 − 1) |
| (`rope_glob=`) the global heads' RoPE | their own Q14 tables: partial (the first ⌊DH/4⌋ pairs, base θ) / none (identity) / full at θ ("Positions on the global heads") | the same rotation |
| ternary k̂, v̂ | int32 Q12 values ±s / 0 per head vector | S1 = Σ\|z\|, keep 2·DH·\|z\| > S1 (exact; MLX: \|z/s\| > 0.5), s = round(S1/DH) |
| scores | Q16 int64 | rshr((q·k̂)·isq, 23), isq = isqrt(2^30 / DH) |
| attention probabilities | Q15 (int32); the decoders' `pbits=N`: QN on the global heads | integer causal softmax: iexp (Q30), exact division |
| attention output O | int32 Q16, then int8 per row + unit (max << 8)/127 (Q24) | rshr(p·v̂, 11) (QN: rshr(p·v̂, N − 4)) |
| (`gate=1`) the output gate z, m | z int32 Q16 (±(2^24 − 1)), m = 2σ(z) Q15; O_h ← clamp(rshr(O_h·m_h, 15)) | "Per-head output gate" |
| code projections p | int32 Q16, clamped ±(2^24 − 1) | rshr(acc·rshr(a·e, 24), 16) |
| codes x, y | int8 per half-row (absmax of p on the levels −CQ..CQ; CQ = 127, or cfg's `codeq`) + unit ac (Q32) = max\|p\|·2^32 / (CQ·n) | n = isqrt(Σp² + 4295) (Q16, the l2norm's √(Σp² + 1e-6)): the l2norm is only a unit |
| pair code x ⊗ y | int16 = x8·y8 (exact, \|·\| ≤ CQ²), unit a_xy = rshr(ac_x·ac_y, 24) (Q40) | as two int8 limbs (hi = rshr(·, 7), lo) for the matrix units; CQ ≤ 45: one half each ([below](#codes-of-45-levels-codeq)) |
| FFN output | Q16: rshr(acc·rshr(a'·e, 34), 22), a' = rshr(a_xy·√D_Q14, 14) | acc = xy16·C8ᵀ (int64, \|acc\| < 2^34) |
| logits | int32 Q16 | rshr(acc·rshr(a·e, 24), 16) |
| loss | Q16 per token; dlogits = p − onehot, Q24 | `intref_train.loss` (iexp, iln) |
| activation gradients (dlogits, dh, dx, dO, dq, dk, dv, dXY, dc, dp) | **int32 Q24**, satc (counted) | sum loss |
| dX through a weight | int8 SR errors of w = dY·e per **row** (token), 30-bit pre-shift; acc = q·W8; dX = satc(rshr(acc·c, 40 − k)) | c = ((m' << 8) + 63)/127 (cube: with √D) |
| weight gradients (the rule's input) | **int32 Q20**, sum loss wrt the real weight | int8 SR errors of u = dY·a with one scale per **output channel** (22-bit pre-shift), G = qᵀ·X8 exact, rescaled per row: satc(rdivs(shift(G·M_r, k_r + 20 − A − 24), 127)) |
| gain gradients | int32 Q24 (satc of `inorm_bwd`'s int64 sums) | |
| codes' backward | dc Q24 from dXY·(other code) with its unit; the l2norm's backward with the reciprocal 2^62/n (Q28 x̂), dynamic shifts | `intref_hybrid.codes_bwd` |
| attention backward | dP = rshr(dO·v̂, 12), rd, dS = rshr(p(dP − rd), 15), dS' = rshr(dS·isq, 15), dQ = rshr(dS'·k̂, 12), dK̂ = rshr(dS'ᵀ·q, 12), dV̂ = rshr(pᵀ·dO, 15) | straight-through: dk = dK̂, dv = dV̂ |
| embedding gradient | satc(G_head + rshr(scatter of dx, 4)) (Q20) | |
| clipping | S2 = Σ_mats (ΣG²) >> 24 + Σ_gains (ΣG²) >> 32 (exact, Q8 units of the sum loss), gmul = ⌊N·2^8·2^16/√S2⌋ when S2 > (N·2^8)² | MLX's clip_grad_norm(1.0) of the mean loss |

Bounds (asserted in the spec, `tern/intref_hybrid.Cfg`, with the proofs; the model refuses other shapes; counted where
saturation is possible): D ≤ 1024, F ≤ 90, T ≤ 32768, N ≤ 2^15, V ≤ 2^15, DH ≤ 128; every product of the step stays below
2^63 given the clamps above and e < 2^29 (rows of |w| < 16, checked at every update). Every int8 × int8 product sums at
most 1024 terms per float accumulator on the matrix units (|·| < 2^24, exact) before it is added into int32 accumulators;
int32 sums are exact for K < 2^17 (the head's dX sums V = 2^15 terms). The cube's int16 pair code runs as two int8 limbs:
a 2-way K split (hi, lo) into int32 partials combined as 128·hi + lo in int64. The attention's bounds that depend on T
(until 2026-10 `Cfg` stopped at T = 1024; "Long windows" below):

| integer | bound | at T = 1024 | at T = 8192 | at T = 32768 |
|---|---|---|---|---|
| Σ_j iexp(S_j − m) (the softmax's sum Ss) | 2^30·T | 2^40 | 2^43 | 2^45 |
| (e << 15) + Ss/2 before the exact division | 2^45 + 2^30·T/2 | < 2^46 | < 2^46 | < 2^46 |
| a row's probability mass Σ_j p_j (rounding: ±½ per key) | 2^15 + T/2 | 2^15.04 | 2^15.17 | 2^15.59 |
| O = Σ_j p_j v̂_j (|v̂| ≤ 2^20) | (2^15 + T/2)·2^20 | 2^35.1 | 2^35.2 | 2^35.6 |
| rd = Σ_j p_j dP_j (dP satc'd to 2^31) | 2^31·(2^15 + T/2) | 2^46.1 | 2^46.2 | 2^46.6 |
| dS = rshr(p (dP − rd), 15), per element | 2^15·2^32.1 / 2^15 | 2^32.1 | 2^32.1 | 2^32.1 |
| dQ = Σ_j dS'_ij k̂_j (the row's mass again) | (2^32.1/√DH + T)·2^20 | < 2^53 | < 2^53 | < 2^53 |
| dV̂ = Σ_i p_ij dO_i (a column: no mass bound) | 2^15·2^31·T | 2^56 | 2^59 | 2^61 |
| **dK̂ = Σ_i dS'_ij q_i** (a column) | 2^52.1·T/√DH | 2^62 (any DH ≥ 2) | **past 2^63 for DH < 19** | (blocks) |
| attn_r's int32 slices, the 11-bit pieces on the matrix units | per slice of 32 terms (by their values) | any T | any T | any T |
| the counted clamps (q, k after RoPE; O; dP, dQ, dK̂, dV̂ satc) | count elements | — | — | — |

The bounds that grow with N (to N = 2^15 since 2026-10-30): the int8 dW sums 127²·N < 2^29 in int32; the cube's dW
product z = G·M' ≤ 127·127²·N·2^27 = 9.008·10^18 < 2^63 at N = 2^15, D = 1024 (the one that sets N's limit); the gains'
terms 2^36·N ≤ 2^51; the two-level head's error-quantizer draws index n·V + v mod 2^32, which wraps past N·V = 2^32
(3^11 × 32768 = 2^32.4: a few (n, v) pairs share a draw, the same integers in every path); the flat head's (N, V)
logits keep N·V ≤ 2^31.

dK̂ is the only sum past int64, so it is summed in **exact blocks**: the queries i in blocks of at most 1024 (each
block's int64 partial P_b < 2^62 at any DH ≥ 2), combined as rshr(Σ_b P_b, 12) = Σ_b (P_b >> 12) + ((Σ_b (P_b & 4095) +
2048) >> 12) — the true rshr of the sum (`tern/intref_hybrid.py` `rshr_sum`, `colsum_dk`); one block is rshr(P, 12),
so T ≤ 1024 computes exactly what it did. The GPU's `attn_r` folds its int64 sums into (hi, lo) the same way every 1024
terms (every mode: a fold never changes a sum that fits), the tensor code sums 1024-row blocks past T = 1024, and the
recomputed attention adds each query chunk's part (`attn_fin`). No other shift or format changes with T.
The Q15 probabilities: a uniform row over T keys has p = 2^15/T ± ½ per key (32 at 1024, 8 at 4096, 4 at 8192, 1 at
32768) and a key below 2^-16 rounds to 0, so the rounding moves O by about 2^-15·√(T/12)·|v|: ~0.9 % of a uniform row's
|O| (~|v|/√T) at 1024 (about the int8 quantization of O that follows), ~3.6 % at 4096, ~7 % at 8192, ~14 % at 32768. Peaked rows (most heads) lose far
less. Training keeps Q15; the decoders can read the global heads at QN instead (`pbits=`, "Long contexts" below:
inference only, every integer at N = 15 the trained one).
With CQ ≤ 45 the pair code runs in one pass: terms \|xy·C8\| ≤ 2025·127 < 2^18, flushed every 64 terms (< 2^24),
int32 sums of at most 8192 terms (< 2^31: F² ≤ 8100, d768 F80: 6400; the dC GEMM's K split covers ≤ 8192 tokens). CQ
enters the bounds through the units: ac ≤ 2^32/CQ, a_xy ≤ 2^40/CQ², so the cube's row factor a'·e < 2^63 needs CQ ≥ 30
/ 39 / 43 / 46 at D = 192 / 512 / 768 / 1024 (asserted in `Cfg` and the model's `ctx`): `codeq=45` runs at d768, not at
d1024. The products acc·rshr(a'·e, 34) and the codes' backward do not grow as CQ shrinks (acc ∝ CQ², the units ∝ 1/CQ²);
u = dY·a_xy < 2^71/CQ² (2^60 at CQ 45).

### PRNG streams

Every draw is `lowbias32((i + key) mod 2^32)`, `key = prng_key(seed, ctr)`, i the flat index of the element:

| draw | seed | ctr |
|---|---|---|
| dX errors of site j (j = 4 l + {qkv 0, o 1, xy 2, C 3}; the head j = 4 L) | run seed + 2^32 | 256 t + 2 j |
| dW errors of site j | run seed + 2^32 | 256 t + 2 j + 1 |
| the rule of tensor k (k = 0 E; 1 + 6 l + {attn_norm 0, qkv 1, o 2, mlp_norm 3, xy 4, C 5}; 1 + 6 L final norm) | run seed + (1000 + k)·2^32 | the tensor's own step |
| (`gate=1`) the output gate's dX / dW errors of layer l | run seed + 5·2^32 | 256 t + 2 l / 256 t + 2 l + 1 |
| (`gate=1`) the rule of layer l's gate | run seed + (1000 + 4 + 6 L + l)·2^32 | the tensor's own step |
| low-rank adapters ([lora.md](lora.md)): the four quantizers w of site s of layer l (dB, dz, dA, dX) | run seed + 4·2^32 | 16 (L t + l) + 4 s + w |
| an adapter's A at initialization | run seed + 5·2^32 | 4 l + s |
| the rule of an adapter (k = 4 + 6 L + 8 l + 2 s + {A 0, B 1}) | run seed + (1000 + k)·2^32 | the tensor's own step |

The gates' and the adapters' seeds overlap (stream 5, and rule indexes from 4 + 6 L) but never draw together: an
adapter's A is drawn once at initialization (ctr < 4 L, below the gates' 256 t), and with `lora=` only the adapters
train, so a gated checkpoint's gates stay as they are (no rule step).

## The rule: integer SR with momentum (`srm`)

Every trainable tensor uses the integer parameter rule of `docs/integer_params.md` ("sr": normalized SGD with
stochastic rounding, the int128 running mean square without lag, global clipping), extended with **momentum**:

    z  = sat32((g K) >> S)                     the normalized gradient (Q16), g = rshr(G gmul, 16)
    M' = clamp(M + floor((clamp(rshr(z, 5)) - M + ((h >> 16) mod 8)) / 8), +-32767)     momentum 7/8, int16 Q11
    v  = (P << 16) - floor(M' L / 2^11) - floor(P lrwd / 2^16)
    P' = floor((v + (h mod 2^16)) / 2^16)       (rows: halved above 32512, doubled below 8129, e adjusted)

with the per-row normalizer for matrices (per tensor for gains), L = min(⌊lr·2^24/e⌋, 2^31 − 1) Q16 LSBs of the int16
master (gains: L = lr), decoupled weight decay lr/10 on the matrices (not the gains, below), lr peak 2e-3 · 192 / D
(Q32: 8589935 at d192, 4294967 at d384; the float simulation's best at both widths) on the integer trainer's schedule
(linear warmup over 10%, cosine to 0.1). State per parameter: int16 master + int8
copy + int16 momentum = 5 bytes (AdamW: 12), plus 16 bytes of normalizer and 8 of scale per row.

Why momentum (the rule of `integer_params.md` has none): the float model trained with the SR rule's float
equivalent trails AdamW, and the integer runs trailed it the same way; momentum closes the gap (MLX, float, d192,
same windows, val at 2M tokens; `uv run python -m triadic.hybrid_rule_sim runs/hybrid-tern-init-d192 --rule R --lr L --b1 B`):

| rule (float simulation) | val @ 2M |
|---|---|
| AdamW lr 1e-3 (MLX's, no bias correction) | 2.909 |
| SR, per-row normalizer, lr 1e-3 (`integer_params.md`'s rule) | 3.057 |
| SR, per-element normalizer | 3.007 |
| SR + momentum 0.9, lr 1e-3 / 2e-3 / 3e-3 | 2.983 / 2.896 / 2.921 |
| **SR + momentum 7/8, lr 2e-3** (chosen) / 1.5e-3 / 2.5e-3 | **2.879** / 2.910 / 2.895 |
| SR + momentum 7/8 lr 2e-3 / 1e-3, 10M schedule (val @ 10M; AdamW: 2.297) | 2.281 / 2.331 |
| d384 (F 56): SR + momentum 7/8 lr 2e-3 / **1e-3**, 10M (val @ 10M; AdamW: 2.227) | 2.329 / **2.184** |

## Trit E and distillation (`etrit=1`, `teacher=`)

A model whose tied embedding / head E is **ternary** keeps the checkpoint format: E's int16 master is `t << 8` with
t ∈ {−1, 0, +1} (so the int8 copy `rshr(P, 8)` is t) and `E.e` is the per-row scale (real row = t·e/2³²). The forward,
the decoders and every checkpoint reader run such a model as they are, bit for bit. `etrit=1` keeps E ternary while
the rest of the model trains with `srm`:

- E is stepped by the project's trit update (`docs/integer_update.md`, with the finer accumulators: `efrac=` fraction
  bits, default 5; `tern/intref_update.py` / `examples/trit_update.tern`, per-tensor normalizer: an MLX probe found
  per-row normalization makes the updates too small) on E's integer gradient after global clipping
  (`rshr(G·gmul, 16)`, E's rows still count in the clipping norm). Its settings follow
  `phase0/optim.LatentFree(gamma=5e-4, tau=0.05, acc_frac=5)`: `egamma=` (γ, default 5e-4, Q16 33) and `etau=` (τ,
  default 0.05) give the pressure gain η = 2γ/τ (Q16 1311); both are scaled by the run's lr schedule (×lr/peak lr,
  floor), so they warm up and decay with it.
- E's row scales are frozen by default; `elr=` (e.g. 1e-4) steps them by sign at that relative size per update
  (scheduled): `e −= sign(Σ_c G t)·rshr(e·es, 24)`, es = elr·2²⁴ at the peak (the trits before the step).
- E's srm state (momentum, normalizer) is not used; the update's state is saved with every checkpoint
  (`E.tacc.npy` the int8 accumulators, `E.tst.npy` = [t, flips, rms, K, S, c, frac], `E.tr2hi/lo.npy`) and resumed
  (a resume, `branch=`, and `from=` with `from_opt=1`: e.g. a grown checkpoint, docs/grow.md; plain `from=`: fresh).
  Its settings are kept with it (`E.tset.txt`: `egamma=` `etau=` `efrac=` `elr=` lines, the values the session
  trained with): a resume without the options continues with them; an option given on the resume replaces the kept
  value (as `lr=` and `lr_*=` do) with a `WARNING` line naming both values (`efrac=` must equal the accumulators'
  fraction bits); a state written before the file existed resumes with the options given or the defaults (efrac:
  `E.tst.npy`'s), with a note. Each session prints its settings in the `etrit:` line and logs them in RUN/log.txt
  as `etrit STEP egamma=... etau=... efrac=... elr=...`.
- **The peak lr the update is relative to** (`peak=` in `E.tset.txt`, and in `ttrit.txt` for `ttrit=1`'s matrices) is the
  run's own `lr=` at its start, and a continued update state (a resume, `branch=`, `from=` with `from_opt=1`) keeps its
  source's: the kept `peak=`, else the source run's `sched.npy` peak lr (with a note). So a continuation at the source's
  last lr runs E's update at the source's last strength. Before, a `from=` run took its own `lr=` as the peak: continuing
  next6 at its final lr (26844, 0.1 of its peak) ran E's update at 10× its final η and γ, and next6's val rose from
  3.195 to 3.29 nats in 0.5M tokens (`docs/smollm_conversion.md`, "Distilling SmolLM2 into next6"). `peak=` sets it
  explicitly (`tests/test_hybrid_trit_e.py::test_from_continues_trit_peak`).
- A non-ternary E (e.g. `from=` an ordinary checkpoint) is ternarized at the start: per row of the int8 copy keep
  sign(w) where |w| > 0.7·mean|w| (the absmean rule), least-squares row scale e' = e·Σ_kept|w| / count
  (`intref_hybrid.ternarize_rows`, `HM.ternarize_mat`).

`teacher=STATE` (distillation; any trainer run, with or without `etrit`): the loss is KL(teacher ‖ student) of the
next-token distributions instead of the cross-entropy. The teacher (a checkpoint of the same shape; the batch shape may
differ) runs forward-only in its own context on the same windows (`HM.teacher_ctx`, `HM.forward_kd`; images too), then
per token (`intref_hybrid.kl_loss`; the gpu kernel `kl`, tensor code `HM.kl`):

    p = ((iexp(l − m) << 24) + S/2) // S   (Q24, both models; m = max l, S = Σ iexp(l − m))
    log p = (l − m) − iln(S)               (Q16)
    loss  = rshr(Σ_v rshr(p_t (log p_t − log p_s), 16), 8)      (Q16)
    dlogits = p_s − p_t                    (Q24; masked targets: 0)

The train lines report the KL (nats per token), the val lines the cross-entropy as always. In the MLX probe (vlm-v3,
trit E, 2000 steps) distillation recovered 54 % of the ternarization gap against 50 % for the plain loss.

`scripts/trit_e_ckpt.py SRC OUT` writes a trit-E copy of a checkpoint (E.npy, E.e.npy; the other files symlinked, the
run's cfg.npy too): ternarized by the rule above, or imported with `--trits T.npy --scales S.npy` (int8 (V, D) trits,
float (V, 1) scales with real row = t·s: e = round(s·2³²)). Fine-tuning vlm3-s2mix with a trit E:

    uv run python scripts/trit_e_ckpt.py runs/vlm3-s2mix/step_13917 runs/tritE-int/vlm3_tritE_init
    hybrid_int_train train runs/tritE-int/kd from=runs/tritE-int/vlm3_tritE_init etrit=1 \
        teacher=runs/vlm3-s2mix/step_13917 data=data/mix tokens=8192000      # drop teacher= for the plain loss

Memory: the teacher's context and parameters add a few GB at d768, B 4, T 1024 (the trainer with a teacher: 7.4 GB).

**E's step on the GPU.** On the GPU path E's trit step runs inside the step's batch, after the rule (gpu kernel
`etrit_row`, one threadgroup per row of E: the clipped gradient, `step_frac`'s integers, the int8 / master / half
copies, the row scales; per-row sums of squares and flips, folded into the update's state on the host after the
batch). The normalizer lags a step (K, S come from the steps before), so the host computes it before the batch; only a
fresh update's first step (which needs its own sum of squares first) runs on the CPU after the batch. A step is again
one GPU batch. `etrit_gpu=0` keeps the earlier path (E stepped on the CPU after every batch; for timing).

**Top-k teacher** (`teacher_topk=K`, 1..256; an option, not the default: it changes the loss). Per position, T = the
teacher's K largest logits (ties: the lower index); with p, log p as above (both models over the whole vocabulary):

    P_r = max(2^24 − Σ_T p_t, 0)                    the teacher's tail mass (Q24)
    Q_r = Σ_{v∉T} p_s,  Q = max(Q_r, 1)             the student's
    loss = rshr(Σ_T rshr(p_t (log p_t − log p_s), 16) + [P_r > 0] rshr(P_r (iln(P_r << 6) − iln(Q << 6)), 16), 8)
    dlogits_v = p_s − p_t on T,   p_s − (P_r p_s + Q/2) // Q off T

the KL of the two distributions coarsened to T plus one tail bucket, and its exact gradient (the tail's mass spread
as the student's). Spec `intref_hybrid.kl_topk_loss` / `teacher_topk`; tensor code `HM.tk_sel` + `HM.kl_tk`; gpu
kernels `tk_sel` (binary search for the K-th largest value, ties by index) + `kl_tk`. With K = V it is the full KL's
dlogits and its loss up to ±2. All it needs of the teacher is, per position, T's indices, their l − m and S: with
`teacher_cache=DIR` these are written per step (`DIR/step_NNNNN.{ti,ta,ts,tok}.npy`, ~3 MB per step at K 64) and a
later run on the same windows (same data, seed, batch) reads them instead of running the teacher (no `teacher=`
needed; a step whose stored tokens differ stops the run).

Speed (d768, `from=runs/tritE-int/vlm3_tritE_init data=data/mix`, B 4 × T 1024; tok/s over steps 10-30 of 30-step
runs, interleaved, medians; rough: the GPU was shared with MLX distillation runs, spreads up to ±20 %):

| setup | tok/s (median) | / plain, same pairs (median, range) |
|---|---:|---:|
| plain fine-tune (`etrit=0`) | 2271 (set 1) / 2133 (set 2) | 1 |
| `etrit=1`, E's step in the batch (now) | 2479 / 2352 | 1.01 (0.93-1.28; 7 pairs) |
| `etrit=1 etrit_gpu=0` (E's step on the CPU, before) | 2066 | 0.84 (0.57-1.15; 4 pairs; in the batch / on the CPU: 1.22) |
| `etrit=1` + full teacher | ~1650 | 0.73 (0.71-0.75; 2 pairs, a third one swapped) |
| `etrit=1` + `teacher_topk=64` | 1578 | 0.74 (0.72-0.76; 3 pairs) |

E's step in the batch costs nothing measurable (before: ~15 % of the step by the median, up to 40 % under contention; E's
update pass alone moved ~25 M int8 accumulators on the CPU). The teacher is ~26 % of a step: its forward (12 layers + the
V 32768 head GEMM, in the same batch, forward-only, no gradients, the attention's probabilities in one shared buffer).
That forward has nothing left to skip exactly (the windows have no masked targets; every position's logits enter the
KL), so the top-k KL alone does not make it cheaper (its kernels are a few ms); the saving is the cache, which removes
the teacher's forward from every later run on the same windows (not timed here; `teacher_topk=32` not timed either).

`tests/test_hybrid_trit_e.py`: reference == interpreter (tensor code, and the kernels' simulation) == compiled CPU ==
GPU (E in the batch, and `etrit_gpu=0`) bit for bit with `etrit=1`, with a teacher and with `teacher_topk` (K 1, 8, V;
losses, every parameter, E in {−1, 0, 1}, its accumulators and statistics); one GPU batch per step; the default path
unchanged; a stopped and resumed `etrit` + teacher run byte for byte; KL and top-k KL against float; the cache (a
cache-only run == the reference, the same files from CPU and GPU, other windows refused); the ternarization and the
tool.

## Two-level head (`head=two groups=FILE`)

The class-factored output head that docs/next_pretraining.md ("The output head for 3^11 tokens") chose for a 3^11
vocabulary: the tokens are split by a fixed map into NG groups of S = V / NG tokens each, and

    p(token) = p(group | h) · p(token | group, h)

with an integer softmax over the NG group scores and one over the S token scores of the chosen group. The token scores
are the tied E's rows (the flat head's logits, int8 or trit E as before); the group scores come from the group scorer
`grp` (NG × D, int16 master + Q32 row scales like every matrix, its own parameters, trained by `srm`). The spec is
`tern/intref_head2.py` (and `tern/intref_hybrid.py` Trainer(groups=), `tern/intref_hybrid_decode.py`).

    hybrid_int_train train RUN head=two groups=GROUPS.npy ...    # a new run, or from= / init= a flat model

- **The map**: a `.npy` of V ints, each token's group; every group the same size (2..1024 groups, at most 1024
  tokens per group: 3^5 × 3^6 = 243 × 729 fits); a group's tokens in ascending id order are its slots. It is kept as
  `RUN/groups.npy` and in every checkpoint (`STATE/groups.npy`), and read back on a resume, a branch, `from=` /
  `init=` of a two-level state, `eval`, `merge` (the scorer merges with `emb=`) and by the decoders. cfg.npy gets a
  12th entry NG (`[V, D, NL, H, F, KVQ, B, T, CQ, DI, D0, NG]`; NG 0 or absent: the flat head).
- **The scorer** is the last matrix (`grp.npy`, `grp.e.npy`; rule seed index 3 + 6 NL, error-quantizer site 4 L + 2).
  A state without one (`from=` a flat checkpoint, a new run from float parameters) starts from the mean of each
  group's E rows, integers only (`init_grp`: w = Σ E8·e, mean = round(w / S), e_g = round(max|mean| / 127), P =
  round(256·mean / e_g)).
- **The loss** (no flat loss): per position with target y in group g, `[iln(Sg) − (gl_g − mg)] + [iln(St) − (l_y −
  mt)]` (Q16 nats: −log p(g) − log p(y | g), each level the flat loss's formulas on its own set); dgl = pg − onehot(g)
  over the groups and dl = pt − onehot(y) on g's tokens, 0 elsewhere (Q24). As dense dlogits over V, E's head products
  (dX, dW) would give exactly zero rows off the target groups: the gradient reaches the scorer's rows, the target
  groups' E rows and h (`dh = satc(dX(dl, E) + dX(dgl, grp))`, on the GPU the scorer's dX GEMM adds into the head's in
  its epilogue: `immh` mode 2 with beta 1), and training computes just those (the gathered head, below). Masked targets
  (SFT) give 0. The tensor code `HM.xent2g` / gpu kernel `xent2g` on the gathered logits (`xent2` on full ones: `loss`
  after a head that computed all V).
- **The gathered head** (training): per position only the NG group scores and the S token scores of the target's
  group are computed, and only their backward: the head's products cost N·S·D instead of N·V·D (spec: `tern/
  intref_head2.py` `gathered_logits`, `loss2g`, `head_dx`, `head_dw`; `tests/test_head2.py` proves them equal to the
  full logits' loss2 / lin_dx / lin_dw, masked rows and 3^11 included). The integers are the dense path's: a row's dX
  scale and a token's dW channel scale see only zeros off the target group, and the error quantizers draw the dense
  (N, V) stream's elements n·V + v (the tensor code: `rand32_at`, LANGUAGE.md §31; the kernels: lowbias32 of the same
  index). One difference: only the computed logits are clamped and counted (`sat`'s forward count), the dense path also
  counted clamps of logits the loss never read. The trainer's contexts keep X.LOG as (N, S) (`HM.use_gathered`; the
  decoders keep (N, V)). Tensor code: `h2_step` (the rows sorted by target group), one product per present group,
  `head_dx` (`take_wsum`), `head_dw` (`scatter_wadd`). GPU (`hybrid_int_kernels.tern` "the gathered two-level head"):
  E in members order as halves every step (`eperm`, V·D), the final norm's rows sorted by group in blocks of 32
  (`hgather`), `immg` (the integer GEMM over a table of 32 × 128 tiles with a row map and transposed loads / stores:
  forward, dX, and dW as dW^T = FH_g^T · Q_g), `xent2g`, the quantizers `qrow2`, `ucolg`, `uquantg`, and `dw_convg`
  (E's gradient rows, 0 for tokens of no row's target group).
- **Step time** (GPU, one shared machine, ms per step over steps 21-40, N = 2048 tokens per step; random tokens):

  | model | V | flat head | two-level head |
  |---|---|---|---|
  | d64 L1 F8 | 32768 (128 × 256) | 23.5 | 5.0 |
  | d64 L1 F8 | 131072 (128 × 1024) | 101.3 | 10.1 |
  | d64 L1 F8 | 177147 = 3^11 (243 × 729) | (above the flat bound) | 12.6 |
  | d512 L2 F48 | 32768 | 80.1 | 39.3 |
  | d512 L2 F48 | 177147 = 3^11 | | 84.9 |

  The flat head's cost grows with N·V·D; the two-level head's products no longer do (N·S·D). What still grows with V is
  per-step O(V·D) work independent of N: the rule's update of every E row (srm, momentum and weight decay on all
  rows), E's half and members-order copies, the embedding's gradient scatter and E's gradient conversion. At d512 and
  3^11 that was most of the ~45 ms above V = 32768; [E's per-step cost](#es-per-step-cost-the-batchs-rows) below
  removes all of it but the rule's update (the same integers).
- **Vocabularies above 2^15** (tern/intref_hybrid.py Cfg's proofs, `ctx`'s bounds): the flat head's dX GEMM sums
  127² V terms in int32, so V <= 2^17; the two-level head's training products sum over one group (S <= 1024) and its
  losses over S and NG <= 1024 keys, so V = NG·S <= 2^20 (3^11 = 243 × 729 fits). The draws index the (N, V) stream mod
  2^32 (distinct while N·V <= 2^32: 3^11 × 16384 = 2^31.4). Token files above 65536 tokens are trit11 up to 3^11 (5 ids in 11
  bytes) or uint32: a data dir whose `meta.json` says `"dtype": "trit11"` / `"uint32"` (`ternary/corpus.py`
  `token_format`, `read_tokens`, `write_tokens`; the tern side `tern/std/tokfile.tern`, read by the trainer, `acts`,
  `splice` and modelbench; `phase0/web_data.py` and `examples/tokenize.tern` write trit11 for a new 3^11 data dir;
  docs/web_data.md "trit11"; masks and image rows stay per token). `tests/test_vocab_3_11.py`: the trainer at 3^11 bit for bit the
  spec, and a synthetic 3^11 corpus with ids above 65535 through training (CPU = GPU), eval, the decoder and modelbench.
- **Block diffusion** (`mixed=`, docs/diffusion.md): a diffusion step's masked positions take the two-level loss
  (−log p(group) − log p(token | group)), both levels' dlogits weighted by the row's weight; the sampler
  (`diffusion=1`) draws the group, then the token in it (`sample_conf2`).
- **Distillation** (`teacher=STATE`): KL(teacher || student) over every token
  through the student's full two-level product, log q(v) = log q(g) + log q(v | g) (spec `intref_head2.kl2_loss`;
  tensor code `HM.kl2`; kernels `kl2_row`, `kl2_grp` (one simdgroup per row and group), `kl2_fin`). The teacher is a
  flat model of the student's shape (cfg NG 0: its softmax over V, e.g. the model the student was made from with
  `from= head=two`) or a two-level one with the same map (p = rshr(pg pt, 24) group by group). With PT(g) the teacher's
  mass of group g: dgl = q(g) − PT(g), dl_v = rshr(PT(g) q(v | g), 24) − p(v) (Q24), loss rshr(Σ_v rshr(p (log p − log
  q), 16), 8) as the flat KL's. Every logit is read, so a distillation run uses the dense head (all V logits and their
  backward; its diffusion steps' loss2 too) instead of the gathered one. `tests/test_head2.py` (against float64),
  `tests/test_head2_train.py` `test_distill_*` (flat and two-level teachers, mixed=2; every path bit for bit the spec).
- **Top-k distillation** (`teacher=STATE teacher_topk=K`, and `teacher_cache=DIR`): the flat top-k KL (the teacher's K
  most likely tokens T and one tail bucket, "Trit E and distillation" above) with the student's q(v) = q(g) q(v | g).
  Per position the student needs q(g) over all NG groups and q(v | g) only in the touched groups (those holding a
  token of T, at most K of them); the teacher's part is K tokens' p and log p, so a 3^11-vocabulary run's cache keeps
  K values per position instead of 177k. In Q24 / Q16, with q(v) = rshr(q(g) q(v | g), 24), log q(v) = log q(g) + log
  q(v | g):

      P_r = max(2^24 − Σ_T p_t, 0)                                 the teacher's tail mass
      Q_r = Σ_{untouched h} q(h) + Σ_{v touched, not in T} q(v)    the student's (Q = max(Q_r, 1))
      loss = rshr(Σ_T rshr(p_t (log p_t − log q_v), 16) + [P_r > 0] rshr(P_r (iln(P_r << 6) − iln(Q << 6)), 16), 8)

  The gradient is the cross-entropy's against the target r: r = p_t on T, the teacher's tail spread as the student's
  mass, r(v) = (P_r q(v) + Q/2) // Q for v off T in a touched group, an untouched group h as a whole R(h) = (P_r q(h)
  + Q/2) // Q, a touched one R(g) = Σ_{v in g} r(v); then dgl_h = q(h) − R(h) for every group and dl_v = rshr(R(g)
  q(v | g), 24) − r(v) in the touched groups, **0 in the others** (exactly: in an untouched group the target is the
  student's own in-group shape, R(h) q(v | h) = r(v)). So the gradient reaches the group scorer,
  the touched groups' rows of E and h. With K = V (T is every token) dl and dgl are `kl2_loss`'s exactly and the loss
  differs by the tail term (the teacher's rounding, ±2). Spec `intref_head2.kl2_topk_loss`; tensor code `HM.kl2tk`;
  kernels `kl2_row` (tg 2: the group level only), `kl2tk_grp` (one simdgroup per row and group: touched or not, the
  touched group's off-T mass, Σ_T p, its KL part), `kl2tk_fin` (per row: P_r, Q, the loss, the untouched groups' dgl),
  `kl2tk_dl` (per touched group: R(g), dl, dgl). The teacher is flat (its part as the flat option's: `HM.tk_sel` /
  `tk_sel`, indices, l − m, S; the same cache files a flat student writes) or two-level with the student's map: T =
  the K largest keys pg(g) pt(v | g) (Q48, the exact product of its two Q24 levels; ties: the lower id), p = rshr(key,
  24), log p = log pg + log pt (spec `teacher_topk2`; `HM.tk_sel2`; kernels `grp_ms` (each group's max and sum) and
  `tk_sel2` (tk_sel's selection on the key)); its cache keeps log p in `ta.npy` and p in an extra `tp.npy` (a flat
  student refuses such a cache). The student still computes every logit (the dense head, as `teacher=`): only the
  loss is restricted to the touched groups, so a gathered head over them (the target-group head generalized to K groups
  per row) would give the same integers and is left for later. `tests/test_head2_topk.py`: against float64 (k 1..40,
  flat and two-level teachers), k = V against `kl2_loss`, the tensor code and the kernels (simulated and on Metal,
  V 72 and 1280 in 20 groups, k 1..256, masked targets) bit for bit the spec, cache round trips (CPU = GPU files, a
  cache-only run = the spec, other windows refused), and 60 steps of a tiny model whose top-8 KL falls by >10x.
- `grow/` widens the scorer as E (new columns 0) and copies the map (docs/grow.md).

**At generation** (`hybrid_int_gen`; `hybrid_int_decode.tern` `sample2`, `greedy2`, `full_dist`, `logprob2`): the
probabilities are Q30 at each level, `p = ((iexp(s − m) << 30) + S/2) // S`, multiplied in 64 bits, `p(v) = rshr(pg·pt,
30)` (Q15 or Q24 would round an in-group probability below 2^−16 / 2^−25 to 0; at Q30 a token near 1e−6 keeps ~3
digits).

- `temp=0`: the **certified greedy search**: groups in order of pg (largest first, ties the lower id), each scored in
  full; stop before a group whose pg is below the best p found (p(v) ≤ pg for every token of the group). The result is
  the argmax of the full distribution (ties: the lowest id). On postv4's E with groups by id order (a meaningless
  grouping) and the mean-row scorer, a prompt's next token needed 9 of 128 groups.
- `temp > 0`: the group, then the token in it, each by the flat sampler's integer level (`sample`: top-k, weights
  `rshr(iexp(((s − s_max) << 16) // tq), 10)`), the PRNG's element r for the group and R + r for the token. At
  temperature 1 with no top-k this draws exactly p(v); otherwise temperature and top-k act per level.
- The GPU's matrix-vector path runs both levels in **one dispatch**, `dn_head2` (one threadgroup per row: the NG group
  scores from the final norm's int8 words, then the search or the two draws, each group's token rows read from E's
  words at its members); the steps skip the flat head (`set_lazy`). The CPU and the GEMM path (≥ 33 rows) compute the
  logits and the group scores and pick from them on the CPU (the same integers). A trit E (`etrit=1`, or auto) is read
  as its packed 2-bit codes by `dn_head2` too (`dot_e`: dn_lin_t's dot; the same integers).
- `dist=PREFIX`: the next token's full distribution, every group's softmax on its own (exact, in any order), Q30
  integers (R, V) in `PREFIX.npy`, with the certified greedy token. `score=` uses log p(g) + log p(y | g).
- Speed (postv4 d768, V = 32768 as 128 × 256, one row, greedy / temp 0.8 top-k 40, 400 tokens, best of 3 on a shared
  machine): flat 580 / 528 tokens/s, two-level 573 / 560. At this vocabulary the flat head is ~30 % of the multiply-adds
  and one wide matrix-vector product; the two-level head's single threadgroup per row reads ~10 groups' rows. The gain
  is for the large vocabulary, where the flat head would read 177k rows per token.

Tests: `tests/test_head2.py` (the spec: sums to 1 within the rounding bound, rare tokens, certified greedy == argmax,
sampling, loss and gradients against float64 and finite differences, the gathered head == the dense one),
`tests/test_head2_train.py` (the trainer bit for bit the spec: interpreter CPU / simulated GPU, compiled CPU / Metal;
600-token groups over several GEMM tiles; mixed=2; train from a flat checkpoint, resume, eval),
`tests/test_head2_decode.py` (the decoder: group scores, the full distribution, greedy and sampled tokens on every
path, score), `tests/test_hybrid_decode_trit_e.py` (dn_head2 on a trit E), `tests/test_vocab_3_11.py` (3^11),
`tests/test_hybrid_diffusion_decode.py` (the two-level diffusion sampler), `tests/test_grow.py` (growth).

## E's per-step cost (the batch's rows)

With the two-level head the head's products no longer grow with V, but every step still made passes over all V·D
entries of E (V = 3^11, D = 512: 90.7 M). GPU time per step of the gathered two-level trainer (d512 L2 F48 H8, N =
2048, `TERN_GPU_BATCH_PROF=1`, which runs every op in its own command buffer; 40 steps):

| pass over V·D | before (ms) | now (ms) |
|---|---:|---:|
| `dw_convg`: E's head gradient from the gathered dW sums, zeros written on the rows of absent groups | 13.2 | — |
| `egrad`: the embedding gradient added to E.G (DE: V·D int64, 725 MB, read and zeroed) | 9.0 | — |
| `escatter` (into DE) | 0.8 | 0.5 (`escatter_rows`, into N·D) |
| `rowsq` over E's rows (the rule's sums of squares) | ~1.4 | — |
| `eperm`: E's rows in members order as halves (the gathered head's GEMM operands) | 3.2 | — (once) |
| `egrow` (replaces the four above) | — | 3.6 |
| the rule over E (`rule16s`: srm on every row; and its half copies) | ~15 | ~15 |
| all of E's per-step work | ~42 | ~19 |
| the whole step (every kernel) | 75.8 | 54.8 |

What changed (the GPU path of a gathered context, i.e. `head=two` without `teacher=`, unless `freeze=1`; with
`etrit=1` on the steps whose trit step runs in the batch, below; `HM.efast`). Every integer is the one the old path computed:

- **E's gradient on the touched rows only** (`egrow`, one simdgroup per row of E): a row of a target group (a group
  of some kept row's target: `GP`) gets dw_convg's conversion of its gathered dW sums, an input token's row adds the
  embedding gradient (egrad's clamp and saturation count), and the row's 128-bit sum of squares goes straight to the
  rule's `SQ` (rowsq's). A row of neither gets SQ 0 and a flag `RF = 0`; its G is not written (stale), and nothing
  reads it. dw_convg's `quot(·, 127)` (a 64-bit division) is `div127`: sums of shifts plus a 12-bit correction.
- **The embedding gradient through first positions** (all GPU paths, the flat head too): `eslot` (atomic min) gives
  each input token its first position in `Bw.ESL` (V; 2^31 − 1 = none), `escatter_rows` sums dx into DE at those
  positions (one writer per element, as escatter), `egrad_rows` (flat head) or `egrow` add them, `ereset` clears ESL.
  DE is N·D instead of V·D (the CPU path's own scatter is unchanged).
- **The rule reads no gradient of an untouched row** (`rule_row` mode 1: G is 0 there) and **keeps E's members-order
  copies** itself (it writes EP, EPT, eP at the row's member position instead of WH, WT, which the gathered head
  never reads): eperm runs only when the copies are stale (`H2Buf.cur`: after `gpu_sync`, or every step with trit E).
- **Half copies only where a weight changed**: every rule kernel writes W and its half copies only where the new int8
  value differs from the old one (the copies stay equal to W).
- `rule16m`: the rule with 128 threads per row for rows of 512 < n ≤ 1024 (before: rule16's 256 threads and a
  32-entry per-thread array; E at d768 took that path). On E alone (V = 3^11, the kernel by itself, shared GPU):
  D 512: rule16s 15.2 ms, rule16m 14.7, rule16 22.5; D 768: rule16m 34.8, rule16 45.0.

**Trit E on the gathered head** (`etrit=1` with `head=two`; the trit update replaces the rule on E). `eperm` used to run in every step's forward (a V·D pass with transposed writes). Now (`HM.etkeep`)
`etrit_row` keeps E's members-order copies itself (mode 1: it writes EP, EPT at the row's member position and eP's row
scale, as `rule_row` mode 1 does), so `eperm` runs only when they are stale (`gpu_sync`, a step of E on the CPU:
`etrit_step`, e.g. a fresh update's first step). `etrit_row` also writes W, the master and the half copies only where
a trit moves (they hold the old values elsewhere: P = W << 8 for a trit E), instead of all V·D of them every step; E's
own half copies (WH[0], WT[0]) are then stale on this path, as on the efast path (a gathered context never reads
them). Other exact changes in the same pass: `dw_convg` / `dw_conv` divide by 127 with `div127` (no 64-bit division,
as `egrow`); the head's tables (`h2_step`, whose tensor element writes wait for queued kernels) are built before the
forward's layers are queued, so a step is one GPU batch again (it was two, with the GPU idle while the host built
them); `softmax` divides by the row's normalizer with a per-row float reciprocal and one correction (`divr`; udiv's
loop as a checked fallback); `rope_tern_sg` takes the levels of q^ / k^ / v^ as a 32-bit float estimate with one
correction each way (`levq`, checked, udiv beyond its bounds) instead of a 64-bit udiv per element; and the bd3 mask's
skipped ranges in the attention kernels (docs/diffusion.md "Speed of the doubled windows"). Host time per step after
them (a `sample` of the trainer at the next pretraining's options, 2 layers): ~2% of the main thread outside the GPU
waits (`h2_step` 1%), against the batch split before. Tests: `tests/test_hybrid_trit_e.py`, `test_head2_train.py`,
`test_hybrid_mixed.py`, `test_hybrid_int.py` `test_int_helpers_simulated` (divr, levq against exact floors), and the
trainer at those options: the same log and checkpoint byte for byte after 40 steps.

**Trit E's gradient on the touched rows** (2026-10-21). Until then trit E took the full table every step: `dw_convg`
over all V·D entries (zeros on the rows of absent groups), `egrad_rows` on the input rows, `rowsq` over all of E for
the clipping factor, and `etrit_row` read all of E.G. What the trit update needs from the gradient: per row g
(rshr(G gmul, 16)) elementwise, the row's sum of g² (its statistics: ESB) and Σ g·w (the row scale's step), and the
clipping factor's SQ. A row with G = 0 is still stepped: its accumulators decay (⌊A·decay / 2^F⌋) and take a fresh
rounding draw every step, and a trit can move on the decayed accumulator alone (|u| > 2^17), so laziness would change
the integers (as for srm). Now (`HM.etq`: the step's trit step is in the batch, i.e. from the update's second step on,
not `etrit_gpu=0`) `efast` holds for trit E too: `egrow` writes E's gradient, SQ and `RF` on the touched rows, `rowsq`
skips E, and `etrit_row` (`rf = 1`) reads G only where RF = 1, taking g = 0 elsewhere: every row still stepped, with
the integers of g = 0 (sums 0, Σ g·w 0: the row scale stays). A step whose trit step runs on the CPU (a fresh update's
first step, `etrit_gpu=0`) keeps the full table, which `etrit_step` reads. The CPU path (tensor code) is unchanged.

GPU time, 2 layers at the next pretraining's options (d768, F80, H8, codeq 45, 4 × 1024 tokens, `head=two etrit=1
qlevels=4 mixed=2`, YaRN; `TERN_GPU_BATCH_PROF=3`, 9 steps × 3 rounds interleaved before / after, min over rounds,
**alongside the 12-layer run**, so noisy): `dw_convg` 46 ms per step and E's `rowsq` 7.6 ms gone, `etrit_row` 35.6 →
32.8 ms (no G read on the untouched rows; at 4096 tokens per step ~88 % of E's rows are touched), `egrow` +12 ms
(AR and diffusion steps); the profiled total 447 → 360 ms per step (−19 %; unchanged kernels moved by ±20 % between
rounds, the E kernels' sum by −45 ms). Wall time unprofiled (steps 10-40, 4 rounds interleaved): median ~480 → ~410
ms per step. At 12 layers (~1.3 s per step in the run) the same ~45 ms is ~3-4 %. The same integers: logs and every
checkpoint file byte for byte against the trainer before (vocab 3^11 at d32 and the 2-layer d512 / d768 configs, AR and
diffusion steps), and a stopped + resumed run against both; `tests/test_hybrid_e_rows.py` `test_trit_*` (trit E on
batches that leave most of E untouched, clipped and unclipped, interpreter tensor code / simulation, compiled CPU /
Metal / `etrit_gpu=0`; the spec moves untouched rows' accumulators, so the RF masking is load-bearing: without it the
simulation diverges from the spec).

`tests/test_hybrid_e_rows.py`: batches whose targets come from 5 of 24 groups and whose inputs touch further rows
(most of E untouched, some rows only as inputs), clipped and unclipped steps, bit for bit the spec in the interpreter
(tensor code, the kernels' simulation) and compiled (CPU, Metal); rows of 576 (rule16m). The existing trainer tests
(`test_hybrid_int`, `test_head2_train`, `test_vocab_3_11`, `test_hybrid_trit_e`, mixed / bd3 / SFT / VLM / codeq /
qtrain, grow) run the new kernels unchanged.

**What stays: the rule on every row.** An untouched row (G = 0) still changes every step under `srm`, and not by a
function that can be applied later with the same integers:

    M' = M + floor((u_t − M) / 8)               u_t = (h_t >> 16) mod 8, h_t = lowbias32(i + key_t): a fresh draw per
                                                element and step (the momentum's stochastic decay)
    v  = (P << 16) − floor(M' L_t / 2^11) − floor(P lrwd_t / 2^16)
    P' = floor((v + (h_t mod 2^16)) / 2^16)     the weight decay's (and the momentum's) stochastic rounding
    rows: halved / doubled by the row's max      (depends on the whole row at step t)

M reaches 0 and stays there (u_t < 8), but weight decay moves P by a draw of each step's hash at every element. Catching
a row up after k skipped steps exactly means drawing those k hashes for its D elements: the same work as stepping it
every step. (The normalizer's part is exact and cheap: r2 − floor(r2 / 2^7) per skipped step; it is not the cost.)
So the exact rule stays the default, a V·D pass at close to the memory's speed (a kernel that only reads G, M, P, W and
writes M, P takes ~8 ms of the ~12-15).

**`elazy=1`: the lazy rule** (an option, a semantic change; `HM.set_elazy`, spec `Trainer(elazy=1)`,
`intref_params.update(lazy=)`): a row of E the step does not touch (neither an input token's nor in a kept row's target
group) is not stepped at all: its values, momentum and row scale stay, its clips are not counted; its normalizer still
folds (so a later step normalizes as the exact rule's would). The rule kernel returns early for such rows (mode 2), the
tensor code restores them. Only for the two-level head without distillation and without trit E; give it on every resume.

How much it can skip depends on how many rows a batch touches. Every token of a target group gets a gradient (the
in-group softmax's), so the touched rows are the target groups' 729 each, plus the inputs. On data/next-small (the
3^11 tokenizer, data/next/groups.npy), 20 random batches each:

| tokens per step | target groups (of 243) | rows of E touched |
|---:|---:|---:|
| 2048 (8 × 256) | 185 | 76 % |
| 4096 (4 × 1024) | 213 | 88 % |
| 16384 (16 × 1024) | 242 | 99.4 % |

So at pretraining batch sizes the lazy rule skips almost nothing (and the exact path above already skips everything
else); it saves at most a quarter of the rule's pass at N = 2048. Its effect (d512 L2 F48 H8, data/next-small,
seed 1, the same windows):

| tokens | val, exact rule | val, `elazy=1` |
|---:|---:|---:|
| 0.5 M | 7.0781 | 7.0825 |
| 1.0 M | 6.6489 | 6.6387 |
| 1.5 M | 6.3941 | 6.3912 |
| 2.0 M | 6.2870 | 6.2749 |

(val: the first 262144 tokens of data/next-small/valid.bin; one seed, 977 steps of 2048 tokens, lr and schedule the
defaults.) Within ~0.01 nats of the exact rule either way at this length, slightly lower at 2M; a single short run,
not evidence that it is better. The default stays the exact rule.

Step time (wall clock, ms per step over steps 21-40, N = 2048, d L F as given, H 8; data/next-small with
data/next/groups.npy at 3^11, data/mix with groups of 256 consecutive ids at 32768; the machine shared with other jobs,
the minimum of interleaved runs):

| model, V | | before | now | `elazy=1` |
|---|---|---:|---:|---:|
| d512 L2 F48, 3^11 | GPU ms / step, profiled (an earlier, quieter hour; zipf tokens) | 75.8 | 54.8 | |
| | of it E's gradient / copies (dw_convg, egrad, escatter, eperm / egrow, ...) | 26.2 | 4.1 | |
| | GPU ms / step, profiled, contended (2 runs each) | 273 / 180 | 120 / 131 | 109 / 128 |
| | wall ms / step, contended (best of 3 interleaved) | 415 | 242 | 226 |
| d512 L2 F48, 32768 | GPU ms / step, profiled, contended | 106 / 72 | 56 / 82 | 94 / 72 |
| | wall ms / step, contended (best of 2) | 170 | 100 | |
| d768 L2 F80, 3^11 | GPU ms / step, profiled, contended; E's gradient / copies; the rule (all matrices) | 769; 257; 199 | 461; 35; 148 | |

The contended numbers were taken while another agent's trainer and a group-clustering job shared the GPU and the
memory (swap full; PR #91 measured 84.9 ms for the first row on a quieter machine), so only the ratios mean much: E's
gradient and copies drop 6-8x, the rule (now rule16m for d768's rows) ~1.3x, the step 1.4-1.9x. The val losses of
"before" and "now" are equal in every run (the same integers). Peak memory at d512 / 3^11: 5.9 GB -> 5.5 GB (DE).

## Codes of 45 levels (`codeq`)

`codeq=45` (a new run's cfg.npy gets a 9th entry CQ; without it CQ = 127, and every result above is unchanged bit for
bit) quantizes the codes to −45..45 instead of −127..127. The pair code x8·y8 then fits half precision exactly
(\|·\| ≤ 2025 ≤ 2048), so the GPU reads it as one half per pair (`pair1`) instead of two int8 limbs: the cube's forward
is one GEMM with the forward epilogue (residual included) instead of a 2-way K split plus `cube_epi`, and the dC GEMM
reads K = F² columns instead of 2·F². The float accumulators are flushed every 64 terms instead of 1024 (`immh`'s `fl`:
64 · 2025 · 127 < 2^24, while 72 terms could exceed it; the flushes cost the cube's GEMMs 2-4%, docs/gpu_training.md
"The GEMMs at the next pretraining's shapes", which also times every GEMM of a d768 layer against the matrix units'
ceiling: `examples/hybrid_int_gemm_bench.tern`).
The decoder reads CQ from the run's cfg.npy (the codes kernel takes it; `cube_dec` is exact for any CQ).
`tests/test_hybrid_codeq.py`: reference == interpreter (tensor code, the kernels' simulation) == compiled CPU == GPU
(small shapes, one d192 step), the GEMM at its bound, the decoder (1 and 17 rows).

Quality and speed (single seed, shared machine; `runs/` in the worktree of the change):

| | CQ 127 | CQ 45 |
|---|---|---|
| d192 2M (MLX init, `starts_2m`, kvq 4), val @ 2M | 2.7707 (= `runs/hybrid-int-kv4-d192-2m` bit for bit) | 2.7722 |
| d192 2M, ms / step (steps 100-977, load ~35-55) | 50.2 | 39.0 |
| d768 L12 H8 F80 (tern init seed 1), ms / step (steps 10-40), run 1: 127 then 45 (load 21 -> 11) | 661 | 550 |
| same, run 2: 45 then 127 (load 17 -> 36) | 739 | 635 |

The 45 levels cost 0.0015 nats at d192 2M; the d768 step is 16-20% faster (the cube's products are only part of it).
At the 1024-token config (d768 L12 F80, V 32768, batch 4 x 1024) 7 alternating 40-step runs of each, with another
d768 trainer sharing the GPU, gave ms / step (steps 10-40) min / median 1079 / 2176 (CQ 45) vs 1218 / 1959 (CQ 127):
too noisy to measure; one step of it (2 layers) equals the reference bit for bit with either CQ.

## Base width (D0)

cfg.npy's 11th entry D0 (absent or 0: D; `Cfg`, `cfg_of`) replaces D as the RMSNorms' mean-square divisor (forward and
the backward's mean) and in the cube's √D (SQD = isqrt(D0 << 28)): a model whose residual stream was zero-padded from
width D0 to D (`grow --dmodel`, [grow.md](grow.md)) computes the source's integers. Every path takes it (the spec, the
tensor code, the gpu kernels `norm_fwd` / `norm_bwd` / `dn_norm`, the decoder); with D0 = D nothing changes.

## Trit queries

K and V are already quantized per head vector (KVQ = 4: two balanced trits, −4..4 times round(max/4)); q stays an
int32 Q12 row. Quantizing q after RoPE the same way, with no training (`scripts/research/tritq.py`, the exact numpy
forward of bilinear/core.py; runs/mix-d768-l12-v3-decay100m/step_268556; 32 held-out windows of 256 tokens and 6 of
1024 of data/mix/valid.bin, the recitation passages and capitals / facts of `bilinear/sparsity.py`):

| q | loss @256 | loss @1024 | recite | capitals | facts |
|---|---:|---:|---:|---:|---:|
| int32 Q12 (the model) | 2.6761 | 2.8697 | 2.444 | 88.7 | 72.7 |
| 27 levels (−13..13) | 2.6755 | 2.8701 | 2.449 | 88.7 | 70.5 |
| **two trits (−4..4)** | **2.6775** | **2.8779** | 2.442 | 86.8 | 72.7 |
| −2..2 | 2.7137 | 2.9499 | 2.475 | 86.8 | 72.7 |
| ternary (absmean rule) | 3.1373 | 3.8874 | 2.612 | 81.1 | 65.9 |

Two-trit queries cost 0.002 nats at 256 tokens and 0.008 at 1024 (one capital of 53): with them every attention
score is a dot product of two vectors of −4..4 (|q·k| ≤ 16·96 per head, an int16 sum) times two per-vector scales,
and the attention is trit-coded end to end but for the integer softmax. Ternary queries cost 0.46 / 1.02 nats
untrained (the long-range attention suffers most); a short fine-tune with ternary q (or training with it from the
start) is the untested next step.

**In the trainer** (`hybrid_int_train train RUN qlevels=L`, also `steps ... qlevels=L`; default 0: int32 q, unchanged
bit for bit): q after RoPE and its clamp is quantized in the forward exactly as the decoder does (`q_quant`, the
`Trainer(qlevels=L)` of the spec), on every path: the CPU's tensor code (`hybrid_int_model.tern` `rope_tern`), the GPU's
`rope_tern_sg` (its `QL` argument: q^ written into QKV's q part as int32), attn=stored and attn=recompute, with YaRN's
tables, in distillation the teacher's forward too. The backward is straight through: the attention backward reads q^
where it read q (so dK^ = Σ dS' q^, and dq^ from k^), and dq^ is taken as dq, through the quantizer with no mask. No
clamp mask applies: with levels the scale is max |q| / L, so n_q in −L..L covers every entry and nothing clips (the
absmean rule's zeros, L = 1, pass their gradient as K's and V's do); the clamp before it is RoPE's, whose backward is
the plain one as without qlevels. Tested bit for bit against the spec (`tests/test_hybrid_qtrain.py`: the CPU tensor
code, the kernels' simulation, compiled CPU and Metal, stored and recomputed, DH 96 past 1024 positions), and the
spec's forward against the reference decoder's with qlevels. A run keeps L in `RUN/qlevels.npy` (`[L]`; read on a
resume and a branch, the default of a `from=` fine-tune of its checkpoints, `qlevels=0` drops it); the trainer's `eval`,
`hybrid_int_gen` (its `qlevels=` default), `modelbench_hybrid` and the chat harness's reference backend read it, so a
model trained with quantized queries is evaluated and decoded with them.

A short check that it trains (runs/pile5/step_11824, the d768 L12 pile-v5 model; 300 steps of `from=` fine-tuning at
seq 1024, batch 1, from_opt=1 etrit=1 attn=recompute lr=268435 seed=5, the same windows for both; val: the first
32768 tokens of data/pile-v5/valid.bin, nats; ~0.35 s / step on the GPU for both, within the shared machine's noise):

| | step 0 | step 150 | step 300 | step 300 evaluated with int32 q |
|---|---:|---:|---:|---:|
| qlevels=0 | 2.4147 | 2.4005 | 2.3731 | — |
| qlevels=4 | 2.4238 | 2.4105 | 2.3778 | 2.3711 |

The loss falls as fast with two-trit queries as without, and the gap to int32 q narrows from 0.009 to 0.005 nats in
300 steps (307k tokens); the model trained with q^ still loses 0.007 when evaluated with them rather than with int32
q, so the adaptation is only starting. A pretraining run with qlevels=4 from the start is the real test.

**The training kernels don't exploit two-trit q, and making them would gain ~1%** (checked 2026-10-21, after PR #101).
With qlevels > 0, `rope_tern_sg` writes q^ = s_q n_q into QKV's q part as int32 (n_q and s_q are not kept), and every
kernel reads it as it read int32 q: the scores (`attn_s` mode 0: the forward and the backward's recomputation) split q^
into two 11-bit half pieces against the exact half n_k on the matrix units, and dK^ = Σ_i dS'_ij q^_id (`attn_r` mode
2) sums int64 dS' times int32 q^ on the ALUs (its int32 fast path only when 32 max |dS'| max |q^| < 2^31). dQ, P v^,
the softmaxes and dV^ don't read q. Bounds, measured at the next pretraining's options with 2 layers (d768, H 8 of
96, 3^11 two-level head, etrit=1 qlevels=4 mixed=2 dlen=1024 dblock=16, YaRN, batch 4 x 1024; `TERN_GPU_BATCH_PROF=3`,
10 steps, beside the 12-layer run, so noisy): the attention is ~30% of the profiled GPU time (`attn_r` 14%, `attn_v`
5%, `attn_s` 5%, `softmax` 3%, `dsoft` 1.6%), the parts that read q ~8% (`attn_s` mode 0 ~3%, dK^ ~5%). An upper
bound for the gain, from a build that is *not* exact: `attn_s` mode 0 with one piece (what n_q as the exact half
would cost) and dK^ forced onto the int32 slices (what any smaller-operand ALU form could do at best): `attn_s` mode
0 2.0-2.9 → 1.9-2.5 ms per launch, dK^ 6.1 → 5.3 ms (recomputed chunks) and 7.8 → 7.3 ms (stored), ~1.5 ms per layer
per step in all. Wall time, 4 interleaved A/B pairs of 30 steps: 412 ms per step both (no change above the noise).
At 12 layers (~1.26 s per step for the run) that is ≤ 18 ms, ≤ 1.4%. A matrix-unit dK^ (n_q as the exact half,
dS' s_q in 11-bit pieces, as `attn_v` does P s_j) would cost about what `attn_v` does at the same shape (4.5 ms
against dK^'s 5.9 per chunk): ≤ ~2%. Not done; the attention's real costs are `attn_r`'s loads of the int64 dS' / P
and the T x T score traffic (a fused flash-style backward, [gpu_training.md](gpu_training.md) "Remaining
opportunities"), not the width of q.

**In the decoder** (`hybrid_int_gen qlevels=L`, `qtrit=1` = `qlevels=4`; `Dec.new_opts(c, P, R, Tmax, gpu, [yarn, L,
prefill])`; inference only, default 0: the model as trained, unchanged bit for bit): q after RoPE and its clamp is
quantized per head vector exactly as K is with KVQ = L (`tern/intref_hybrid.py` `q_quant`: L = 1 the absmean rule
`ternary`, L > 1 `levels`), q̂ = s_q n_q with n_q in −L..L and one scale s_q = max |q̂| / L per head vector, and every
score is rshr(s_q s_j (n_q · n_j) isq, 23) — the int64 product (q̂ · n_j) s_j isq in another order, so the logits are
the training forward's with q̂ for q (`Trainer.qlevels`, `train_logits(..., qlevels=L)`), position by position. With
L = 4 and the two-trit cache |n_q · n_j| ≤ 16 DH (1536 at DH 96). Every path takes it: the CPU's tensor code
(`q_quant` after `rope_at`), and on the GPU the `pf_*` attention below at every step (the matrix-vector step and the
GPU step; the cache as words, so the GPU needs DH ≤ 256 and a multiple of 4): `pf_rope` writes n_q and s_q; the
scores of a prefill chunk run on the matrix units (`pf_scm`: n_q in one exact half piece, where int32 q needs two),
a step's on the ALUs (`pf_sct`: n_q packed as words of 4 int8, a key word times a query word summed in int32,
`dotw`). `qk=alu|packed|mma` (tests, timing) picks the kernel; all give the same integers. Speed: "Batched prefill"
below. Two-trit q makes the prefill's scores ~2x cheaper on the matrix units, but the scores are no longer the
prefill's bottleneck (the softmax, P·v̂ and the score buffer's traffic are), so the prefill is ~1 % faster; a step
with trit q runs the 5-dispatch `pf_*` attention instead of `dn_attn` / `attn_split`, so generation is 15-17 % slower.

## Local / global attention

Each (layer, head) has a window W. W = 0 makes the head global: it sees every key its mask allows, as before. With W > 0
the head is local: query i attends to the keys j of its mask with |pos(i) − pos(j)| < W, plus the **sinks**, the keys at
positions pos(j) < S (the first S tokens of the sequence; StreamingLLM's attention sinks). Under the causal mask the
window condition is i − j < W, so the query sees the last W positions, its own included. pos is the RoPE position: t,
or for block diffusion's doubled bd3 window t mod L, so a noisy row's window is its clean twin's. The window is only a
mask on the keys. The exact integer softmax over the kept keys does not change, and with no local head every integer is
what it was (all-zero windows give today's step bit for bit). Measurements and the recommended layouts are in
[next_pretraining.md](next_pretraining.md) "Local / global attention".

The layout is one int64 vector, `[S, W(0, 0), .., W(0, H − 1), W(1, 0), .., W(NL − 1, H − 1)]` (1 + NL·H entries).
Its spec is `tern/intref_hybrid.py` `window_layout` / `window_split`. `with_window(cfg, W_l, S)` gives the cfg of one
layer, and `mask_block` then returns an (H, i, j) mask. The spec also has `Trainer(window=)`,
`intref_hybrid_decode.Decoder(window=)`, `train_logits(window=)` and `window_of(ckpt)`.

**Training** (`hybrid_int_train train RUN ...`, and `steps` the same way):

- `window=W`: every head is local with the last W keys, except the layers listed in `global=L,L,..`. Example: `window=1024
  global=4,9,10,11`.
- `local=L|L.H,..`: with `window=W`, only these layers or heads are local, and the rest stay global.
- `window_heads=FILE`: a .npy int64 vector of NL·H windows (layer-major), or a whole window vector (S first).
- `sinks=S`: default 1. `sinks=0` gives a plain sliding window.
- `window=0`: every head global. This drops a kept layout.

A run keeps the layout in `RUN/window.npy`. A resume, a `branch=` and a `from=` fine-tune (its default) read it back,
and so do `eval`, `acts`, `hybrid_int_gen` (default: the checkpoint's or its run's `window.npy`; `window=FILE` or
`window=0` overrides it), `modelbench_hybrid` (the model's name says so) and the chat harness's reference backend.

Every path takes the windows: the forward, the backward, attn=stored and attn=recompute, YaRN, qlevels, the AR and
the diffusion steps of `mixed=` (the window on top of the bd3 mask), and the teacher's forward.

- The CPU's tensor code: `HM.amask_l`, layer l's (H, T, T) mask.
- The kernels: `allow(i, j, mk, blk, L, w, s)` takes the head's window (w = WB[wo + h]: `HM.win_buf`, `win_off`) and S.

A local head **skips the keys outside its window** instead of computing and masking them, under every mask, block
diffusion's bd3 included. The window's gap and bd3's are one mechanism: each row and each tile of rows has up to two
gaps of keys no allowed (i, j) falls in, in order. g1 is a local head's keys between its sinks and its window,
[min(S, kwin), kwin) with kwin = pos + 1 − W (the lowest position of the tile's rows for a tile; under bd3 these are
clean keys, below a noisy row's own block). g2 is bd3's (`kgap_*`, docs/diffusion.md "Speed of the doubled windows"),
and g1 ends where g2 starts.

- `softmax` / `dsoft` step every lane over both of a row's gaps (`rg1hi`, `kgap_*`; `jfirst2` / `jnext2`).
- `attn_v` and `attn_r` modes 0 / 1 jump over the 32-key slices in a tile's gaps (`tg1lo` / `tg1hi`, `kgap_*`;
  `kfirst2` / `knext2`).
- `attn_r` modes 2 / 3 (dK̂, dV̂: sums over the queries) stop at the last query whose window holds the key tile. Under
  bd3 a clean key tile's clean queries stop there, and that gap joins the noisy rows' gap of bd3 (`qgap_*`).
- **The grids are sized to the windows** (`HM.kgrid`, `kgrid_r`). `attn_s` enumerates a row tile's key tiles that
  are not wholly in a gap (`tcount`, `tnth`). Its grid is as wide as the tiles a local head sees: its sinks' tiles and
  ⌈(W − 1)/32⌉ + 1 window tiles. A threadgroup loops over the tiles g, g + width, ..., so a global head in the same
  launch covers its row tile in a few passes. Under bd3, every head's grid also shrinks to the clean keys and the own
  block's: about half the doubled window, with windows or without. `attn_r`'s dK̂ / dV̂ of a recomputed chunk launch
  only the key tiles of the sinks and of the chunk's windows, because the parts below are zeros. A layer with no local
  head keeps the full grid, apart from bd3's shrink. `attn_grid=0` (`HM.set_attn_grids(0)`) gives full grids, one
  tile per threadgroup with the skipped ones exiting at once, as before; `attn_grid=2` gives grids one tile wide, so
  every threadgroup loops (a test of the loops).

Every sum stays exact, because skipped terms are zeros and the 1024-term folds are order-free. Which tiles a
threadgroup computes changes nothing either: each tile writes its own outputs, and the saturation counts are sums.
`attn_grid` 0, 1 and 2 give the same integers, with every layout and with none. Not skipped: under the full and
block-causal masks, a local head's keys more than W positions above the query, and under bd3, the out-of-window
noisy keys of a noisy row's own block (blocks wider than W); `allow` masks them.

**Decoding**: the cache keeps every position (simplest, exact), and a local head's step reads only its window and its
sinks:

- the CPU's `cpu_step` / `cpu_block` (`HM.win_keep`);
- `dec_attn` and `dn_attn`, which visit the sinks and positions ≥ p + 1 − W (`dkb`);
- `attn_split`: `dn_asc` scores only the kept positions, `dn_asm` sums only those, and `dn_apv` gives a chunk of 256
  positions outside the window 0 without reading its values;
- the batched prefill: `pf_ok` / `wkeep` on top of `pf_last`, and `wtile` skips the score and value tiles below the
  block's windows in `pf_scm`, `pf_rcs`, `pf_rcv`, `pf_sc` / `pf_sct` and `pf_pv`;
- block diffusion, where a block's rows see |p − j| < W, the block's later keys too.

The packed cache stays, and its memory is unchanged (a ring buffer per local head: "Speed" below).

**Grow** (`python -m grow ... [--new-window copy|W]`, `grow/core.py` `grown_window`):

- a source layer keeps its heads' windows;
- a new layer copies its source layer's windows (its input side is a copy of that layer), or `--new-window W` sets W for
  every head of the new layers (0: global);
- a widened layer's new heads take the layer's largest window (their output is 0, so any window is exact);
- S is kept, and the grown layout goes to `NEWRUN/window.npy`.

The grown model computes the source's logits through the windows (`grow.core.StepModel` reads `window.npy`).

**Tests** (`tests/test_hybrid_window.py`):

- the spec against `scripts/research/localglobal.py`'s windowed attention (with S = 0 they are the same integers) and
  against its own reference decoder (step by step and the prefill);
- recompute == stored with windows, with mixed= and qlevels;
- the trainer against the spec bit for bit: in the interpreter (the CPU tensor code, the kernels' simulation: stored,
  recomputed past several 32-key slices at T 160, YaRN with ternary queries) and compiled (CPU, Metal; T 300 with
  skipped slices, T 1100 at DH 96 stored and recomputed with two-trit queries; mixed= on the CPU and the GPU);
- `train` → stop → resume == not stopped (the checkpoints byte for byte), `eval` == the logged val loss and the spec's,
  `from=` keeps the layout and `window=0` drops it, `local=` / `window_heads=`;
- the compiled decoder == the reference decoder: the CPU, the matrix-vector step (`dn_attn`), `attn_split`, the GPU step
  (`dec_attn`, 33 rows), quantized queries, past 1024 positions;
- the batched prefill (recomputed, stored, the matrix-unit and ALU score kernels, 3 rows);
- block diffusion's tokens, CPU and GPU;
- grow with new layers and new heads (logits equal; the layout as documented);
- the next phases' options together with windows (the two-level head, trit E, qlevels=4, YaRN, mixed=2, lr_layers;
  T 96 compiled, CPU and Metal, attn=stored / recompute, dattn= recompute / stored; T 32 in the interpreter);
- the crash path (`fail_test=`): the report and dump, `eval` of the dump with the run's layout, the resumed run ==
  a never-failed one;
- the grids (`attn_grid=` 0 / 1 / 2: full, sized, one tile wide), against the spec. In the kernels' simulation: T 160,
  stored and recomputed, and mixed=2. Compiled on Metal: T 300 / 1100 with a local and a global head, and
  `test_compiled_grids`, AR steps at T 256 with mixed=2 at L 256 (bd3 windows of 512 rows, where the sized grids
  bind for global heads too). These run with windows and without any (the all-global layout), stored and recomputed,
  with the doubled windows recomputed or stored.

**The lens** reads the layout too: `intref_hybrid_decode.load_params` keeps `window.npy` as `cfg.window`,
`intref_hybrid.ckpt_kw` passes it to the Trainer, and `ckpt_lcfg(cfg, c, l)` gives layer l's windowed cfg to the tools
that compute attention themselves (the inspector's probabilities, numerics, the head survey, DLA, dictionaries,
patching, the weak-unit ablations, neuron graphs). `tests/test_lens_two_level.py` runs every tool with and without a
`window.npy`.

**Speed** (M4 Pro, measured alongside the 12-layer `runs/next6` pretraining on the same GPU, so absolute times are
inflated and noisy; the layouts run interleaved in one process, so the ratios hold up better than separate runs did).

Training: `examples/hybrid_int_window_bench.tern`, the trainer's step (forward, backward, update) of a fresh d768
model, 4 layers, 8 heads of 96, F 80, V 32768, qlevels=4, attn=recompute, batch 1, W 1024, S 1. The layouts: full;
per head (the pile5 per-head layout of its layers 1, 4, 6, 10: 20 of 32 heads local, the 12-layer layout's 62 %); layers
(3 of 4 layers local, the 8 + 4 layout's share). ms per step, the minimum / median of 12 (4k) or 10 (8k) blocks:

| seq | full | per head | layers |
|---:|---:|---:|---:|
| 4096 | 2500 / 2751 | 2173 / 2392 (1.15× / 1.15×) | 1771 / 2254 (1.41× / 1.22×) |
| 8192 | 4401 / 4894 | 2887 / 3109 (1.52× / 1.57×) | 2623 / 2923 (1.68× / 1.67×) |

The gain grows with the context, as the cost model predicts (attention is most of an 8k step). Separate
`hybrid_int_train train` runs of the same shapes (20 steps each, back to back) varied up to 3× from run to run with
the shared GPU, so they gave no usable ratio.

**Grids sized to the windows** (`attn_grid=1`, the default above) were measured on a quiet GPU (next6 paused; no other
GPU job during the runs). `hybrid_int_window_bench grids=both` interleaves every layout with sized and full grids in one
process. The shapes are as above; ms per step, min / median of 8 (4k) or 6 (8k) blocks of 2 steps:

| seq | full | per head, full grid | per head, sized | layers, full grid | layers, sized |
|---:|---:|---:|---:|---:|---:|
| 4096 | 921 / 926 | 749 / 760 (1.23×) | 730 / 747 (1.26×) | 697 / 718 (1.32×) | 694 / 711 (1.33×) |
| 8192 | 3037 / 3063 | 1962 / 2021 (1.55×) | 2000 / 2010 (1.52×) | 1735 / 1782 (1.75×) | 1742 / 1764 (1.74×) |

Main's build before the change (separate runs, the same quiet GPU, 6 blocks) gave the same ratios: 4k 982 / 785 / 747
(1.25× / 1.31×), 8k 3157 / 2099 / 1842 (1.50× / 1.71×). Sizing the grids changes the step by at most 2-3 %, within the
noise: a threadgroup that exits at once costs next to nothing. The windows' gain is already what the attention's cost
predicts. A per-kernel profile at 8k (`TERN_GPU_BATCH_PROF=3`, GPU ms per step) puts the attention kernels (`attn_s`,
`softmax`, `attn_v`, `dsoft`, `attn_r`) at 2455 ms with full attention and 1080 ms with 3 of 4 layers local. The cost
model gives 2455 × (1/4 + 3/4 × 1/4) = 1074 ms (a local query sees ~1024 keys, a causal one ~4096 on average). The
rest of the step (`immh`, the GEMMs: ~580 ms, the same in both) is why the step gains 1.74× and not the attention's
2.3×. The largest attention kernels left are `attn_v` (P·v̂) and `attn_r` mode 1 (dQ). They scale with the keys a
head sees, so only a cheaper kernel would make them faster.

Decoding: `hybrid_int_step_bench` (now with `window=FILE`) on `runs/pile5/step_14783` (12 layers, 8 heads) at position
8000, the whole matrix-vector step (`attn_split` past 512 positions), the minimum over 2 runs of 8 blocks: full 2.44
ms, the per-head layout (60 of 96 heads local) 2.01 ms (1.21×), 8 local + 4 global layers 1.98 ms (1.23×). Layer 0's
attention alone (all 8 heads local in the layer layout) takes 49 µs instead of 81 µs (`dn_asc` 20 vs 33, `dn_apv` 21 vs
39). At 8k the step is mostly the weights' reads, so the attention saving is a fifth of it; it grows with the context.
`hybrid_int_gen` at 8k (an 8064-token prompt, 128 new tokens) gives the same tokens with every layout, but its
tokens/s varied 14-511 from run to run on the shared GPU, so it is no measurement here. Memory: the cache is unchanged
(9984 bytes per position, 82 MB at 8k; peak RSS ~0.6 GB with or without windows). A ring buffer of W + S positions
per local head would keep 37 MB of it at 8k with the per-head layout (and ~0.4× at 128k). It is left for later,
because at 8k the cache is a small part of the decoder's memory.

## LFM3's options: positions on the global heads, a per-head output gate

Two of Liquid AI's LFM3 architecture changes, both **off by default** (every existing checkpoint, run and option
computes the same integers bit for bit: tests/test_lfm3_arch.py, tests/l8_fingerprint.py's next6-l8 fingerprint), for
the A/B in docs/next_pretraining.md "LFM3's per-head gate and global-head positions".

### Positions on the global heads (`rope_glob=full|partial|none`, `rope_glob_theta=N`)

The **global heads** are the heads with window 0 in the run's layout (window.npy, "Local / global attention"; with no
layout every head is global). The local heads keep the run's tables (plain, or YaRN's) unchanged; the global heads rotate
q and k by tables of their own (`tern/intref_hybrid.py` `glob_tables`, built by `tern/intref_rope.py` `rope_tables(base=,
nrot=)` / `tern/std/ropeint.tern` `tables_b`, the same integers):

| mode | the global heads' tables | q's temperature (YaRN) |
|---|---|---|
| `full` (default) | every pair, base θ (`rope_glob_theta`, default 10000): with θ = 10000 the run's own tables, nothing changes | as the run's |
| `partial` | the first ⌊hd / 2⌋ pairs (hd = DH / 2; the highest frequencies of the full head-dim progression θ_j = θ^(−2j/DH)) rotate, the rest are the identity (Q14 cos 16384, sin 0: rshr(x·16384, 14) = x exactly) | none: q's table is k's |
| `none` | the identity on every pair (NoPE) | none |

LFM3's choice is `partial` with θ = 10^6 on its global layers. A base other than 10000 needs ln θ in Q60: θ = 10000
keeps the constant every existing table uses (`LN10000`), other bases use the series `ln_int(θ)` (exact integers, within
~2^-58 of ln θ; `ln_base`), 2 ≤ θ < 2^40. YaRN (`rope=yarn`, a run's rope.npy, the decoders' YaRN past L) applies to the
rotated pairs as to the run's tables (an identity pair has frequency 0, and YaRN keeps 0: a = 0, g = 0). The attention
temperature ((0.1 ln s + 1)² on q) applies only to tables that rotate every pair (`full`): under `partial` / `none` the
global heads' q table is their k table (LFM3 has no temperature; a temperature on half of q's pairs would scale only
the rotated half of the score). The integer tables only (`rope_int=1`). The tables are a per-head choice of rows:

- the spec: `Trainer.ltab(l, q)` gives layer l's table, (T, hd, 2) when its heads agree, else (T, H, hd, 2) per head
  (`layer_table`), which `rope` / `rope_bwd` read; the decoder's `rope_rows(.., l)`;
- tern tensor code: `HM.lrope(X, l, q)` (the (T, D) cos / sin tables by columns: all-local and all-global layers read
  one table, a mixed layer selects by head columns); the decoders' `rope_rows` / `gsel`;
- gpu kernels: the table buffers hold the run's T rows followed by the global heads' T rows (2T rows) and each kernel
  reads row GF[h]·T + pos (`rope_tern`, `rope_tern_sg`, `rope_bwd`; GF = the layer's global-head flags, `Rope.gf`, all 0
  without rope_glob); the decoders' tables are interleaved by position (row 2p the run's, 2p + 1 the global heads'),
  `dn_attn` / `dn_asc` read row GF[h] of the position's table, `pf_rope` row (1 + rg)·p + GF[h].

Every q / k rotation and its backward reads them: stored and recomputed attention, `mixed=` (full and bd3 steps, RoPE at
t mod L), windows, `qlevels`, `pbits`, the teacher's forward, the decoders (CPU step and block, `mv_step`, `gpu_step`,
the batched prefill). A run keeps **`RUN/rope_glob.npy` = [mode, θ]** (mode 0 full, 1 partial, 2 none; absent: [0,
10000]), read on a resume and a branch, by from= (its default), `eval`, `acts`, `hybrid_int_gen` (`rope_glob=` /
`rope_glob_theta=` override it), `hybrid_int_step_bench`, `modelbench_hybrid`, `overmann_model`, the spec's
`intref_hybrid_decode.load_params` (cfg.rope_glob: `Decoder`, `train_logits`, the chat's reference backend, `ckpt_kw`,
`ckpt_layer_tables` for lens/ and bilinear/), grow (copied) and slim_ckpt (a run file). Cost: the rotation is the same
work; `none` and the identity half of `partial` could skip it (not done: the integers are the same).

### Per-head output gate (`gate=1`)

LFM3's gate = sigmoid(gate_proj(h)) per head, multiplied into each head's attention output before o_proj. Per layer a
matrix **`L.g`** (H × D), quantized like every other matrix (int16 master, int8 copy W8 = rshr(P, 8), Q32 row scale,
the `srm` rule; `lr_layers=L:F` scales it with layer L, `lr_layers=L.g:F` alone), reads the attention's normed input h
(the same int8 rows and Q24 units as qkv's):

| integer | format | how |
|---|---|---|
| z (N × H) | int32 Q16, clamped ±(2^24 − 1) (counted) | lin(h, L.g): rshr(acc·rshr(a·e, 24), 16) |
| m = 2σ(z) | Q15, 0 ≤ m ≤ 2^16 | e = iexp(−\|z\|) (Q30), den = E0 + e (E0 = iexp(0) = 1073682383), z ≥ 0: m = (E0·2^16 + den/2) // den, z < 0: m = (e·2^16 + den/2) // den |
| the gated O_h | int32 Q16 | clamp(rshr(O_h·m_h, 15), ±(2^31 − 1)) (counted), then o's int8 quantization as before |
| dO (the ungated O's gradient) | int32 Q24 | satc(rshr(dO'·m, 15)) (dO' the gated O's, from o's lin_dx) |
| dm (N × H) | int32 Q24 | satc(Σ_{d in head} rshr(dO'_d·O_d, 16)) |
| dz (N × H) | int32 Q24 | satc(rshr(dm·m·(2^16 − m), 31)) (= dm·2σ(1 − σ)) |
| h's gradient | added to the attention input's: satc(dh_qkv + lin_dx(dz, L.g)) | then the attn_norm's backward |
| L.g's gradient | Q20 | lin_dw(dz, h) (the other matrices' rule) |

σ uses e^−\|z\| as iexp(−\|z\|)/iexp(0), so **m(0) = 2^15 exactly** (e = E0): z = 0 gives rshr(O·2^15, 15) = O. m is
monotone in z (iexp is), 2^16 for z ≥ ~2^20.6 (16 real), 0 for z ≤ −2^20.6, within 4 units (6e-5) of 2^16 σ(z)
(`test_gate_mul`). **Init: L.g = 0** (row scale `gate_e(D)` = 2^36 // (127 isqrt(D·2^8)): an int8 copy of 127 is a weight
of 1/√D), so z = 0 and a gated model starts as the ungated one bit for bit: `from=CKPT gate=1` on an ungated checkpoint
adds zero gates (the retrofit; step 1's forward and loss are the plain from= run's), and an ungated teacher of a gated
student runs as its zero-gated self. The first step's updates of the other tensors are the ungated run's whenever the
global gradient clip does not bind (the gates' gradient joins the clipping norm).

Bounds: |dO'·O| < 2^31·2^31 = 2^62, a head's sum of DH ≤ 128 terms rshr'd by 16 < 2^53 before its satc; dm·m(2^16 − m) <
2^31·2^30 = 2^61; dO'·m < 2^47; O·m < 2^47; dz's lin_dx: w = dz·e < 2^60 as every dX; den < 2^31, the numerators < 2^47.
The gate's error quantizers draw from **seed + 5·2^32**, ctr = 256 t + 2 l (dX) / 2 l + 1 (dW); its rule from seed +
(1000 + 4 + 6 NL + l)·2^32 (after the group scorer's index; a mixture of experts' expert cubes and routers, moe/,
come first: + (NE − 1)·NL + NL). The step's clamp / satc counts include the gate's.

The model records it in **cfg.npy's 14th entry** (`GATE` = 1; written with CQ, DI, D0, NG and NE, the experts per
layer of moe/ (0: dense), before it): every loader knows
the model has gates (`mat_names` lists `L.g` after every other matrix: E, layers, proj, grp, then 0.g .. (NL − 1).g; the
tern model's `n_mats`, `gti(c, l)`, `mat_kind_c`). A spec `Trainer` / `Decoder` also runs the gates when the
parameters hold them (a Cfg rebuilt without GATE). Paths: the spec (`gate_mul`, `gate_apply`, `gate_bwd`, `gate_of` /
`gate_par` for tools); the tern tensor code (`HM.gate_fwd`, `HM.gate_bwd`, every forward and backward: stored and
recomputed attention, mixed=, windows, qlevels, pbits); the gpu kernels `gate_fwd` / `gate_bwd` with the gate's GEMMs
(`glin`, `gdx_add`, `gdw`), tested in the interpreter's simulation against the spec; the decoders (spec; tern CPU step
and block; `mv_step`: `dn_norm` + `dn_lin` for z, then `gate_fwd` before o's product; `gpu_step` and the batched prefill:
`glin` + `gate_fwd`); save / load / resume / branch / from= (missing gate files: zero gates), `merge`, `acts`, grow (new
layers' gates zero, new heads' gate rows zero, the old rows' new columns sampled: exact), slim_ckpt (`L.g.w8.npy`), lens/
and bilinear/ (`IH.gate_of`).

Tests (tests/test_lfm3_arch.py): the tables (partial's columns, none's identity, θ's ln); the spec forward with rope_glob
changes only the global heads (a local head's q / k unchanged); decoder (steps, prefill) == training forward for both
options; `gate_mul` (m(0) = 2^15, monotone, range, error); `gate_bwd` against a float64 finite difference of the real
gate; zero gates == ungated (forward, loss, a step's updates; stored and recomputed, windows, qlevels); the tern
trainer == the spec bit for bit (CPU tensor code and the kernels' simulation; rope_glob partial / none / full at θ 10^6
with YaRN; gate with windows, rope_glob, qlevels, recomputed attention; mixed=2 with both), every state array; the tern
decoders (CPU, `mv_step`'s `dn_attn` and `attn_split`, `gpu_step`, the batched prefill's stored / recomputed / quantized
query kernels) == the spec decoder; a run stopped and resumed == uninterrupted (byte-equal checkpoints); the from=
retrofit; grow; slim pack / unpack; lens' rebuilt forward. Not run here (Linux, no Metal): the compiled Metal paths of
the new kernels (`gate_fwd`, `gate_bwd`, and the GF reads of `rope_tern` / `rope_tern_sg` / `rope_bwd` / `dn_attn` /
`dn_asc` / `pf_rope`); they are the simulated kernels' code.

## Implementations

**Tensor code (CPU)**: the spec's operations as tern tensor ops (`int8 @ int8` exact products, fused elementwise
passes, int128 sums for the normalizers), the RMSNorm forward / backward, attention softmax and cross-entropy as in
`examples/int_tensor.tern`.

**GPU**: 36 gpu kernels; a step is one GPU batch: forward, backward and the whole rule, with no CPU work in between
(the rows' 128-bit sums of squares, the clipping factor, every row's normalizer with the int128 running mean square
kept on the GPU as two int64 limbs, the update one threadgroup per row; the host only folds each tensor's step count
and reads gmul and the clip count after the batch). The driver reads the next batch's windows while the GPU runs the
step:

- `imm`: the integer GEMM on the 8 × 8 simdgroup matrix units: int8 operands (any strides) through threadgroup
  memory as halves, 64 × 64 tiles of 4 simdgroups, K slices of 32, float accumulators flushed into int32 every 1024
  terms; epilogues: raw / K-split partials, the forward rescale (+ residual), the dX rescale.
- attention: tiled scores and P·v̂ (int64 sums), a row softmax with iexp and exact division, the backward as dP,
  the softmax backward, and three tiled products (dQ, dK̂, dV̂); with `attn=recompute` the same kernels by chunks of query
  rows, the softmax keeping / reading each row's m and Ss, and `attn_fin` rounding dK̂ / dV̂ ("Long windows").
- norms (one simdgroup per row, `tern/gpu/iops.tern`'s algorithm), RoPE + ternary K / V, codes, the pair code (limbs or one pass),
  the cube's epilogue, cross-entropy (a threadgroup per row), the error quantizers (dX per row; dW per output
  channel in three passes), the dW rescale, column sums, the embedding scatter, the rule (`rowsq`, `rclip`, `rnorm`,
  `rule16`, `rule32`; in a clipped step the rule kernels sum their row's clipped squares and run its normalizer
  themselves).

Integer sums are associative, so every kernel's result is independent of its schedule; the interpreter simulates the
kernels and stops on races, divergent barriers and matrix-unit sums that could leave the exact range (the tests run
it). The run is reproducible bit for bit and its results do not depend on the device.

### No silent fallbacks

The rule: **a broken precondition is an error, never a number.** The kernels' helpers that are exact only under a
precondition (a float estimate corrected by a bounded loop, a quotient that must fit 32 bits, `d <= 0` for `iexp`)
call `gpu_fail(code)` (docs/LANGUAGE.md §32) when an input breaks it, instead of returning a fallback value or
whatever a capped loop reached. Such an input never comes from correct upstream code (the d768 buffer overrun of
docs/diffusion.md is the kind of bug it catches), so the run stops: the step's GPU batch ends with `gpu kernel NAME:
gpu_fail(CODE) (a broken precondition: no exact result)` at the failing launch, before the step's results are read
and before any checkpoint is written. The interpreter's simulation raises the same error at that launch. On valid
inputs nothing changes (the same integers, checkpoints and speed: one compare per helper call).

| helper (file) | code | precondition broken (before: the silent result) |
|---|---|---|
| `udiv`, `divq` (hybrid_int_kernels) | 1 | a divisor b < 0 (0), or the remainder still outside 0..b-1 after the 16 rounds (a wrong quotient). b = 0 stays 0, as `quot`: `select` evaluates both sides, so `select(m != 0, udiv(x, m), 0)` divides by 0 in the branch it drops |
| `isqrt64` (hybrid_int_kernels) | 2 | a < 0 (0), or a root that is not floor(sqrt(a)) after the capped corrections (a near 2^63: (x + 1)² wraps; 2^63 - 1 gave 3037000507, not 3037000499) |
| `div127` (hybrid_int_kernels) | 3 | a < 0 (`abs` of the minimum wraps: a wrong quotient) |
| `iexp` (hybrid_int_kernels) | 4 | d > 0 (a meaningless shift) |
| `kdiv` (hybrid_int_kernels) | 5 | a quotient >= 2^32 or d = 0 (2^32 - 1) |
| `div_small` (hybrid_int_kernels) | 6 | d = 0 or d > 2^32 (a quotient whose digit products wrap) |
| `iexp` (tern/gpu/iattn.tern) | 11 | d > 0 |
| `divp` (iattn) | 12 | S <= 0 (the correction loop never ended: a hung GPU) |
| `iexp32` (tern/gpu/ihead.tern) | 21 | l > m (0) |
| `iln` (ihead) | 22 | S <= 0 or S >= 2^62 |
| `divp` (ihead) | 23 | S <= 0 (a hang) |
| `isqrt64` (tern/gpu/iops.tern) | 31 | a < 0 (0) |
| `q8` (tern/gpu/imma.tern) | 41 | mm <= 0 (a hang) |

`divr` (softmax) and `levq` (rope_tern_sg's levels) fall back to `udiv` outside their fast path's bounds, which is exact
(or fails as above), so they need no check of their own. The other helpers are exact on every input or saturate by the
spec (`clamp`ed formats, counted in the `sat` counters of the log lines): saturation is the spec's arithmetic, not a
fallback. Unbounded correction loops that are exact whenever they end (`ucol`'s quantizers, `div_small`'s digits,
`isqrt128`, iops `isqrt64`'s Newton) are left as they are. `tests/test_hybrid_int.py` `test_int_helpers_*` checks
every helper on valid inputs (simulation and Metal), and each broken precondition above in hybrid_int_kernels, also
for the trainer's kernel `codes` fed garbage inside a GPU batch (no file saved after it).

### Crash reports

When a runtime error stops `train` once its steps began (a kernel's `gpu_fail`, a panic, a file error), its
`on_error` handler (docs/LANGUAGE.md "Program arguments, environment, exit") writes, before the program exits:

- `RUN/crash.json`: `error` (the message), `kernel` and `code` (a `gpu_fail`'s; else null), `step` (the failing
  step), `phase` (step, eval or checkpoint), `diffusion_step`, `last_checkpoint` (`resume_step`, its dir: what a
  rerun resumes from), `data` (the failing step's `window_starts`, the data PRNG before they were drawn
  `prng_before`, `starts_file`, `seed`), `replay` and `state_dump`.
- `RUN/crash_NNNNN/` (NNNNN the failing step): the state at the failure in the checkpoint format (the chat harness,
  the inspector, `eval` and `from=` load it), with a copy of crash.json. `state_dump.when` says what it holds: for a
  `gpu_fail` in a step, the state after that step's GPU batch, whose forward, backward and update all ran (so the
  update is applied, possibly with the wrong values; the host's bookkeeping after the batch did not run); for an
  error in the evaluation or checkpoint save, after the step's update. `complete` is false until the dump is written.

It is **not a resume point**: never named resume_NNNNN / step_NNNNN, never referenced by resume.npy, and `branch=`
refuses it (`from=` takes it, with a fresh optimizer, for exploration only). Nothing else changes after a failure:
no checkpoint is written and resume.npy still names the last good one. The replay is the same command again: it
resumes from that checkpoint and runs the same windows with the same integers, so it fails at the same step with the
same report and the same dump, byte for byte (`tests/test_hybrid_int.py test_crash_report`, which makes step 11 fail
with `fail_test=11`, a test option that runs a helper on a broken input in that step's batch; also in the
simulation: `test_crash_report_simulated`). Without the failure the resumed run ends with the same checkpoints as one
that never failed.

## Checks

`tests/test_hybrid_int.py`:

- 3 steps (a 10-step schedule, warmup 2: clipping and the cosine both act) on small shapes (V 70, D 32, 2 layers,
  2 heads, F 6, 2 × 20 tokens): reference == interpreter (tensor code) == interpreter (the gpu kernels' simulation)
  == compiled CPU == compiled GPU == `auto`: the per-step lines (loss, saturation counts, clipping factor, clipped
  values) and all 79 state arrays (int16 masters, scales, momentum, normalizer r2 / c / t, gains).
- one step at the full d192 shape (V 8192, 4 layers, F 40, 8 × 256): reference == GPU, all 147 arrays.
- past the d192 shape: T 320 with V 9000 (tensor code and the kernels' simulation), the d768 width (D 768, head size 96,
  F 80: C rows of 6400) in the simulation, compiled CPU and GPU at T 1024 / V 12000 and at d768 / F 80. (The norm
  backward's and the rule's per-thread arrays covered D ≤ 512 and F² ≤ 4096 before: the d768 F 80 run
  `runs/hybrid-int-d768-l12-120m` trained with GPU writes past them, so its norm gradients and cube updates are not the
  spec's.)
- `train` stopped at a checkpoint and resumed == not stopped: every checkpoint file byte for byte, the log lines.
- `sched=wsd`: stopped and extended with a larger `tokens=` == trained with it from the start; a decay branched from
  a `step_` or `resume_` checkpoint == the run with that decay at its end (checkpoint files byte for byte).

The GPU rule handles rows of up to 8192 values (C's rows are F²): earlier, rows of more than 4096 values (F 80, as in `runs/hybrid-int-d768-l12-120m`) overflowed `rule16`'s per-thread array and the
GPU path diverged from the spec from the second step (found comparing the CPU and GPU paths at F 80; that run's
checkpoints are not reproducible by the spec).

Reproducibility across versions: the first checkpoint of the d192 10M run (`step_00488`, 147 arrays) reproduced
byte for byte by a later binary (the rule moved from tensor code to gpu kernels) with `TERN_DEVICE=gpu` instead of
`auto`.

## Diagnosis of the integer-vs-float gap

`triadic/hybrid_int_compare.py` runs one step in both: MLX autodiff of the float model on the dequantized integer
parameters, and the reference's integer gradients; per tensor the cosine, norm ratio, sign agreement, averaged over
error seeds. The investigation, in order:

1. **A bug**: the codes' backward multiplied the x code's gradient by the x code's unit instead of y's; cosines
   fell layer by layer (0.99 → 0.94). Found by comparing every activation gradient with MLX probes; fixed, the
   integer backward with exact products then matches float autodiff to cos ≥ 0.9996 everywhere.
2. **Forward quantization costs nothing**: the trained integer weights evaluated in the float model give the same
   val loss as the integer forward (2.3505 vs 2.3511 on the first 10M run).
3. **The rule**: SR without momentum trails AdamW by 0.15 nats at 2M in float as well (table above); momentum fixes it.
4. **dW error noise**: with one int8 scale per call (the integer transformer trainer's `iqerr8w`), single draws of
   the q / k gradients (30× smaller than v's in the same W_qkv) had cos 0.973–0.991 to their expectation, and 5100 of
   the 8192 embedding rows got no gradient at all in a step; one scale per output channel gives cos ≥ 0.998 for every
   tensor and a gradient for every row (median row cosine 0.9999). The dX quantizers' noise is harmless (exact dX
   products change nothing).
5. Saturations: none at d192; at d384 a handful of activation gradients (732 in 4883 steps). With d192's lr at
   d384 the raw k projection outgrew Q12's ±256 in the last layer late in the run (forward clamps, up to ~1600 per
   step), another sign that lr was too high there. The normalizer has no lag.

## Results

TinyStories, batch 8 × 256, MLX's seed-0 initialization (quantized at load) and MLX's windows, val = the first 64k
valid tokens (triadic/README.md section 53 has the curves):

| run | integer | float tern (section 52) | MLX |
|---|---|---|---|
| d192, 2M tokens | **2.890** | 2.892 | 2.909 |
| d192, 10M tokens | **2.297** | 2.293 | 2.297 |
| d384 (F 56), 10M tokens | **2.200** | 2.226 | 2.227 |

Speed (M4 Pro, idle GPU): 68k tokens/s at d192, 33k at d384 (39k / 20k before the GEMMs read halves from device memory
and the attention, quantizer and norm kernels were rewritten; float tern: 60k / 23.5k; MLX 115-121k / 56k).
Checkpoints: `runs/hybrid-int-d192-2m`, `runs/hybrid-int-d192-10m`, `runs/hybrid-int-d384-10m` (`step_NNNNN/` every
10% and at the end, `resume_NNNNN/` + `resume.npy`); ablations `runs/hybrid-int-exp-*`.

## Decoding

Text from a checkpoint, integers only, one token per step with a cache of the ternary keys and values, on the CPU
(tensor code) or the GPU (gpu kernels, up to 16 sampled steps per GPU batch):

```sh
uv run python -m tern.compiler examples/hybrid_int_gen.tern -o build/hybrid_int_gen
./build/hybrid_int_gen runs/hybrid-int-d192-10m/step_04883 text="Once upon a time" n=100 temp=0.8 topk=40 seed=1 rows=4
./build/hybrid_int_gen runs/hybrid-int-d192-10m/step_04883 ids=0,412,9 check=/tmp/c   # decoder vs training forward
./build/hybrid_int_gen $CK tokenizer=data/mix/tokenizer.json text="..." tmax=4096 rope=yarn   # long context, YaRN RoPE
./build/hybrid_int_gen $CK idsfile=win.npy tmax=8192 rope=yarn score=/tmp/s   # log p per position ("Scoring")
uv run python -m chat --model runs/hybrid-int-d384-10m/step_04883                    # the chat harness (docs/chat.md)
```

**The step** is row t of the training forward (`HM.logits`, the trainer's own forward without the loss): every op
is per row except attention, and the cache keeps the attention's integers exactly. A quantized head vector is s times
integers −L..L (KVQ = L; ternary L = 1: ±s or 0; two trits L = 4) whose largest |n| is L, so the cache holds per
layer, position and head the levels n (int8; the trits sign(k̂) for L = 1) and one int32 scale s = max|k̂| / L each;
the scores read s_j (q · n_j) = q · k̂_j and the output Σ_j (p_j s_j) n'_j = Σ_j p_j v̂_j. RoPE is applied
at the step's position (the table extends past the trained window T only with `tmax=`). R rows decode together (the
same position, a PRNG element each). GPU below 33 rows (`mv_step`): eight dispatches per layer of kernels that spread
a row over many threads (`examples/hybrid_int_kernels.tern` `dn_*`): `dn_norm` / `dn_quant` (a threadgroup per row,
the int8 activations as words of 4), `dn_lin` (matrix-vector: the matrices packed once as int32 words of 4 int8, a
simdgroup per output reading its row once for 4 rows), `dn_attn` (RoPE, quantization and the cache write of the step's
position fused with the scores, integer softmax and P·v̂ over the cache, the levels as words: 8 levels of 4 bits per
int32, "The packed cache" below; a threadgroup per row and head; past 512 positions `attn_split`'s four dispatches),
`dn_cube` (the codes on the levels −CQ..CQ, then the cube's product); the sampler runs on the GPU too (`dn_sample`, greedy or
top-k ≤ 1024: a radix select of the k-th logit), so up to 16 steps go in one GPU batch and only the token ids are read
back. From 33 rows: the trainer's GEMM kernels plus `kv_put` and `dec_attn` (and, when the matrix-vector step can't run
— D > 1024 — below 16 rows `cube_dec`). Contexts past 1024 positions: "Long contexts" below.

**The sampler** (integers; `Dec.sample`): temperature tq in Q16 (`temp=0.8` is parsed to 52429 with integers; 0:
greedy, the first maximum), top-k (0: all): over the k largest logits (ties in index order)
w = rshr(iexp(⌊((l − l_max) << 16) / tq⌋), 10) (Q20), S = Σw, u = (r S) >> 24 with r = `rand32([R], seed, ctr)[row] >> 8`
(the trainer's counter-based PRNG, ctr = the drawn token's position); the token is the first whose running sum of w
exceeds u. Seedable and independent of the device.

**Exactness** (`tests/test_hybrid_decode.py` on small shapes; the checkpoints below by hand): the decoder's logits for a
prompt equal the training forward's position by position, bit for bit (KVQ 1 and 4), in the reference, the interpreter (tensor code
and the gpu kernels' simulation, 1, 3 and 6 rows; 270 positions), compiled on the CPU and the GPU (1, 5, 6, 9, 17 and 33
rows: both GPU paths; 1000 positions), also with codeq 45 and V = 9000; `tests/hybrid_decode_kernels_check.tern` the `dn_*` kernels on larger shapes and the GPU sampler on ties);
the sampled tokens equal the reference's for the same seed. On the 10M checkpoints: a full 256-token window of
TinyStories valid, d192 and d384, CPU and GPU, decoder == training forward == `tern/intref_hybrid_decode.py`; sampled
ids (d192, 3 rows, temp 0.8, top-k 40) == the reference's; the chat backends (compiled, `ref`) give the same reply.

**Long contexts** (`tmax=` past 1024, any length: the cache's memory is the limit). The forward is exact at any T
(the attention's sums and the integer softmax hold for longer rows, the bounds above; `Cfg`'s T ≤ 1024 bounds the
training backward), so the decoder runs any `tmax`; the training forward does not (`check=` past 1024 positions saves
only the decoder's logits). `dn_attn` keeps a (row, head)'s scores in threadgroup memory (1024 int64), and so did
`dec_attn`: the matrix-vector step used to stop at Tmax ≤ 1024, and longer caches fell back to the GPU step (7x slower
at 1025, and past 1024 positions its `dec_attn` wrote beyond its threadgroup array). Now the attention over L > 512
positions (`SPLIT_AT`; 1024 until 2026-10-20, "Fewer dispatches" below) runs split into chunks of 256 (`attn_split`,
four dispatches per layer): `dn_asc` (threadgroups per chunk × row and head: q's RoPE, the chunk's scores of the
positions before the step's into a buffer (R H, Tmax) and its maximum; one more threadgroup per row and head does
`dn_attn`'s RoPE, quantization and cache write of the step's position and its score, so that no chunk waits for it),
`dn_asm` (per chunk, row and head: the maximum m over the chunks' maxima and the chunk's Σ iexp(s − m)), `dn_apv` (per
chunk: S = the chunks' sums, p_j s'_j by the exact division and the chunk's Σ (p_j s'_j) n'_j, int64), `dn_aout` (the
chunks' sum, rshr 11, the counted clamp). Integer sums are order-free, so the logits are `dn_attn`'s bit for bit. Up
to 512 positions the step runs `dn_attn`; the GPU step (33+ rows) with Tmax > 1024 keeps the cache as words too and
runs `attn_split` at every position. Prompt processing ran the same step per token in one
GPU batch (`prefill=0`); now it runs in chunks of rows ("Batched prefill" below). Memory per row: the cache 2 · NL · Tmax · (D + 4H) bytes as int8 levels
(d768 L12 H8: 19.2 KB per position, 157 MB at 8192), 2 · NL · Tmax · (D / 2 + 4H) packed (10 KB, 82 MB: "The packed
cache" below), plus the scores 8 H Tmax bytes.

**Probabilities past the trained length (`pbits=N`).** Q15 rounds a long flat row badly: on next6-l8's global heads
(`scripts/research/ctx256k.py`) the mass lost to rounding grew 0.13 % (2K) → 1.1 % (8K) → 2.1 % (16K) and O's relative
error against the unrounded softmax 0.2 % → 1.6 % → 3.6 %. `pbits=N` (15..26; `auto`: 15 + ⌈log2(tmax / 1024)⌉, at
most 24, Q23 at 256K) computes the global heads' p = ((e << N) + Ss/2) // Ss and O = rshr(Σ p v̂, N − 4) (the same
Q16 O); local heads (a window of ≤ 512 keys) stay Q15. Default 15: every integer as trained. The spec
(`tern/intref_hybrid_decode.py` `Decoder(pbits=)`, `IH.attend` / `probs` / `attend_3pass` with `cfg.pbits`:
`IH.with_pbits`, `head_bits`, `qprobs`; the backward asserts N = 15), the tern CPU step and block (`cpu_step`,
`cpu_block`: p = (e·2^N + Ss/2) // Ss, O = rshr(Σ p v̂ · 2^(pb − N), pb − 4), exact as rshr(a·2^k, s + k) = rshr(a, s))
and every GPU attention kernel (`hbits`: `dn_attn`, `dn_apv` + `dn_aout`, `dec_attn`, `pf_pv` / `pf_rcv` + `pf_out`;
the kernels writing PART scale a local head's sums by 2^(N − 15) so `dn_aout` / `pf_out` shift by N − 4 for every
head). Bounds (N ≤ 26, T ≤ 2^22):

| integer | bound | N = 24, T = 2^18 |
|---|---|---|
| e << N (e ≤ 2^30) | 2^(30 + N) | 2^54 |
| a row's mass Σ p_j | 2^N + T/2 | 2^24.01 |
| O = Σ p_j v̂_j (\|v̂\| ≤ 2^20) | (2^N + T/2)·2^20 | 2^44 |
| the GPU's int32 limb sums Σ (p s' >> 16)·\|n'\| (s'·\|n'\| ≤ \|v̂\| ≤ 2^20) | (2^N + T/2)·2^4 < 2^31 | 2^28 |
| a local head's PART scaled by 2^(N − 15) | (2^15 + W/2)·2^20·2^(N − 15) | 2^44 |
| `pf_rcv`'s matrix sums: p s' (< 2^(N + 20)) in pieces of pw = 19 − bits(KVQ) bits, 32 terms × \|level\| ≤ 13 | < 2^24 per piece, ⌈(N + 20)/pw⌉ pieces | 3-4 pieces |
| `pf_rcv`'s float32 quotient estimate | off by ≤ 2^(N − 23), corrected by `divf`'s loops | exact |
| the spec's `IH.mm` float64 carrier | max\|p\|·max\|v̂\|·K < 2^53, else int64 | int64 |

The two-limb plan for float matrix units (split p into hi / lo, two multiply-accumulates against the same V tile,
combined in int64 at the flush) is what `pf_rcv` already does generically: its p·s' runs in as many pw-bit pieces as
the tile's largest needs (`apiece`, `mag`), so a wider N costs at most one more piece; every other decoder kernel is
integer ALU code (int32 limbs ph = p s' >> 16, pl, as above). The trainer's `softmax` / `attn_v` (uint16 P) are not
decoder paths and keep Q15. Tested (`tests/test_longctx.py`) in the interpreter's kernel simulation against the spec bit
for bit at N = 15, 21, 22 (dn_attn, attn_split, dec_attn at 33 rows, the batched prefill stored / recomputed /
quantized queries, local + global heads); the Metal build and on-device runs need a Mac:
`uv run pytest -q tests/test_longctx.py tests/test_hybrid_decode.py tests/test_hybrid_window.py` there
(`test_compiled_pbits*`: the compiled `hybrid_int_gen` with `pbits=21` / `22` on the device against the reference).

**Integer RoPE tables (the default; `rope_int=0`: libm's).** Every implementation used to build the Q14 tables from
libm's cos / sin / exp / log in float64, and libms may round differently (macOS vs glibc; arguments p·θ up to 2.6e5 rad
at 256K). `tern/intref_rope.py`
defines them in integers only and `tern/std/ropeint.tern` (`import ropeint`: `tables`, `hash`, `phis`, `mag`) computes
the same integers: the frequencies in turns per position φ_j = θ'_j/(2π) in Q60 (exp, ln by series on int128 tensors;
YaRN's blend and q's temperature in Q60 / Q40), the angle's reduction mod 2π a mask ((p·φ) mod 2^60, exact in int64),
cos / sin from a 4096-sector table (Q40) and a Taylor step, rounded to Q14 (error ≲ 2^-37 per entry: an entry differs
from the correctly rounded one only within ~2^-24 of a half). Against libm (glibc) at DH 96: 0 differences in the plain
table at 256K positions (25M entries) and in YaRN 8192/1024 at 16K; YaRN 256K/8192: 2 of 25M q entries off by one,
both near-ties (one each side wrong against exact decimal values; `scripts/research/ropeint_diff.py`).

They are **the default everywhere**: the spec (`rope_table`, `rope_tables`, `ckpt_tables`, `Trainer`,
`intref_hybrid_decode` `load_params` / `Decoder` / `train_logits`), the tern trainer (`HM.set_rope_int`, default 1),
decoder (`Dec.new_opts` o[6], default 1), `hybrid_int_gen`, modelbench, `eval`, the chat engine's reference backend,
`scripts/hf_release/inthybrid.py` (the plain table inline). libm's builder (`rope_table_libm` / `rope_tables_libm`,
the tern `rope_tables` / `yarn_tab` / `rope_yarn`) is **machine-dependent** and stays only as an escape hatch
(`rope_int=0`; a run trained with it keeps `RUN/ropeint.npy = [0]`, read by resume, branch, `from=`, `eval`, the
decoders and modelbench) and as the reference of tests and research scripts. A run without `ropeint.npy` uses the
integer tables.

Existing checkpoints (next6, L4, L8, mix-d768...) were trained with libm's tables on a Mac, so the switch keeps their
integers only where the two builders agree. On glibc they agree entry for entry at every table those checkpoints use,
at their lengths and past them: plain to 32K, YaRN 4096/1024 and 8192/1024 to 2·L, DH 16, 32, 48, 64, 96, 128
(0 differing entries; `uv run python scripts/research/ropeint_diff.py --checkpoints`, also
`tests/test_longctx.py` `test_checkpoint_tables_integer_equals_libm`), and the next6-l8 fingerprint
(`tests/l8_fingerprint.py`) is unchanged. **Run `uv run python scripts/research/ropeint_diff.py --checkpoints` on the
Mac before relying on the switch there:** it prints, per setting, the entries where that libm differs from the
integer tables and both hashes, and must end with `total differing entries: 0` (exit status 0). Any difference means
that checkpoint's trained tables were libm's, not these: decode it with `rope_int=0` (or write `ropeint.npy = [0]`
into its run).

The guard: `ropeint.hash` / `intref_rope.table_hash` = (h(k)·1000003 + h(q)) mod (2^31 − 1), h(t) = Σ_i t_i (i + 1)
mod (2^31 − 1), printed by `hybrid_int_gen` (`rope_hash=`) and the trainer's `eval` / `rope_int=0` runs: two machines
with equal hashes have equal tables. The GPU reads the same host-built tables.

RoPE past the trained window: the plain table extrapolates; `rope=yarn yarn=L` (default L = `tmax`) uses YaRN's
table for a target length L (`tern/intref_hybrid_decode.py` `rope_tables`, the same floats in `Dec.new_rope`): θ_j =
10000^(−2j/DH), s = L / T, r_j = T / (2π / θ_j), g_j = clip((r_j − 1) / 31, 0, 1), θ'_j = (1 − g_j) θ_j / s + g_j θ_j
(the fast dimensions kept, the slow ones interpolated); k uses round(cos / sin(p θ'_j) · 16384) (Q14, as the plain
table), q the same angles with magnitude 16384 (0.1 ln s + 1)² (the attention temperature, on q only: k is quantized
per head vector). q and k then have tables of their own (`rope_tern` / `dn_attn` / `dn_asc` take both; the default
passes one table twice and is unchanged). A YaRN checkpoint (`rope.npy` = [T0, L]) past its L: YaRN's tables for L
break right past L (next6-l8, L 8192: passkey wrong even 1.6K back; with L = 16384 2/3 at 16K), so with `tmax` > L
the decoders take L = `tmax` over the same T0 (`IH.yarn_at`: `hybrid_int_gen` with a note, `ckpt_tables`, the
reference `Decoder`'s default, `yarn_kw(cfg, T)` / `ckpt_kw(cfg, T)`, the chat engine's reference backend, the
trainer's `eval seq=` past L); within L the tables are the checkpoint's bit for bit, and an explicit `yarn=` wins.
modelbench's longctx keeps its labelled modes (`own`: the checkpoint's L at every T, `yarn`: L = T). Every line of
`hybrid_int_gen` that reports numbers (`score`, `check`, `metrics`) ends with the tables used: `rope=plain`,
`yarn:L/T0` (`:stretched` when L came from `tmax`), `rope_tables=libm|int`, `rope_hash=`, `pbits=`; `eval` prints an
`eval-tables:` line before its loss lines (`eval-`: not the loss lines' `eval ` prefix).

Tests (`tests/test_hybrid_decode.py`): 1100 positions on the small models, CPU and GPU (1, 6 and 33 rows) == the
reference decoder; the split attention at short contexts (`split=N`, one to three chunks) == the training forward,
compiled and in the kernels' simulation; YaRN on the CPU, both GPU attentions and the GPU step == the reference, and
its tables at DH 96 == the expressions it was specified by. By hand on `runs/mix-d768-l12-v3-decay100m/step_268556`:
the GPU decoder's logits at all 1300 positions of a valid.bin prompt (tmax 1400) == the reference decoder's, and with
`rope=yarn yarn=4096` at 1100 positions. Batched prefill and quantized queries (`tests/test_hybrid_decode.py`
`test_trit_queries`, `test_batched_prefill*`): the reference decoder with `qlevels` equals the training forward
with `q_quant`. Compiled, both of them equal the reference, position by position or as the last logits plus the whole
cache, on the CPU, in the matrix-vector step and in the GPU step (1, 6, 33 rows), up to 1100 positions with every score
kernel. They also pass in the interpreter's kernel simulation (races, the matrix units' exactness). By hand on
step_268556 with `qlevels` 0 and 4: the batched prefill's last logits and whole cache equal the reference's at 300
and 1300 positions (`qk` packed and mma), and the GPU's step-by-step logits with two-trit q equal the training forward
with `q_quant` at all 300 positions.

Speed on that checkpoint (one row, greedy, 128 new tokens, `tmax` = prompt + 128; M-series GPU, a shared machine:
±10 %); before, contexts past 1024 ran the GPU step, whose output past 1024 positions was garbage ("civil civil ..."):

| prompt (tmax) | before: prompt, generation | now: prompt, generation |
|---|---|---|
| 880 (1024) | 1.6 s, 434-455 tok/s | 1.6-1.7 s, 421-450 tok/s (the same kernels) |
| 900 (1028) | 10.4 s, 65 tok/s | 1.8 s, 399 tok/s |
| 1900 (2028) | 28.9 s, 44 tok/s | 4.0 s, 414 tok/s |
| 3900 (4028) | 287 s (87.7 s in an earlier run), 27 tok/s | 9.2 s, 350 tok/s |
| 8000 (8192) | — | 22.7 s, 260 tok/s |

(`split=256` runs the split attention from 257 positions: at 880-1008 positions ~5-10 % more tokens/s than `dn_attn`,
so the crossover could move below 1024.)

YaRN costs nothing per step: its tables are made once in `Dec.new_rope` (on the GPU path only the (Tmax, DH / 2, 2)
tables, per position views bound to `dn_attn` / `dn_asc` like the plain table's), and the kernels are the same.
On that checkpoint, an idle GPU, 128 greedy tokens: prompt 1900 (tmax 8192) 3.6 s and 505-509 tok/s for both,
prompt 8000 18.0-18.1 s and 347-353 tok/s for both. `check=` at 8192 positions runs ~19 s per window for both (plus
~1 GB of logits written). An earlier measurement of 8 windows that took 249 s (plain) and then 2254 s (YaRN)
did not reproduce with the same binary and script (21 s per window for each): the GPU was shared at the time.

**Scoring** (`score=PREFIX`): the prompt's tokens fed one by one (L − 1 steps: the last token is only a target, so a
window of `tmax + 1` tokens fits), and after step t the log-probability of token t + 1 from the integer logits l (Q16)
of row 0 (`Dec.logprob`): m = max l, lse = ln Σ_j exp((l_j − m) / 65536) in float64 (l_j − m exact, the sum the left
fold in index order, the platform libm's exp / ln), log p = (l_y − m) / 65536 − lse. Written: `PREFIX.npy` (float64,
L − 1) and `PREFIX_int.npy` (int64 (L − 1, 2): l_y and m, exact); printed: the sum of log p and the mean NLL. Nothing
of the V logits leaves the step but these (`check=` writes them all: 1 GB per 8192-token window at V 32768).
`idsfile=F.npy` (int64, rank 1) takes a long prompt. Tests (`tests/test_hybrid_decode.py` `test_score`,
`test_score_real`): equal bit for bit to the same formula in numpy (`math.exp`, a sequential sum) on the reference
decoder's logits (CPU, GPU matrix-vector step, split attention, GPU step, YaRN, the interpreter; a prompt of tmax + 1
tokens), and on 300 positions of `runs/mix-d768-l12-v3-decay100m/step_268556` (plain and YaRN) on the logits `check=`
saves. modelbench's `longctx` (docs/modelbench.md) is built on it.

The logits are read back after every step (a GPU batch per step) and the float64 row reduction runs on the CPU: 8000
positions score in 19.6 s against 18.0 s for the batched prefill (+9 %), plain and YaRN alike. 8 windows of 8192 book
tokens (`data/mix/text/gutenberg.valid.txt`), plain and YaRN, take 171 s + 168 s, ~21 s per window including
loading. Mean NLL by position bucket (nats) on those windows: plain RoPE climbs past the trained window T = 1024,
YaRN (`yarn=8192`) stays flat at the cost of ~0.1 nat inside it:

| positions | 0-256 | 256-512 | 512-1024 | 1024-2048 | 2048-4096 | 4096-6144 | 6144-8192 |
|---|---|---|---|---|---|---|---|
| plain | 3.815 | 3.633 | 3.592 | 4.464 | 5.318 | 5.645 | 5.703 |
| YaRN 8192 | 3.915 | 3.751 | 3.712 | 3.733 | 3.670 | 3.745 | 3.661 |

**Batched prefill** (`prefill=N`, default 128 in `hybrid_int_gen`; `Dec.new_opts(..., [yarn, qlevels, N])`, `Dec.feed`;
on the GPU whenever the cache is words: the matrix-vector step or Tmax > 1024, else one step per token; `prefill=0`:
one step per token). The prompt goes in chunks of C ≤ N positions. A chunk's C R rows (row t R + u is position p0 + t of
row u) go through the trainer's own kernels once: norms, GEMMs over the first C R rows (`HM.glin_rows`,
`HM.gcube_rows`), codes, pair code. The weights are read once per chunk instead of once per token, and only the last
position's rows run the head (`pf_copy`, then the decoder's own norm and head). Attention is five `pf_*` dispatches per
layer (`examples/hybrid_int_kernels.tern` "batched prefill"):
- `pf_rope` writes the chunk's k̂ / v̂ to the cache, with q (or n_q, s_q) at each row's own position (the full RoPE tables `Dec.tab` / `tabq`).
- The scores are causal within the chunk and over the cache: `pf_scm` on the matrix units (32 queries × 256 keys per threadgroup), or `pf_sc` / `pf_sct` on the ALUs (8 queries per threadgroup).
- `pf_sm` computes the softmax's m and S per query.
- `pf_pv` computes p_j s'_j (exact division) times the key chunk's levels, in int64. A step's single query is split over the threadgroup's threads.
- `pf_out` sums the chunks, applies rshr 11 and the counted clamp.

Integer sums don't depend on order, so the last logits and the whole cache are the step-by-step decoder's, bit for bit.
The spec is `Decoder.prefill` / `forward_rows` in `tern/intref_hybrid_decode.py`, which equals `step` token by token.
Memory: the scores take 8 H R C Tmax bytes (68 MB at d768, C = 128, Tmax 8192; C is halved while they would pass
512 MB).

Speed on that checkpoint: one row, greedy (`temp=0 topk=0 stop=-1`), 128 new tokens, valid.bin ids from offset
777777, M4 Pro shared with other runs (±10 %). The generated text of the batched prefill with int32 q equals main's
in every row below; trit q changes the text, as quantized queries do.

| prompt (tmax) | main: prompt, gen | prefill, int32 q (`qk=alu` / `mma`) | prefill + two-trit q (`packed` / `mma`) |
|---|---|---|---|
| 1900 (2028) | 3.6-3.9 s, 403-506 tok/s | 0.43 / 0.39 s, 501-517 tok/s | 0.42 / 0.39-0.41 s, 428-433 tok/s |
| 3900 (4028) | 7.7 s, 442 tok/s | 1.25 / 1.09 s, 435-441 tok/s | 1.18-1.23 / 1.08-1.13 s, 366-370 tok/s |
| 8000 (8192) | 18.0 s, 348 tok/s | 4.2 / 3.5-3.7 s, 345 tok/s | 3.9-4.1 / 3.5-3.7 s, 286 tok/s |

So with `qk=mma` (the default) prefill is 9x faster at 1900 tokens, 7x at 3900 and 5x at 8000. Generation with int32 q is
unchanged (the same step kernels). Past ~4000 positions the prefill's attention dominates (at 8000 tokens ≈ 2.7 of the
3.5 s), in `pf_sm` / `pf_pv` and the score buffer's traffic more than in the scores. Next: P·v̂ on the matrix units
(`attn_v`'s 11-bit pieces of p s'), or a fused softmax that doesn't store the scores (both: "Recomputed attention"
below).

**Recomputed attention** (`attn=recompute`; `Dec.new_opts(..., [yarn, qlevels, N, 1])`; the default of `hybrid_int_gen` since 2026-10-19 (`attn=stored`: the
kernels above). The batched prefill's chunks of 8 positions or more never store the scores: after `pf_rope`, three
passes over the keys each recompute S = rshr((n_q · n_j) s_q s_j isq, 23) on the matrix units (`pf_qk`, `pf_scm`'s
tiles of 32 queries × 32 keys, threadgroups per key chunk of 256 × query block of 32 × row and head; in `pf_rcs` the
block's q pieces stay in threadgroup memory for DH ≤ 128, and every tile's matrix sums are flushed once, DH ≤ 256
terms of |piece| ≤ 2048 times |level| ≤ 13 staying below 2^24):
- `pf_rcs` mode 0: each query's maximum over the chunk into MB;
- `pf_rcs` mode 1: m = the maximum over MB's chunks, the chunk's Σ iexp(S − m) into SC;
- `pf_rcv`: Ss = the sum over SC's chunks, p_j s'_j = ((iexp(S_j − m) << 15) + (Ss >> 1)) // Ss · s'_j for the tile
  into threadgroup memory (p as int32, the exact quotient from a float reciprocal of Ss, corrected), then P·v̂ on the
  matrix units (`attn_v`'s scheme with float32 operands: p s' in the w-bit pieces its largest value needs, w = 19 −
  bitlen(KVQ), 16 at KVQ 4, so that 32 terms times the levels n'_j, the other operand, stay ≤ 2^24; one 8 × 8
  accumulator per block of 8 elements, flushed into int64 per piece) into the chunk's partial sums PART (int64);
- `pf_out` as before (the chunks' sum, rshr 11, the counted clamp).

Exactness: m is a maximum and Ss and Σ (p_j s'_j) n'_j are sums of integers, all independent of the order and of the
grouping into chunks, and each pass computes the same S_j (the same integer expression), so the logits and the cache
are the stored kernels' (and the step-by-step decoder's) bit for bit. The spec is `tern/intref_hybrid.py`
`attend_3pass` (the three passes over blocks of keys), equal to `probs` / `attend` (`tests/test_attn_recompute.py`:
random rows of any block size, int32 and quantized q, and every layer of a forward of step_268556 over 300 valid.bin
tokens). Compiled (`tests/test_hybrid_decode.py` `test_recomputed_prefill`): the last logits and the whole cache ==
the reference decoder's for 40-1100 positions, 1 / 6 / 33 rows, int32 q and qlevels 1 / 4, chunks below 8 positions
(the stored kernels) mixed in, past the split threshold, and pf_rcv's elements in blocks (`rcw=8`); in the
interpreter's simulation (races, the matrix units' exactness) up to two key chunks. By hand on step_268556: the
dump (last logits and all 12 layers' cache) of `attn=recompute` == `attn=stored` at 300 and 1300 positions, int32 q
and two-trit q. Memory: no score buffer (8 H R C Tmax bytes: 68 MB at C = 128, Tmax 8192), SC (8 H R C Tmax / 256).

Speed on step_268556 (as the table above: one row, greedy, 128 new tokens, valid.bin from 777777, prompt time,
three runs each, every run with no other GPU job logged; the generated text is the same for both, and generation
uses the step kernels, unchanged):

| prompt (tmax) | int32 q: stored | recompute | two-trit q: stored | recompute |
|---|---|---|---|---|
| 1900 (2028) | 410 ms | 402-410 ms | 403-412 ms | 393-394 ms |
| 3900 (4028) | 1146-1150 ms | 1102-1119 ms | 1149-1170 ms | 1039-1050 ms |
| 8000 (8192) | 3732-3765 ms | 3457-3465 ms (−8 %) | 3684-3708 ms | 3187-3195 ms (−14 %) |

Where the time goes at 8000 tokens (the attention dispatches skipped as a measurement: everything else ≈ 0.98 s):
the stored attention ≈ 2.75 s, of which `pf_pv` (int64 P·v̂ on the ALUs) ≈ 2.2 s; the recomputed ≈ 2.5 s (int32 q) /
2.2 s (two-trit q): each score pass (`pf_rcs`) ≈ 0.4 s, `pf_rcv` ≈ 1.6 s (its P·v̂ products were ≈ 1.3 s with
11-bit half pieces and 16 accumulators per thread; one accumulator and float32 pieces took ≈ 0.5 s off). Trit q halves the score passes' matrix work
(one half piece instead of two), so the recomputation gains most with it. The score buffer's traffic itself was not
the bottleneck (writing and reading 8 bytes per score is ~0.3 s at 8000 tokens); the gain is P·v̂ on the matrix
units, paid for by two more score passes. Not done: larger tiles per simdgroup (the score passes run at ~25 % of the
matrix units' rate: 4 loads per 4-8 products), which would make the recomputation clearly cheaper than storing.

Decode past 1024 positions (`attn_split`) keeps its stored scores: a step's scores are 8 bytes per head and position
(4 MB per layer at 8192 positions, ~2 % of a step), while recomputing them means reading the cache's keys (DH bytes
per head and position, 12x the scores) twice more per layer, so the split step would get slower.

Training: the stored attention keeps per layer P (int32, B H T T) and shares S (int64), DPS (int32) and DS (int64) of
B H T T across layers (at d768 B 4 T 1024: 1.6 GB of P plus 0.67 GB); the trainer's `attn=recompute` keeps only each
row's m and Ss and recomputes the probabilities in the backward by chunks of query rows ("Long windows" above).

**The packed cache** (2026-10-20; `hybrid_int_gen kvpack=0` for the old layout, tests only). The GPU's cache of words
(the matrix-vector step, Tmax > 1024, quantized queries, block diffusion) holds 8 levels of 4 bits (two's complement,
−8..7: KVQ ≤ 7) per int32 word when DH is a multiple of 8, else 4 int8 levels per word as before. With d768 L12 H8
(DH 96, KVQ 4: pile5, postv4) the cache is 9984 instead of 19200 bytes per token and row (the int32 scales stay): 82
instead of 157 MB at 8192 positions. Every kernel that reads or writes the levels takes `pk` (`examples/hybrid_int_kernels.tern`
"the K / V cache's levels as words"): the writers (`dn_attn`, `dn_asc`, `pf_rope`) pack a head vector's levels with
`kv_wr`; the score loops of `dn_attn` / `dn_asc` read 8 nibbles per word (int32 sums: |q| < 2^20 times |level| ≤ 7 over
DH ≤ 256 terms stay below 2^31); the P·v̂ loops read the word's half (`kvh`) or whole word, and the prefill's kernels
(`pf_sc`, `pf_sct`, `pf_pv`, `pf_scm`, `pf_rcs`, `pf_rcv`) read "virtual" words of 4 levels unpacked to bytes (`kvw`).
The levels are the same integers, so logits, tokens and the cache's contents are the int8 layout's bit for bit;
`dump=` unpacks the words (`kv_unpack`) and writes the layout the tests read. Tests (`tests/test_hybrid_decode.py`
`test_packed_cache*`, `test_unpacked_odd_words`, `test_packed_fused_interpreter`): packed and `kvpack=0` == the
reference decoder position by position (1 / 6 / 33 rows, dn_attn and attn_split, 1100 positions, two-trit q), the
batched prefill's last logits and whole cache (stored and recomputed attention, every score kernel), the sampled
tokens of 3 rows; a DH of 12 (unpacked, an odd number of words); the interpreter's simulation of the kernels.

The process's peak memory at long contexts was not the cache: `rope_yarn` / `HM.rope_tables` built the RoPE tables
element by element (a tensor and two views per element, 2 × 393k elements at 8192 positions and DH 96), and that
garbage set the peak. The decoder now builds them from lists of ints (the same values: `int` and `cast` both round half
to even) and keeps the CPU's (Tmax, D) tables only on the CPU. Peak RSS (`/usr/bin/time -l`, pile5, 128 greedy tokens):

| prompt (tmax) | before | now |
|---|---|---|
| 880 (1024) | 646 MB | 520 MB |
| 880 (8192), plain RoPE | 1986 MB | 543 MB |
| 8000 (8192), YaRN | 1578 MB | 582 MB |

**Fewer dispatches** (2026-10-20). `examples/hybrid_int_step_bench.tern CKPT pos=P` times each kernel of a step in
blocks of 100 dispatches in one GPU batch (a buffer barrier between consecutive dispatches, as in a step), and whole
steps. On pile5 step_14783 (d768 L12 H8 F80, one row, an idle M4 Pro GPU), µs per dispatch (medians of 6 blocks):

| kernel (per layer unless noted) | before | now |
|---|---|---|
| an empty dispatch | 2.3-2.9 | 2.3-2.9 |
| `dn_norm` (×2) | 9.2 | 7.8 (one reduction: Σ x² taken with the maxima when max \|x\| < 2^24) |
| `dn_lin` qkv / o / xy | 11.0 / 6.4 / 4.2 | the same |
| `dn_quant` | 6.2 | the same |
| `dn_cube` | 27.0 | 26.7 (no division in its index loop) |
| attention at 1000 positions | 54.9 (`dn_attn`) | 35 (`attn_split`) |
| attention at 4000 | 68.3: `dn_asc` 23.5, `dn_asm` 7.0, `dn_apv` 32.2, `dn_aout` 5.8 | 52.9: 23.0, 4.9, 21.3, 3.6 |
| attention at 8000 | 110.8: 33.0, 11.4, 55.6, 8.6 | 81: 30.9, 6.6, 36.2, 4.2 |
| head (trit E; per step) / `dn_sample` / embedding | 85 / 24 / 3 | the same |

A step is ~100 dispatches up to 512 positions and ~136 past them, so the dispatches themselves cost ~0.3 ms of a
~1.8-2.5 ms step (~15 %); most of the rest is attention (35-80 µs × 12) and the cube (27 µs × 12, ~180 GB/s on its
4.9 MB of C per layer). What changed in the attention: (1) `attn_split` from 512 positions instead of 1024 (`dn_attn`
is one threadgroup per row and head, 8 at H 8: 26 µs at 250 positions, 41 at 600, 55 at 1000, while `attn_split` costs
~37 µs from 300 to 1000); (2) `dn_asc`'s step position in a threadgroup of its own; (3) `dn_asm` per chunk (the
maximum over the chunk maxima, then the chunk's Σ iexp; `dn_apv` adds the chunks' sums: integers, any grouping) instead
of one threadgroup per row and head over all positions; (4) `dn_apv`'s P·v̂ with 16 (DH ≤ 128) or 8 adjacent lanes
per 8 levels, summed by shuffles instead of 8 KB of threadgroup memory per threadgroup (occupancy), and p = p_h 2^16 +
p_l (p < 2^35) in two int32 products instead of an int64 product (|p_h n| ≤ 2^22, ≤ 256 terms per lane); also in
`dn_attn` and `pf_pv`; (5) `dn_aout` with 8 lanes per output. The packed cache alone moved the attention little
(at 8000 positions 112 → 111 µs: these kernels are latency-bound, not bandwidth-bound).

Fusing the norms / quantization into the next product (`dn_nlin`: every threadgroup of the matrix-vector product
quantizes its rows itself in threadgroup memory; `hybrid_int_gen fuse=` bits 1 qkv, 2 o, 4 xy; the same integers,
`tests/test_hybrid_decode.py test_fused_step`) saves a dispatch each but costs more than it saves: qkv 45 µs fused
against 18.6 for `dn_norm` + `dn_lin` (288 threadgroups, each waiting for its own norm), o 24 against 12, xy 11
against 11.8; whole steps were 2-15 % slower (fuse=2, 6, 7), so the default is 0 (none). Encoding a whole step into
one command buffer is what `steps_sampled` already does (up to 16 steps per GPU batch, the sampler on the GPU).

`hybrid_int_gen` on pile5 step_14783 (one row, greedy, 128 new tokens, valid.bin ids from 777777, `tmax` = prompt + 124
to 192; old and new binaries interleaved, 3 runs each, an idle GPU; the generated ids are the same in every run):

| prompt (tmax) | before: prompt, generation | now: prompt, generation |
|---|---|---|
| 880 (1024) | 187-218 ms, 424-437 tok/s | 192-222 ms, 547-556 tok/s (+28 %) |
| 3900 (4028) | 1159-1172 ms, 409-415 tok/s | 1183-1250 ms, 459-484 tok/s (+14 %) |
| 8000 (8192) | 3574-3667 ms, 325-330 tok/s | 3595-3640 ms, 384-410 tok/s (+20 %) |

On postv4 step_09766 (the same shape): prompt 3900, 408 → 458 tok/s; prompt 8000, 322 → 385 tok/s; the same ids. The prefill is unchanged (its
attention, `pf_*`, reads the packed words through `kvw`; its time is the GEMMs and the recomputed attention).

**KV cache per token** (all 4 layers, one sequence; the 10M checkpoints are KVQ 1; with KVQ 4 the int8 storage is
the same and packed levels take 4 bits):

| | d192 (H 4) | d384 (H 4) |
|---|---|---|
| as stored: int8 trits + int32 scale per head vector | 1664 B | 3200 B |
| trits packed at 2 bits (+ scales) | 512 B | 896 B |
| float16 K / V | 3072 B | 6144 B |
| float32 K / V | 6144 B | 12288 B |

**Speed** (M4 Pro shared with training runs and other agents: rough; tokens/s over 200 new tokens, prompt "Once upon a
time", temp 0.8, top-k 40, sampling included; GPU: the matrix-vector step and the GPU sampler):

| | 1 row | 8 rows | 32 rows |
|---|---|---|---|
| d768 L12 GPU (95M) | 600 | 2250 | 2550-2850 |
| d768 L12 CPU | 125 | 410 | 800 |
| d384 GPU (KVQ 4) | 1950-2000 | 10600-10800 | 17700-18100 |
| d384 CPU | 550-640 | 1500 | 2400 |
| d192 GPU (before the matrix-vector step) | 739 | 4750 | 9644 |

Before the matrix-vector step (the trainer's GEMMs, `cube_dec` below 16 rows, one batch per step with the sampler on
the CPU), d768 GPU was 110-115 / 400-420 / 1800-1950 and d384 GPU 445 / 2400 / 6400-7000, back to back on the same
machine: single-stream d768 went from 8.8 ms to 1.65 ms per token. One row is latency (~85 dispatches, each a few
microseconds, plus the ~95 MB of int8 weights read once per step); rows are nearly free up to a few.

Samples (prompt "Once upon a time, there was a little dog named Max.", temp 0.8, top-k 40, seed 7):

> d192: Max loved to play and run in the park. One day, Max saw a big tree with many leaves. He picked it up and
> played with it. Max climbed the tree to get a big tree. He went up and down the tree and saw a small bird. The bird
> was sad. Max wanted to help the bird. ...

> d384: Max loved to play in the park. One day, Max saw a big tree with a big, red ball. Max wanted to run to the
> ball, but the ball was stuck in a tree. He asked his friend, a small bird. The bird said, "Hi, Max! Do you want to
> help me?" ...

**A trit E** (`hybrid_int_gen etrit=auto`, the default; `Dec.new_opts(..., [yarn, qlevels, N, rc, etrit])`: −1 auto,
0 int8, 1 an error unless trits). A checkpoint whose tied embedding / head E holds only trits (int8 values in −1..1,
the row scales in E.e: a trit-E fine-tune saved as E = t << 8, E.e = round(s 2^32)) decodes in the matrix-vector step
with E as 2-bit codes, 16 per int32 word (`dn_pack_t` at load, the int8 words of E then not kept; D a multiple of 16):
6 MB instead of 25 MB at V 32768 × D 768. The head `dn_lin_t` (one row: a simdgroup per 4 outputs, each lane holding
the activation words of its two trit words in registers; 2-32 rows: groups of 4 rows as `dn_lin`) and the embedding
`embed_t` compute dn_lin's / embed's integers (the same sums, `lin_out`), so the logits and tokens are the int8
path's bit for bit. From 33 rows (the GPU step: the trainer's GEMMs) E stays int8. Tests
(`tests/test_hybrid_decode_trit_e.py`): a tiny trit-E checkpoint's logits == the training forward (1 / 3 / 6 / 33
rows compiled, 1 / 5 rows in the interpreter's simulation of the kernels), sampled tokens and the batched prefill's
last logits packed == int8 == the reference decoder; a non-trit E stays int8. On step_268556 with the trit E of
runs/tritE (`ft_t_tensor_kd`): decoder == training forward at 128 positions, and 256 greedy tokens (1 row) and 200
sampled tokens (4 rows) the same as `etrit=0`.

Speed (2026-10-20, step_268556 + trit E, one row, M4 Pro **under contention**: an MLX training job and other GPU
work ran throughout, so absolute numbers are indicative only; the ratios come from interleaved runs, int8 and packed
alternating). `examples/hybrid_int_ehead_bench.tern` (40 blocks of 100 head dispatches, then 100 steps, per path):

| packed / int8 | median | quartiles |
|---|---|---|
| head (`dn_lin_t` vs `dn_lin` on E) | 0.52 | 0.42-0.81 |
| a whole step | 0.976 | 0.954-1.006 |

Head per dispatch: int8 min 130 / median 450 µs, packed min 85 / median 277 µs. `hybrid_int_gen` n=128 greedy, 12
interleaved pairs: generation time packed / int8 median 0.95 (quartiles 0.86-1.06) after a 128-token prompt, 1.01
(0.96-1.76) after 1900; prompt time 1.03 / 1.03 (the prefill's head is one position); tok/s medians 124 → 132 and
104 → 100, swamped by the contention (single runs ranged 110-290 tok/s). So the head is ~2x cheaper, but a step is
mostly other work (the layers' ~70 MB of int8 words and ~85 dispatches' latency): with the head ~7 % of a quiet
step (~110 of ~1500 µs), the gain is a few percent, not the 15-20 % that a purely bandwidth-bound step would give.
The packed head runs at ~75 GB/s, so it is bound by its ALU work and dispatch, not by reading 6 MB (a variant with
the activations pre-extracted into registers was no faster).

### Sparse pairs

An inference option: drop the weak pair activations of the triadic FFN before the cube's C product. Thresholds
`thr` (NL, F²) int64, one per layer and pair, in a `.npy` file (e.g. made by `bilinear/sparsity.py`); pair k of a
token at layer l is **kept iff |xy_k| · a_xy ≥ thr[l, k]** (an int64 compare: |xy| ≤ CQ², a_xy ≤ 2⁴⁰ / CQ², so the
product fits), otherwise xy_k := 0 before acc = xy · C8ᵀ; everything else is unchanged. Thresholds of zeros keep every
pair and give the dense integers bit for bit. The reference is `tern/intref_hybrid.py` `sparse_pairs` (`cube(...,
thr)`, `Trainer.thr`, `intref_hybrid_decode.Decoder(thr=)`, `train_logits(thr=)`, `--sparse`).

```sh
./build/hybrid_int_gen CKPT text="Once upon a time" n=200 sparse=sparse_thr.npy          # decoding
./build/modelbench_hybrid CKPT --sparse sparse_thr.npy ...                                # the benchmarks
uv run python -m bench.run CKPT --sparse sparse_thr.npy                                   # suite + chat checks
```

`sparse=` (or `Dec.load_sparse` / `HM.set_sparse`) applies to every forward and decoder of the run, so the decoder
stays bit for bit the training forward (`check=` compares the two with the thresholds). Where the zeroing happens:

- **GPU decoder below 33 rows** (`mv_step`; what modelbench's decoder, `hybrid_int_gen` and the chat checks run): `dn_cube` is
  replaced by three dispatches per layer. `dn_pairs` (a threadgroup per row) computes the codes and a', then lists the
  kept pairs (xy ≠ 0 and above the threshold) in index order: k and xy. `dn_cube_sp` reads, for each listed k, row k
  of a transposed copy C8ᵀ (F² × D, packed once as int32 words of 4 outputs: one 768-byte row per kept pair at d768)
  and accumulates xy_k · C8ᵀ[k, :] (threadgroups over 32 words of outputs × 16 splits of the list × rows; int64
  partial sums), `dn_cube_sp_epi` adds the 16 partials and applies the cube's epilogue. Only the kept rows of C8ᵀ are
  read; the dense packed C is not kept (the same memory).
- **CPU decoder** (T = 1 contexts): `take_wsum` over the kept rows of C8ᵀ (made when first used).
- **Scores / the training forward** (`HM.logits`, modelbench's `score`): the pairs are zeroed (CPU: in the pair
  code; GPU: `pair_mask` on the GEMM's half-precision pair code) and the GEMM stays dense: the same integers, no
  speedup; this path is for the quality numbers.
- **GPU decoder from 33 rows** (or D > 1024): `pair_mask` + the trainer's cube GEMM.

Integer sums are exact and order-free, so the sparse product equals the dense product with the pairs zeroed, bit for
bit (`tests/test_hybrid_sparse.py`: the reference decoder == training forward with thresholds; interpreter (tensor
code and kernel simulation) and compiled CPU / GPU (1-33 rows, Tmax > 1024) == the reference; zeros == dense;
modelbench's losses and decoder consistency; the chat backends; 6 tokens of the d768 L12 F80 checkpoint
`runs/mix-d768-l12-v3-decay100m/step_268556` with `TERN_SPARSE_CKPT`).

**Expected speed** (by memory traffic, not measured): a d768 L12 F80 step reads ~114 MB of int8 weights (per layer
qkv 1.77 MB, o 0.59, xy 0.12, C 4.92; the head 25 MB), the C products 59 MB of it (52 %). Keeping a share f of the
pairs reads f · 59 MB plus ~3 MB of overhead (thresholds, partial sums), so a bandwidth-bound step would take
~0.77x the bytes at 50 % sparsity (~1.3x tokens/s) and ~0.64x at 75 % (~1.55x). One row is partly latency
(~85 dispatches, now ~110), so expect less: roughly 1.1-1.25x and 1.3-1.5x. Each row reads its own kept rows, while
the dense step reads C once per 4 rows: with R ≥ 4 rows sparse pays only below f ≈ 1/4.
