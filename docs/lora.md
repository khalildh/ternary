# Low-rank adapters (LoRA) on the integer hybrid

**Status: provisional.** Implemented on both paths and checked bit for bit (spec = interpreter's tensor code = the
interpreter's simulation of the GPU kernels = compiled CPU; compiled Metal has a test, not yet run). The experiment
below is small: a d128, 4-layer model on the repo's own markdown, one seed, on a CPU. It has not been run on the d768
models.

The integer hybrid ([integer_hybrid.md](integer_hybrid.md)) keeps every matrix as an int16 master with per-row scales
and computes with its int8 copy. An adapter of rank r on a matrix W (out × in) adds a second path to W's output:

    y = W x  +  B quant(A x)          A: r × in,  B: out × r

A and B are matrices like every other: int16 masters, Q32 row scales, int8 copies in the products, the `srm` rule with
its momentum, normalizer and stochastic rounding, global clipping. Only the adapters train: the base's matrices and
gains stay bit for bit as they were. B starts at 0, so step 0's model is the base's, integer for integer.

| part | file |
|---|---|
| the spec: `lora_names`, `lora_init`, `lin_pair`, `bake_lora`, `Trainer(lora=, lora_sites=, lora_par=)` | `tern/intref_hybrid.py` |
| tern: the adapters in the forward / backward / rule (tensor code; the GPU path: `lora_gz`, `lora_gy`, `lora_gbwd`), `bake_lora` | `examples/hybrid_int_model.tern` |
| tern: `clampk` (the qkv / xy sites' bound after the adapter, counted) | `examples/hybrid_int_kernels.tern` |
| tern: `lora=`, `lora_sites=`, `lr_lora=`, saving / resuming / evaluating adapters, `bake` | `examples/hybrid_int_train.tern` |
| tests | `tests/test_lora.py` |
| the experiment | `scripts/research_lora/` (`corpus.py`, `run.py`) |

```sh
B=./build/hybrid_int_train
$B train runs/my-lora from=runs/base/step_02930 data=data/my-domain tokens=150000 lora=16 lr_lora=3
$B eval runs/my-lora/step_00147 data=data/my-domain     # the adapted model
$B bake runs/my-lora/step_00147 runs/my-lora/baked      # merged into the base: an ordinary checkpoint
```

Adapters apart from the base (the LLM crowd's jobs, [crowd_training.md](crowd_training.md) "Training the LLM"):
`$B lora_init STATE OUT lora=R [lora_sites=...] seed=S` writes new adapters alone (as `lora=R seed=S` would start
them); `train RUN from=BASE lora_from=DIR` continues the adapters of DIR with their momentum and rule states over the
base of `from=`; `save_base=0` writes only the adapters into the checkpoints (no base files, no resume dir); `eval
BASE lora_from=DIR` evaluates them.

## The sites

Every layer has four matrices; `lora_sites=` picks which of them get adapters (default: all four):

| site | W | the adapter's input x (format) | where B z goes |
|---|---|---|---|
| `qkv` | W_qkv (3D × D) | the attention norm's output h (int8, Q24 unit) | added to the q / k / v projection (Q12) before its clamp, RoPE and the K / V quantizers |
| `o` | W_o (D × D) | the attention output o8 (int8, Q24) | added to the residual after W_o |
| `xy` | W_xy (2F × D) | the FFN norm's output (int8, Q24) | added to the code projections p (Q16) before their clamp and the codes |
| `C` | the cube Cᵀ (D × F²) | the pair code xy16 (int16, Q40) | added to the residual after the cube |

For the cube the adapter reads the pair code without the cube's √D: `lin_pair` = `rshr(acc rshr(a_xy e, 34), 22)`.
The bound: |acc| < CQ²·127·F² < 2^34 and a_xy·e / 2^34 < 2^25, so the product stays below 2^59.

## The integers

Forward, site s of layer l (x8 the site's input with its per-row unit a):

    z      = lin(x8, a, A8, eA, 16, 2^31 - 1)        (the cube's: lin_pair(xy16, a_xy, A8, eA))   [Q16]
    z8, az = quant(z)                                 absmax int8 per row, unit Q24
    d      = lin(z8, az, B8, eB, s2, 2^31 - 1)        s2: 20 for qkv (Q12), 16 otherwise
    qkv / p: clamp(satc(W's output (clamped only to 2^31 - 1) + d), the site's bound)
    o / C:   satc(residual + d)

(d enters as lin's residual: the GEMM epilogue's order, so the GPU path computes the same integers.)

Backward from the site output's gradient dY (Q24), with the trainer's error quantizers (`lin_dx`, `lin_dw`):

    dB = lin_dw(dY, az, z8, 24)            dz = lin_dx(dY, B)              (straight through quant)
    dA = lin_dw(dz, a, x8, 24 | 40)        the input's gradient += lin_dx(dz, A)

The PRNG streams: the quantizers draw from seed + 4·2^32, ctr = 16 (L t + l) + 4 s + {0 dB, 1 dz, 2 dA, 3 dX}; the
rule states of the adapters have their own k = 4 + 6 L + 8 l + 2 s + {0 A, 1 B} (integer_hybrid.md "PRNG streams").

Initialization (`lora_init`): A is uniform on ±16256 (half the master's range: an outward step does not double the
row scale at once) with one row scale for every row, the real bound 1/√in (PEFT's `kaiming_uniform(a=√5)`) or 1 for
the cube's (the pair code has l2 norm 1): e = isqrt((2^80 // 16256²) // in), 2^40 // 16256. The draws:
`rand32(seed + 5·2^32, 4 l + s)`. B is 0 with row scales 2^23. The rule's row renormalization (a row's scale halves
while its master's maximum is below 8129, doubles when it passes 32512) then adapts B's scales within a few steps.

The lr: the trainer's (scheduled) lr times `lr_lora=` (default 1), weight decay lr / 10 as for every matrix. The
clipping norm is the adapters' gradients only.

## Checks (`tests/test_lora.py`)

- B = 0: the adapted model's logits and loss are the base's, bit for bit; only the adapters change in training; the
  rule seeds of the adapters and the base's are distinct.
- The gradients: dB = G_W Aᵀ and dA = Bᵀ G_W (G_W the base matrix's gradient) up to the quantizers' noise: averaged
  over 12 seeds every site's cosine is above 0.95 (0.97-0.999 measured).
- The interpreter (tensor code) and the compiled trainer (x86-64 here) equal the spec: the step lines and every
  integer of the state (the base's tensors unchanged, the adapters' masters, scales, momentum, normalizers).
- `train` with `from=` and `lora=`: a run stopped and resumed writes the same checkpoints as one that was not; the
  base's files in its checkpoints are the `from=` state's; `eval` equals the logged val and the spec's `evaluate`.
- `bake`: B = 0 bakes to the base exactly; the interpreter's bake equals the spec's.

## Memory: the frozen base

A LoRA run never steps the base, so `train` with `lora=` loads the base's matrices frozen (`HM.mat_frozen`): only the
int8 copy W (what the forward and the backward through the matrix read) and the row scales e, plus the rule state (a
few integers per row, which the checkpoint writes). No int16 master, int32 gradient or int16 momentum is in memory.
On the CPU path W is read from the master's .npy by chunks of rows, so the master itself is never in memory either.
`eval` loads every state this way (forward only).

The checkpoints still hold the base's files, the same bytes as before: a checkpoint copies each base matrix's master
and momentum files from the state it was loaded from (then from the last checkpoint written), by 256 KB chunks on the
CPU path; with `from=` and a fresh optimizer the momentum written is zeros, as it was. The row scales and rule state
are written from memory as before. The projector's gradient (DI > 0) is computed only when it trains.

Measured on next6-l8 (225M parameters, E 177147 x 768), `seq=256 batch=1 lora=16`, compiled CPU, 2 threads, 3 steps
with a checkpoint (val 3.5726530841577833 before and after; 10 steps: every train / val line and all 2028 checkpoint
files, adapters and base, byte-identical, on the CPU and the GPU path):

| | peak RSS |
|---|---|
| before (every matrix with P, W, G, M) | 4.09 GB |
| frozen base | 1.33 GB |
| frozen base, `TERN_GC_MAX_MB=420` | 0.61 GB |
| `eval` of a checkpoint: before / after | 2.57 / 0.89 GB |

The 32-bit WebAssembly build (Safari, iPhones: memory capped at 1 GB; docs/wasm.md) runs the same 3 steps under
Node with `TERN_WASM_HEAP_MB=768` (built at `TERN_WASM_OPT=-O1`): val 3.5726530841577833, every checkpoint file the
native run's bytes, 13.6 s of training (native: 3.5 s), the heap's high-water 752 MB of its 768 (Node's process: 1.33
GB RSS, its own JavaScript and the 9 MB module's code included). Before, the base alone (P, W, G and M: 2 GB) did
not fit, and the 64-bit build needed a 4 GB heap.

What is left is the live set (about 405 MB: W 225 MB, the activations the backward reads 133 MB, the adapters and
the rest) and the collector's headroom: it collects at 2 x live, and peaks at about 465 MB in use. `TERN_GC_MAX_MB`
(tern/rt_gc.c) caps that target; in WebAssembly it defaults to three quarters of the fixed heap block. Two runtime
fixes went with this: `load_tensor` of a plain .npy unmaps the file after its copy (mappings were kept, all of them:
the base's 1 GB of files stayed resident, and under WebAssembly, where mmap is a malloc'd copy, never freed).

## Bake: merging the adapters into the base

`bake STATE OUT` writes an ordinary checkpoint (no adapters; the decoders and the chat harness read it) with each
adapted matrix W' = W + B A (the cube's W + B A / √D): per row the exact value in units of 2^-64,
S = P e 2^24 + eB (B8 (A8 eA)) (int128), then P' = round(S / (e' 2^24)) with e' = e doubled until |P'| ≤ 32512.

This is where the integer format bites. The forward reads W8 = rshr(P', 8), whose step is a row's maximum / 127: a
merged delta smaller than half a level moves W8 only where it crosses a level boundary. The master's low byte is the
trained model's (not zero), so the crossings are spread like dithering and the expected change is right. But each
weight still changes by a whole level or not at all, and the quant(A x) step of the adapter path is gone. The table
below measures how much of the adapter's gain survives.

## Experiment: a new domain on a small model

Data (`scripts/research_lora/corpus.py`): the repo's markdown in two domains with one BPE tokenizer (2048 tokens,
trained on the base domain). The **base** domain is docs/*.md and the READMEs without LANGUAGE.md (820k train tokens;
valid: docs/chat.md and docs/explanations.md, 30k). The **new** domain is docs/LANGUAGE.md, the language reference: prose and
tern code (75k train tokens; every 7th paragraph held out, 14k).

The base: d128, 4 layers, 4 heads, F 24, KVQ 4, batch 8 × 128, 3M tokens on the base domain (cos schedule, seed 1;
compiled CPU, x86-64, shared cores). Each arm then fine-tunes it on the new domain for 150k tokens (2 epochs, 147
steps, the trainer's default lr 3e-3 with a cos schedule, seed 2) and is evaluated on both valid sets.

| arm | trained parameters | new-domain val (gain) | base-domain val (forgetting) | gain / forgetting | baked: new / base | time (s) |
|---|---|---|---|---|---|---|
| base (no fine-tuning) | — | 3.902 | 3.980 | — | — | — |
| full, lr 3e-3 (the default) | all 0.85M | 3.179 (−0.724) | 4.839 (+0.858) | 0.84 | — | 171 |
| full, lr 1e-3 | all | 3.211 (−0.691) | 4.407 (+0.427) | 1.62 | — | 166 |
| full, lr 3e-4 | all | 3.385 (−0.517) | 4.137 (+0.157) | 3.30 | — | 162 |
| full, lr 1e-4 | all | 3.578 (−0.324) | 4.027 (+0.047) | 6.91 | — | 161 |
| lora r4 | 26k | 3.653 (−0.249) | 4.054 (+0.074) | 3.38 | 3.652 / 4.053 | 191 |
| lora r16 | 105k | 3.505 (−0.397) | 4.124 (+0.144) | 2.77 | 3.506 / 4.124 | 199 |
| lora r16, `lr_lora=3` | 105k | 3.404 (−0.498) | 4.261 (+0.281) | 1.78 | 3.403 / 4.263 | 201 |
| lora r64, `lr_lora=3` | 422k | 3.317 (−0.585) | 4.400 (+0.419) | 1.40 | 3.319 / 4.400 | 222 |
| lora r16 attention only (qkv, o), `lr_lora=3` | 49k | 3.561 (−0.341) | 4.160 (+0.180) | 1.90 | 3.560 / 4.160 | 159 |
| lora r16 FFN only (xy, C), `lr_lora=3` | 56k | 3.482 (−0.421) | 4.176 (+0.196) | 2.15 | 3.483 / 4.177 | 159 |

Val in nats per token (every window of each valid set). Time: the fine-tune with its checkpoints and evals, on a
shared 4-core x86-64 container.

What it shows, on this model and data:

- **At equal forgetting, full fine-tuning with a lower lr gains more than every adapter.** Full fine-tuning's points
  (lr 1e-4 → 3e-3) trace a front: forgetting 0.047 / 0.157 / 0.427 / 0.858 for gains 0.324 / 0.517 / 0.691 / 0.724.
  Every adapter lies below it. r16 forgets 0.144 for a gain of 0.397, where full fine-tuning at 3e-4 forgets about
  as much (0.157) and gains 0.517. r64 ×3 forgets 0.419 and gains 0.585, against full at 1e-3 with 0.427 and 0.691.
  The adapters' "forgets less" is real against the default lr (3e-3, which is tuned for pretraining), but it comes
  from learning less: a lower full lr buys the same trade at a better rate.
- **Rank and lr move the adapters along their own, lower front.** Rank 4 → 16 → 64 and lr ×3 each add gain and
  forgetting together. The FFN sites (xy, C) give more per parameter than the attention sites (0.421 vs 0.341 gain at
  similar forgetting and size); all four sites at r16 ×3 do better than either half.
- **Bake loses nothing measurable.** The merged checkpoints are within 0.002 nats of the adapted models on both
  domains (some slightly better, some slightly worse). The master's low byte dithers the merged deltas as hoped, and
  the adapter path's own quantization of z is not needed. So an adapter can be shipped as an ordinary checkpoint: the
  decoders and the chat harness need no change.
- **No speedup on the CPU path.** The adapters skip the base's weight gradients but still need its input gradients,
  and they add their own small products and allocations: the all-site arms are 15-30% slower than full fine-tuning
  here, the half-site arms 1-2% faster. Memory is not an issue at this size either.

Caveats: one seed, one small model (0.85M parameters, val 3.98 nats), one domain shift of 75k tokens over 2 epochs.
The full-fine-tuning arms train every gain and E. An adapter's advantages that this setting cannot show: many
adapters on one shared base (one base in memory, one small file per skill: r16 is 105k parameters against 850k), and
none of the base's integers change, so an adapter can be switched off exactly.

## The GPU path

The adapters' products run on the trainer's GEMM kernel (`immh`) as the base's do, with their own half copies of A and
B (`w2h`, remade after every update): z = A x with the glin epilogue (the cube site's on the pair code: one pass for
CQ ≤ 45, else the limbs' K split and `cube_epi` with a zero residual), `quant` into halves, B z with the residual
epilogue (in place), then `clampk` for the qkv / xy bound. The backward is `gdw` / `qrow` + GEMM as the base's (dB,
dz, dA, the input's part added in place). The base's weight gradients and the GPU rule are skipped; after the step's
batch the adapters step on the CPU (`cpu_update`'s integers, the clipping norm theirs). That keeps one GPU batch per
step plus a small CPU update (r16 on every site of the d768 model: 2.4M parameters).

Checked: the interpreter's simulation of the kernels equals the spec over two steps (the second step depends on the
first's adapters), on the limbs and in one pass (`test_interpreter_gpu_kernels_match_reference`). Compiled on Metal:
`test_compiled_metal_matches_reference` (not run here: no Apple Silicon in the container).

## What next

- The d768 experiment the motivation asked for: chat SFT from the mix base, adapters vs full at matched forgetting
  (masked chat val vs the mix val), with full fine-tuning at a lower lr as the baseline that matters (above).
- Adapter files without the base: today every checkpoint of an adapter run holds the base's tensors too (unchanged,
  copied from the files they were loaded from: "Memory" above).
- Seeds (and a bigger domain) before any of the above is a claim.
