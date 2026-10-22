# Low-rank adapters (LoRA) on the integer hybrid

**Status: provisional.** Implemented and checked bit for bit (spec = interpreter = compiled CPU). The experiment below
is small: a d128, 4-layer model on the repo's own markdown, one seed, on a CPU. It has not been run on the d768 models
or on the GPU path, which does not support adapters yet.

The integer hybrid ([integer_hybrid.md](integer_hybrid.md)) keeps every matrix as an int16 master with per-row scales
and computes with its int8 copy. An adapter of rank r on a matrix W (out × in) adds a second path to W's output:

    y = W x  +  B quant(A x)          A: r × in,  B: out × r

A and B are matrices like every other: int16 masters, Q32 row scales, int8 copies in the products, the `srm` rule with
its momentum, normalizer and stochastic rounding, global clipping. Only the adapters train: the base's matrices and
gains stay bit for bit as they were. B starts at 0, so step 0's model is the base's, integer for integer.

| part | file |
|---|---|
| the spec: `lora_names`, `lora_init`, `lin_pair`, `bake_lora`, `Trainer(lora=, lora_sites=, lora_par=)` | `tern/intref_hybrid.py` |
| tern: the adapters in the forward / backward / rule (tensor code: the CPU path), `bake_lora` | `examples/hybrid_int_model.tern` |
| tern: `lora=`, `lora_sites=`, `lr_lora=`, saving / resuming / evaluating adapters, `bake` | `examples/hybrid_int_train.tern` |
| tests | `tests/test_lora.py` |
| the experiment | `scripts/research_lora/` (`corpus.py`, `run.py`) |

```sh
B=./build/hybrid_int_train                     # TERN_DEVICE=cpu: the adapters run on the CPU path only
TERN_DEVICE=cpu $B train runs/my-lora from=runs/base/step_02930 data=data/my-domain tokens=150000 lora=16 lr_lora=3
TERN_DEVICE=cpu $B eval runs/my-lora/step_00147 data=data/my-domain     # the adapted model
TERN_DEVICE=cpu $B bake runs/my-lora/step_00147 runs/my-lora/baked      # merged into the base: an ordinary checkpoint
```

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
    qkv / p: clamp(W's output (clamped only to 2^31 - 1) + d, the site's bound)
    o / C:   satc(residual + d)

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

RESULTS
