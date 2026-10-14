---
license: apache-2.0
language:
- en
datasets:
- roneneldan/TinyStories
library_name: custom
pipeline_tag: text-generation
tags:
- integer-only
- fixed-point
- ternary
- quantized
- int8
- kv-cache-quantization
- tinystories
- numpy
---

# inthybrid-95M-tinystories

A 95M-parameter language model for short children's stories (TinyStories) that was **trained with integers
only**: every value of every training step (the forward pass, the backward pass, the optimizer and its state) is an
integer in a fixed-point format; no floating-point number was computed after initialization. Inference is integer
only too, so the model's logits are **bit-exact**: the same integers on the CPU, on the GPU and in the reference
interpreter, independent of thread count or summation order. This folder contains a self-contained numpy
implementation (`inthybrid.py`, `generate.py`) that reproduces the training framework's decoder token for token and
logit for logit.

The architecture is a "hybrid" transformer:

- **Attention with a two-trit K / V cache.** Keys (after RoPE) and values are quantized per head vector to integers
  in −4..4 (two balanced ternary digits per entry) times one scale (max|z| / 4), during training (straight-through)
  and decoding. The cache stores 4-bit levels plus one int32 scale per head vector: 19,200 bytes per token as stored
  here (int8 levels), 9,984 bytes packed at 4 bits, against 36,864 bytes for a float16 K / V cache.
- **Triadic FFN instead of an MLP.** Each token is projected to two codes x and y (80 entries each), both
  l2-normalized; the FFN output is √d · (x ⊗ y) · C, a bilinear read of a learned 80 × 80 × 768 tensor C (the
  "cube"). In integers the codes are int8 vectors with one unit each, and x ⊗ y is an exact int16 product.
- RMSNorm before each block, rotary position embeddings, tied input / output embedding, no biases.

All weight matrices are stored as int8 (|w| ≤ 127) with one integer scale per row; the training masters were int16
with stochastic rounding (see below).

## Architecture

| | |
|---|---|
| parameters | 95,079,168 (embedding 6.29M; 12 × 7.40M per layer, of which 4.92M in the FFN cube) |
| layers / d_model / heads / head dim | 12 / 768 / 8 / 96 |
| FFN | triadic: two codes of 80 (`ffn_code_dim`), cube 6400 × 768 |
| K / V | levels −4..4 × one scale per head vector (`kv_levels` 4) |
| context | 256 tokens (the trained window; RoPE base 10000) |
| vocabulary | 8192 (byte-level BPE trained on TinyStories; id 0 = `<|endoftext|>`) |
| weights | int8 + per-row int64 scale (real = W8 · e / 2³²); gains int32 Q16 |
| activations | residual int32 Q16; q / k / v Q12; attention probabilities Q15 (integer softmax); logits Q16 |

The exact integer semantics of every operation (rounding shifts, integer RMSNorm with an integer square root,
polynomial `iexp`, clamps) are in the docstring and code of `inthybrid.py`.

## Files

| file | contents |
|---|---|
| `model.safetensors` | the integer inference state (int8 weights, int64 row scales, int32 gains); 123 tensors |
| `model_float.safetensors` | the same weights as float32 real values, for porting (see Limitations) |
| `config.json` | hyperparameters, number formats, tensor layout |
| `tokenizer.json` | the BPE tokenizer (Hugging Face `tokenizers` format) |
| `inthybrid.py` | the integer model: weights, incremental decoder with the K / V cache, integer sampler; also `float_forward` |
| `generate.py` | command-line text generation |

Tensor names: `embed.{weight,scale}`; per layer `layers.{l}.attn_norm.gain`, `layers.{l}.attn.qkv.{weight,scale}`
(rows: q, k, v), `layers.{l}.attn.o.{weight,scale}`, `layers.{l}.ffn_norm.gain`, `layers.{l}.ffn.xy.{weight,scale}`
(rows: the x code, then the y code), `layers.{l}.ffn.cube.{weight,scale}` (shape (768, 6400): column i·80 + j
multiplies xᵢ·yⱼ); `final_norm.gain`. Every matrix is (out_features, in_features).

## How to run

```sh
pip install numpy tokenizers
python generate.py --prompt "Once upon a time" --n 100 --temp 0.8 --topk 40 --seed 1
python generate.py --prompt "Once upon a time" --temp 0            # greedy
python generate.py --prompt "Once upon a time" --rows 4            # 4 samples decoded together
```

`generate.py` prepends `<|endoftext|>` (id 0) to the prompt, as in training, and stops a sample at `<|endoftext|>`
(`--stop -1`: never). Sampling is integer-only and seeded (temperature parsed to Q16, top-k, a counter-based
32-bit PRNG): the same arguments give the same text on any machine. The decoder runs one token at a time against the
quantized K / V cache, at about 80 tokens/s for one sequence on an Apple M4 Pro CPU (numpy). From Python:

```python
import inthybrid as IH
from tokenizers import Tokenizer
m = IH.Model(".")
tok = Tokenizer.from_file("tokenizer.json")
out = IH.generate(m, [0] + tok.encode("Once upon a time").ids, n=100, temp=IH.q16("0.8"), top_k=40, seed=1)
print(tok.decode(out[0]))
logits = IH.window_logits(m, [0] + tok.encode("Once upon a time").ids)   # (T, 8192) int64, Q16
```

## Training

| | |
|---|---|
| data | TinyStories (`TinyStoriesV2-GPT4-train.txt`), random 257-token windows; 120,000,512 tokens (≈ 0.25 epochs) |
| batch / steps | 16 × 256 = 4096 tokens per step, 29,297 steps |
| optimizer | integer normalized SGD with momentum 7/8 (int16 momentum per parameter), a per-row running mean-square normalizer (int128), global gradient-norm clipping at 1.0, decoupled weight decay lr / 10, stochastic rounding of the int16 master weights |
| learning rate | peak 5e-4 (as a Q32 integer), linear warmup over the first 10% of steps, cosine decay to 0.1 × peak |
| gradients | activation gradients int32 Q24; the backward's matrix products use int8 operands with stochastically rounded errors (exact int8 × int8 products) |
| hardware / time | one Apple M4 Pro (GPU, Metal), 6.6 h (23,702 s), 5,063 tokens/s |
| implementation | a ternary-native research language and its compiler (integer GPU kernels); the trainer is bit-reproducible across CPU and GPU |

Validation loss (nats per token, the first 65,536 tokens of `TinyStoriesV2-GPT4-valid.txt` as 256 windows of 256
tokens, the trainer's integer cross-entropy):

| tokens seen | 12M | 24M | 36M | 48M | 60M | 72M | 84M | 96M | 108M | 120M |
|---|---|---|---|---|---|---|---|---|---|---|
| val loss | 2.3604 | 1.9373 | 1.7924 | 1.6993 | 1.6307 | 1.5754 | 1.5299 | 1.4924 | 1.4692 | **1.4525** |

## Samples

Temperature 0.8, top-k 40 (the prompt is in bold):

> **Once upon a time, there was a little dog named Max.** Max loved to play in the mud. One day, Max found a big,
> dirty puddle. He thought it would be fun to jump in it. But Max's mom said, "No, Max! You can't jump in the dirty
> puddle!"
> Max was sad but he knew his mom was right. He was a little scared, but he wanted to try again. So, Max went to the
> puddle and started to jump. He jumped and splashed, but he got very dirty.
> Max didn't know what to do. He tried to get out of the puddle, but he slipped and

(`--seed 1 --n 120`)

> **Once upon a time**, there was a little boy named Tim. Tim loved to eat vegetables. One day, he was very
> enthusiastic about his vegetables. He wanted to make a big, yummy vegetable cake for his mom.
> Tim went to the store to order the ingredients. He found a big, round, and a little bit of the sugar. He put the
> cake in the oven. Tim was very excited to eat the cake.
> When the cake was done, Tim took it out of the oven. He put it on the table. It smelled so good! They all sat down
> and ate the delicious vegetable cake

(`--seed 7 --n 120`)

## Exactness

`inthybrid.py` was checked against the training framework's compiled decoder (GPU kernels): the sampled tokens of
the prompt "Once upon a time, there was a little dog named Max." (50 new tokens, temperature 0.8, top-k 40,
seeds 1 and 2, and greedy) are identical, and the logits of a 256-token validation window are identical, integer for
integer, to both the framework's incremental decoder and its training forward pass. The numpy code uses float32
BLAS only where every partial sum is an integer below 2²⁴ (hence exact in any order) and int64 elsewhere. Its
validation loss over the first 65,536 tokens, 1.4526 (float64 cross-entropy of the integer logits), matches the
trainer's integer cross-entropy, 1.4525.

## Limitations

- Trained on TinyStories only: it writes simple stories in a small vocabulary and knows little else. It is not an
  instruction-following or chat model, and it has a 256-token context.
- A single training run (one seed); no hyperparameter search at this size.
- The validation loss is measured on 65,536 tokens of the TinyStories validation split, with this model's 8192-token
  tokenizer: it is not comparable to losses of models with other tokenizers or data (e.g. GPT-2 on web text).
- `model_float.safetensors` and `float_forward` are a float re-implementation for porting. They do **not** reproduce
  the integer model bit-exactly (rounding, integer RMSNorm, softmax and code normalization differ slightly); on the
  first 65,536 validation tokens both give 1.4526 (cross-entropy of the logits in float64; the float model is ahead
  by less than 0.0001), but individual logits differ and the two pick a different top-1 token at roughly 2-4% of
  positions, so sampled text diverges after a few tokens.
- To our knowledge few models have been trained without any floating-point arithmetic; this one is a research
  artifact, not a quality benchmark.

## License

Apache-2.0. The training data, TinyStories, is distributed under CDLA-Sharing-1.0, whose share-alike terms apply to
the data; its section 3.5 imposes "no obligations or restrictions" on Results (outputs of computational use of the
data, such as these trained weights and the tokenizer).

## Citation

The training data:

```bibtex
@article{eldan2023tinystories,
  title   = {TinyStories: How Small Can Language Models Be and Still Speak Coherent English?},
  author  = {Eldan, Ronen and Li, Yuanzhi},
  journal = {arXiv preprint arXiv:2305.07759},
  year    = {2023}
}
```
