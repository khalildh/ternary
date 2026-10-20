# Image post-training: a vision-language integer hybrid

**Status: provisional** — only stage-1 smoke runs (300 steps, 614k tokens) exist; the "1.17 nats per caption token" figure is from them. The full stage 1 / stage 2 runs and any captioning or VQA evaluation have not been done. See [research_status.md](research_status.md).

The integer hybrid (docs/integer_hybrid.md; d768 L12 H8, vocabulary 32768, context 1024) learns to read images the
LLaVA way: a frozen pretrained vision encoder, run once offline, turns each image into feature rows; a trained
**projector** maps them into the residual stream at the positions of an `<|image|>` placeholder token; stage 1 trains
the projector alone on captions, stage 2 the projector and the model on image instructions. Everything the trainer
computes stays integer (the projector is one more int16-master / int8-copy matrix with row scales, trained by the same
`srm` rule), and the spec `tern/intref_hybrid.py` gives the integers bit for bit on the CPU and the GPU.

| part | file |
|---|---|
| the vision tower (SigLIP 2 in MLX), preprocessing, pooling | `phase0/siglip_mlx.py` |
| data: download, features, the int8 store, stage 1 / stage 2 data dirs | `phase0/vlm_data.py` |
| spec: `init_proj`, `image_rows`, `Trainer(freeze=)`, `forward(.., img)` | `tern/intref_hybrid.py` |
| tern: the projector in the forward / backward / rule (tensor code and gpu kernels; `set_img`, `set_freeze`) | `examples/hybrid_int_model.tern` (+ `i8h` in `examples/hybrid_int_kernels.tern`) |
| tern: data dirs with images, `freeze=`, `from=` with a new projector, `eval` | `examples/hybrid_int_train.tern` |
| tests | `tests/test_vlm.py` |

## The model

- **Encoder**: [google/siglip2-base-patch16-256](https://huggingface.co/google/siglip2-base-patch16-256) (Apache-2.0),
  the vision tower only (86M parameters, 12 layers, width 768), at 256 x 256: 16 x 16 = 256 patch rows of 768, the
  last hidden state (after `post_layernorm`). Why: a permissive license, the best small open image encoder for VLMs
  (SigLIP 2 adds captioning / self-distillation losses that improve dense, per-patch features over SigLIP and CLIP),
  the width equals the model's (768), and it runs in MLX in ~100 lines (`phase0/siglip_mlx.py`, equal to
  transformers' `SiglipVisionModel` to 1.4e-5 relative, max |diff| 8e-4 on values up to 38: float32 on the GPU).
- **Pooling**: 2 x 2 average pooling on the patch grid: **64 rows per image** (8 x 8), so an image costs 64 positions
  of the 1024-token window and 48 KB of int8 on disk.
- **Rows as integers** (once, in the builder): each row divided by its RMS, then absmax int8 with a Q24 unit per row
  (`int8_rows`: real = q a / 2^24), the format of the model's norm outputs.
- **Projector** `proj` (D x DI = 768 x 768, the last matrix; cfg.npy's 10th entry DI, with CQ written as the 9th):
  `x0 = satc(embed(tok) + lin(F8, FA, proj))`: at an image row the projected features are **added** to the
  embedding of the placeholder token (`<|reserved_0|>`, id 7), elsewhere F8 = 0 and FA = 0 so the projection is 0
  and x0 is the plain embedding (bit for bit the model without images). The placeholder's embedding row acts as a
  learned "image position" bias (frozen in stage 1). `lin` is the model's: `rshr(acc rshr(a e, 24), 16)`, acc = F8
  @ W8^T exact, clamped (counted) like every forward product; its bounds are those of the attention's input
  projection (DI <= 1024 terms of int8 x int8; a row of RMS 1 has max <= sqrt(DI), so its unit a <= 2^24 sqrt(DI) /
  127, as a norm output's).
- **Backward**: the projector's gradient is the rule's usual `lin_dw` of dx0 (the gradient of the residual stream's
  input x0) with the rows F8 and units FA as the input (rows without an image have FA = 0, so they add nothing), PRNG
  site j = 4 NL + 1 (after the head's 4 NL). The embedding's scatter still receives dx0 at the image rows (the
  placeholder row's gradient).
- **Initialization** (`init_proj`, integers): int16 masters uniform on +-32512 from the PRNG stream seed + 2 * 2^32,
  one row scale `e = rms * 1774 / (127 isqrt(DI 2^20))` with rms the embedding's RMS (Q32): on rows of RMS 1 the
  projection has about the RMS of an embedding row. `from=` a checkpoint without a projector initializes one from
  the run's seed (and the run's cfg gets DI from the data dir's feature store).
- **Freezing** (`freeze=1`, `Trainer(freeze=True)`): only the projector trains: the other matrices' weight gradients
  are not computed (no dW GEMMs: the frozen step is cheaper), no tensor of the language model is updated (parameters,
  momentum and rule states stay as loaded; the gains' gradients are still computed and counted, as the norm backward
  does), and the clipping norm is the projector's. On the GPU the frozen tensors' rows keep row sums of 0 and their
  rule kernels are not queued; `rule_pull` keeps their host state.

Exactness (`tests/test_vlm.py`, small shapes V 70, D 32, 2 layers, DI 24, 3 steps with clipping and the cosine,
one batch without image rows): reference == interpreter (tensor code) == interpreter (gpu kernels' simulation: races,
divergent barriers, matrix-unit exactness) == compiled CPU == compiled GPU, the per-step lines and every state array
(the projector's master, scale, momentum and rule state), trained jointly and frozen; the projector at the d768
widths (D 768, DI 768, CQ 45) on the GPU; no image rows == the model without a projector; frozen == the language
model unchanged byte for byte; `train` from a checkpoint without a projector (new cfg, `batch=` override), `eval`
with images == the reference's masked loss.

## Data

| | source | license | used |
|---|---|---|---|
| images | COCO 2017 (Flickr) | the images' own Flickr licenses (COCO terms of use; each image's license id is in the annotations) | 60000 train2017 images of LLaVA-Instruct's 81479 (seeded subset) + 1000 val2017 |
| captions | COCO 2017 captions (`annotations_trainval2017.zip`) | CC BY 4.0 | 5 per image |
| instructions | [LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) `llava_instruct_150k.json` | CC BY 4.0 (text generated with GPT-4: OpenAI's terms of use apply) | the conversations of the train images |
| text-only chat (stage 2, 10%) | `data/mix/text/chat.train.txt` (docs/web_data.md) | its sources' | against forgetting |
| encoder | google/siglip2-base-patch16-256 | Apache-2.0 | |

`--licenses 4,5,7,8` keeps only images whose license allows commercial use (CC BY, CC BY-SA, no known copyright, US
government work). `--images 81479` takes every LLaVA-Instruct image (then rerun `feats` and `build`: present shards
are kept); more captions without instructions: the rest of train2017 (118k).

Layout (`data/vlm/`, git-ignored; sizes for the default 61000 images):

    raw/              captions_{train,val}2017.json, llava_instruct_150k.json          316 MB
    images/           train2017/*.jpg, val2017/*.jpg (COCO's files)                     9.4 GB
    encoder/          the SigLIP 2 checkpoint (model.safetensors, configs)             1.4 GB
    feats/            f16_NNNNN.npy (2048 images x 64 x 768 float16 each) + names_NNNNN.txt: the cache   5.6 GB
                      rows.i8 (rows x 768 int8), rows.unit (int32 Q24), rows.npy, images.txt: the store  2.8 GB
    stage1/, stage2/  train/valid .bin (uint16 tokens) .mask.bin (1 = trained target) .img.bin (int32: feature
                      row or -1), feats.* symlinks to the store, tokenizer.json, meta.json      182 MB, 251 MB

Documents (each ending with `<|endoftext|>`, shuffled and concatenated: the trainer draws windows as in pretraining):

- **stage 1**: `<|user|>` + 64 x `<|image|>` + one of six short caption requests + `<|end|><|assistant|>` + the
  caption (first letter capitalized, a final period) + `<|end|><|endoftext|>`; every caption of every train image;
  loss on the caption and its `<|end|>` (`phase0/sft_data.py chat_mask`). valid: the val2017 images' captions.
- **stage 2**: LLaVA-Instruct-150K's conversations in the chat template, the 64 placeholders where the human turn
  has `<image>`; loss on the assistant turns; 10% text-only conversations. valid: the conversations of 500 train
  images that neither stage trains on (`meta.json` `heldout_images`).

| | documents | tokens | trained targets | image rows |
|---|---|---|---|---|
| stage 1 train | 297641 (59500 images x 5 captions) | 26.7M | 4.02M | 19.0M |
| stage 1 valid | 5007 (1000 val2017 images) | 449k | 67k | 320k |
| stage 2 train | 117811 (115k conversations + 10% text-only chat) | 37.1M | 25.0M | 7.37M |
| stage 2 valid | 954 (500 held-out images) | 275k | 180k | 61k |

Times (M4 Pro, shared with other GPU jobs): fetch 17 min (60 images/s, 32 threads), features 13.8 min (74 images/s,
float32, batches of 32; float16 would be ~1.4x faster at 1% relative error), build 3 min.

```sh
uv run python -m phase0.vlm_data all          # fetch (~17 min at 60 images/s), encoder, feats (~14 min), build
uv run python -m phase0.vlm_data fetch --images 81479 && uv run python -m phase0.vlm_data feats   # more images
```

## Training

```sh
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
# stage 1: the projector alone, on captions, from the chat model (the base model works too)
./build/hybrid_int_train train runs/vlm-s1 from=runs/sft-mix-d768/step_04883 data=data/vlm/stage1 freeze=1 \
    tokens=26000000 lr=4294967 sched=wsd decay=0.2 seed=1
# stage 2: projector + model on the instructions (loss on assistant turns)
./build/hybrid_int_train train runs/vlm-s2 from=runs/vlm-s1/step_NNNNN data=data/vlm/stage2 \
    tokens=37000000 lr=268435 sched=wsd decay=0.2 seed=2
./build/hybrid_int_train eval runs/vlm-s1/step_NNNNN data=data/vlm/stage1            # masked caption loss
./build/hybrid_int_train eval runs/vlm-s1/step_NNNNN data=data/vlm/stage1 noimg=1    # the same without the images
uv run python -m phase0.vlm_data caption --ckpt runs/vlm-s1/step_NNNNN --n 8       # greedy captions (the spec)
```

`tokens=` is about one epoch of each (stage 1: 6350 frozen steps of 4 x 1024, ~0.8 s each: ~1.5 h; stage
2: ~9000 full steps, ~4 h at the SFT run's speed). lr: the projector moves like every matrix of the rule (about lr per
element per step in real units, its weights start at ~1e-3), so stage 1 takes a larger lr than the model's (1e-3 =
4294967 in Q32; 1e-4 was worse in the smoke runs); stage 2 the SFT run's (`docs/integer_hybrid.md`).

**Smoke runs** (stage 1 from the chat model `runs/sft-mix-d768/step_04883`, `freeze=1 batch=2`, 300 steps of 2 x 1024
tokens = 614k tokens, cosine schedule with 10% warmup, `eval_tokens=32768`: 4955 caption targets of val2017):

| | masked caption loss (val) | train (mean of 10 steps) at 10 / 100 / 300 | time |
|---|---|---|---|
| the chat model, blind (no projector: placeholders only) | 4.677 | | |
| lr 1e-4 (`runs/vlm-s1-smoke-lr1e4`), val at 150 / 300 | 3.705 / 3.625 | 4.88 / 3.91 / 3.80 | 2 min (5.1k tokens/s) |
| **lr 1e-3** (`runs/vlm-s1-smoke-lr1e3`), val at 150 / 300 | 3.599 / **3.507** | 4.67 / 3.82 / 3.66 | 3.5 min (2.9k tokens/s, GPU shared) |
| lr 1e-3, step 300, `eval noimg=1` | 4.677 (= the chat model: the frozen model is unchanged) | | |

The images are worth 1.17 nats per caption token after 4 minutes of training the projector alone; `eval` equals the
run's val line bit for bit. Greedy captions of the lr 1e-3 checkpoint (`phase0.vlm_data caption`) are still generic
("A man standing in a park.", "A man walking on a street." for a bear, a skier, a phone and a bus): a full stage 1 is
the next step. A checkpoint with a projector still decodes text as before (`examples/hybrid_int_gen.tern`: the same
tokens as the chat model).

## What's left

- **Chat with images**: the chat harness (chat/) has no image upload yet. Needed: encode the upload with
  `phase0/siglip_mlx.py` + `int8_rows`, and a decoder step that adds the projected rows at the 64 placeholder positions
  of the prompt (examples/hybrid_int_decode.tern runs the prompt through its per-row step: the image rows' x0 is
  `embed + lin(F8, FA, proj)` there too; the spec `tern/intref_hybrid_decode.py` likewise), then the client's upload
  button and the API's image field.
- The full stage 1 and stage 2 runs and their evaluation (captioning metrics on val2017, e.g. CIDEr; a VQA set).
- A two-layer projector (LLaVA-1.5's MLP) needs an integer nonlinearity between two `lin`s; checkpoints of a frozen
  run could store only the projector (now each checkpoint has the whole model).
- Features of the encoder's penultimate layer (LLaVA's choice) or more rows per image (all 256, or 2 x 2 pooled at
  a higher resolution) are a builder option away.
