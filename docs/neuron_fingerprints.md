# Neuron-ID fingerprints as a memory index

**Status: small / one model.** The 95M TinyStories integer hybrid only, one seed of the facts set. The result is
negative: on this model, the fingerprints retrieve much worse than BM25 or a small embedding model.

## The idea tested

The idea comes from a social-media post (@icodeagents). Store each memory as a **fingerprint**: the IDs of the most
and least active neurons in a few layers while the model reads it (~320 bytes). Keep the text next to it. When a
prompt arrives, take the same fingerprint during its **prefill**, match it to the stored ones by **overlap of IDs**
(not by cosine of dense vectors), and inject the best memory's text into the context. The post claims this beats
embeddings + RAG: it is smaller, it comes from the model's own representation, and an ID index needs no vectors in
RAM.

## What was built (`scripts/research_fingerprint/`)

- **Model:** `loveofdoing/tern-int-hybrid-95m-tinystories`, the integer hybrid exported to Hugging Face. It is run
  with the repo's own numpy reference (`inthybrid.py`).
- **Hooked prefill (`hooked.py`):** at every token and layer, it records three kinds of neuron:
  - the FFN's code projections x | y (160 per layer, each half l2-normalized as the model does);
  - the triadic pair units x_i·y_j (6400 per layer);
  - the residual stream (768, RMS-normalized).

  These are pooled over the text's tokens as mean, max / min, or last token. Two int64 contractions run in float64
  BLAS. Their sums stay below 2^53, so the logits are bit-exact with `inthybrid.Decoder` (`exact.py` checks it).
  This runs at about 120 tokens/s on 4 CPU cores.
- **Fingerprint (`retrieve.py` `Fingerprinter`):** per selected layer, the top-N and the bottom-N neurons after
  z-scoring each neuron. An ID is `layer_slot * units + unit`, stored as uint16.
  - With N = 20 and 4 layers, that is 160 IDs = **320 bytes**, the post's size.
  - `norm=side` z-scores the queries with statistics of *other* queries, and the memories with the bank's.
- **Matching (`fp_scores`):** IDs shared top-with-top and bottom-with-bottom, each weighted by an idf of
  `log(N / df)`. This is an inverted index over neuron IDs.
- **Baselines:**
  - BM25 on words;
  - all-MiniLM-L6-v2 (384 float32 = 1536 bytes);
  - dense cosine on the same model's z-scored pooled activations.

## Benchmarks

- **stories:** TinyStories validation stories of 80–180 words, cut at the sentence nearest the middle. The memory is
  the first half; the query is the second half (same characters and topic, different text).
  - Configs were chosen on dev (stories 0–199). Results are on test (200–599, a bank of 400).
- **facts:** 20 children × 8 facts in TinyStories style, for example "Lily's favorite food is pancakes."
  - Each fact has a reworded **question** ("What does Lily like to eat the most?") and a **cloze** prompt, which is
    what the model would prefill ("Lily was very hungry, so Mom gave her a big plate of").
  - `norm=side` query statistics are cross-fitted over the two halves of the names.
- **end to end:** prefill the cloze prompt, retrieve the top-1 memory, and prepend its text. Then measure whether the
  model's greedy next token is the answer's first token.

## Choosing the config (dev, 3 × 3 × 3 × 4 grid, `results/sweep_dev.json`)

Best: **code units, mean pooling, `norm=side`, layers 2/5/8/11, idf**, giving dev R@1 0.515. Other findings:

- Max pooling and the pair units are close behind.
- Last-token pooling is the worst.
- `norm=side` matters most. Without it, the stories test R@1 falls from 0.42 to 0.30. Prompts and stored memories sit
  in different regions of activation space, and z-scoring both sides with the bank's statistics leaves that shift in
  every fingerprint.

## Results (held out, `results/final.json`)

R@1 (R@5):

| method | bytes / memory | stories (400) | facts, questions (160) | facts, cloze (160) |
|---|---:|---:|---:|---:|
| BM25 | text only | 0.843 (0.955) | 0.356 (0.625) | 0.250 (0.750) |
| MiniLM-L6 | 1536 | **0.927 (0.980)** | **0.700 (0.950)** | **0.812 (0.981)** |
| fingerprint 5+5 × 4 | 80 | 0.225 (0.458) | 0.075 (0.188) | 0.169 (0.375) |
| fingerprint 10+10 × 4 | 160 | 0.355 (0.555) | 0.119 (0.281) | 0.281 (0.544) |
| **fingerprint 20+20 × 4** | **320** | **0.420 (0.660)** | **0.169 (0.356)** | **0.306 (0.581)** |
| fingerprint 40+40 × 4 | 640 | 0.465 (0.730) | 0.188 (0.388) | 0.281 (0.619) |
| fingerprint 80+80 × 4 | 1280 | 0.438 (0.670) | 0.175 (0.362) | 0.294 (0.537) |
| fingerprint, pair units 20+20 × 4 | 320 | 0.383 (0.580) | 0.163 (0.525) | 0.263 (0.606) |
| fingerprint, residual 20+20 × 4 | 320 | 0.335 (0.552) | 0.113 (0.338) | 0.206 (0.438) |
| dense code, same 4 layers | 2560 | 0.482 (0.725) | 0.225 (0.412) | 0.394 (0.656) |
| dense residual, 12 layers | 36864 | 0.632 (0.850) | 0.237 (0.369) | 0.506 (0.787) |

**Facts, which part of the match was right** (top-1, 320-byte fingerprint):

| query | right child | right kind of fact |
|---|---:|---:|
| questions | 0.58 | 0.30 |
| cloze | 0.53 | 0.58 |

MiniLM gets the right child 1.00 of the time on both.

**Rank fusion on stories** (`results/fusion.json`): adding the fingerprint to the ranking makes both baselines worse.

| ranking | R@1 |
|---|---:|
| BM25 alone | 0.843 |
| BM25 + fingerprint | 0.677 |
| MiniLM alone | 0.927 |
| MiniLM + fingerprint | 0.705 |

**End to end** (cloze, `results/e2e.json`):

| memory injected | retrieval R@1 | answer is the top token | answer log-prob |
|---|---:|---:|---:|
| none | — | 0.000 | −6.32 |
| BM25 | 0.25 | 0.050 | −6.14 |
| fingerprint | 0.31 | 0.125 | −5.54 |
| dense residual | 0.38 | 0.150 | −5.37 |
| MiniLM | 0.81 | 0.350 | −3.31 |
| the right memory | 1.00 | 0.406 | −2.50 |

## Reading

- **The compression works.** 320 bytes of IDs keep most of what the same layers' dense vector retrieves (0.42 vs
  0.48 on stories) at 1/8 of the size. Doubling N to 640 bytes reaches 0.47.
- **The representation is the problem.** This model's activations are poor retrieval features. Even the 36 KB dense
  residual vector is below BM25 on stories. Pooled activations mostly encode the sentence frame (a hungry-kid
  sentence, a fear sentence). They encode much less of which entity the text is about. That is why the right child
  is found only about half the time.
- **The claim does not hold here.** "Better than embeddings + RAG" is false on this model: MiniLM retrieves 2–4×
  better, and the fingerprint adds nothing in fusion.
- **What is untested:** whether a larger, general model's activations carry enough meaning to change this. The post
  presumably used such a model. The next checks are the 114M mix checkpoint (it needs the tern runtime) or an open
  1–8B model.

## Running it

```sh
D=scripts/research_fingerprint
uv run python $D/fetch.py                  # model -> build/hf/..., data/TinyStories-valid.txt (HF_TOKEN: private repo)
uv run python $D/exact.py                  # hooked forward == inthybrid.Decoder, bit for bit
uv run python $D/encode.py facts           # ~2 min on 4 cores
uv run python $D/encode.py stories         # ~12 min; *.npz in build/fingerprint (~600 MB)
uv run --with sentence-transformers python $D/minilm.py
uv run python $D/sweep.py                  # dev config sweep -> results/sweep_dev.json
uv run python $D/final.py                  # held-out tables -> results/final.json
uv run python $D/fusion.py                 # -> results/fusion.json
uv run python $D/e2e.py                    # injection end to end -> results/e2e.json (~3 min)
```

`FP_MODEL`, `FP_VALID` and `FP_WORK` override the paths (`paths.py`). This is Python, not tern: it builds on the HF
repo's numpy reference forward, and the MiniLM baseline needs PyTorch.
