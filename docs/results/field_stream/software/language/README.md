# Frozen next6 request transfer

The existing next6-l8 CPU model encodes each complete request independently.
A pooled 768-component integer feature vector feeds a margin perceptron
trained on 40 short requests. Its serialized Tern graph outputs one of
decline, minimum, maximum, sum or mean. A lexical classifier uses the same
training pairs. Neither readout is authorized to run commands in this test.
The intent benchmark does not measure schema binding or numerical execution.

On Linux, use the pinned browser export described in docs/integer_field.md.
Run from the repository root in the project Python environment.

```sh
gcc -O3 -fPIC -fwrapv -DFIELD_SCALAR -fopenmp -shared scripts/research/field_cpu/stream.c -o /tmp/language.so
OMP_NUM_THREADS=4 python -m scripts.research.field_cpu.language_probe "$model" /tmp/language.so /tmp/language-run
```

The initial splits were fixed in commit 45035af before scoring. The direct
split changes fields. Transfer rephrases the requested operation. After this
first comparison both classifiers receive all 40 labeled transfer requests.
The integer readout is rebuilt from a saved 80-record replay buffer. Two
additional hand-written splits compare both versions on identical inputs.
Reuse keeps much of the phrasing and changes the fields. Novel changes the
wording further. These are development probes, not an independent corpus.
Some prompts admit more than one interpretation. Every label and prediction
is in requests.jsonl. The module writes the equivalent grouped requests.json.

| Split | Lexical | Frozen features | Lexical after feedback | Frozen after feedback |
| --- | ---: | ---: | ---: | ---: |
| Direct | 18/20 | 16/20 | | |
| Transfer | 8/40 | 9/40 | | |
| Reuse | 4/20 | 5/20 | 20/20 | 19/20 |
| Novel | 3/20 | 10/20 | 10/20 | 11/20 |

Each split includes 20% unsupported requests. Declining every request
would score 8/40 on transfer. Requiring both original classifiers to agree
did exactly that. After correction, the frozen-feature model made eight
wrong nonzero suggestions on novel requests, including two unsupported
requests. The lexical classifier made two. The learned head remains an
offline experiment. No changes are made to the model weights or the
persistent field. The program checks byte equality of the field after
feature extraction. Its separate replay file is outside the field budget.

## Earlier layer readouts

The native CPU feature API can return all 13 normalized representations in
one pass or stop after a specified number of blocks. Depth zero uses the
embedding before the first attention projection. Depths 1 through 11 use
the next layer's attention input norm. Depth 12 uses the model's final norm.
These are independent short requests. No tokens are ingested into the field.

```sh
bash scripts/research/field_cpu/build.sh /tmp/layerbin
OMP_NUM_THREADS=4 python -m scripts.research.field_cpu.layer_transfer "$model" /tmp/layerbin/libternfield.so /tmp/layer-run
```

The 50 new examples were fixed in d6eaf7b before evaluation. Training used
80 requests from TRAIN and TRANSFER. Each of eight folds omitted one request
per class from each source. The selection rule maximizes correct out-of-fold
decisions, then minimizes wrong nonzero suggestions, then prefers lower depth.
The selected depth was 2 with 43/80, versus 37/80 for the final layer.
Neither model was tuned on the new examples.

| Readout | Fresh correct | Wrong suggestions | Unsupported accepted |
| --- | ---: | ---: | ---: |
| Lexical | 36/50 | 8 | 3/10 |
| Depth 2 | 30/50 | 19 | 8/10 |
| Depth 12 | 29/50 | 17 | 7/10 |

On one Intel Xeon Platinum 8573C CPU run with four OpenMP threads, median
feature extraction time was 0.91 ms for depth 2 and 6.85 ms for depth 12.
The 90th percentiles were 2.17 and 11.43 ms. Each path was warmed once,
then timed in alternating order on pretokenized requests. These numbers
exclude tokenization, pooling and classification. The scalar and native
builds gave the same fresh predictions. Each early-exit output matched
the corresponding layer in a full forward pass byte for byte. A separate
native test checks all depths before and after ingestion.

The shorter prefix is useful for offline experiments. Its one additional
correct answer does not demonstrate better language understanding, and its
false acceptance rate makes it unsuitable for triggering software actions.
No production routing or default model depth changed.

## When to request clarification

Run after building the native library above.

```sh
OMP_NUM_THREADS=4 python -m scripts.research.field_cpu.clarification_eval "$model" /tmp/layerbin/libternfield.so /tmp/clarify-run
```

The five labels are unsupported, minimum, maximum, sum and mean. TRAIN and
TRANSFER train the lexical and depth-2 readouts. DIRECT, REUSE and NOVEL
supply 60 calibration cases. The 70 evaluation requests were fixed in
b9f08af before scoring. The integer graph adds the ranks of each label
across the two readouts, assigning equal rank to ties. For nominal coverage
p it uses the calibration true-label cost at sorted position ceil(61p),
including all labels whose costs do not exceed that cutoff. A singleton
zero declines, a singleton operation proposes that operation, and empty
or multi-label sets require clarification. The statistical coverage
argument assumes exchangeability, which these deliberately different
splits do not satisfy. Set coverage measures inclusion of the correct
label, not correctness conditional on answering.

Each cell gives proposed operations / incorrect proposals. The 20 direct
and 30 indirect requests include four and six unsupported cases respectively.
Every one of the 20 outside requests is unsupported.

| Policy | Direct | Indirect | Outside |
| --- | ---: | ---: | ---: |
| Lexical | 16 / 0 | 26 / 6 | 12 / 12 |
| Depth 2 | 16 / 1 | 28 / 9 | 20 / 20 |
| Both agree | 15 / 0 | 18 / 1 | 9 / 9 |
| Rank set 80% | 16 / 0 | 23 / 4 | 13 / 13 |
| Rank set 90% | 0 / 0 | 4 / 0 | 7 / 7 |
| Existing table grammar | 14 / 0 | 0 / 0 | 0 / 0 |

The rank-set policies are offline experiments. They consume raw scores
without a language guard. The 90% set included the unsupported label on
only 6/20 outside cases. Model agreement and calibrated scores are
insufficient grounds for executing arbitrary actions.

The separate grounded comparison uses the existing table model with 16
training phrases and the four literal fields rainfall, balance, storage
and latency. It requires a complete question that fits the grammar on an
isolated two-row table. This scores only operation identity. It requested
clarification for 56/70 cases. The JSON-lines table dialogue now reports
available fields and operations for unresolved requests, clearing old
context. A complete structured reply can resume the conversation, e.g.
`{"field":"margin","operation":"mean","category":"clean"}`.
No neural fallback runs on an unclear request.

## External sentence encoder comparison

This optional research baseline uses sentence-transformers/all-MiniLM-L6-v2
(Apache-2.0) revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 from Hugging
Face. Supply model.safetensors and tokenizer.json from that revision. Both
files are hash-checked before use. No weights are included in the repository.
Requires NumPy, SciPy and tokenizers.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.research.field_cpu.sentence_transfer model.safetensors tokenizer.json /tmp/sentence
```

The local implementation runs six floating-point attention blocks, averages
token vectors and maps each example to signed integer features with peak
magnitude 127. Tern fits the same five-class integer head on the same
80 requests as the depth experiment. This evaluates an external representation,
not an upgrade of next6. The 90,868,376-byte weight file and tokenizer are
separate from the field. See sentence.json and sentence.jsonl for all scores.

On the earlier 50 fresh prompts this model scored 40/50, compared with
36/50 lexical and 29/50 full-depth next6. The novel split scored 15/20
versus 10/20 lexical and 11/20 next6. On the indirect split it scored
21/30 versus 22/30 lexical. It wrongly proposed operations for 16 of the
20 outside requests. All splits are development sets at this point.
No model here triggers automatic actions.

### Packed sentence weights

Run the same pinned model through three precisions with a new output directory.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.research.field_cpu.ternary_sentences model.safetensors tokenizer.json /tmp/packed
```

Each matrix uses groups of 64 weights with a shared FP16 scale fitted by
five least-squares updates. Five base-three digits occupy one byte. Biases
and normalization vectors retain FP32. The unused pooler is omitted.
Each experiment refits the integer head on the same 80 examples.

| Trit count per weight | NPZ bytes | Fresh exact / 50 | Novel exact / 20 | Outside accepted / 20 |
|---|---:|---:|---:|---:|
| 1 | 5,392,523 | 31 | 11 | 18 |
| 2 | 9,899,453 | 36 | 17 | 17 |
| 3 | 14,406,380 | 41 | 13 | 16 |

See packed.json for all seven splits. The three-trit score differs from
full precision by one fresh request and drops two novel requests. These
small development sets provide no evidence of a reliable improvement.
The archive excludes the tokenizer, head and field snapshot. The loader
expands matrices into FP32 at startup, so the sizes measure disk storage
only. All results are offline.
