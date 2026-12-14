# Continual learning with bounded replay on next6

See [the agent experiment](field_agent.md) for learning tool choices from verified outcomes.

A frozen next6-l8 encodes short text. A small integer linear classifier learns
from explicit, labeled updates. A stable record ID lets a later correction
replace an old label. The feature buffer persists between updates. A compiled
Tern reader uses only the base export and the learned classifier at inference.

This is a closed-set experiment. It always picks a class for each output,
including on unknown inputs. Use a separate head for each task. The base
decoder and its ordinary generation behavior stay unchanged. These trials
use independent short inputs and give no evidence of continual learning
across a four-million-token conversation.

## What survived the updates?

[Full results](results/field_stream/continual.json) include each intermediate
stage, the sequential control and all seeds. Each replay checkpoint was
saved, restored and checked for exact weight equality after each stage.

### New classes

We introduced Python, Markdown and Tern in that order, 48 training files
per stage, with a disjoint 48 test files per class. Each input is a distinct
48-token interior excerpt from a file at the pinned stream revision. No path
is supplied. The files are held out from head training. Overlap with base
pretraining is unknown.

| Final correct on unseen files | Python | Markdown | Tern | Total |
|---|---:|---:|---:|---:|
| Sequential weight updates | 30 | 29 | 42 | 101/144 |
| Refit on latest 48 | 0 | 0 | 48 | 48/144 |
| Refit on 48 balanced slots | 40 | 46 | 29 | 115/144 |
| Refit on all 144 | 37 | 42 | 38 | 117/144 |

Balanced replay retained more of the earlier classes and lost accuracy
on the newest one relative to sequential updates. Its checkpoint was
38,326 bytes. This is one class order and sample. The sequential arm
keeps the original feature center and continues its weights. Replay arms
recompute the center and refit, so the comparison also changes optimization.

### Correcting facts

We added 24 synthetic place and five-digit associations at each of four
stages, then replaced 16 labels spanning all batches. The input contains
only the question. Five classifiers predict one digit each. A match requires
all five correct. Across three random label assignments, replay on 96 slots
learned each batch and retained all earlier original prompts. After correction
it recovered 16/16 changed and 80/80 unchanged answers in every seed.
Sequential updates learned the corrections but kept only 2, 0 and 1 of
the other 80 answers. These measure training prompt recall.

**Rewording failed.** After corrections, both unseen phrasings scored 0/96
in every seed with one training template. Training with three templates
still scored zero on both phrasings and reduced original prompt accuracy
to 25, 28 and 14 of 96. The 128-epoch budget gave no guarantee of fitting
the larger dataset. These exploratory runs used permissive updates.

A structured control extracts the unique pair of adjacent title-case words.
We verified that all templates map to the same name and reused the resulting
feature for every wording. This recovered 94, 96 and 96 names out of 96.
It assumes the caller supplies the same key and a single relation.
This is an input normalization control, with no semantic paraphrase test.

## Training and deployment

Each token's final normalized residual is quantized to int8. Sum the rows
and scale by the largest absolute component to get a 768-byte feature.
The multiclass margin perceptron caches pairwise dot products during training,
then folds its updates into integer weights. Training scratch includes an
int64 matrix quadratic in retained examples. The 96-fact replay file was
76,006 bytes. The independent exported head was 307,744 bytes. These are
additional to the base model and separate from the field snapshot.

Use trusted updates, a single writer and the pinned MODEL, RUN and BIN paths
from the [stream](field_stream.md) and [protected reader](field_introgression.md).
Keep the same encoder, tokenizer and feature code for the lifetime of a buffer.
The replay file includes labels and derived features and should be protected
like the input. Replacing an ID does not erase older exported files.

```sh
bash scripts/research/field_cpu/build.sh "$BIN"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PKG=scripts.research.field_cpu
LIB="$BIN/libternfield.so"
cat > batch.jsonl <<'JSON'
{"id":1,"text":"Cedar Hill","labels":[1,2,3,4,5]}
{"id":2,"text":"Maple Bay","labels":[2,4,6,8,0]}
JSON
python -m "$PKG.learn" update "$MODEL" "$LIB" memory.npz batch.jsonl --capacity 96 --classes 10 --strict
echo '{"id":1,"text":"Cedar Hill","labels":[9,9,7,7,6]}' > correction.jsonl
python -m "$PKG.learn" update "$MODEL" "$LIB" memory.npz correction.jsonl --capacity 96 --classes 10 --strict
python -m "$PKG.learn" export memory.npz head.npy
python - "$MODEL" > queries.txt <<'PY'
import sys
from pathlib import Path
from scripts.research.field_cpu.pilot import encode, tokenizer
tok = tokenizer(Path(sys.argv[1]))
for name in ("Cedar Hill", "Maple Bay"):
    print(",".join(map(str, encode(tok, name))))
PY
"$BIN/continual" "$RUN/model.bin" head.npy queries.txt
```

Expected outputs are `9,9,7,7,6` and `2,4,6,8,0`. Export again after each
accepted update. Strict mode rejects eviction or any incorrect retained
answer before replacing the checkpoint. It cannot guarantee accuracy on
unseen text. Without strict mode the oldest record is evicted at capacity.
For a single output, `--balanced` evicts the oldest member of a largest
class instead. Use 1 to 64 tokens per input and zero-based labels.

## Reproduce the trials

```sh
python -m "$PKG.continual_trial" prepare "$MODEL" "$LIB" features.npz
python -m "$PKG.continual_trial" evaluate features.npz results
TERN_REAL_CKPT=1 TERN_FIELD_MODEL="$MODEL" TERN_CONTINUAL_BIN="$BIN" TERN_PROTECTED_BIN="$BIN" \
  python -m pytest -n0 -q tests/test_field_continual.py tests/test_field_training.py \
  tests/test_introgression.py tests/test_field_stream.py
```
