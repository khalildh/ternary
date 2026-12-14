# Training with a four-million-token history

See [continual readout training](field_continual.md) for sequential updates, corrections and retention tests.

The [stream pilot](field_stream.md) provides the input and the frozen next6-l8
weights. Three experiments use that history differently. Only the first reads
from a fixed-size snapshot at inference. The other two require a token archive
and an offline search index. [Results](results/field_stream/training.json)

## Which memories should survive?

Starting from the 4,000,000-token state, we ingested another 32,768 tokens
through all layers. The continuation introduced 24 single mentions with
new names and five-digit numbers. Each reader answered the same questions
from 2,040 retained spans in a 4,203,272-byte snapshot, using the
[protected KV reader](field_introgression.md).

| Admission policy | Old repeated | New single passkeys | New single access codes |
|---|---:|---:|---:|
| Nearby repetition | 32/32 | 0/12 | 0/12 |
| Trained selector | 31/32 | 12/12 | 12/12 |
| Half of each | 32/32 | 12/12 | 12/12 |

The integer ranker learned token weights from synthetic facts paired with
hard negative spans in each 8,192-token block of the original 4M. The
averaged perceptron made 33 updates and retained 627 nonzero weights.
Training phrases included “secret passkey”, “entry code” and “reference
number”. The old records occur in the training background. Only the fresh
suffix tests unseen records. Questions share wording with the evidence.
These results leave single mentions millions of tokens in the past untested.

Admission rescans the input, scores 32-token windows every four tokens,
emphasizes their center and rejects overlapping learned windows. The hybrid
takes the union of up to 1,020 spans per policy. Training, selection scratch,
weights and the archive are separate from the snapshot byte count.

## Should the model copy a previous continuation?

At every 2,048th token of the original 4,194,304-token input, frozen
next6-l8 predicts from 16 local tokens with no field state. For the same
prefix, retrieve the oldest and newest prior matches to its last three
tokens at least 1,024 positions back. Prefer the longer suffix match up to
16 tokens, breaking ties by recency. Retrieval uses only prior evidence.
The offline index prefilters keys for the requested positions.

Train an integer perceptron on the first 1,536 predictions to choose
between the model and the historical continuation using agreement, count,
distance and match length. Freeze for the final 512 predictions. The
separate all-data refit has no held-out score.

| Prediction rule | Correct / 512 |
|---|---:|
| Local model | 168 |
| Copy whenever available | 192 |
| Copy at eight matching tokens | 182 |
| Learned decision | 205 |

There were 306 retrieval hits and 84 learned overrides. The most distant
selected candidate was 3,935,970 tokens away. The 7.2 percentage point
gain applies to sparse samples of this repository corpus with a short
local baseline. It does not establish gains over a longer local context.

## How to train next6 itself

For each block of 64 targets, use the same causal search on the preceding
16 tokens. Supply 48 older tokens (16 before the historical continuation
and 32 from it), then the 16 local tokens and 64 targets. On misses use
64 local tokens. Mask the first 64 positions and the next row boundary.
Each gradient spans one 128-token example. Historical text is re-encoded
and gradients do not propagate back through the original stream.

The default chronological split at 3,145,728 gives 49,151 training rows and
16,384 validation rows. The first 64 tokens seed the history. Every later
token is a target once. In 6,800 rows the donor is at least a million
positions back. The maximum distance is 4,176,858 in validation.

Use seq=128 and starts=DATA/train.starts.npy to preserve alignment.
One full training pass at batch=1 uses tokens=6291328, including masked
inputs. Use eval_tokens=2097152 for the full validation split. This corpus
was built and checked in full. Only the sampled runs below were trained.

### Matched LoRA pilot

A separate experiment reserves the final 65,536 tokens, divides the earlier
rows into 16 chronological bands and picks the most distant donor per band.
The largest gap was **4,122,301 tokens** (target 4,123,520, donor continuation
1,219). Both arms start from the same reconstructed public weights with
fresh optimizers, 48 rank-four adapters and 609,792 trainable parameters.
They see identical local suffixes and targets. The control replaces the
first 48 tokens with contiguous local text. Both validate on the same
first 16 retrieval hits after the cutoff.

| Training inputs | Validation loss in nats per target |
|---|---:|
| Local | 4.11800 |
| Retrieved | 4.11339 |

Each arm took 16 steps with 1,024 supervised tokens. The difference is too
small to infer an advantage on this one validation slice. The replay run
also logged ten saturation events at step 16. A larger run should compare
multiple seeds, local-only validation and shuffled donors. The experiment
demonstrates a working gradient update with remote evidence. The index is
external and the weights are reconstructed from the public inference export,
with no original optimizer state.

## Reproduce on Linux

Use MODEL, RUN and BIN from the [protected reader](field_introgression.md).
Use fresh output paths. The checkpoint conversion below requires the pinned
web files in MODEL.

```sh
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PKG=scripts.research.field_cpu
python -m "$PKG.memory_train" extend "$MODEL" "$BIN/libternfield.so" "$RUN" /tmp/extension
python -m "$PKG.memory_train" trial "$MODEL" "$RUN/model.bin" "$BIN/protected" /tmp/extension /tmp/ranked
python -m "$PKG.copy_train" "$MODEL" "$BIN/libternfield.so" "$RUN/input.i32" /tmp/gate.json
python -m "$PKG.replay_data" "$RUN/input.i32" /tmp/longsft
python -c 'from pathlib import Path; import sys; from scripts.research.field_next6 import unpack; unpack(Path(sys.argv[1]), Path("/tmp/fieldbase"))' "$MODEL"
TERN_DEVICE=cpu TERN_NO_GPU=1 python -m tern.compiler examples/hybrid_int_train.tern -o /tmp/trainfield
python -m "$PKG.replay_trial" /tmp/trainfield /tmp/fieldbase/step "$RUN/input.i32" /tmp/compare
```

For a full pass on the default split, the corresponding command is

```sh
TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=4 /tmp/trainfield train /tmp/full-run \
  from=/tmp/fieldbase/step lora=4 batch=1 seq=128 tokens=6291328 \
  data=/tmp/longsft starts=/tmp/longsft/train.starts.npy eval_tokens=2097152 \
  ckpt_every=49151
```
