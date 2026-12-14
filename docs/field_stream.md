# Streaming the public next6-l8 checkpoint on a four-core CPU

See [indexed retrieval and incremental ingestion](field_index.md) for the accelerated reader.

This opt-in research runner tests a specific long-context task. Given a named
location, can next6-l8 generate a five-digit value written much earlier? The
runner processes every input token through all 12 transformer layers. It also
keeps a searchable token archive on disk. The **attention read is bounded to
169 positions**. Exact matches here measure the complete archive-assisted
system. They cannot establish dense four-million-position attention, general
long-document understanding or the paper's RULER results.

## Results on next6-l8 step 03973

Every token in this run passed through all 12 layers, in order, once for
ingestion. The decoder took 54 minutes 12 seconds to ingest 4,000,000 tokens
and 57 minutes 29 seconds to reach 4,194,304, averaging 1,216 tokens/s overall.
These wall times include writing checkpoints and some competing CPU work.
The first record, at token 128, was answered correctly at both final depths.

The table gives exact answers for the standard question. Automatic search
selected the right record in every case. The model made one digit error at
4,000,000, generating 22226 for 22286 at input position 8031.

| Tokens ingested | Field + search | Field alone | Wrong record | Archive alone |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 4/4 | 0/4 | 0/4 | 4/4 |
| 131,072 | 8/8 | 0/8 | 0/8 | 8/8 |
| 1,048,576 | 16/16 | 0/16 | 0/16 | 16/16 |
| 2,097,152 | 22/22 | 0/22 | 0/22 | 22/22 |
| 4,000,000 | 31/32 | 0/32 | 0/32 | 32/32 |
| 4,194,304 | 32/32 | 0/32 | 0/32 | 32/32 |

A shorter question revealed a retrieval failure. Longest-match search
often preferred generic text in repository source code. An exploratory
inverse-trigram-frequency rule found 0/32 target records at 4,000,000.
Weighting **individual tokens** instead recovered every target. This
optional rule makes a first pass to count occurrences of each query token
and a second pass to score each shared phrase by the sum of floor(2^32 /
frequency) over its tokens. Both passes stop at the checkpoint. We developed
the rule after seeing the short-question misses. The results below are
tuning results on the same 32 questions.

| Short question | Search | Matched | Field + search | Archive alone |
| ---: | --- | ---: | ---: | ---: |
| 4,000,000 | Longest | 5/32 | 4/32 | 3/32 |
| 4,000,000 | Weighted | 32/32 | 29/32 | 23/32 |
| 4,194,304 | Longest | 5/32 | 4/32 | 3/32 |
| 4,194,304 | Weighted | 32/32 | 27/32 | 23/32 |

The field-alone and wrong-record controls scored zero on every short run.
**The archive is essential to these results.** On the standard task the
archive alone suffices. The short-question improvement with a field warrants
a new held-out test before drawing a broader conclusion.

- [Audited metrics, input hashes and snapshot hashes](results/field_stream/metrics.json)
- [Locations, answer keys and model outputs](results/field_stream/answers.jsonl)
- [Ingestion progress and cumulative hashes](results/field_stream/ingest.jsonl)

## What changed from the first prototype

[The unbatched experiment](integer_field.md) recalculates rotations across
the window after every overflow. It is useful for checking Tern against
NumPy. The streaming experiment uses a different budget and algorithm,
with integer weights from the same public browser export. Both leave ordinary
decoding untouched.

- `scripts/research/field_cpu/stream.c` uses the project's
  `space/web/decoder.c` for weights, arithmetic primitives, reference checks
  and greedy sampling. It packs int8 weights into AVX-512 VNNI strips.
  Eight input rows share each 32-output tile. The pair-code layer uses
  int16 products with int32 accumulators. Even its largest possible absolute
  sum is bounded by 6400 × 2025 × 127, below 2^31. A prefill block computes
  all transformer layers and skips the vocabulary readout.
- Each block reads an immutable prefix followed by up to 128 causal positions.
  After the first block, global heads see one anchor, eight centroid slots
  and the last 32 raw rows. Local heads skip the eight slots. This deliberately
  shortens the model's 512-token local windows. Keys rotate and quantize after
  placement in the bounded frame. All heads in a layer share the assignment.
- The first block seeds the slots with rows 1 through 8. Each outgoing row
  chooses a slot by squared distance on 16 evenly spaced pre-rotation key
  components. Full-width int64 key/value sums and counts update the signed
  means once per block. There is no mass bias on this path. The final 32 rows
  remain exact in pre-rotation coordinates. Each layer accounts for every
  position as one anchor, 32 recent rows and N − 33 compressed rows.
- `reader.tern` invokes the same native kernel through the Tern FFI.
  `pilot.py` drives it directly for long runs so it can checkpoint and log
  hashes. The reader can independently ingest the same int32 file via
  `ingest`. Query evaluation always uses the compiled Tern program.
- The archive is every original token ID in order. For each question the
  reader finds the longest shared contiguous sequence of at least three
  token IDs. Ties favor the latest occurrence. It scans 16,384 IDs per page
  with overlap, bounded by the selected snapshot. It reads a 48-token span
  starting 12 positions before the match where available. The model reads
  this text before the question and greedily generates six tokens, feeding
  each prediction back. Reads leave the saved field unchanged. Storage and
  worst-case query time grow with stream length.
- This is a lexical retrieval implementation. The paper's proprietary
  selection policy is unavailable. There is no semantic index, fact parser,
  target-position argument or answer lookup in the query process.

## Protocol

A pinned Git tree supplies Markdown, Python and Tern source in seeded order.
The tokenizer runs on each file. Files larger than 250,000 bytes are skipped.
We overwrite fixed spans with 32 named records. The records combine eight
names and four geographical suffixes to produce distractors. Each states
the same randomly sampled five-digit number twice. The first starts at
position 128 and the last at 3,960,000. No checkpoint is fine-tuned.
This deliberately simple synthetic test uses distinctive repeated phrases.
The same probes recur at increasing depths, so the checkpoints are correlated.

Only questions for complete records are scored. The question file contains
no digits. The scorer keeps the expected answers and locations separate
from the model. It checks both record selection and exact decoded answers,
with surrounding whitespace stripped. Controls use the same questions and
weights.

| Mode | History | Evidence given to the model |
| --- | --- | --- |
| auto | field | automatically selected span |
| none | field | no span |
| wrong | field | span selected by the previous question, wrapping around |
| archive | empty | automatically selected span |

The standard question repeats the record's subject before the answer.
A second question form at 4,000,000 uses the location once and ends with
“Answer: The passkey is”. It tests sensitivity to wording. Both forms retain
lexical overlap. These checks cover neither multi-hop reasoning nor a
complete long-context benchmark.

## Memory and correctness

The saved field is 4,203,272 bytes. Its header holds one int64 count.
Each of 12 layers holds 41 × 1536 int32 activations, 8 × 1536 int64 sums and
eight int64 counts. At 4,000,000 tokens the archive uses 16,000,000 bytes on
disk. At 4,194,304 it uses 16,777,216 bytes. Only the current scan pages and
selected span are needed during retrieval. The disk source, saved snapshots,
model, packed weights, decoder allocations and temporary activations are
separate. The field size alone is **not total process memory**. On this four-core
Linux Xeon 8573C instance, /proc reported 295,716 KiB resident during
ingestion at 3,637,248 tokens (about 303 MB) and 410,504 KiB peak up to
that point (about 420 MB).

The benchmark compares every final residual component for blocks of 1, 17
and 128 positions with the unbatched browser model. The tests also check a
block following compression against the same decoder with a reconstructed
prefix and equivalent masks. Tests cover page boundaries, tied matches,
truncation, query isolation and split-run replay. The audit compares the
archive byte by byte with the input up to each checkpoint, verifies the
per-layer mass and centroid arithmetic, and checks every reported score.
The compiled Tern replay reproduced the first 32,768-token snapshot byte
for byte. We also compared all final residual components for a fresh 128-row
block at the 4,000,000 and 4,194,304 snapshots with the unbatched reference
under the same prefix and masks. Both matched.

## Reproduce

Use a Linux x86-64 host with GCC, OpenMP and AVX-512 VNNI, plus the Tern
compiler prerequisites in [Linux](linux.md), Python 3.11+, NumPy and tokenizers.
The benchmark compiles for the host CPU. Use only trusted local checkpoints
and shared libraries. The archive and snapshots contain private input data.
Keep them outside the checkout. Allocate at least 1 GB of free disk space.

Run from the repository root in the activated Python environment. Set MODEL
to a local directory containing the seven pinned gzip files listed in
[the first pilot](integer_field.md#reproduce). The Python entry points verify
their hashes. The input generator needs the Git commit named in `pilot.REV`
in the local object store. Fetch it if using a shallow checkout.

```sh
export BIN=/tmp/field-bin RUN=/tmp/field-pilot
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
bash scripts/research/field_cpu/build.sh "$BIN"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m scripts.research.field_cpu.pilot prepare "$MODEL" "$RUN"
python -m scripts.research.field_cpu.pilot ingest "$MODEL" "$RUN" \
    --library "$BIN/libternfield.so" | tee "$RUN/ingest.log"
for n in 32768 131072 1048576 2097152 4000000 4194304; do
    python -m scripts.research.field_cpu.evaluate "$MODEL" "$RUN" "$BIN/reader" "$n"
done
for n in 4000000 4194304; do
    python -m scripts.research.field_cpu.evaluate "$MODEL" "$RUN" "$BIN/reader" "$n" --short
    python -m scripts.research.field_cpu.evaluate "$MODEL" "$RUN" "$BIN/reader" "$n" --short --weighted
done
python -m scripts.research.field_cpu.audit "$RUN"
python -m scripts.research.field_cpu.report "$RUN" "$RUN/report"
diff docs/results/field_stream/metrics.json "$RUN/report/metrics.json"
diff docs/results/field_stream/answers.jsonl "$RUN/report/answers.jsonl"
TERN_REAL_CKPT=1 TERN_FIELD_MODEL="$MODEL" python -m pytest -n0 -q tests/test_field_stream.py
```

Preparation creates a fresh directory. Ingestion resumes from
`latest.state` if interrupted and checks the saved archive prefix first.
It checkpoints every 32,768 positions or at the next milestone, whichever
comes first. Do not run concurrent writers. The raw binary snapshots are
specific to this model and struct layout. Evaluation creates a verified
`model.bin`, the tokenized query files and per-question JSON. For example,
to replay the first 32K entirely through the compiled Tern driver and compare
the result with the Python-driven native kernel:

```sh
"$BIN/reader" "$RUN/model.bin" "$RUN/replay.state" "$RUN/input.i32" ingest 32768
cmp "$RUN/replay.state" "$RUN/32768.state"
```
