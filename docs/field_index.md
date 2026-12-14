# Indexed memory for next6-l8

This is an optional reader for the [streaming experiment](field_stream.md).
It supports two ways to ingest a document collection. Both keep exact token
IDs on disk and use automatic lexical search.

| Mode | Before the first query | During each query |
| --- | --- | --- |
| Fast | Tokenize and index the documents | Run next6 on the selected span and question |
| Deep | Also run the stream through all 12 layers and save the field | Include the recurrent field as well as the selected span and question |

**Fast ingestion does not run the transformer over the entire collection.**
It can answer while deep ingestion catches up. The two modes have different
accuracy on the short questions. Neither is a test of dense 4M attention.

## Try a document collection

Build the reader using the compiler and pinned tokenizer described in
[field_stream.md](field_stream.md). Set MODEL to the directory of gzip
files, BIN to the native build directory and RUN to a new private run
directory outside the checkout. The following commands run from the repository
root. Use one writer at a time and only trusted local files.

```sh
mkdir -p "$RUN"
bash scripts/research/field_cpu/build.sh "$BIN"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
LIB="$BIN/libternfield.so"
python -m scripts.research.field_cpu.index "$RUN/books.tfi" --model "$MODEL" \
    --workers 4 docs/integer_hybrid.md docs/long_context.md
python -m scripts.research.field_cpu.index "$RUN/books.tfi" --append --model "$MODEL" docs/chat.md
```

For answering, use the pilot's verified model.bin, or reconstruct it once
from the pinned export in a fresh directory.

```sh
python - "$MODEL" "$RUN/model.bin" <<'PY'
from pathlib import Path
import sys
from scripts.research.field_cpu.pilot import MODEL, checked
parts = (Path(sys.argv[1]) / f"model.{i:03}.gz" for i in range(6))
data = checked(b"".join(p.read_bytes() for p in parts), MODEL)
with open(sys.argv[2], "xb") as dst:
    dst.write(data)
PY
python -m scripts.research.field_cpu.ask "$MODEL" "$RUN/model.bin" "$BIN/reader" \
    "$RUN/books.tfi" "The d768 hybrid trains on" --tokens 8
```

The output includes the matching position and greedy continuation. A match
of -1 means no shared trigram. The model can still generate a continuation
without evidence. Questions must fit 3–64 tokens. This research driver
generates 1–16 tokens and defaults to inverse-frequency scoring. Use
`--longest` for the original longest phrase rule.

For deep ingestion, run the following after the initial build and again
after each append. Specify the checkpoint printed by the command when
asking a question with `--checkpoint "$RUN/deep/field-1.state"` (the slot
alternates, so use the current filename).

```sh
python -m scripts.research.field_cpu.deepen "$MODEL" "$LIB" "$RUN/books.tfi" "$RUN/deep"
```

The updater verifies the previous token prefix and state hashes before
processing new blocks. It writes a state file then atomically replaces
the manifest, alternating two files. The model never has to reprocess a
committed block. Hashing the old prefix still costs a sequential read.
Fewer than 128 pending tokens remain visible only to fast mode until the
next complete block. A fresh collection shorter than a block has no
checkpoint yet. Keep each archive paired with its own deep directory.
Raw reader calls can check the snapshot length but cannot authenticate
its source. Use separate directories for each model and block size.

## Implementation and costs

- Independent UTF-8 files tokenize in parallel and join in command-line
  order with two newlines added per file. Pass raw little-endian int32
  files without `--model`. The reader treats the collection as one stream.
  Matches and returned text can cross document boundaries.
- A TERNIDX1 file contains independent segments. Each stores a uint32
  count, token IDs, 177,148 cumulative offsets and sorted positions for
  each token. Appending copies the existing segments into a temporary
  file and indexes only new tokens. This takes extra disk space during
  publication and copying costs grow with the archive. Batch small updates
  since each segment has about 709 KB of offsets.
- The C reader maps the index read-only. For each question trigram the
  rarest member supplies candidate positions. Full phrase verification,
  scoring and latest-position tie breaking follow the scan. Binary searches
  exclude future postings even when one index serves earlier checkpoints.
  Very common phrases can still have many candidates. The OS may cache
  mapped pages in RAM. All tokens and activations are sensitive.
- The decoder stores each layer's rotated keys and values for the current
  question. Only the newest generated token needs another forward step.
  Starting another question drops the cached prefix. The CPU path computes
  signed attention dots on levels −4 through 4 with VNNI and assigns outgoing keys to
  wells while preparing the attention cache. The first block seeds the
  wells separately.
- `FIELD_BLOCK=256` at build time selects an experimental larger prefill
  block. It changes the attention geometry and the snapshot contents.
  Keep the 128 default for the original benchmark. The 256 trial did
  not show a consistent throughput advantage.

## Apple Silicon

On macOS the same build script uses Xcode's Metal tools and creates
`libternfield.dylib` with an adjacent `products.metallib`. Set LIB to the
dylib path. The experimental shader uses exact integer matrix products
for batches of 16 or more rows. The CPU handles small steps, attention,
normalization and field updates. The synchronous bridge can incur substantial
dispatch and copy overhead. No Apple GPU was available in the Linux test
environment, so this backend is unverified. Run this gate before benchmarking.

```sh
python -m scripts.research.field_cpu.check_backend "$MODEL" "$LIB"
```

The check compares every residual component against the browser CPU reference
on row counts 1, 15, 16, 17 and a full block with and without a prefix.
For 128-token blocks the expected two-block snapshot SHA-256 is
`3c53c9294d940ca7ab4fa9fed7f714369aed9f6e6686d8bf97b4bef142b79af6`.

## Pilot results

Measured on the same four-core Linux cloud machine using the pinned next6
export and the [previous pilot's inputs](field_stream.md). These are timings
on an experimental workload. File system cache and CPU contention affect them.

- Building a fresh index from 4,194,304 **already tokenized** IDs took 0.882 s
  inside the CLI. The self-contained file is 34,263,036 bytes, including the
  original 16,777,216 bytes of IDs. This cost excludes tokenization and model
  inference. A separate UTF-8 smoke test indexed two documents and appended
  a third, reaching 80,614 tokens.
- At every tested prefix (32,768 through 4,194,304), indexed positions
  matched the scan. On the largest prefix, the median time for 32 standard
  searches was 377.105 ms scanning versus 0.936 ms indexed. Weighted short
  queries took 764.219 ms versus 0.983 ms. These are search-only measurements
  over three passes with the library and files already open for indexed reads.
- The standard 32-question run with a field took 2.995 seconds including
  loading the model, searching and generating six tokens per question.
  A separate before/after test with the same index measured 12.505 seconds
  recomputing the prompt for each token versus 2.976 seconds reusing keys
  and values. The output IDs and positions were identical.
- Both modes exactly reproduced all prior greedy answers on both question
  forms. On the standard questions both scored 32/32. On the tuned short
  questions the fast reader scored 23/32 and the field reader 27/32.
  This optimization preserves existing retrieval behavior, including errors.
- The default 128-token CPU path processed the first 8,192 tokens at 1,408
  and 1,473 tokens/s versus 1,129 and 1,491 on the earlier kernel. Both
  produced identical snapshots. The ranges overlap. There is no established
  sustained deep-ingestion speedup. Larger 256-token blocks change the
  field and did not consistently improve the smaller 4,096-token trial.
- Resuming the saved 4,000,000-token field and ingesting the final 194,304
  tokens reproduced the 4,194,304-token state byte for byte. A separate
  check of the fused assignment path reproduced the 32,768-token snapshot.
  The original full run remains the source of the earlier checkpoints.

[Recorded timings](results/field_stream/indexed.json) include the input
and final snapshot digests. To repeat after running the original pilot,
set RUN to that pilot directory and use a fresh index path.

```sh
export OMP_NUM_THREADS=4
python -m scripts.research.field_cpu.index "$RUN/all.tfi" "$RUN/archive.i32"
python -m scripts.research.field_cpu.bench_index "$LIB" "$RUN" "$RUN/all.tfi"
python -m scripts.research.field_cpu.bench_reader "$MODEL" "$RUN" "$BIN/reader" "$RUN/all.tfi"
TERN_REAL_CKPT=1 TERN_FIELD_MODEL="$MODEL" python -m pytest -n0 -q tests/test_field_stream.py
```
