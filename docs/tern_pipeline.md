# The training setup in tern

A training run of the integer ternary model is tern end to end: tokenization, model
initialization, training, evaluation and the checkpoint. Python is only used to check the tern
results against the reference implementations (HF `tokenizers`, phase0/data.py,
tern/intref_init.py).

```sh
# everything: tokenize TinyStories (64 MiB of train by default; train_bytes=0 for all of it),
# initialize the smoke model, train 200 steps (B x T = 8 x 128) with evaluation, save runs/e2e/model_out.npz
mkdir -p runs/e2e
uv run python -m tern.compiler examples/train_tiny_end_to_end.tern --run -- out=runs/e2e steps=200
# only the token files (byte-identical to phase0/data.py's data/train.bin, data/valid.bin)
uv run python -m tern.compiler examples/tokenize.tern --run -- \
    data/tokenizer.json data/TinyStoriesV2-GPT4-train.txt build/train.bin 8
```

| piece | file | replaces |
|---|---|---|
| JSON parser | `tern/std/json.tern` | reading tokenizer.json in Python |
| byte-level BPE tokenizer | `tern/std/bpe.tern`, `tern/std/unicode_classes.tern` | HF `tokenizers` (encode / decode) |
| TinyStories → uint16 tokens | `examples/tinystories.tern`, `examples/tokenize.tern` | `phase0/data.py` `encode_split` |
| training a BPE tokenizer | `examples/bpe_train.tern`, `examples/train_tokenizer.tern` | HF `BpeTrainer` (same tokenizer.json; docs/web_data.md) |
| web text (FineWeb-Edu) → uint16 tokens | the same, driven by `phase0/web_data.py --encoder tern` (docs/web_data.md) | HF `encode_batch` |
| .npz writer | `tern/std/npz.tern` | `np.savez` |
| integer model init | `examples/int_init.tern` | `tern/intref_init.py`, the DSILU table of `tern/intref_bwd.py` |
| trainer | `examples/int_tensor_trainer.tern` (`train()`; `examples/train_int_tensor.tern` is its command line) | the cfg.npy / dsilu.npy files of `phase2/check_train_int.py` |
| the run | `examples/train_tiny_end_to_end.tern` | `phase2/check_train_int.py train` |

`tern/std/` is on the module search path after `TERN_PATH` (`tern/modules.py` `STD_DIR`), so
`import json`, `import bpe`, `import npz` work from any program.

## Standard library additions

Builtins (interpreter `tern/stdlib.py`, compiled `tern/rt_std.c`): `file_size(path)`,
`read_bytes_at(path, offset, count)` (a byte range, for files larger than memory),
`append_bytes(path, v)`, `bytes_str(v)` (ints → str, checked UTF-8 without NUL) and
`str_bytes(s)`. Type annotations and type declarations can name `map[K, V]` and `set[T]` (a record
holding maps: `bpe.Tokenizer`).

**json** (`tern/std/json.tern`): `type Json = JNull | JBool(logic) | JInt(int) | JFloat(float) |
JStr(str) | JArr(list[Json]) | JObj(list[(str, Json)])`; `parse(text)`, `parse_bytes(ints)`,
`read(path)` → `Result[Json, str]` (errors name the byte offset); `get(v, key)`, `as_str`,
`as_int`, `as_float`, `as_bool`, `as_list`, `as_members`, `is_null`; `dump(v)` (compact). Parsing
works on bytes, so it is linear: data/tokenizer.json (552 KB) parses in ~15 ms compiled. Numbers
without fraction / exponent are `JInt` if they fit the 40-trit range, else `JFloat`; `\u0000` is
an error (a str can't hold NUL).

**npz** (`tern/std/npz.tern`): `create(path)`, `add(w, name, itemsize, shape, ints)` (signed
little-endian int8 / 16 / 32 / 64, shape `[]` for a scalar), `close(w)`, `crc32`. Entries are
stored (uncompressed, as `np.savez` and the C `save_imodel` write them) with their CRC-32, computed
in tern with byte-xor tables (tern's `&` / `|` are trit-wise min / max, not bitwise). No zip64.

## Tokenizer (`bpe`)

```
let tok = expect(bpe.load("data/tokenizer.json"), "no tokenizer")
let ids = bpe.encode(tok, "Once upon a time")        # list[int]
bpe.encode_bytes(tok, b, lo, hi, out)                 # bytes b[lo..hi), special tokens split out
bpe.encode_ordinary(tok, b, lo, hi, out)              # no special-token matching
bpe.next_piece(tok, b, i, hi)                         # the pre-tokenizer: end of the piece at i
bpe.splitter()                                        # a Tokenizer with only the character classes
print(bpe.decode(tok, ids))                           # HF decode: specials skipped, lossy UTF-8
```

Loading reads the HF tokenizer.json (BPE model + ByteLevel pre-tokenizer, `add_prefix_space`
false): the vocabulary strings are mapped back through GPT-2's byte ↔ unicode table to bytes, the
merges (`[a, b]` pairs or the older `"a b"` strings) become a map from a pair of ids to (rank,
merged id), and the added tokens (`<|endoftext|>`) are matched before pre-tokenization.

Pre-tokenization implements the GPT-2 regex
`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+` directly on UTF-8
code points: at each position the first alternative that matches wins (contractions are
case-sensitive and matched only at an apostrophe; a single U+0020 space attaches to the following
letter / number / other run; a whitespace run followed by a non-space gives back its last
character, unless it is a single character). The classes come from
`tern/std/unicode_classes.tern`, **generated from HF tokenizers itself**
(`scripts/gen_unicode_classes.py` pre-tokenizes a probe string per code point), so they agree with
its Oniguruma regex and Unicode version: 831 ranges, 141 028 letters, 1 911 numbers, 25 whitespace
characters. BPE then merges each piece's bytes, lowest rank first, all non-overlapping occurrences
of the best pair left to right (equivalent to HF's priority queue); pieces are cached per
tokenizer value (hash of the bytes, verified on lookup).

**Equality.** Token-for-token identical to HF `tokenizers` 0.23 on: the whole validation set
and the **whole training set** — the tern-encoded `valid.bin` (5 414 812 tokens) and `train.bin`
(536 193 451 tokens, 2.2 GB of text) are byte-identical to phase0/data.py's files (`cmp`);
`tests/test_tern_pipeline.py` checks a corpus sample (stories from valid and three places in
train) and tricky strings (contractions, Unicode spaces and numbers, CJK, emoji, combining marks,
long runs, NUL, `\r`) against HF, the first 8 MiB of the validation text against `data/valid.bin`,
and decode(encode(t)) == t.

**TinyStories encoding** (`examples/tinystories.tern`) reproduces phase0/data.py's
`encode_split`: split the text on `<|endoftext|>`, strip each story with Python's `str.strip()`
whitespace (`bpe.py_spaces()`, also generated), skip empty ones, encode, append the
`<|endoftext|>` id, write little-endian uint16. The file is cut into 8 MiB chunks that end at a
separator (chunk k runs from the first separator at or after k·8 MiB to the first one at or after
(k+1)·8 MiB, so chunks tile the text exactly); `workers` tasks each encode every workers-th chunk
with their own tokenizer copy (the cache persists across a worker's chunks) and send the results
on their own channel; the main task appends them in order (`append_bytes`).

**Speed** (compiled, M4 Pro shared with other jobs; noisy): valid (22.5 MB) in 0.3–0.45 s;
the full train set (2.23 GB, 536 M tokens) in 34–38 s with 8–10 workers (59–65 MB/s, ~15 M
tokens/s; one worker ~50 MB/s, 4 workers on 200 MB 161 MB/s). Scaling stops at ~2–3× because
every byte is an int64 in `ints` (8× the text in memory traffic: the 2.2 GB file is ~18 GB of
allocation) and allocation is serialized between tasks. The Python pipeline (phase0/data.py's
loop around HF's Rust `encode_batch`) runs at ~0.9 M tokens/s: 6.5 s for valid, ~10 minutes for
train, so the tern encoder is 10–20× faster end to end.

## Initialization (`examples/int_init.tern`)

`int_init.init_model(path, vocab, dim, n_layers, n_heads, ffn, seed)` ports
tern/intref_init.py: embedding N(0, 0.02) → int8 rows + per-row scale (amax / 127, Q32),
BitLinear N(0, 0.02) (o, down: 0.02 / √(2 n_layers)) → trits clip(round(w / absmean)) + scale
absmean (Q24), gains 65536, shifts / saturation widths per site, and the RoPE and SiLU tables;
`dsilu_table()` is the trainer's SiLU' table. Normal draws use Box–Muller on tern's
`rand_float` (xoshiro256**, `rand_seed(seed)`), so the values are not numpy's, the distribution
is: on the smoke model the trit densities are 0.686–0.694 (numpy init 0.687–0.693), the code
means |·| < 0.02, BitLinear scales within 3 %, embedding std 45.8 vs 45.7 and mean per-row scale
within 0.2 %. The RoPE, SiLU and SiLU' tables are bit-identical to Python's (libm `cos` / `sin`
/ `exp` / `pow`, round half to even). Floats appear only here, offline, as in the Python init.

**Format decision.** The init writes the existing `load_imodel` format (an uncompressed .npz)
with a writer in tern (`tern/std/npz.tern`, zip stored entries + .npy v1 headers + CRC-32), not a
new tern-native format: `load_imodel` (compiled and interpreted), `save_imodel`, `np.load` and
every Python tool (phase2/check_train_int.py, intref) already read it, so nothing else changes.
Arrays are int8 (codes, embedding) and int64 (the rest).

## The end-to-end run

`examples/train_tiny_end_to_end.tern` (arguments `key=value`; see its header): load the
tokenizer, tokenize valid + train into `out/` (reused if present), print a tokenizer round trip,
initialize, build the hyper-parameter vector (tern/intref_trainstep.py HP order) and the DSILU
table in tern, call `int_tensor_trainer.train` (step / eval lines as examples/train_int_tensor.tern; the results below were
measured with the earlier builtin trainer, int_trainer.train, which computed the same integers), save
`model_out.npz` and `state_out.npy`.

**Results** (smoke model: 128 wide, 2 layers, 1.45 M parameters; B × T = 8 × 128, warmup 60,
the trainer's default hyperparameters: lr 1.5e-3, no-lag SR normalizer, gradient clipping, grouped
scales; full TinyStories tokenized in tern; validation = 64 windows of 128 tokens; nats per token):

| init | step 0 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|
| tern (`examples/train_tiny_end_to_end.tern`, everything in tern) | 9.020 | 6.013 | 5.491 | 4.953 | 4.779 |
| numpy (`phase2/check_train_int.py train`, same trainer and batches) | 9.061 | 6.008 | 5.417 | 4.810 | 4.668 |

The batches are identical (the tern-encoded train.bin is byte-identical, same data seed), so the
only difference is the init's random draws: the tern-made init trains stably at the default
learning rate and tracks the numpy one (0.11 nats behind at step 200, one seed each; run-to-run
seed variation was not measured). 200 steps took 230 s on the shared machine. (Before the
trainer's no-lag / clipping fixes, both inits diverged identically at lr 1.5e-3 and lr/4, with
"iqerr8: errors must fit int32".)

## Gaps

- BPE training (learning merges) is not ported; encoding only.
- `\r\n` is not translated as Python's text mode would (TinyStories has no `\r`).
- Tokenization scaling is limited by `ints` being int64 per byte and serialized allocation
  between tasks (a byte-vector type, or reading into a reused buffer, would help).
