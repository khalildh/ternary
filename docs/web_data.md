# Training corpora: TinyStories and web text

TinyStories (`phase0/data.py`) is a corpus of simple children's stories: a small model learns grammar and narrative
from it quickly, which makes it good for comparing architectures, but it has no facts, code, reasoning or dialogue.
Small open chat models pretrain on filtered web text instead and then fine-tune on conversations:

| model | pretraining | conversations |
|---|---|---|
| SmolLM2 / SmolLM3 (Hugging Face) | FineWeb-Edu and DCLM about 50/50, plus code (Stack v2) and math (FineMath) | SmolTalk |
| OLMo 3 (AllenAI) | Dolma 3 (6T tokens, mostly Common Crawl filtered with DCLM's tools) | AllenAI's post-training sets |
| nanochat (Karpathy) | FineWeb-Edu (a 100B-token shuffle, ~11B tokens used) | SmolTalk, MMLU, GSM8K |

`phase0/web_data.py` prepares FineWeb-Edu the way nanochat uses it, for every trainer here; `phase0/chat_data.py` and
`phase0/finetune_chat.py` (docs/chat.md) do the conversation step.

## Corpora

A corpus is a directory holding `tokenizer.json` (byte-level BPE, `<|endoftext|>` = id 0: the separator between
documents and the chat harness's BOS), `train.bin` and `valid.bin` (uint16 token ids; above 65536 tokens up to 3^11
trit11, 5 ids packed in 11 bytes, and uint32 above, which the directory's `meta.json` records as its `"dtype"`
(an existing directory keeps the format it names): `ternary/corpus.py` `token_format` / `read_tokens` /
`write_tokens`, `tern/std/tokfile.tern`; `--vocab-size` up to 2^20 with `--encoder python`, the tern encoder writes
uint16 only).
TinyStories is `data/` itself; the others are `data/<name>/`.

```sh
uv run --with pyarrow python -m phase0.web_data fineweb-edu --tokens 300M --vocab-size 32768
```

- **Source**: `karpathy/fineweb-edu-100b-shuffle`, FineWeb-Edu shuffled into 1823 parquet shards of ~95 MB. Training
  text comes from shards 0, 1, ... until `--tokens`; validation text (`--valid-tokens`, 4M) from the last shard, 1822.
  Shards are downloaded once to `data/fineweb-edu/raw/` (`--keep-raw 0` deletes each one once encoded).
- **Tokenizer**: trained on the first `--tokenizer-bytes` (200 MB) of training text, or reused with `--tokenizer
  path/tokenizer.json` (to compare corpora on one vocabulary). 32768 tokens by default. The embedding is
  `vocab × dim`, so for very small models `--vocab-size 16384` keeps it from dominating the parameter count.
- **Training the tokenizer is tern** (`--encoder tern`): `examples/train_tokenizer.tern` (`examples/bpe_train.tern`)
  is HF's `BpeTrainer` (tokenizers 0.23) step for step: the same word counts (the GPT-2 pre-tokenizer of
  `bpe.tern`, `bpe.next_piece`), the same alphabet order, the same lazy merge queue (highest count first, ties to
  the smaller pair of ids, each entry carrying the words where its pair formed), the same `Word::merge`. So it
  writes the same `tokenizer.json` (compact instead of indented): checked in tests (overlapping pairs, Unicode,
  whitespace runs, a vocabulary the text can't fill, interpreter = compiled) and on the real corpus (200 MB, 32768
  tokens: all 32511 merges equal). It takes 3.3 s on 200 MB with 8 workers counting words (HF: 5.5 s on the same
  documents), 1.6 GB peak.
- **Encoding is tern** too: Python reads the parquet shards and writes
  the documents as text pieces (256 MB, each document followed by `<|endoftext|>`), which the compiled
  `examples/tokenize.tern` (`examples/tinystories.tern`, `tern/std/bpe.tern`; built to `build/tokenize` on first
  use) encodes on all cores. Its tokens are HF's, byte for byte (`tests/test_web_data.py`; checked on the real
  corpus: a 20M-token train prefix and all of valid.bin), and it is about twice as fast as HF's multithreaded
  `encode_batch` (43 MB of FineWeb-Edu text: 0.52 s vs 1.1 s, 85 MB/s). `--encoder python` uses HF `tokenizers`.
- Documents are stripped, and a literal `<|endoftext|>` inside one becomes a space (`web_data.doc`), so both
  encoders see the same documents.
- `data/fineweb-edu/meta.json` records the shards, token counts and encoder.
- Cost, measured: with the shards downloaded, the whole preparation of 300M training tokens (6 shards) takes 18.5 s
  (tokenizer 4 s, encoding the rest; peak 3.6 GB), and writes 577 MB of tokens plus 675 MB of cached shards;
  downloading is ~13 s per shard, and one shard is ~55M tokens at 32768 tokens of vocabulary.

What stays in Python: the HTTPS download and parquet decoding (tern has no networking or Snappy/Zstd), and moving
documents from parquet into text files for tern.

## Mixed corpus (`data/mix`)

`phase0/mix_data.py` builds `data/mix`: ~1B training tokens from eight sources, a 32768-token tokenizer trained (in
tern) on the mixture, with the chat template's special tokens. Python downloads and reads parquet; tern trains the
tokenizer and encodes everything.

```sh
uv run --with pyarrow python -m phase0.mix_data fetch      # text per source: data/mix/text/<source>.{train,valid}.txt
uv run --with pyarrow python -m phase0.mix_data vocab --sizes 16384,32768,49152,65535   # candidate tokenizers
uv run --with pyarrow python -m phase0.mix_data build --vocab 32768
./build/hybrid_int_train train runs/mix data=data/mix ...           # or --corpus mix for the Python trainers
```

| source | HF dataset | license | share | train tokens | bytes/token (mix) | (FineWeb 32768) | (TinyStories 8192) |
|---|---|---|---|---|---|---|---|
| fineweb-edu | karpathy/fineweb-edu-100b-shuffle | odc-by | 23.25% | 232.5M | 4.52 | 4.61 | 3.13 |
| python | Avelina/python-edu-cleaned (SmolLM python-edu with contents) | odc-by; files under their repos' licenses | 23.25% | 232.5M | 3.31 | 2.01 | 1.85 |
| math | HuggingFaceTB/finemath, finemath-4plus | odc-by | 18.6% | 186.0M | 3.51 | 3.17 | 2.31 |
| cosmopedia | HuggingFaceTB/smollm-corpus, cosmopedia-v2 | odc-by | 11.16% | 111.6M | 5.06 | 5.02 | 3.27 |
| wikipedia | wikimedia/wikipedia, 20231101.en | cc-by-sa-3.0, gfdl | 7.44% | 74.4M | 4.41 | 4.47 | 2.88 |
| gutenberg | manu/project_gutenberg, en | public domain (US) | 6.51% | 65.3M | 3.83 | 3.70 | 3.12 |
| tinystories | TinyStoriesV2-GPT4 (data/) | cdla-sharing-1.0 | 2.79% | 27.9M | 4.05 | 3.96 | 4.10 |
| chat | HuggingFaceTB/smoltalk (6 subsets) | apache-2.0 / odc-by | 7% | 70.0M | 4.59 | 4.11* | 3.00* |

(bytes/token: UTF-8 bytes of the held-out documents over their tokens; * the other tokenizers split the template
tokens into ~5 pieces each.)

- **Files**: `train.bin` (1.00B tokens, 2.0 GB), `valid.bin` (4.1M, mixed in the same shares), `valid_<source>.bin`
  (each source's held-out documents, ~1.1M tokens: per-domain evaluation), `tokenizer.json`, `meta.json` (sources,
  files, licenses, token counts, shares, bytes/token, special token ids), `vocab/report.json` (the vocabulary
  comparison below), `text/chat.sft_heldout.txt` (2000 conversations reserved for evaluating post-training).
- **Held out**: validation documents are the first documents of each source's stream (FineWeb-Edu: shard 1822;
  TinyStories: its valid file), never in train; exact duplicates of a held-out document are dropped from train.
- **Order**: each source's documents are shuffled (seed 0) and spread evenly through `train.bin` (a document's position
  is its source-relative offset plus a random fraction of its length), so every prefix has the target mix: the shares
  of the first 1% of tokens are within 0.007 of the totals. Gutenberg books (~87k tokens each) are the coarsest
  grain: the first 1M tokens may hold none.
- **Cleaning** (light): documents are stripped, CRLF becomes LF, documents under 50 characters (Python 100, Wikipedia
  500, Gutenberg 20000) are dropped, Gutenberg keeps the text between the `*** START` / `*** END` markers,
  `<|endoftext|>` or a template token inside a document becomes a space.
- **Chat** documents are conversations in the template `<|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|>`
  (system turn only if present), from smoltalk's train splits: smol-magpie-ultra, smol-constraints, smol-rewrite,
  smol-summarize, everyday-conversations, self-oss-instruct, drawn in proportion to their size. Left out:
  metamathqa-50k, numina-cot-100k and openhermes-100k (GSM8K / MetaMathQA are reserved for post-training and
  evaluation), longalign, apigen-80k, and the subsets with unclear licenses.
- **Special tokens**: `<|endoftext|>` 0, `<|system|>` 1, `<|user|>` 2, `<|assistant|>` 3, `<|end|>` 4, `<|think|>` 5,
  `<|/think|>` 6, `<|reserved_0|>` … `<|reserved_9|>` 7–16; they count toward the 32768. The tern trainer takes them
  as `examples/train_tokenizer.tern`'s 6th argument (HF's `BpeTrainer(special_tokens=[...])`: same ids, same
  tokenizer.json), and `examples/tokenize.tern` encodes a special token inside a document as its id, as HF's
  encoder does (`tests/test_web_data.py`). The tokenizer's training text has the template tokens replaced by
  newlines, so their pieces (`<|`, `|>`) are not counted as words.
- **Checked** on the real corpus: HF's trainer on the same 295 MB sample writes the same tokenizer.json, and HF's
  encoder gives the same tokens on every valid file and a 20 MB train prefix of each source.

**Vocabulary size.** Tokenizers trained on the same balanced 295 MB sample, measured on the held-out text and on a
different 455 MB mixed sample (~110M tokens; "rare" = fewer than 1000 occurrences per 110M tokens, tokens a run of
that length barely learns):

| V | fineweb | python | math | cosmo | wiki | gutenberg | tinystories | chat | mixed sample | rare tokens | text in rare tokens | embedding (V × 768) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | 4.19 | 3.12 | 3.34 | 4.69 | 4.04 | 3.60 | 3.92 | 4.35 | 3.76 | 4605 (28%) | 2.8% | 12.6M |
| 32768 | 4.52 | 3.31 | 3.51 | 5.06 | 4.41 | 3.83 | 4.05 | 4.59 | 4.00 (+6.4%) | 22326 (68%) | 8.8% | 25.2M |
| 49152 | 4.66 | 3.39 | 3.59 | 5.21 | 4.59 | 3.93 | 4.09 | 4.67 | 4.11 (+2.7%) | 39282 (80%) | 10.9% | 37.7M |
| 65535 | 4.74 | 3.44 | 3.63 | 5.29 | 4.70 | 4.00 | 4.10 | 4.71 | 4.17 (+1.5%) | 55989 (85%) | 11.8% | 50.3M |

Compression gains flatten after 32768 (+6.4% bytes/token from 16384, then +2.7% and +1.5%) while rare tokens and the
embedding keep growing, so the corpus uses 32768. 16384 is the alternative for runs of ~100M tokens or small models:
6% more tokens per text for half the embedding and a third of the rare tokens.

Cost, measured (shared machine): fetching 3.4 GB of parquet (plus the 6 FineWeb-Edu shards already in
`data/fineweb-edu/raw`) and writing 4.6 GB of text ~5 min (mostly download, ~9 MB/s); each tokenizer 5–9 s on 295 MB
(peak 2.7 GB); tokenizing all sources and writing the mix ~70 s (pieces of 384 MB: `tokenize.tern`'s memory grows
with its input, ~10 GB for 1.3 GB of text). Disk: `data/mix` 13 GB (raw 3.4 GB, text 4.6 GB, per-source tokens
2.3 GB, samples 0.7 GB, the corpus 2.0 GB).

## The 3^11 tokenizer (`data/next`, `data/next-small`)

The next pretraining's tokenizer (docs/next_pretraining.md "What was built": the numbers), from
`phase0/next_vocab.py`:

```sh
uv run --with pyarrow python -m phase0.next_vocab text   # data/next/text: wiki_es..it, europarl, pile, tern
uv run python -m phase0.next_vocab sample                # data/next/tmp/tok_sample.txt (1.65 GB, balanced)
uv run python -m phase0.next_vocab train                 # data/next/tokenizer.json (177147 tokens, ~30 s)
uv run python -m phase0.next_vocab build                 # data/next-small (80M tokens; a new build: trit11)
uv run python -m phase0.next_vocab report                # data/next/report.json
```

What the tern tools gained for it:

- **The split pre-tokenizer** (`tern/std/bpe.tern` split mode, `bpe.split_pre_tokenizer(ndig)`): DeepSeek-V3's
  pre-tokenizer sequence (digits, then CJK runs, then its letter / punctuation / whitespace regex, then ByteLevel
  without its regex), with single digits (`split1`) or groups of <= 3 (`split3`). `bpe.load` recognizes it in a
  tokenizer.json; the classes it needs (`\p{L} \p{N} \s \p{P} \p{S} \p{M}`) are measured from `tokenizers` into
  `tern/std/unicode_classes.tern` (`GC`, scripts/gen_unicode_classes.py). `tests/test_bpe_split.py`: the same pieces
  as HF on tricky strings and 3000 random strings of tricky characters per digit mode.
- **The trainer** (`examples/train_tokenizer.tern` arguments 7 and 8: `pre`, `init`): the pre-tokenizer
  (`bytelevel`, the default, `split1`, `split3`; with split, still HF's `BpeTrainer` step for step: the same
  tokenizer.json); up to 2^18 tokens (pair keys a·2^18 + b, the merge queue ordered by (count, pair) instead of one
  packed key; tested at 70000 against HF); and a nested start: `init=TOKENIZER.json` keeps that tokenizer's ids,
  strings and merges as the first ones (its special tokens' ids, the names from the new list) and continues from the
  words as it encodes them.
- **SuperBPE** (`pre=super1`, bpe.tern mode 2): a second stage whose pre-tokenizer is split1's except that a run of
  letters takes up to 3 more ` word`s joined by single spaces (`[\p{L}\p{M}]+(?: [\p{L}\p{M}]+){0,3}`), so merges can
  cross word boundaries. Train stage 1 with `split1` to part of the vocabulary, then stage 2 with `super1` and
  `init=` stage 1's tokenizer.json. On 32 MB held out (stage 1 at 120k or 90k of 3^11, the same): 8.1 % fewer
  tokens overall (English 13.3 %, fr/es/pt 10.8 %, Python 6.6 %, Russian 4.0 %, CJK 0.1 %), encoding ~2x slower.
  HF's `tokenizers` loads the tokenizer.json and gives the same ids (`tests/test_bpe_split.py`).
- **Wide token files**: `examples/tokenize.tern` writes trit11 for a vocabulary above 65536 tokens up to 3^11 and
  uint32 above (`tinystories.out_format`: the directory's meta.json "dtype" if it has one, else the vocabulary's
  default, recorded in a new meta.json), which `phase0/web_data.py` (`--encoder tern`) and `phase0/mix_data.py`
  (`tokenize`) read back (`ternary/corpus.py`, `tern/std/tokfile.tern`).
- **trit11**: an id < 3^11 is 11 base-3 digits, and 5 ids fill 11 bytes of 5 digits (0..242): 2.2 bytes per token
  instead of 4 (45 % smaller files and reads). Id k of a block is the top 5 - k digits of byte 2k, byte 2k+1 and
  the low k + 1 digits of byte 2k+2 (two divisions to pack or unpack); a last block of 1..4 ids has 3, 5, 7 or 9
  bytes, so the count follows from the size. On the 60 MB MDN + books sample with a 3^11 tokenizer: 52.3 MB
  (uint32) -> 28.8 MB; tokenizing with 4 workers slightly faster than uint32 (less to convert and write), 1 worker
  ~10 % slower; reading a 1025-token window ~50 us in tern (~12 us uint32), a Python batch of 8 windows ~0.3 ms
  (`read_tokens` decodes only the bytes it needs). Existing uint32 data dirs (data/next-small) stay readable as
  they are.
- Training on 1.65 GB with 6 workers takes ~30 s, 6.3 GB peak; tokenizing data/next-small's ~400 MB of text ~40 s.

## The next pile (`data/next-pile`)

The next pretraining corpus (docs/next_pretraining.md "What was built: data/next-pile": sources, shares, numbers),
1.3B uint32 tokens of the 3^11 tokenizer with loss masks, from `phase0/next_pile.py` and the synthetic generators
`examples/next_synth/main.tern` (self-correcting arithmetic, backtracking search, long-context recall; in tern):

```sh
uv run python -m phase0.next_vocab text             # data/next/text (wiki_es..it, europarl, tern), if missing
uv run python -m phase0.next_pile text              # data/next-pile/text: pile, cot, the generated sources
uv run python -m phase0.next_pile tokenize          # data/next-pile/tok: every source, uint32 (4 workers)
uv run python -m phase0.next_pile followers         # tok/followers.npz: the plausible wrong tokens
uv run python -m phase0.next_pile build --tokens 1.3B   # train / valid .bin + .mask.bin, valid_<source>, meta.json, READY
./build/next_synth selfcorrect OUT.txt 100000 1     # one generator alone (search, passkey FILLER, mqar FILLER, bookqa BOOKS)
```

- Every stage skips what is there (`--force` redoes it); `build` writes READY (the train token count) last.
- A source is taken whole-document at its share, repeated at most `--max-repeat` (2) times; documents are interleaved
  as data/mix (any prefix holds the shares). Chat-template documents are masked to their assistant turns; the token
  before every `<|back|>` (id 9) is masked; `--inject` (0.06) of the text sources' documents get plausible errors
  followed by `<|back|>`.
- Memory: tokenizing holds ~2.5 GB per 256 MB piece (`--piece-mb`, default 192); `build` peaks at 4 GB. Disk: 6.6 GB
  of token and mask files, 5.6 GB of caches (tok/, text/).
- `hybrid_int_train train RUN data=data/next-pile vocab=177147 ...` trains on it.

### next-pile2 (`data/next-pile2`, built 2026-10-30)

The corpus of the pretrain after next6 (docs/next_pretraining.md "Data for the next run": the plan and why), at the
2B budget: 2,001,067,381 train tokens (1,959M trained targets), 1,500.8M fresh and 500.3M (25.0 %) replayed from
data/next-pile; 2.24M mixed valid tokens; next-pile's layout (uint32 ids of the 3^11 tokenizer, train / valid
`.bin` + `.mask.bin`, `valid_<source>.bin`, long_docs.npy, meta.json, README.md, READY), so `hybrid_int_train ...
data=data/next-pile2` reads it unchanged, plus `train.docsrc.bin` (uint32 per train document: a line of
`docsrc.txt`, its source; `replay:<source>` for the replay) for `examples/long_starts.tern`, and the long stages'
windows `s8_starts.npy` (8192 x 1, 219,727 steps) and `s32_starts.npy` (32768 x 1, 6,104 steps).

```sh
uv run --with pyarrow python -m phase0.next_pile2 fetch      # data/next-pile2/raw: ~4.2 GB transferred
uv run --with pyarrow python -m phase0.next_pile2 text --workers 2   # text/: converters, then the tern generators
uv run python -m phase0.next_pile2 tokenize --workers 2      # tok/ (examples/tokenize.tern; ~10 min in all)
uv run python -m phase0.next_pile2 seen                      # tok/seen.npz: next-pile's documents (30 s)
uv run python -m phase0.next_pile2 followers                 # tok/followers.npz = next-pile's
uv run python -m phase0.next_pile2 build --tokens 2B         # replay 0.25, max-repeat 1, inject 0.06 (90 s)
uv run python -m tern.compiler examples/long_starts.tern -o build/long_starts
./build/long_starts data/next-pile2 8192 1 219727 71 long=0.30 recall=0.03 cap=books:0.35 \
    out=data/next-pile2/s8_starts.npy
./build/long_starts data/next-pile2 32768 1 6104 72 long=0.60 recall=0.10 cap=books:0.50 recall_min=8193 \
    out=data/next-pile2/s32_starts.npy
```

- **Code:** `phase0/next_pile2.py` (fetch, stages), `next_pile2_src.py` (the source table: planned tokens, licenses),
  `next_pile2_text.py` (converters), `next_pile2_io.py` (readers, the evaluation filter), `next_pile2_books.py` (the
  pre-1929 / Gutenberg dedup), `next_pile2_stages.py` (text stage, generators), `next_pile2_build.py` (tokenize,
  seen, build), `next_pile2_meta.py`; tests in tests/test_next_pile2.py (+ the docsrc case of
  tests/test_long_starts.py). The generators are next-pile's tern programs with new seeds; `recall.tern` takes its
  length range (main.tern's `LO HI`: 8000 32000 for the `_long` sources).
- **Fresh by construction:** each converter drops a document whose text is in data/mix / data/next's text files
  (what next-pile could take: by exact hash; cosmopedia 162,830, python 552,953, math 164,802, wikipedia 73,847, chat
  46,044, gutenberg 2,289 documents), and the build drops a document whose token ids (a 64-bit hash with its length)
  equal a next-pile train document's (with its injected `<|back|>` corrections removed) or valid document's, or an
  earlier one of this build: 1,725 selfcorrect, 1,615 search, 538 cot traces (the short ones repeat), 1,059 chat and
  1,869 chatraw conversations; plus the within-run duplicates (commits 970, prm800k 1,128 texts, ~3,000 short
  traces / chats). next-pile's per-source token files' documents its train.bin never took are fresh too (python,
  math, wikipedia, cosmopedia, fineweb-edu, chat, wiki_*: up to 54M tokens for python).
- **Evaluations:** a document is dropped when it holds >= 50 % (or >= 200) of the distinct 13-word sequences of an
  item of data/tasks/*.jsonl (bench/tasks.py's words; 31,310 items, 3.3M sequences). Measured on samples: every
  held-out Gutenberg book and 64 % of FineWeb-Edu's held-out documents (the recall evaluations' filler) are caught,
  no fresh book, DOAB or FineWeb-Edu document; a single shared 13-gram instead flagged ~10 % of the books and DOAB
  documents for license notes, Bible verses and publishers' lists. Dropped: fineweb-edu 18, chatraw 17, math 1,
  wikipedia 1, books1929 1.
- **Pre-1929 books vs Gutenberg:** 8-word sequences, 1 in 32 kept by hash; a book with >= 25 % of its kept sequences
  in Gutenberg's (data/mix's shards 0-1 and this build's 2-3) or an earlier pre-1929 book's is a duplicate: 12 of
  1,129 (unrelated books share <= 9 %, measured on 150).
- **Replay:** 671,956 whole next-pile train documents (500.3M tokens) drawn uniformly over its distinct texts without
  its generated sources (136,943 left out; they come fresh with new seeds) and 8,220 documents matched to no source;
  their masks are recomputed by next-pile's rule (the same bytes), no new errors injected.
- **Passes** (next6's one epoch + this run): every replayed text at most 4 (next-pile had it <= 3 times; 517 texts it
  held >= 4 times are left out). Of next-pile's 1.61M distinct texts 808k get 1 pass, 697k 2, 105k 3, 1,303 4, and
  148 short ones more (duplicates inside next-pile itself, up to 36 for a pile-v5 item: next6 already saw them so).
- **Long documents:** 561.8M tokens (28.1 %) in documents of >= 8k tokens, 323.1M (16.1 %) in >= 32k; 45,892 of >= 4k
  (long_docs.npy). S8 draws its 65,918 long windows from the 17,540 non-recall documents of >= 8k (books 67 % of
  their windows, capped at 35 %: 23,071; 12,264 distinct documents) and 6,592 recall windows from 5,588 documents;
  S32 its 3,662 from the 3,130 of >= 32k (books 88 %, capped at 50 %; 1,502 distinct) and 610 from the 1,829 recall
  documents of 8k-32k. 147,217 / 1,832 mix windows.
- **The recall rule** (long_starts' `recall_whole=1`, docs/long_context_phase.md §1 item 1): no window starts inside
  a recall document other than at its first token, so a window never holds a recall document's question without its
  planted key. The first s8 / s32 files (kept as `s8_starts.v1.npy` / `s32_starts.v1.npy`, with `.v1.json` / `.v1.log`;
  `recall_whole=0` remakes them byte for byte) had 10,489 / 50 windows starting part-way into a recall document
  (S8: passkey_long 2,994, bookqa_long 2,911, mqar_long 2,684, passkey 709, bookqa 622, mqar 569); the current
  files (same seeds and shares) have none, checked with numpy against train.bin: every recall window at a recall
  document's first token and within T. The rule leaves 1,842 (S8) / 13 (S32) recall documents longer than T out of
  the long pool and redraws 4,509 / 60 mix starts. Recall-document tokens fall from 6.39 % to 2.47 % of S8's window
  tokens (the `_long` documents, 8k-32k tokens, can only be cut at 8k, so S8 no longer reads them; S32 does, whole
  from their start) and from 6.79 % to 6.58 % of S32's; the kinds' counts are unchanged.
- **Repeats** (windows starting in a document × T / its length, all kinds): S8's most read is an arxiv paper of 659k
  tokens, 302 windows, 3.75 passes (a 1.59M-token Gutenberg book 270 windows, 1.39 passes); S32's the same arxiv
  paper, 52 windows, 2.58 passes. The arxiv paper is not an outlier: with books capped at 35 %, every non-book
  document of >= 8k gets about 42,847 × 8,192 / 126M ≈ 2.8 passes from S8's long windows, plus ~0.6 from mix
  windows. Within the ~4 epochs that cost little against fresh data; a lower book share or more long non-book text
  would lower it.
- **Downloads:** FineWeb-Edu shards 6-11, Wikipedia en shard 1, FineMath 4+ shard 2, SmolTalk magpie-ultra shard 1,
  Gutenberg shards 2-3 (shards 0-1 hold only ~600 books next-pile did not take: 55M tokens of the 140M planned),
  arxiv-papers-0007, public_library_1929_dolma-0025, doab-0004, CommitPackFT data/python, PRM800K phase 1-2 train,
  MATH-500 (left out of PRM800K), stack-edu-0094 (TypeScript: stack-edu's files are sorted by language) and the first
  ~170 MB of lines of one file each of Markdown, C, C++, C#, Go, Java, JavaScript, PHP, Rust, Shell, Swift (streamed,
  0.43 GB): ~4.2 GB transferred. stack-edu files that are generated (a "do not edit" header), hold a line of >= 1000
  characters or exceed 1 MB are dropped (they were the longest documents: embedded assets, generated C).
- **PRM800K:** phase 1 (alternatives per step) as `wrong step` + `Check: this step is wrong. Redo.` + the chosen
  step; phase 2 (rated up to the first wrong step) as its steps, the wrong one, `Check: this step is wrong. Redo
  from the start.` and a fully correct rated solution of the problem (else MATH's reference); at most 4 per problem.
- **Disk:** 29 GB in data/next-pile2: 10.2 GB of train / valid / mask / starts files, 7.0 GB text/, 6.8 GB tok/,
  5.4 GB raw/ (2.3 GB of it stack-edu's uncompressed prefixes). Memory: the converters ~0.6 GB per worker; build
  peaks at 14 GB RSS, most of it the memory-mapped token files (91 s).

### next-pile2b (`data/next-pile2b`, built 2026-11-02)

next-pile2 plus 112.9M tokens of multi-turn chat whose follow-ups depend on earlier turns (docs/next_pretraining.md
"next-pile2b": why, the generator's families). 2,113,968,845 train tokens (2,042M trained targets), 2,421,606
documents. next-pile2's documents, masks and docsrc entries are byte for byte unchanged and in their order (checked:
the concatenation of next-pile2-labelled documents hashes equal to next-pile2's train.bin and train.mask.bin); the new
ones sit at seeded random positions (`mix_data.interleave`: each decile of the run holds 10.0 ± 0.1 % of each new
source). Same layout as next-pile2: `docsrc.txt` keeps next-pile2's 44 names and adds `ultrachat_mt`, `oasst2_mt`,
`refer`; valid: next-pile2's files copied, plus `valid_<new source>.bin` (~0.2M tokens each); `long_docs.npy`
recomputed (>= 4k); `s8_starts.npy` (233,509 = 219,727 + 112.9M / 8192 windows) and `s32_starts.npy` (6,104) from
`long_starts` with next-pile2's seeds and shares (`rebuild.sh`); none starts inside a recall document.

```sh
uv run python -m phase0.next_pile2_add seen          # work/seen.npz: 238k next-pile2 chat documents decoded (34 s)
uv run --with pyarrow python -m phase0.next_pile2_add text      # UltraChat, OASST2, refer.tern (~80 s)
uv run python -m phase0.next_pile2_add tokenize --workers 2     # (~15 s)
uv run python -m phase0.next_pile2_add splice        # 14 s, 0.85 GB peak RSS (base ranges copied with plain reads)
uv run python -m phase0.next_pile2_add starts        # long_starts s8 / s32 (85 s)
```

- **Dedupe:** UltraChat by a hash of the first user message's letters and digits (lower case) against every chat
  document of next-pile2 (sources chat, chatraw, replay:chat, replay:pile, and valid / valid_chat / valid_chatraw,
  decoded with the tokenizer): 4 dropped (train_sft shards 1-2 were read first and sufficed; shard 0 is where
  pile-v5 and chatraw drew from). OASST2 by the same hash of the whole thread: 591 dropped (pile-v5's best paths),
  130 exact within-source duplicates. The evaluation filter of next-pile2 (13-word sequences of data/tasks) dropped
  none.
- **UltraChat:** 77,281 conversations of >= 2 user turns written (5 single-turn, 2 over 24k characters dropped),
  70,086 picked (80.0M tokens, 5.1 bytes / token); 78 % of their tokens are trained targets.
- **OASST2:** 30,110 threads (every root-to-leaf path, assistant replies in rank order, <= 8 per tree; en, es, fr,
  de, pt, pt-BR, it; deleted and review-failed messages left out; cut after the last assistant turn, >= 2 user turns),
  28,875 kept: 12.9M tokens, all of them (the 10-20M target's low end: a thread shares its first turns with its tree's
  other paths, so more paths per tree would mostly repeat text).
- **refer:** 231,133 dialogues generated (seed 110; 96 MB, 4.45 bytes / token), 214,369 picked (20.0M tokens);
  49 % of their tokens are trained targets.
- **Code:** `phase0/next_pile2_add.py`; tests in tests/test_next_pile2_add.py (the generator's answers recomputed,
  its template variety, compiled = interpreted; the splice on a tiny pile; the OASST2 thread builder).

### next-pile2c (`data/next-pile2c`, built 2026-11-02)

next-pile2b plus 59.4M tokens of multi-turn chat whose later turns lean on the earlier ones: questions about one
passage that refer back ("what happened next?", "who was he?"), code refined over execution results and reviews,
instructions that stack on the previous reply. 2,173,379,786 train tokens (2,084M trained targets), 2,472,922
documents. Same procedure and checks as next-pile2b (`phase0/next_pile2_add.py --pile c`, the same splice code):
next-pile2b's documents, masks and docsrc entries byte for byte unchanged and in their order, the new ones at seeded
random positions; `docsrc.txt` adds `coqa_mt`, `quac_mt`, `codefb_mt`, `smoltalk2_if`; valid: next-pile2b's files plus
`valid_<new source>.bin` (~0.2M tokens each, carved from the train splits); `s8_starts.npy` 240,761 = 233,509 +
59.4M / 8192 windows, `s32_starts.npy` 6,104 (`rebuild.sh`); none starts inside a recall document.

| source | train tokens | docs | trained | license | what |
|---|---:|---:|---:|---|---|
| `coqa_mt` | 2.7M | 4,536 | 14 % | CC BY-SA 4.0 (Wikipedia, literature passages) / Apache-2.0 (CNN passages) | CoQA train, only the passages of permissive domains (MCTest's MSR-LA and RACE's licenses: 2,261 rows dropped); passage + first question in the first user turn, then question / answer turns; "unknown" answers as a short honest reply |
| `quac_mt` | 9.7M | 10,950 | 16 % | CC BY-SA 4.0 (quac.ai; the HF card says MIT) | QuAC train v0.2 (the official JSON: the HF loader is a script): title, background and section text as the passage, the teacher's excerpts as answers ("Yes." / "No." prefixed for yes / no questions), CANNOTANSWER as one of 8 wordings of "The text doesn't say." |
| `codefb_mt` | 35.0M | 25,688 | 82 % | Apache-2.0; **partly generated by GPT-4-0613 / GPT-3.5-turbo-0613** (OpenAI's terms apply, the card says) | m-a-p/Code-Feedback conversations of >= 2 user turns in a seeded shuffle (execution results, reviews, "add comments", "optimize it"); 3,833 rows dropped whose follow-ups all read as a new task (> 600 characters, not an execution result: packed single-turn rows) |
| `smoltalk2_if` | 12.0M | 10,142 | 92 % | Apache-2.0 (turns by Qwen3-235B-A22B, replies by Qwen3-32B, both Apache-2.0; first prompts from Tulu 3 Personas IF, ODC-BY) | HuggingFaceTB/smoltalk2 SFT `multi_turn_reasoning_if_think` (28,217 rows, 3 user turns of verifiable constraints: "add a postscript", "capitalize every word"); the `<think>` traces stripped: the pile's general chat has none (think markers are for the reasoning sources) |

```sh
uv run --with pyarrow python -m phase0.next_pile2_add --pile c tasks   # data/tasks/coqa_mt.jsonl, before text
uv run python -m phase0.next_pile2_add --pile c seen                   # 554k next-pile2b chat documents (190 s)
uv run --with pyarrow python -m phase0.next_pile2_add --pile c text    # (~100 s)
uv run python -m phase0.next_pile2_add --pile c tokenize --workers 2
uv run python -m phase0.next_pile2_add --pile c splice                 # 10 s
uv run python -m phase0.next_pile2_add --pile c starts                 # (85 s)
```

- **Dedupe:** the first user message's hash (as next-pile2b) against every chat document of next-pile2b: next-pile2's
  sources and valid files as before plus `ultrachat_mt`, `oasst2_mt`, `refer` and their valid files (554k documents
  decoded): 2 Code-Feedback and 1 SmolTalk2 conversation dropped; within each source 8 (CoQA), 38 (QuAC), 253
  (Code-Feedback), 8 (SmolTalk2) duplicates dropped.
- **Evaluation filter:** written after data/tasks/coqa_mt.jsonl, so the train documents sharing its passages are out:
  38 CoQA and 330 QuAC train dialogues dropped (mostly QuAC articles whose background appears in a dev dialogue).
- **Sizes:** CoQA + QuAC 12.4M (the 15-20M target's low side: all of their permissive train dialogues; 0.4M more are
  the valid files); Code-Feedback 35.0M of 37.2M written (of ~100M); SmolTalk2 12.0M of 14.8M written (~34M without
  traces). CoQA and QuAC train only the short answers (14-16 % of their tokens), the passages being user text.
- **Held-out evaluation:** data/tasks/coqa_mt.jsonl, 1,279 items from the dev splits only (300 CoQA validation
  dialogues of the permissive domains, 979 QuAC val): per dialogue one answerable question at its third turn or later
  (seeded), the dialogue so far in the chat template through `<|assistant|>` as `context`, the gold answer as
  `continuation`, every annotator's answer in `answers`. In data/tasks/MANIFEST.json.

## Training on a corpus

Every trainer takes `--corpus NAME` (default: `$TERN_CORPUS`, else `tinystories`), reads its token files and takes
the vocabulary size from its tokenizer, and records the corpus in the run's `config.json` / `args.json`:

```sh
uv run python -m phase0.train --corpus fineweb-edu --run ternary-bitnet --preset 100m --tokens 300e6
uv run python -m phase2.train --corpus fineweb-edu ...          # also phase2.train_fused, train_intparams, equal_memory
uv run python -m triadic.train_memory --corpus fineweb-edu --mixer tri-tern --ffn tri-tern \
    --token-codes all-embed --code-levels 4 --chunk 32 --tokens 10e6 --save runs/tri-web
```

Scripts that load a run (`phase0.finetune_chat`, `triadic.export_lm`, `triadic.continual`) use the run's corpus:
its tokenizer, and for `finetune_chat` its `train.bin` for replay. Story requests (`--story-requests`) need
TinyStories, so they default to 0 on any other corpus. The chat harness takes the tokenizer with `--tokenizer
data/fineweb-edu/tokenizer.json` (`finetune_chat` prints the command).

Losses are comparable only within a corpus and tokenizer: web text has a larger vocabulary and is much less
predictable than TinyStories.

## Training in tern

The tern trainers take the corpus the same way (`examples/corpus.tern`: `corpus=NAME`, default `$TERN_CORPUS`, else
`tinystories`; the vocabulary from its tokenizer), with no Python in the run:

```sh
uv run python -m tern.compiler examples/hybrid_train.tern -o build/hybrid_train
./build/hybrid_train train runs/tern-web corpus=fineweb-edu tokens=2000000 lr=0.002      # dim= layers= heads= ...
uv run python -m tern.compiler examples/chat_attn.tern -o build/chat_attn
./build/chat_attn runs/tern-web --text "The history of the printing press" --max-new 60 --seed 1
uv run python -m chat --model runs/tern-web                                              # the browser chat
```

- `examples/hybrid_train.tern train RUN corpus=NAME` (the hybrid: ternary K / V attention + triadic FFNs, float32 on
  the GPU; triadic/README.md section 52): `data=DIR` names a corpus directory directly. The run keeps its corpus
  (`RUN/data.txt`, which a resumed run reuses) and a copy of the tokenizer (`RUN/tokenizer.json`). Validation uses at most the whole `valid.bin`.
- `examples/chat_attn.tern RUN` generates from it (`examples/attn_model.tern` `load_run`, the KV cache), from token
  ids for the chat harness or from `--text`; `uv run python -m chat --model RUN` serves it (docs/chat.md).
- `examples/train_tiny_end_to_end.tern corpus=NAME` trains the integer model (docs/tern_pipeline.md) on the corpus's
  token files instead of tokenizing TinyStories; `uv run python -m chat --model OUT/model_out.npz --tokenizer
  data/NAME/tokenizer.json` chats with it.

Measured on FineWeb-Edu (300M tokens prepared, vocabulary 32768; one seed, a shared machine): the default hybrid
(d192, 4 layers, 8.17M parameters, 6.3M of them the embedding; B × T = 8 × 256) trained on 2M tokens in 129 s
(15.5k tokens/s) to a validation loss of 6.43 at lr 2e-3. (`triadic.train_memory` at lr 1e-3 on the same 2M tokens:
transformer 6.58, all-triadic 6.71; the learning rates differ, so this is not a comparison.) At that scale it
writes words in roughly the right places and no sense:

> The history of the printing press of the New States of the U. (I), his country of the National most time, a very
> common to be the most used as that these, but the first way in the early time.

## From web text to a chat model

```sh
uv run --with pyarrow python -m phase0.web_data fineweb-edu --tokens 300M
uv run python -m phase0.train --corpus fineweb-edu --run ternary-bitnet --tokens 300e6 --name web-bitnet
uv run --with pyarrow python -m phase0.chat_data smoltalk --max 100000
uv run python -m phase0.finetune_chat --checkpoint runs/web-bitnet --data data/chat/smoltalk.train.jsonl --steps 3000
uv run python -m chat --model runs/web-bitnet-chat/model_int.npz --tokenizer data/fineweb-edu/tokenizer.json
```

Scale sets what to expect: nanochat's smallest chat model is ~560M parameters on ~11B tokens; SmolLM2-135M saw 2T.
A ~100M model on a few hundred million tokens learns fluent English and the turn-taking format, but few facts.
