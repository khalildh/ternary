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
documents and the chat harness's BOS), `train.bin` and `valid.bin` (uint16 token ids, so at most 65536 tokens).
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
  (`RUN/data.txt`, which a resumed run reuses) and a copy of the tokenizer (`RUN/tokenizer.json`), and stops if the
  model's vocabulary is smaller than the tokenizer's. Validation uses at most the whole `valid.bin`.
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
