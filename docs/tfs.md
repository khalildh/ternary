# tfs: a filesystem compiled into the integer model's layers

[qwenFS](https://github.com/vixhal-baraiya/qwenFS) puts a filesystem into Qwen3.5-2B's weights: eight hand-set layers in
front of Qwen's own, with no training. Attention stores file text, Gated DeltaNet state holds the tables, and MLPs
parse the tool calls and force the reply tokens. tfs is the same idea for this repo's integer models, with **every
table in attention** (no recurrent state) and **exact integer arithmetic** in place of qwenFS's float tricks (ballast
dimensions, padded rails, very negative inactive keys).

| part | file |
|---|---|
| the net: wire circuits plus hard attention heads, the silence theorems, export | `examples/wire/fs_net.tern` |
| the spec (the filesystem's meaning, token layout) | `tfs/ref.py` |
| the net run on token streams, with the model's integer softmax (teacher-forced and incremental) | `tfs/net.py` |
| the merge: a hybrid checkpoint grown by the 106 filesystem tokens, plus the net | `tfs/merge.py` |
| the merged decoder (hybrid + net, summed at the head) | `tfs/model.py` |
| tool-use SFT data | `tfs/sft.py` |
| scenario evaluation (`--no-fs` baseline) | `tfs/evaluate.py` |
| the toy pipeline on the CPU: tokenizer, base, merge, SFT, eval | `tfs/toy.py` |
| disk images, mounting, paging | `tfs/disk.py` |
| chat backend and the Filesystem panel (`--fs-image`, `/api/fs`), persistent per-user memory (`--fs-dir`, `--fs-persist`) | `tfs/chat.py`, `chat/server.py`, `chat/static/index.html` |
| sleep: the most-read files consolidated into the weights, and what it costs | `tfs/sleep.py` |
| tests | `tests/test_tfs.py` |

```sh
uv run python -m tern examples/wire/fs_net.tern 32768 build/tfs/net   # build + export the net for base vocab 32768
uv run pytest -q tests/test_tfs.py                                     # the net vs the spec, merge exactness
uv run python -m tfs.merge RUN/step_N RUN-fs/step_N --check 3           # merge a trained checkpoint
uv run python -m tfs.sft --tokenizer RUN-fs/tokenizer.json --out data/sft-tfs --sessions 20000
uv run python -m tfs.evaluate RUN-fs-sft/step_M --n 200 [--no-fs]
uv run python -m chat --model RUN-fs-sft/step_M --backend ref --fs-image notes.tfs
uv run python -m tfs.toy --dir build/tfs_toy                            # everything at toy scale, CPU only
```

## The protocol

The base vocabulary is 0 .. V0 − 1. The filesystem's S = 106 tokens come after it (`tfs/ref.py` Layout):

| ids | tokens | who writes them |
|---|---|---|
| V0 + 0..4 | `<\|fs_write\|>` `<\|fs_read\|>` `<\|fs_list\|>` `<\|fs_text\|>` `<\|fs_end\|>` | the model |
| V0 + 5..9 | `<\|fs_mount\|>` `<\|fs_data\|>` `<\|fs_done\|>` `<\|fs_none\|>` `<\|fs_err\|>` | the net (mount: the runtime) |
| V0 + 10..105 | `<\|fs_new_k\|>`, `<\|fs_ok_k\|>`, `<\|fs_item_k\|>`, k = 0..31 | the net |

```text
<|fs_write|> PATH <|fs_text|> TEXT <|fs_end|>   ->  <|fs_new_k|>      a new file, k = the files so far
                                                    <|fs_ok_k|>       file k overwritten
                                                    <|fs_err|>        path not 1..8 tokens, or 32 files already
<|fs_read|> PATH <|fs_end|>                     ->  <|fs_data|> TEXT <|fs_done|>   the latest text written there
                                                    <|fs_none|> | <|fs_err|>
<|fs_list|> <|fs_end|>                          ->  <|fs_item_0|> PATH0 <|fs_item_1|> PATH1 ... <|fs_done|>
any other <|fs_end|>                            ->  <|fs_err|>
```

PATH is 1..8 ordinary tokens. TEXT is any number of ordinary tokens. There are at most 32 files, and the context holds
at most 16384 positions. The acks carry the file index in the token itself, as qwenFS's do: a later call reads
`<|fs_new_k|>` from the context instead of keeping a counter. Path, file count and record are all functions of the
token stream, with no recurrence, so a fixed depth of attention computes them.

## The net

The net is examples/wire/fs_net.tern. It has 2282 wires, 1465 ReGLU operations, 19 attention heads and 22 levels for
V0 = 32768 (16 code bits). Every ReGLU weight is a trit (`wire.tern`, docs/wire.md). It reads two tables:

- **A token embedding** (`tfs/net.py` `_features`). Each token's id is a 16-bit code of ±1. A special token also gets
  flags (marker, call, text, ack, and so on), its index k, and one-hots of k for acks and new files.
- **A position table**. Each position's base-32 digits and their squares, for the position itself and for −1 and
  +1..+8 around it.

Every head is a **hard read through the model's integer softmax** (`intref.iscores`, `isoftmax`, `iexp`, the hybrid's
exp and division). The winning key's score is at least GAP = 2^21 above every other key's (32 nats, against the 31·ln 2
at which `iexp` rounds to 0). So every other key's weight is exactly 0, the winner's probability is exactly 2^15, and
the head outputs exactly 32 × the winner's value. The runner checks this at every position where the output depends on
the read. The score of every key stays below 2^42, because `iscores` multiplies the dot product by 1/√hd in Q15 before
shifting, and the product must fit in int64. That bound shaped the design:

| head kind | score | used for |
|---|---|---|
| latest(flag) | 2^37 · flag_j + 2^21 · j + 2^36 · [j = 0] | the latest marker, call, new file, text marker, `<\|fs_end\|>` |
| abs(target) | −2^21 · ((j_a − t_a)² + (j_b − t_b)² + (j_c − t_c)²), base-32 digits | the previous position, the 8 path tokens, the copy |
| lookup(path) | −2^21 · \|a − b\|² on 8 × 16 path codes; −2^32 off records; BOS −2^22 | path → file index (none: BOS) |
| index(k) | 2^37 · [k = k_j] + 2^21 · j + 2^36 · [j = 0] | file k's path for a listing; the latest write of file k |

Absolute position uses three base-32 digits, not a quadratic in j, because −c(j − t)² over 16k positions would pass
2^42. A path lookup only finds the file index; the "latest write" is a separate recency head on the acks of that
index, so the path match needs no recency term on top of its distance.

The circuit, in order of depth:

1. latest marker, latest call, latest new file (n = k + 1);
2. the previous position's marker; the 8 path tokens after the call, masked past the path's length;
3. at every position, the latest text marker's path, validity and text position (at an ack that is the file record);
4. the read's and the write's lookups, and a listing's path;
5. the read's source (the latest write of the found file), carried to the data positions by the latest `<|fs_end|>`;
6. the copy: the source token at `x + 1 + (t − d)` (copying `<|fs_end|>` emits `<|fs_done|>`);
7. 15 case bits (`w_new`, `w_ok`, `w_err`, `r_data`, …, `i_done`), each an AND of 0/1 bits, and the output code
   Σ case · code(token).

**Silence.** The file proves, when it loads, that every case bit is 0 at a position whose token is not `<|fs_end|>`
and whose latest marker is neither `<|fs_data|>` nor an item marker. The theorems are `and_n`, `and_zero`,
`eq_bit`, `and2` and `gated`. In that case the output code and the fire bit are exactly 0.

## Results (stage 1: the net against the spec)

`tests/test_tfs.py` and the fuzzing behind it check the net against the spec:

- 40 random sessions with 5..60 calls each, a fifth of them malformed (empty paths, paths too long, stray markers),
  some on an 11-token vocabulary so that paths and texts collide: 16,928 positions. At every position the net forces
  the spec's token or is silent (code and fire exactly 0). That includes 194 creations, 314 overwrites, 231 data
  responses with 2,351 copied text tokens, 452 list items, 148 not-found answers and 345 errors.
- 34 files: the 33rd and 34th writes give `<|fs_err|>`, and the listing shows all 32.
- Mounted files (below): stubs in the context, text paged into the copy head.
- The incremental decoder (KV caches per head) equals the teacher-forced forward, wire for wire.
- The compiled program (ternc on x86-64) exports byte-identical files to the interpreter's.

## The merged model (stage 2)

`tfs/merge.py` grows a hybrid checkpoint's vocabulary by the 106 tokens. E gets 106 rows, each a random old row with
its entries shuffled and its row scale kept (`grow/core.py` regrid "copy"). Momentum starts at 0 and r2 at the mean. A
trit E's accumulators get zero rows, `cfg.V` becomes V0 + 106, and `tokenizer.json` gets the tokens as special tokens.
Nothing else in the hybrid reads V, so the old tokens' logits are the source's integer for integer (`merge.check`, and
`test_merge_exact` through the training forward). A two-level head (`cfg NG > 0`) is refused, because the new tokens
would need groups.

The net goes into `STEP/tfs/`. At each position, `tfs/model.py` computes

    logits = sat(base + B · R @ [code, nb · (1 − fire)], 32)        B = 2^24, R: (V, nb + 1) trits

R holds every token's code, plus −1 on the reserved tokens in the last column. So:

- where the net is silent, the 5 tokens the model writes and every base token keep the base logit bit for bit, and
  the reserved tokens drop by B · nb, so they appear only when forced;
- where it fires, the forced token leads every other token by at least 2B minus the base logits' range. With a base
  range around 6 × 10^5 in Q16, that is more than 2^24, about 256 nats, so any sampling temperature picks the forced
  token.

`test_merged_silent_and_forced` checks both, position by position, on a small trained hybrid.

The net keeps its own residual stream, its wires. The merged model is block-structured: the hybrid's layers never read
the net's dimensions, the net never reads the hybrid's, and the head reads both. qwenFS widens Qwen's residual stream
instead and clears the FS dimensions before Qwen's layers. Here no clearing is needed. The net's layers are also not
in the hybrid's formats. Its ReGLUs are wire's, not the triadic cube, and its attention uses int64 queries and keys
with large constants, not ternary K/V. Only the softmax arithmetic is the model's.

## Teaching the model to call it (stage 3)

The net answers calls, but the model has to make them. `tfs/sft.py` writes SFT data dirs in the trainer's format
(`train.bin`, `train.mask.bin`, …; docs/integer_hybrid.md "Fine-tuning with a loss mask"). A session starts with the
stubs of 0..4 mounted files. Their text is on disk, so the only way to answer about one is to read it. Then come
remember / recall / list / small-talk turns in the chat template. The tokens the net forces have mask 0, since the
model never has to predict them. The rest of each reply has mask 1, including the call and the answer that copies
from `<|fs_data|>`.

`tfs/evaluate.py` runs held-out sessions. The model generates greedily with the net beside it, and the files are
mounted from a real image, so their text is paged in only when read. It scores the call (kind, path, text), the whole
reply, recall (the answer contains the file's text), forced exactness and the decoded state. `--no-fs` runs the same
model without the net, as a baseline.

### A toy run

`tfs/toy.py` runs the whole pipeline on a CPU with the compiled trainer (`TERN_DEVICE=cpu`). It builds a 256-token
word-level tokenizer, trains a base hybrid from scratch on tool-free dialogues, merges, fine-tunes from the merged
checkpoint, and evaluates.

`uv run python -m tfs.toy --dir build/tfs_toy2 --dim 128 --layers 4 --base-tokens 1500000 --sft-tokens 6000000
--sft-sessions 40000 --eval 200` (d128 L4 H4 F8, T 256, 4 CPU cores):

| step | result |
|---|---|
| base: 1.5M tokens of tool-free dialogues | val loss 0.504 (431 s) |
| merge (V 256 -> 362) | old tokens' logits bit for bit (4 windows, max \|logit\| 798815 vs B = 2^24) |
| SFT: 6M tokens of tool-use sessions (46% of tokens trained), from the merged checkpoint | masked val loss 0.028 (52 min) |

Evaluation on 200 held-out sessions (706 assistant turns, 306 reads of existing files, mostly mounted ones whose
text is only on disk):

| | with the net | the same model alone (`--no-fs`) |
|---|---|---|
| call right (kind, path, text) | 100% | 100% |
| whole reply right | 100% | 0% |
| recall (the answer has the file's text) | 100% (306 / 306) | 0% (0 / 306) |
| forced tokens = the spec's | 100% (2,239) | n/a |
| files decoded from the net's state = the spec's | 200 / 200 sessions | n/a |
| file texts paged in from disk | 185 (only the files read) | n/a |

The model learns *when* and *how* to call, and the net does the storing. Without the net, the same model makes the
same calls but has nothing to answer from, since the files' text is not in its context.

The base model here is tiny and trained only on this toy grammar. On a real checkpoint the same commands apply, with
the run's own tokenizer: merge, `tfs.sft` (mixed with the usual SFT data through `sources=`), then
`hybrid_int_train train ... from=RUN-fs/step_N data=...`. That run has not been done (no trained checkpoint or Metal
in the container this was written in).

## Disk images (stage 4)

`tfs/disk.py` stores an image as `b"TFS1"`, V0, then per file the path and its latest text as 3-byte token ids (ids
< 2^24). Saving decodes the files **from the net's state**, not from a separate copy: the paths come from the record
wires at each `<|fs_new_k|>` (the `last_text` head's path slots), and the text from each file's latest write (the
`x_val` wire at its latest ack).

Mounting puts one stub per file at the start of the context: `<|fs_write|> PATH <|fs_mount|> <|fs_end|>`. The net
forces `<|fs_new_k|>` after it, so lookups, listings and overwrites behave as for written files. `<|fs_mount|>` is a
text marker whose text position is a virtual block VB + 512k (VB = 16384). When the net forces `<|fs_data|>` for a file
whose latest write is still its stub (wires `r_k`, `x_src`), the runtime reads the file's ids from the image and adds
them to the copy head's keys and values at those positions (`Mount.after`, `Decoder.add_virtual`). The net then copies
them as it copies written text. No other head reads text, so nothing else needs it. A file that is never read is never
loaded (`disk_reads`), and a mounted file holds at most 510 tokens.

## Chat

`uv run python -m chat --model STEP --backend ref --fs-image notes.tfs` opens a merged checkpoint (one with `STEP/tfs/`)
with `tfs/chat.py`'s backend: the hybrid reference decoder, the net, and the image's stubs after BOS in every
conversation. The chat page's settings gain a **Filesystem** panel. It shows the files, decoded by the server from the
net's state after the last reply, says which files were paged in, and has **Save image**, which writes the files back
(`POST /api/fs/save`). `GET /api/fs` returns the same state as JSON.

### Persistent memory

```sh
uv run python -m chat --model STEP --backend ref --fs-dir users/ --fs-persist     # one image per user, kept up to date
uv run python -m chat --model STEP --backend ref --fs-image notes.tfs --fs-persist  # one image for everyone
```

With `--fs-persist`, after every reply the backend decodes the files from the net's state (as Save does) and writes
them back to the image. `tfs/disk.py` `save` is atomic: it writes a temporary file in the same directory, fsyncs it
and renames it over the image, so a crash leaves the old image or the new one, never a part. The next conversation
mounts what the last one wrote. Nothing is kept beside the net's state: a file is in the image because the net
acknowledged its write (`<|fs_new_k|>` or `<|fs_ok_k|>` in the context).

- **Users.** `--fs-dir DIR` keeps one image per user, `DIR/USER.tfs`, created at the user's first reply. The client
  sends `fs_user` with `/api/generate` (the Filesystem panel has a User field when the server runs with `--fs-dir`).
  Without it, the user is `default`. `GET /api/fs?user=U` and `POST /api/fs/save {fs_user}` take the same user. A user
  name is 1..64 of `A-Z a-z 0-9 . _ -`, not starting with a dot. There is no authentication: the user name chooses
  the image, so this is for one person's server or a trusted group.
- **Conversations and snapshots.** The chat client re-sends the whole conversation each turn. A conversation's
  history already holds its own writes (the calls and the acks the net forced), so mounting the image as it is now
  would list those files twice, once as stubs and once as writes. The second write would be acked as an overwrite
  while the context holds `<|fs_new_k|>`, and the file count would be wrong. Each conversation therefore mounts a
  **snapshot**, the image as it was when the conversation began, for all its turns. `disk.Image` keeps the file open,
  so after a rename the snapshot still pages in its own version. The client sends `fs_session`, a new id per
  conversation (Clear conversation makes a new one). Without an id, a prompt that continues the last conversation's
  tokens continues it, and any other prompt starts a new conversation on a fresh snapshot.
- **Read counts.** After every reply, the reads that found a file are counted in `USER.tfs.reads.json` (path ids →
  reads). The panel shows them, and they are what sleep (below) chooses its files by.
- The reply's last sampled token is stepped through the decoder before the files are decoded. When generation stops
  at `max_new` right after a forced ack, that ack is what makes the write count.

`tests/test_tfs.py` `test_chat_persist` covers two users, a new conversation that mounts the previous one's write and
pages it in, an overwrite in a continued conversation (the image updated, the snapshot kept, no duplicate stub), an
`Image` opened before a save still reading its own version, a generator closed early (as the server does at a stop)
still writing back, and a bad user name. `test_chat_continuation_by_text` covers the fallback without session ids.
Run against the toy model through the HTTP server, "remember my color is red ." as alice in one conversation, then
"what is my color ?" in a new one, gives `<|fs_read|> color <|fs_end|> <|fs_data|> red <|fs_done|> your color is red
.`, with the text paged in from `alice.tfs`. Bob asking the same thing gets `<|fs_none|> i do not know your color .`.

SLEEP_SECTION

## Limits

- 32 files, paths of 1..8 tokens, 16384 positions in a session, mounted files of at most 510 tokens. No search inside
  files, no partial edits, no delete, and no links (qwenFS has `link_files` and backlinks; tfs leaves them out).
- Calls are matched on token ids. The chat client sends text, and a BPE tokenizer may encode an earlier call's path
  differently when it is re-encoded, which the net would see as another file. The chat backend therefore reuses the
  last conversation's own ids for the part of the prompt that repeats it (`TfsBackend.keep_ids`). Another client
  needs to keep the ids too.
- The net runs in numpy beside the hybrid's reference decoder. It is not yet in the compiled decoder
  (`examples/hybrid_int_gen.tern`) or on the GPU.
- The model still decides whether to call. When the model answers from the conversation instead, the net cannot help
  (qwenFS reports the same).
