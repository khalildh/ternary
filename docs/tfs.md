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
| the merge: a hybrid checkpoint grown by the 139 filesystem tokens, plus the net (and the upgrade of one merged with 106) | `tfs/merge.py` |
| the merged decoder (hybrid + net, summed at the head) | `tfs/model.py` |
| tool-use SFT data | `tfs/sft.py` |
| scenario evaluation (`--no-fs` baseline) | `tfs/evaluate.py` |
| the toy pipeline on the CPU: tokenizer, base, merge, SFT, eval | `tfs/toy.py` |
| disk images, mounting, paging | `tfs/disk.py` |
| chat backend and the Filesystem panel (`--fs-image`, `/api/fs`) | `tfs/chat.py`, `chat/server.py`, `chat/static/index.html` |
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

The base vocabulary is 0 .. V0 − 1. The filesystem's S = 139 tokens come after it (`tfs/ref.py` Layout):

| ids | tokens | who writes them |
|---|---|---|
| V0 + 0..4 | `<\|fs_write\|>` `<\|fs_read\|>` `<\|fs_list\|>` `<\|fs_text\|>` `<\|fs_end\|>` | the model |
| V0 + 5..9 | `<\|fs_mount\|>` `<\|fs_data\|>` `<\|fs_done\|>` `<\|fs_none\|>` `<\|fs_err\|>` | the net (mount: the runtime) |
| V0 + 10..105 | `<\|fs_new_k\|>`, `<\|fs_ok_k\|>`, `<\|fs_item_k\|>`, k = 0..31 | the net |
| V0 + 106 | `<\|fs_delete\|>` | the model |
| V0 + 107..138 | `<\|fs_del_k\|>`, k = 0..31 | the net |

Delete came after the first 106 tokens. Its 33 tokens are appended, so the older ids are unchanged, and a checkpoint
merged with 106 tokens (with its SFT data and tokenizer) is upgraded by `tfs.merge` without remapping anything.

```text
<|fs_write|> PATH <|fs_text|> TEXT <|fs_end|>   ->  <|fs_new_k|>      a new file, k = the files so far
                                                    <|fs_ok_k|>       file k overwritten
                                                    <|fs_err|>        path not 1..8 tokens, or 32 files already
<|fs_read|> PATH <|fs_end|>                     ->  <|fs_data|> TEXT <|fs_done|>   the latest text written there
                                                    <|fs_none|> | <|fs_err|>
<|fs_list|> <|fs_end|>                          ->  <|fs_item_i|> PATHi <|fs_item_j|> PATHj ... <|fs_done|>   live files
<|fs_delete|> PATH <|fs_end|>                   ->  <|fs_del_k|>      file k deleted
                                                    <|fs_none|>       no such file, or deleted already
                                                    <|fs_err|>        path not 1..8 tokens
any other <|fs_end|>                            ->  <|fs_err|>
```

After a delete, reads of the path give `<|fs_none|>` and listings skip it (the items keep their indices:
`<|fs_item_0|> a <|fs_item_2|> c` after b is deleted). **A file's index belongs to its path for the whole session.**
Deleting the file leaves the index, and its slot of the 32, taken. Writing the path again re-creates the file under
the same index and is acknowledged as `<|fs_ok_k|>`. Saving an image keeps only the live files, renumbered from 0, so
the slots come back when the image is mounted in the next session. The reasons:

- Every ack already in the context stays true. `<|fs_new_3|>` at position 200 names one path for the whole session,
  for the model reading its own transcript and for the net (a listing finds path k at the record `<|fs_new_k|>`).
  Reusing index 3 for another path would make the earlier acks name two files.
- Reuse would need recency in the path lookup. With reuse, one path can have several records (created at 3, deleted,
  created again at 5), and an old record can carry a reused index. The lookup would then have to pick the latest
  matching record whose index is still its own. Breaking ties by recency costs 2^21 per position over 16384
  positions, so the path distance would have to be scaled to about 2^33, and the scores would pass the 2^42 bound
  (below). With one record per path, the lookup stays as it was, and a delete only changes whether the file is live.
- Compaction happens where it is free: at save time, outside the context.

PATH is 1..8 ordinary tokens. TEXT is any number of ordinary tokens. There are at most 32 files, and the context holds
at most 16384 positions. The acks carry the file index in the token itself, as qwenFS's do: a later call reads
`<|fs_new_k|>` from the context instead of keeping a counter. Path, file count and record are all functions of the
token stream, with no recurrence, so a fixed depth of attention computes them.

## The net

The net is examples/wire/fs_net.tern. It has 2637 wires, 1752 ReGLU operations, 51 attention heads and 22 levels for
V0 = 32768 (16 code bits). Every ReGLU weight is a trit (`wire.tern`, docs/wire.md). It reads two tables:

- **A token embedding** (`tfs/net.py` `_features`). Each token's id is a 16-bit code of ±1. A special token also gets
  flags (marker, call, text, ack, delete, and so on), its index k, and one-hots of k for acks, new files and
  deletes.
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
| live(i), i = 0..31 | 2^37 · [ack or delete of file i at j] + 2^21 · j + 2^36 · [j = 0] | file i is live: its latest event is an ack |

Absolute position uses three base-32 digits, not a quadratic in j, because −c(j − t)² over 16k positions would pass
2^42. A path lookup only finds the file index; the "latest write" is a separate recency head on the acks of that
index, so the path match needs no recency term on top of its distance.

Deletion adds the 32 live(i) heads, one per file, each with one value (the ACK flag of the latest ack or delete of
file i; 0 at BOS). They are the only per-file state. A listing needs all 32 bits at every item, because the next item
is the next live file after the current one. That is not a property of any single key, so one head cannot find it
(a head that took the latest event of the smallest index above k would stop at a deleted file). From the bits, ReGLUs
compute the first live file, fl_i = relu(live_i − Σ_{j<i} live_j), and the next live one after the listed file k,
the same over live_i ∧ [i > k]. A read or delete of found file k reads live_k through Σ_i [k = i] ∧ live_i.

The circuit, in order of depth:

1. latest marker, latest call, latest new file (n = k + 1), and which files are live (the 32 live heads);
2. the previous position's marker; the 8 path tokens after the call, masked past the path's length;
3. at every position, the latest text marker's path, validity and text position (at an ack that is the file record);
4. the read's and the write's lookups (a delete uses the read's), and a listing's path;
5. the read's source (the latest write of the found file), carried to the data positions by the latest `<|fs_end|>`;
6. the copy: the source token at `x + 1 + (t − d)` (copying `<|fs_end|>` emits `<|fs_done|>`);
7. 18 case bits (`w_new`, `w_ok`, `w_err`, `r_data`, …, `i_done`, `x_del`, `x_none`, `x_err`), each an AND of 0/1
   bits or a difference of such ANDs, and the output code Σ case · code(token).

| case | when (at `<\|fs_end\|>` unless said) | forces |
|---|---|---|
| `w_new` / `w_ok` / `w_err` | after a text marker: no record and fewer than 32 / a record (live or deleted) / otherwise | `<\|fs_new_n\|>` / `<\|fs_ok_k\|>` / `<\|fs_err\|>` |
| `r_data` / `r_none` / `r_err` | after a read: path 1..8 and the file live / not live / bad path | `<\|fs_data\|>` / `<\|fs_none\|>` / `<\|fs_err\|>` |
| `x_del` / `x_none` / `x_err` | after a delete: path 1..8 and the file live / not live / bad path | `<\|fs_del_k\|>` / `<\|fs_none\|>` / `<\|fs_err\|>` |
| `l_first` / `l_empty` / `l_err` | after a list: no path and a live file / none / a path | `<\|fs_item_f\|>` (f the first live file) / `<\|fs_done\|>` / `<\|fs_err\|>` |
| `stray` | any other `<\|fs_end\|>` | `<\|fs_err\|>` |
| `d_copy` / `d_done` | latest marker `<\|fs_data\|>`: inside the text / at its end | the source token / `<\|fs_done\|>` |
| `i_tok` / `i_next` / `i_done` | latest marker an item: inside its path / at its end, a live file after it / none | the path token / `<\|fs_item_j\|>` (j the next live file) / `<\|fs_done\|>` |

**Silence.** The file proves, when it loads, that every case bit is 0 at a position whose token is not `<|fs_end|>`
and whose latest marker is neither `<|fs_data|>` nor an item marker. The theorems are `and_n`, `and_zero`,
`eq_bit`, `and2` and `gated`. In that case the output code and the fire bit are exactly 0. The delete cases are
ANDs that include `<|fs_end|>`, as the other calls' are. `first_bit` proves relu(l − s) = l · [s = 0] for a bit l and a
count s ≥ 0, so fl_i is "file i is live and no earlier file is". At most one fl_i (and one next-file bit) is then 1, a
listing names one file per item, and a deleted file, whose live bit is 0, is never named.

## Results (stage 1: the net against the spec)

`tests/test_tfs.py` and the fuzzing behind it check the net against the spec:

- 40 random sessions with 5..60 calls each, a fifth of them malformed (empty paths, paths too long, stray markers),
  some on an 11-token vocabulary so that paths and texts collide: 16,928 positions. At every position the net forces
  the spec's token or is silent (code and fire exactly 0). That includes 194 creations, 314 overwrites, 231 data
  responses with 2,351 copied text tokens, 452 list items, 148 not-found answers and 345 errors.
- 34 files: the 33rd and 34th writes give `<|fs_err|>`, and the listing shows all 32.
- Deletes (`test_delete_examples`, `test_fuzz_deletes`, `test_fuzz_cap`, `test_full_with_deletes`, and a larger run
  of the same generators): 40 sessions with a quarter of the calls deletes, 14,255 positions and 2,842 forced tokens,
  among them 114 deletes, 52 re-creates of deleted files (`<|fs_ok_k|>`), 229 not-found answers and 431 listed items
  with deleted files skipped. Then 6 runs of 150 calls on 40 paths, 8,990 positions, where the 32 indices fill up: 100
  deletes, 39 re-creates and 21 writes of new paths refused at the cap although files had been deleted. The net
  matches the spec at every position, and every read is exact.
- Mounted files (below): stubs in the context, text paged into the copy head. A deleted mounted file is never paged
  in, and a re-created one reads its new text from the context (`test_mount_delete`).
- Images saved from the net's state leave deleted files out, and mounted again they list and read the same
  (`test_save_after_delete`).
- The incremental decoder (KV caches per head) equals the teacher-forced forward, wire for wire.
- The compiled program (ternc on x86-64) exports byte-identical files to the interpreter's.

## The merged model (stage 2)

`tfs/merge.py` grows a hybrid checkpoint's vocabulary by the 139 tokens. E gets 139 rows, each a random old row with
its entries shuffled and its row scale kept (`grow/core.py` regrid "copy"). Momentum starts at 0 and r2 at the mean. A
trit E's accumulators get zero rows, `cfg.V` becomes V0 + 139, and `tokenizer.json` gets the tokens as special tokens.
A checkpoint merged with the 106 tokens before delete (its tokenizer has `<|fs_write|>` at V0, `cfg.V` = V0 + 106) is
upgraded the same way: E grows by the 33 new rows, every older row, the trained filesystem tokens' included, stays as it
is, and its logits stay bit for bit (`test_merge_upgrade`).
Nothing else in the hybrid reads V, so the old tokens' logits are the source's integer for integer (`merge.check`, and
`test_merge_exact` through the training forward). A two-level head (`cfg NG > 0`) is refused, because the new tokens
would need groups.

The net goes into `STEP/tfs/`. At each position, `tfs/model.py` computes

    logits = sat(base + B · R @ [code, nb · (1 − fire)], 32)        B = 2^24, R: (V, nb + 1) trits

R holds every token's code, plus −1 on the reserved tokens in the last column. So:

- where the net is silent, the 6 tokens the model writes (`<|fs_delete|>` with the five call tokens) and every base
  token keep the base logit bit for bit, and the reserved tokens drop by B · nb, so they appear only when forced;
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
wires at each `<|fs_new_k|>` (the `last_text` head's path slots), the text from each file's latest write (the
`x_val` wire at its latest ack), and which files are live from the `live_k` wires at the last position. A deleted file
is not saved. The live files are written in index order and get indices 0.. when the image is mounted, which gives
their slots back (`test_save_after_delete`).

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

Each file in the panel has a **Delete** button. It deletes the file the way the model would, in the transcript. The
server (`TfsBackend.delete`, `POST /api/fs/delete {model, index}`) appends `<|fs_delete|> PATH <|fs_end|>` to the last
conversation's context and runs it through the decoder, where the net forces `<|fs_del_k|>`. The client appends the
call's text to the last reply, so the next prompt carries the call at the same place (`keep_ids` keeps its ids), and
the model sees that the file was deleted. The alternative, editing the image, would leave the context's earlier
writes in place, and the net would go on reading them. With the call, the transcript stays the whole state.
Regenerating that reply drops the call with it, and the image on disk changes only with **Save image**
(`test_chat_delete`).

## Why exact deletion matters

A fact the model learned in training, or one written into its weights by an edit (docs/fact_editing.md: ROME / MEMIT
style writes into the triadic FFN cubes), is spread over parameters that also carry other facts. Removing it is
unlearning. Unlearning is approximate, has side effects on nearby facts, can often be undone by a few steps of
fine-tuning or by a paraphrased prompt, and is hard to check: there is no place to look to see that the fact is gone.

A tfs file is a record in the context, and whether it is live is one bit that attention computes from the transcript.
After `<|fs_del_k|>`, every read of the path gives `<|fs_none|>` and every listing skips it. That is not measured on a
sample of prompts. The silence theorems and the spec, checked position by position, say what the net forces, and the
same live bits decide what an image keeps. The delete itself is a token in the transcript, so it can be audited, and it
can be undone only by writing the file again, which is another visible call. What remains is the context. A file's
earlier text can still sit at earlier positions, where the model can quote it. Saving the image and starting a new
session from it removes that too: the image has no trace of the file, and the new context does not either. A mounted
file is never in the context, so deleting one before it is read leaves nothing behind at all.

## Limits

- 32 files, paths of 1..8 tokens, 16384 positions in a session, mounted files of at most 510 tokens. No search inside
  files, no partial edits, and no links (qwenFS has `link_files` and backlinks; tfs leaves them out).
- Deleting does not free a slot within a session: 32 paths per session, deleted ones included. Saving and mounting
  the image compacts them.
- A delete removes the file from the filesystem, not from the context. The text written before is still in earlier
  positions, and the model can still quote it from there (the net never reads it again). A mounted file's text is
  never in the context, so deleting a mounted file that has not been read leaves nothing behind.
- Calls are matched on token ids. The chat client sends text, and a BPE tokenizer may encode an earlier call's path
  differently when it is re-encoded, which the net would see as another file. The chat backend therefore reuses the
  last conversation's own ids for the part of the prompt that repeats it (`TfsBackend.keep_ids`). Another client
  needs to keep the ids too.
- The net runs in numpy beside the hybrid's reference decoder. It is not yet in the compiled decoder
  (`examples/hybrid_int_gen.tern`) or on the GPU.
- The model still decides whether to call. When the model answers from the conversation instead, the net cannot help
  (qwenFS reports the same).
