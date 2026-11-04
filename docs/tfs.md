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
| chat backend and the Filesystem panel (`--fs-image`, `/api/fs`), persistent per-user memory (`--fs-dir`, `--fs-persist`) | `tfs/chat.py`, `chat/server.py`, `chat/static/index.html` |
| the planted filesystem as ground truth for the lens tools ([tfs_lens.md](tfs_lens.md)) | `tfs/lensbench.py` |
| image tools in tern: read / write TFS1, list, diff, three-way merge; the command line | `examples/tfsimg.tern`, `examples/tfs_image.tern` |
| shared images: pinned snapshots, merge on save under a lock | `tfs/shared.py` |
| agents talking through a shared image (the demo) | `tfs/agents.py` |
| sleep: the most-read files consolidated into the weights, and what it costs | `tfs/sleep.py` |
| tests | `tests/test_tfs.py`, `tests/test_tfs_lens.py`, `tests/test_tfs_shared.py`, `tests/tfsimg_test.tern` |

More tools on the same pattern, several in one merged model (an in-weights calculator, the arbiter, the composed
readout, `tfs.merge --tools calc,fs`): [tfs_tools.md](tfs_tools.md).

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

### Teaching it to forget (toy)

`tfs/sft.py` adds "forget" turns (`--forget`, default 0.15 of the turns, taken from the reads): `forget my color .` →
`<|fs_delete|> color <|fs_end|> [<|fs_del_k|>] ok , i forgot your color .`, or `[<|fs_none|>] i do not know your
color .` when there is no such file. Later reads of the path answer from `<|fs_none|>`, and listings name only live
files. `tfs/evaluate.py --forget 0.15` scores the delete calls, and the reads of forgotten files after them.

Starting from a copy of the tuned toy model above, upgraded to the 139 tokens by `tfs.merge` (old tokens' logits
bit for bit, max |logit| 981,047), with two of the toy tokenizer's unused word ids renamed to "forget" and "forgot"
(`sft.words()` has them for new toy runs). It was fine-tuned on 600k tokens of the new SFT data (20,000 sessions, 2.4M
tokens) in 1,254 s on 2 contended CPU threads, to a masked val loss of 0.033. On 100 held-out sessions each:

| | upgraded, before | after 600k tokens |
|---|---|---|
| turns (forget turns) | 359 (55) | 361 (46) |
| call right (all turns) | 84.7% (all 304 other turns right) | 100% |
| whole reply right | 84.7% | 99.4% |
| delete call right (kind, path) | 0% (never calls delete) | 100% (46 / 46) |
| forget reply right | 0% | 100% |
| reads of a forgotten file answered "i do not know" | n/a | 100% (11 / 11) |
| recall of live files / forced tokens = the spec's / state | 100% / 100% / 100 of 100 | 100% / 100% / 100 of 100 |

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

## Shared images

An image is a small memory that can outlive a conversation, so it can also be shared: several conversations, users
or agents mount one image, and each save merges with the saves made since. Agents need nothing else to talk. One
writes a note and saves, and the other mounts the image and reads it.

### The tools (tern)

`examples/tfsimg.tern` reads and writes the TFS1 format (`read_bytes` / `write_bytes`, the same bytes as
`tfs/disk.py`), checks the net's limits, and lists, diffs and merges images. `examples/tfs_image.tern` is its command
line:

```sh
uv run python -m tern examples/tfs_image.tern ls notes.tfs tok=RUN-fs/tokenizer.json   # (or compiled: tern.compiler ... --run)
tfs_image cat IMG PATH | check IMG | diff A B | new OUT V0 | put IMG OUT PATH TEXT | rm IMG OUT PATH | copy IMG OUT
tfs_image merge BASE OURS THEIRS OUT [rule=both|ours|theirs|fail]
```

PATH and TEXT are ids (`ids:12,7`) or, with `tok=` and a word-level tokenizer, words. `check` enforces the net's
limits: at most 32 files, paths of 1..8 tokens, mounted texts of at most 510 tokens, ids below V0, no repeated
paths. A merge whose result breaks one fails and writes nothing, rather than dropping a file or truncating a note.

### Three-way merge

Two images derived from a common base B: "ours" O (saved first) and "theirs" T. Files are matched by path:

- A path changed on one side only takes that side's text, or its deletion. A conversation that deleted a file
  (`<|fs_delete|>`) saves without it, so that is a deletion here, as is an image edited with `rm`.
- A path changed on both sides merges its texts. Each side's edit is one hunk: its text against B with the common
  prefix and suffix cut off. If the hunks don't overlap, both are applied. Two insertions at one place are also
  both applied, ours first. That covers the common case of a shared note that both sides append to, a log or a
  list. Anything else is a conflict.
- Conflicts are overlapping edits, an edit against a deletion, or two different new files at one path. Each is
  reported (`conflict edit/edit 12.7`) and then resolved by the rule. **`both`** is the default. It keeps
  P + O' + T' + S: the two texts with their common prefix P and suffix S kept once, ours first, and an edit wins
  over a deletion. `ours` and `theirs` take one side, and `fail` writes nothing.
- Order: B's surviving files in B's order, then O's new files, then T's. A merge of one side with an unchanged other
  side is that side, byte for byte.

**Why `both` is the default.** Text is token ids, with no lines to align and no meaning to reconcile. That leaves
three choices for two rewrites of one note: pick one, refuse, or keep both. Picking one loses a write silently.
Refusing fails a chat save that nobody is watching. Keeping both loses nothing: each side's text is a subsequence
of the result. The report names the conflict, and a reader (a model or a person) sees both versions in save order.
A memory that agents share should lean towards remembering too much. Where it must not, `rule=fail` makes the
caller decide.

### Concurrent saves

`tfs/shared.py` (Python, because it spawns the tool and takes a file lock, which tern has neither of):

- **Pinned snapshots.** A conversation mounts the image as it was when the conversation started. The bytes are
  copied to `IMG.snap/<sha>.tfs` and mounted from there, page-ins included, for the conversation's life. Its file
  indices (the k of `<|fs_new_k|>` in its context) never shift, whatever others save. A later conversation mounts
  the image as it is then.
- **Merge on save** (optimistic versioning). A save carries its base, the bytes the conversation mounted or last
  saved. Under an exclusive `fcntl` lock on `IMG.lock` (so separate processes and servers coordinate too), it
  runs `tfs_image merge BASE DISK MINE`, compiled once into `build/tfs_image/`, and replaces the image atomically
  (a temporary file, then `os.replace`). The conversation's next base is what it saved. A save with no
  intervening saves is the same merge with an unchanged side, so it writes the conversation's files exactly.

`tfs/chat.py` uses it when the chat runs with `--fs-image`. Conversations are told apart by their text: a prompt
continues the conversation whose context it extends. **Save image** merges, and the reply lists any conflicts. The
panel's state (`GET /api/fs`) gains `shared: {mounted, base, disk, behind}`, where `behind` means another
conversation has saved since. Saving to another path still writes the files as they are.

A merge of two full images (32 files of 500 tokens) takes 9 ms compiled and 9 s interpreted. Both write the same
bytes.

### Agents talking through an image

`uv run python -m tfs.agents` (defaults: the toy run's `build/tfs_toy2/tuned/step_01465`, output in
`build/tfs_agents/agents.json`) runs two agents, each its own chat backend, as two servers would be. They share the
tool-tuned toy model from "A toy run" and one image, and nothing else passes between them. Greedy decoding makes
the transcript reproducible:

```text
[A] remember my color is red .   -> <|fs_write|> color <|fs_text|> red <|fs_end|> <|fs_new_0|> ok , i saved your color .
[B] remember my pet is max .     -> <|fs_write|> pet <|fs_text|> max <|fs_end|> <|fs_new_0|> ok , i saved your pet .
[A] save: files=1 merged=False      [B] save: files=2 merged=True conflicts=[]
[A] what is my pet ?  (the same conversation: pinned to the empty image)
                                 -> <|fs_read|> pet <|fs_end|> <|fs_none|> i do not know your pet .
[A] what is my pet ?  (a new conversation)
                                 -> <|fs_read|> pet <|fs_end|> <|fs_data|> max <|fs_done|> your pet is max .
[B] what is my color ?  (new)    -> <|fs_read|> color <|fs_end|> <|fs_data|> red <|fs_done|> your color is red .
[B] what do you know ?           -> <|fs_list|> <|fs_end|> <|fs_item_0|> color <|fs_item_1|> pet <|fs_done|> i know color , pet .
[A] remember my color is green . [B] remember my color is blue .   (both from the merged image)
[A] save: merged=False           [B] save: merged=True conflicts=['edit/edit 30']
[A] what is my color ?  (new)    -> <|fs_read|> color <|fs_end|> <|fs_data|> green blue <|fs_done|> your color is green .
RESULT ok=True checks=8/8 secs=3.0
```

All 8 checks pass. Both notes survive concurrent saves. A pinned conversation does not see later saves. Each agent
reads the other's note, paged in from disk. A listing shows both notes. The conflict is reported, and rule `both`
keeps both writes. In the last turn the net pages in "green blue" exactly, but the toy model's answer repeats only
"green". It was tuned on one or two values joined by "and", and the net's work ends at `<|fs_done|>`. A model tuned
on merged notes would need such texts in its SFT data.

### Tests

`tests/test_tfs_shared.py`:

- `tests/tfsimg_test.tern` (format, limits, diff, every merge case and rule) passes interpreted and compiled.
- Images from `disk.save` re-encode to the same bytes, and images from the tool load in `disk.load`, in both
  implementations, up to an 8-token path and a 510-token text. Both implementations print the same `ls` and the
  same merge report and write the same merged bytes.
- 30 random three-way merges with appends, overwrites, deletions and colliding new files, conflicts included: every
  edit of either side is a subsequence of the merged text, appends on both sides give base + ours' + theirs', and
  the files come in the stated order. Merging with an unchanged side returns the other side exactly.
- Eight writers commit one image at once from one base, each with its own lock handle. All 8 new files and all 8
  appends to a shared log survive, 7 saves merge, and a conflicting save with `rule=fail` leaves the image
  unchanged.
- Two chat backends on one image (`test_chat_shared`): forced acks, a pinned conversation answering `<|fs_none|>`
  for a file the other saved later, a new conversation paging it in, and repeated saves from one conversation
  merging with the other's.

### Images beside crowd checkpoints (design notes, not built)

The crowd system (docs/crowd_training.md) ships a checkpoint per round by torrent, with its SHA-256 in each job. An
image would ride along the same way:

- **Ship.** A merged checkpoint's round carries `STEP/tfs/` (the net, the same for every round of one V0) and
  optionally a `memory.tfs`. The image is small (at most 32 × (8 + 510) × 3 bytes, about 50 KB), so it can go
  inline in the job or as a second file in the round's torrent, with its SHA-256 next to the checkpoint's.
- **Merge.** Volunteers who change the image (agents running on the checkpoint) return it with their result. The
  coordinator folds the returned images into the round's image one by one, each against the round's image as
  base, with `tfs_image merge`, the same tool as the chat's save. By groups, a sub-coordinator folds its group's
  images first. The fold is order-dependent only in conflicts, and rule `both` keeps every write. The round's
  report lists the conflicts.
- **Trust.** Training results are verified by replay. Image edits can't be replayed without the agent's
  conversation, so an image from an untrusted volunteer should be merged under `rule=ours` (the coordinator's text
  wins conflicts) or kept per volunteer and mounted only by that volunteer.
- **Limits.** 32 files a round is a hard ceiling. A crowd memory would need several images by topic, or a larger
  net (more file slots: `examples/wire/fs_net.tern`'s NF).

## Persistent memory

```sh
uv run python -m chat --model STEP --backend ref --fs-dir users/ --fs-persist     # one image per user, kept up to date
uv run python -m chat --model STEP --backend ref --fs-image notes.tfs --fs-persist  # one image for everyone
```

Shared images make memory last across conversations when someone presses Save. With `--fs-persist`, every reply
ends with that save. The backend decodes the files from the net's state and commits them to the image through
`tfs/shared.py` (merged with whatever other conversations saved since this one's base, under the image's lock, and
renamed into place atomically). The next conversation mounts what the last one wrote. Nothing is kept beside the net's
state: a file is in the image because the net acknowledged its write (`<|fs_new_k|>` or `<|fs_ok_k|>` in the
context). `tfs/disk.py` `save`, used by Save to another path, is atomic too.

- **Users.** `--fs-dir DIR` keeps one shared image per user, `DIR/USER.tfs`, created empty at the user's first
  conversation. The client sends `fs_user` with `/api/generate` (the Filesystem panel has a User field when the server
  runs with `--fs-dir`). Without it, the user is `default`. `GET /api/fs?user=U` and `POST /api/fs/save {fs_user}`
  take the same user. A user name is 1..64 of `A-Z a-z 0-9 . _ -`, not starting with a dot. There is no
  authentication: the name chooses the image, so this is for one person's server or a trusted group.
- **Conversations.** A conversation mounts its pinned snapshot for all its turns (above), because its re-sent history
  already holds its own writes. Mounting the newer image would list those files twice, once as stubs and once as
  writes, and the file indices in the context would be wrong. The client sends `fs_session`, a new id per
  conversation (Clear conversation makes a new one). With an id, a regenerated or edited turn stays on the
  conversation's snapshot. Its reply's save then drops what the cut turns wrote, as a three-way merge against the
  conversation's last save, since those turns are no longer in the conversation. Writes other conversations made
  stay. Without an id, `shared.Conversations` matches by text, as before.
- **Read counts.** After every reply, the reads that found a file are counted in `USER.tfs.reads.json` (path ids →
  reads). The panel shows them, and they are what sleep (below) chooses its files by.
- The reply's last sampled token is now stepped through the decoder before the files are decoded. When generation
  stops at `max_new` right after a forced ack, that ack is what makes the write count.

`tests/test_tfs.py` `test_chat_persist` covers two users, a new conversation that mounts the previous one's write and
pages it in, an overwrite in a continued conversation (the image updated, the snapshot kept, no duplicate stub), a
generator closed early (as the server does at a stop) still writing back, and a bad user name.
`test_chat_continuation_by_text` covers the fallback without session ids. Through the HTTP server with the toy model,
alice saying "remember my color is red ." in one conversation and "what is my color ?" in a new one gets
`<|fs_read|> color <|fs_end|> <|fs_data|> red <|fs_done|> your color is red .`, with the text paged in from
`alice.tfs`. Bob asking the same thing gets `<|fs_none|> i do not know your color .`.

## Sleep: consolidating hot files into the weights

The model can't learn a fact at chat time (docs/fact_editing.md). tfs keeps facts in the net instead, so every
answer costs a read call, and without the filesystem the model knows nothing. `edit/sleep.py` (docs/sleep.md)
consolidates edited facts into a grown layer by distillation. `tfs/sleep.py` asks the same question here: can the
files a user reads most move from their image into a copy of the model's weights, and what does that cost?

```sh
uv run python -m tfs.sleep --step build/tfs_toy2/tuned/step_01465 --dir build/tfs_sleep --tag sleep_r50 \
    --tokens 1000000 --replay 0.5 --hot 6 [--stale 0.5] [--image USER.tfs]
```

**The method: fine-tuning on Q→A without the read call.** Sleep data has two kinds of session. Half are the user's
own sessions, with the user's image mounted (the stubs in the context, as in chat). In them, a question about a
**hot** file is answered straight from the weights ("your city is cake ."), with no read call and the answer trained.
A question about a cold file goes through the filesystem as before, and so does a question about a hot file that
was overwritten earlier in the session, because the weights hold the old value. Writes, unknown paths and small talk
are as before. The other half are tfs/sft.py's generic sessions (other users, random files, every question read),
as replay. `--stale S` makes a share S of the user's sessions overwrite a hot file and ask for it later. Training
runs the compiled trainer with `from=` the tool-tuned step: 1M tokens, the default lr and schedule, 2 threads.

These runs used `build/tfs_toy2/tuned/step_01465` with the 106-token protocol, from before delete. With the current
net, upgrade a copy first (`tfs.merge OLD NEW/step_N`, above) and pass that step. Old ids are unchanged, so the
sleep data and the user's image stay the same.

**The setup.** The user's image has 12 files of the toy grammar (one or two values each). Its read counts are
simulated, 300 reads Zipf(1.2) over the files in a random order, as `--fs-persist` would leave them in
`IMG.reads.json`. The 6 most-read files (118, 55, 30, 21, 16 and 16 reads) are hot, and the other 6 (4..13 reads) are
cold. The evaluation is 100 held-out sessions of the same user (other draws, 2..4 turns, 228 questions). Each
question names a hot file (92), a cold one (113), or a hot one overwritten earlier in the session (23). Writes go to
hot files 70% of the time. Generation is greedy. Recall means the reply contains the value the user gave last. It is
measured in three modes:

- **fs**: the net and the image, as in chat;
- **nofs**: the net's logits off, the image's stubs still in the context (the model alone, in the context it was
  trained in);
- **bare**: no net and no stubs (BOS, then the conversation).

"direct" is the share answered without a call. The costs are the masked loss on the toy run's tool-use validation
sessions (`sft_data/valid.bin`, 32k tokens), the loss on its tool-free dialogues (`base_data/valid.bin`, 16k), and
tfs/evaluate.py on 100 generic sessions (359 turns, 164 reads of existing files).

| | before (the tuned model) | sleep, replay 0.5 | sleep, replay 0.5, stale 0.5 |
|---|---:|---:|---:|
| hot, fs: recall / direct | 100% / 0% | 100% / 99% | 100% / 93% |
| **hot, nofs: recall** | **0%** | **99%** | **89%** |
| hot, bare: recall | 0% | 36% | 33% |
| cold, fs: recall / direct | 100% / 0% | 100% / 0% | 100% / 0% |
| cold, nofs: recall | 0% | 0% | 0% |
| **overwritten hot, fs: recall** | **100%** | **17%** (83% answered stale from the weights) | **91%** (9% direct) |
| tool-use val loss (masked) | 0.0317 | 0.0348 (+10%) | 0.0345 (+9%) |
| tool-free dialogue loss | 4.04 | 3.73 | 3.62 |
| generic sessions: call / reply / recall | 100% / 100% / 100% | 99.7% / 99.7% / 100% | 99.2% / 98.6% / 98.2% |
| training time (shared 4-core container) | | 30 min | 20 min |

What this shows:

- **Consolidation works for the files it targets.** Without the net, recall of the hot files goes from 0% to 99%.
  The model answers them directly, and with the net beside it they still score 100%. A read call and its forced
  tokens (5..8 positions) are saved on each of them.
- **No bleed to the cold files.** They are still always read (0% direct), still 100% with the filesystem, and still
  0% without it. The weights hold only the six hot files.
- **It depends on the context.** With no stubs (bare), hot recall is only 33..36%. The model learned "these six
  paths, in the context of this user's image", not the facts free of context. Sleep data with the stubs left out
  would be the next try.
- **The serious cost is staleness, and the naive version fails it.** A hot file overwritten in the session must be
  read again, since the weights hold the old value. With the overwrite rule present but rare in the data (a few per cent of
  user turns), the model answered 83% of those questions from its weights, wrongly: recall 17%, against 100% before
  sleep. A sleep that does this is worse than no sleep for any user who updates a hot fact. Making the case common
  (`--stale 0.5`) brings it back to 91%. That costs some of the gain (hot without the net 89%) and some general tool
  use. The 9% left are still stale answers, a failure the filesystem alone never makes.
- **General costs are small but real.** The tool-use val loss rises 9..10%. On generic sessions, which ask other
  users' values for the same paths, the stale-trained model makes 4 to 5 more wrong turns in 359 (call 99.2%, recall
  98.2%). The cause wasn't examined, but answering another user's "my city" from this user's weights is the obvious
  candidate. A consolidated checkpoint is therefore per user. The tool-free dialogue loss falls (4.04 → 3.62),
  probably because direct answers look like that corpus. The tool-tuned model had already lost it (the base
  scored 0.50).

So at toy scale, fine-tuning on Q→A consolidates hot files into the weights with no bleed to cold ones. But it is
only safe with a filesystem that stays the source of truth, and with data that teaches the model to defer to a fresh
write, and even then about 1 in 10 overwritten facts comes back stale. The image is never changed by sleep, so a
deployment can always fall back to the net. A safer variant would keep the read call and let the weights only
predict the paged text (a cache that the forced `<|fs_data|>` tokens check), or would invalidate a consolidated file
at its first write. The first is now built (`--cache`: `cache_session`) and runs inside the always-on loop, [tfs_loop.md](tfs_loop.md), with its measurements there. Every number here is one seed of one toy model (d128 L4) on one made-up user.
The results are in `build/tfs_sleep/results.json` (git-ignored).

## Interpretability

The net is a circuit whose every head and case wire is known, and the toy model's copies have known sources, so tfs
is a benchmark for `lens/`. [tfs_lens.md](tfs_lens.md) scores attribution graphs, attention, DLA, activation patching
and the head survey on the toy model and on the net (`python -m tfs.lensbench`), and adds a net-aware logit split
(logit = base + bump).

## Proofs of retrieval

[tfs_proofs.md](tfs_proofs.md): an image's owner publishes a SHA-256 root of it (`examples/tfs_proof.tern commit`),
and the server gives a certificate with each transcript. The verifier re-runs the filesystem's semantics over the
transcript, with the texts that were read opened against the root. It accepts only if every forced token is right
for that image and no reserved token appears unforced, so every `<|fs_data|>` block is a committed file's text (or
an earlier write's). It trusts neither the model, the net nor the runtime, and takes milliseconds at 16k positions.

## Limits

- 32 files, paths of 1..8 tokens, 16384 positions in a session, mounted files of at most 510 tokens. No search inside
  files, no partial edits, and no links (qwenFS has `link_files` and backlinks; tfs leaves them out).
- Deleting does not free a slot within a session: 32 paths per session, deleted ones included. Saving and mounting
  the image compacts them.
- A delete removes the file from the filesystem, not from the context. The text written before is still in earlier
  positions, and the model can still quote it from there (the net never reads it again). A mounted file's text is
  never in the context, so deleting a mounted file that has not been read leaves nothing behind.
- A checkpoint merged before delete (V0 + 106, such as `build/tfs_toy2`'s) no longer loads with the current net
  (`Net` and `FSModel` check the layout). `uv run python -m tfs.merge OLD_STEP NEW_RUN/step_N --check 3` upgrades it
  exactly. Its SFT data and images stay valid, because no id moved.
- Calls are matched on token ids. The chat client sends text, and a BPE tokenizer may encode an earlier call's path
  differently when it is re-encoded, which the net would see as another file. The chat backend therefore reuses the
  last conversation's own ids for the part of the prompt that repeats it (`TfsBackend.keep_ids`). Another client
  needs to keep the ids too.
- The net runs in numpy beside the hybrid's reference decoder. It is not yet in the compiled decoder
  (`examples/hybrid_int_gen.tern`) or on the GPU.
- The model still decides whether to call. When the model answers from the conversation instead, the net cannot help
  (qwenFS reports the same).
