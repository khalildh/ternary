# tfs proofs: provable retrieval from a committed disk image

[tfs](tfs.md) forces the reply tokens of a filesystem call: after `<|fs_read|> PATH <|fs_end|>` the merged model must
write `<|fs_data|> TEXT <|fs_done|>`, with TEXT the latest text written to PATH. This page is about proving that to
someone who does not trust the server: **the tokens forced in a read response really are file k's text from a
committed disk image**, so nothing in the forced part can be made up.

| part | file |
|---|---|
| commitment, prover, verifier (and the filesystem's semantics, a second implementation) | `examples/tfs_proof.tern` |
| tests: agreement with the spec, honest sessions, tampering | `tests/test_tfs_proof.py` |
| measurements (toy model sessions, long sessions, the STARK cost of the net) | `scripts/research_tfs_proofs/measure.py` |

```sh
T=examples/tfs_proof.tern
uv run python -m tern $T commit notes.tfs [SEED]                  # root 3f9c... : publish it (sign it, pin it, ...)
uv run python -m tern $T prove notes.tfs session.ids s.cert [SEED] # the server: a certificate for one transcript
uv run python -m tern $T verify 3f9c... session.ids s.cert          # anyone: ACCEPT + one line per read, or REJECT
uv run python -m tern.compiler $T --run -- verify ...               # the same, compiled (milliseconds)
```

A transcript file is the session's token ids (BOS first), separated by whitespace. `SEED` is a file of secret bytes
that salts the commitment (below).

## The statement

**Accepting `verify R τ cert` means:** τ starts with BOS and the mount stubs of exactly the n files committed under R,
in order and with their paths (`<|fs_write|> PATH <|fs_mount|> <|fs_end|> <|fs_new_k|>`, `tfs/disk.py`), and then, at
every position of τ:

1. where the filesystem's semantics (`tfs/ref.py`: write / read / list / delete, acks, errors, the 32-file limit)
   force a token, given τ so far and the committed image, τ has that token. In particular every read's response is
   `<|fs_data|> TEXT <|fs_done|>` with TEXT the latest text of the path read (`<|fs_none|>` once it is deleted): **the committed text of file k** when
   the file's latest write is its mount stub, or the text of the latest write of it earlier in τ;
2. where nothing is forced, τ has no reserved token (`<|fs_data|>`, `<|fs_done|>`, `<|fs_none|>`, `<|fs_err|>`, the
   acks, the list items, the delete acks `<|fs_del_k|>`, `<|fs_mount|>`). So **every data block in τ is a real read**: a block the model (or anyone)
   wrote on its own is rejected, and a client can mark each block's span as verified.

The verifier also prints each read (its position, path, file index, and whether the text came from the image or
from a write in τ) and says when τ ends inside a forced response (a session cut short).

Rule 2 is what makes fabrication detectable, and it mirrors the merged model: where the net is silent the reserved
tokens' logits drop by B · nb (`tfs/model.py`), so an honest model never writes one unforced.

### Threat model

| | |
|---|---|
| **trusted** | the root R (it comes from the image's owner, out of band: signed, pinned, published); SHA-256 (collision resistance makes the commitment binding: another image with the same root needs a collision); the filesystem's semantics as written in the verifier; the verifier's own copy of τ |
| **not trusted** | the server; the merged model; the fs net (`examples/wire/fs_net.tern`) and the claim that it implements the spec; the runtime that mounts the image and pages texts in (`Mount`, `add_virtual`); the image file on the server; the prover |
| **guaranteed** | the two rules above: every forced token (acks, errors, listings, every data block) is the one the semantics give for this image, and no reserved token appears unforced |
| **not guaranteed** | see [Limits](#limits): the model's own words (including its answer that repeats the data), whether it called at all or called the right path, the image's truth, which root is current, the detokenized text |

Nothing about *how* the tokens were produced is claimed. Any process that writes a conforming transcript passes,
and the server's net is not checked. That is deliberate: the guarantee the reader wants is about what the tokens
are, and it then does not depend on the net being correct (fuzzed against the spec, not proved) or on the runtime.

## Why this statement (and not a STARK of the net)

Three options were on the table.

**(a) Prove the fs net's whole evaluation over the transcript** with wire_stark ([wire_stark.md](wire_stark.md)):
"the net with hash H, run on τ with the image's pages, forces these tokens". Its ReGLU part fits wire_stark's AIR
as is, measured below: **8,756 trace rows per position**, about 1 s of one core per position (16 positions:
140,096 rows, 16.9 s, 452 KB, 29 ms to verify). A 90-position toy session would take ~70 s (788k rows, padded to
2^20), and the 16,384-position limit ~5 hours and ~400 GB of prover memory with this prover. The 51 attention heads
are not in that figure. They are exact hard reads, but a sound proof must show the winner of each read, and
attending to all previous keys is quadratic (16k positions × 51 heads: ~7 · 10^9 score checks). A linear proof is
possible because each head is one of five kinds (docs/tfs.md "head kind"). A latest(flag) head is a running "latest
flagged position" column, and an abs(target) head is a LogUp read of the target position's values. A lookup(path)
head is a membership read into the records table, plus a non-membership argument for "not found". An index(k) or
live(i) head is a set of per-file "latest event" columns. Each kind also needs a one-time check of the exported head's scores (the GAP), and the lemma that `iexp` of a score
32 nats down is exactly 0. That is a multi-table AIR that wire_stark does not have yet. Even done, (a) proves
less about the meaning: its statement is "the net computed this", and that net = spec is only fuzzed.

**(b) The narrower statement above**, with a hash commitment to the image. Its truth is a function of τ and the
image alone. A verifier that has τ (it is the conversation) can decide it by re-running the semantics, which takes
O(|τ|) work and milliseconds. The only thing it lacks is the image, and the certificate supplies just the part it
needs: the texts that were read, opened against the root. No SNARK is needed for soundness. The statement is
strictly stronger about meaning than (a), and costs about 10^4 times less.

**(c) A STARK of the semantics' state machine** (the spec as an AIR over τ, the image as a committed table). It
gives the same guarantee as (b). It pays off only if the verifier must not read τ (succinctness) or must not see it
(zero knowledge, which wire_stark does not have). Both are next steps (below), not needs of the question asked here.

So (b) is the prototype, and (a)'s wire part is measured to put a number on the alternative.

## The commitment and the certificate

All hashes are SHA-256. Tags are ASCII followed by one zero byte, u32 is 4 bytes little-endian, and ids are 3 bytes
each (as in the image file). Every field has a fixed length or a length prefix, so the encodings are unambiguous.

```text
salt_k = SHA256("tfs-salt" 0 || SEED || u32 k)            32 zero bytes without a seed
text_k = SHA256("tfs-text" 0 || salt_k || u32 len || text ids)
leaf_k = SHA256("tfs-leaf" 0 || u32 k || u8 plen || path ids || text_k)
root   = SHA256("tfs-root" 0 || u32 V0 || u32 n || leaf_0 || ... || leaf_{n-1})
```

The certificate is text:

```text
tfscert 1
v0 256
files 3
open 0 <salt_0 hex> 3 11 12 13          a file some response copied from the image: its salt and text
digest 1 <text_1 hex>                   any other file: its text digest only
digest 2 <text_2 hex>
end
```

The verifier takes the paths from τ's stubs, the text digests from the certificate (computed from the opened text
for an opened file), rebuilds the root, and compares it with R. Then it runs the semantics over τ. A read of an image
file the certificate does not open is rejected. There are at most 32 files, so the verifier rebuilds every leaf
(it needs every path anyway, since the stubs are in τ), and a flat list of leaves serves as well as a Merkle tree.

**Salts.** Without a seed the commitment is binding but not hiding: the digest of a short, guessable unread text
("the pin is 1234") can be found by trying candidates. With a seed (the owner's secret, which the server must also
hold, since it holds the texts), every unread text is hidden, its length included. The paths and the number of files
are not hidden: the stubs put them in the context.

## Results

`tests/test_tfs_proof.py` (compiled tool; one test checks the interpreter gives the same output):

- **The two semantics agree.** On 8 random sessions of `ref.session` (5..40 calls, half on an 11-token vocabulary so
  that paths and texts collide, malformed calls included), the forced token after every position equals
  `tfs/ref.py`'s.
- **Honest sessions are accepted.** Four images of 1..6 files, 30 calls each (reads of mounted files, overwrites,
  new files, listings, missing paths). Every data block is reported, and the certificate opens exactly the image
  files a response copied from.
- **Tampering is rejected:**

| tamper | rejected because |
|---|---|
| a token of a data block changed | "the filesystem forces 12, the transcript has 14" |
| a data block appended where nothing was read | "reserved token ... where the filesystem forces nothing" |
| a data block cut short | the next token is not the forced one |
| an ack dropped after a write | the same |
| verified against another image's root (one text token differs) | the root rebuilt from τ and the certificate is not R |
| an opened text changed in the certificate | the same |
| a stub's path changed in τ | the same |
| the opening replaced by the file's (correct) digest | "reads image file 0, which the certificate does not open" |
| a mount after the stubs; stubs missing | rejected (a reserved `<|fs_mount|>` unforced; the stub check) |
| a salted commitment checked as unsalted | the roots differ (and the salted one verifies) |

**Toy sessions with the real model** (`measure.py toy OUT/step_01465 --n 100`): `tfs/evaluate.py`'s held-out sessions, the merged
and tool-tuned toy model of docs/tfs.md (`build/tfs_toy2/tuned/step_01465`, d128 L4, V0 = 256) generating greedily
with the net beside it, 1..3 files mounted from a real image. Each transcript is proved and verified with the
compiled tool (wall time per process, including its start; x86-64, shared machine). The toy model was merged
before delete landed (#224), so it is first upgraded to the 139 tokens (`python -m tfs.merge STEP OUT/step_01465`,
into a scratch directory), which keeps its old tokens' logits bit for bit:

| | sessions | accepted | positions (mean) | certificate (mean) | prove (median) | verify (median) |
|---|---|---|---|---|---|---|
| with the net | 100 | 100 | 92 | 177 B | 5.7 ms | 4.3 ms |
| the same model alone (`--no-fs`) | 100 | 0 | 87 | | | 5.3 ms |

Without the net the model makes the same calls but cannot produce the forced tokens. Every such transcript is
rejected, at the first forced token the model got wrong (an ack, or the `<|fs_data|>` of a read). That is exactly the
case the proof exists to catch: a reply that looks like a read but did not come from the image.

**Long sessions** (`measure.py scale`; V0 = 32768, synthetic sessions):

| positions | files × text tokens | certificate | prove | verify |
|---|---|---|---|---|
| 1,000 | 4 × 100 | 1.5 KB | 5 ms | 6 ms |
| 4,000 | 32 × 100 | 14.9 KB | 5 ms | 5 ms |
| 16,000 | 32 × 510 | 57.4 KB | 11 ms | 12 ms |

The certificate is up to 32 digests plus the texts read from the image. Proving and verifying are linear in the
transcript, and at the context limit they cost less than one model step.

**Option (a)'s wire part** (`measure.py stark 1 4 16`): the fs net's ReGLU circuit (V0 = 256: 2,329 wires, 1,626
ReGLUs, 8,784 trit weights per position) over the last P positions of a session, with the heads' outputs, features,
positions and constants as public inputs, proved by wire_stark (1 thread). This proves the case logic given the heads' reads, not the reads themselves:

| positions | rows (padded) | B | proof | prove | verify (+ setup) |
|---|---|---|---|---|---|
| 1 | 8,756 (16,384) | 15 | 273 KB | 1.0 s | 8 ms (+0.17 s) |
| 4 | 35,024 (65,536) | 15 | 341 KB | 4.3 s | 12 ms (+0.67 s) |
| 16 | 140,096 (262,144) | 15 | 452 KB | 16.9 s | 29 ms (+2.8 s) |

## Limits

- **Only the forced part is covered.** The model's own words are not checked, and that includes the answer it
  writes after `<|fs_done|>` ("your car is red"), which copies the data block. The model can still misquote there.
  The verified quote is the data block itself, so a client should show that span (marked verified), not trust the
  paraphrase.
- **Calls are the model's.** Whether it called at all, and whether the path it chose is the file the user meant, are
  not covered. When the model answers without calling, there is nothing to verify (docs/tfs.md "Limits").
- **Token ids, not text.** The proof is about ids. Rendering them needs the tokenizer, which the root does not
  commit yet. A verifier must decode with the right tokenizer.json.
- **The whole transcript is needed and is seen.** The verifier re-runs the semantics from BOS, because an earlier
  overwrite changes what a later read must return. A third party cannot check one read without the conversation
  before it, and nothing is zero-knowledge about τ.
- **Which root.** A root fixes one image. Whether it is the current one, and who signed it, is out of band. A server
  could prove against an older root the client still accepts.
- **Truncation.** A transcript may end inside a forced response. The verifier accepts the prefix and says how many
  forced tokens were still to come.
- **Not audited.** SHA-256 is `tern/std/sha256.tern` (tested against known digests, `tests/sha256_std_test.tern`).
  The semantics are a second implementation, checked against `tfs/ref.py` on random sessions, not proved equal. If
  both share a misunderstanding of the intended filesystem, the proof certifies the misunderstanding.

## Next steps

- **Open by reference.** The opened text is already in τ, as the first data block read from that file, so the
  certificate could carry only the salt and let the verifier hash the block. That makes it at most 32 × 32 bytes.
- **Commit the tokenizer** (its hash in the root header), so that a verified span renders to a definite string.
- **In the chat**: `GET /api/fs/proof` with the root and the certificate for the current conversation, and the client
  verifying it (e.g. the tool compiled to WebAssembly, docs/wasm.md, not tried) and marking verified spans.
- **Selective disclosure** (prove one read to someone who must not see the rest of the conversation) needs (c) with
  zero knowledge: τ committed, and the semantics' state machine proved over it. In AIR terms that is a
  running-state table plus LogUp reads of the image, small next to (a) (tens of columns per position, not 8,756
  rows).
- **Binding the deployed net** (option a) if an audit needs it: the multi-table AIR with the four head kinds as
  linear arguments, sketched above.
