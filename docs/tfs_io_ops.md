# In-forward I/O ops: a second I/O option for compiled tools

Every compiled tool so far does its I/O **at the token level** ([tfs.md](tfs.md) mounting and paging,
[tfs_fetch.md](tfs_fetch.md), [tfs_fetch2.md](tfs_fetch2.md), [tfs_fetch3.md](tfs_fetch3.md), the self-calls and the
messages). The net forces a token (`<|fs_data|>`, `<|h_send|>`), the runtime sees it between two positions, acts, and
pages the result into the net's copy head as virtual KV entries, which the next positions read. This page adds a
second option beside it: **I/O ops inside the forward pass**, memory-mapped-I/O style. Token-level I/O stays the
default; the new option is selected per decoder (`io=`), per tool (the ports it installs) and per capability.

| file | what |
|---|---|
| `tfs/io_ops.py` | the capabilities (`DiskRead`, `NetPipe`), the I/O log and its replay, the training guard, the ports (`fs_port`, `fetch2_port`), `attach` |
| `tfs/net.py` | `Decoder.ports`: a head served by a port (6 lines; empty by default) |
| `tfs/model.py` | `ToolModel.decoder(mount, tmax, io=None)`: io's ports on the merged decoder; with the fs port the mount's page-ins are off |
| `tfs/sleep.py`, `tfs/sft.py` | the guard on the training paths (`trainer`, the data builders) |
| `scripts/research_tfs_io/measure.py` | the measurements below |
| `tests/test_tfs_io_ops.py` | the tests |

```python
from tfs import io_ops as IO
io = IO.IO(IO.DiskRead("notes.tfs"), log="io.jsonl")    # IO() holds no capability: every op denied, the op inert
d = model.decoder(mount="notes.tfs", io=io)             # the fs port on the net's copy head; no page-ins
...
d = model.decoder(mount="notes.tfs", io=IO.IO(replay="io.jsonl"))   # offline: the logged results, no I/O
IO.verify("io.jsonl")                                    # the SHA-256 chain
```

## The op

A port turns one **abs head** of a tool net into a memory-mapped device. An abs head (examples/wire/toolnet.tern,
fs_net.tern) reads the position whose base-32 digits are on three wires: those wires are the address bus, and the
nets already compute them. At every position, before the head attends:

1. if the port's **trigger wire** is 1 and the address is in the port's **region**, the head does not attend. The op
   decodes its arguments from the address, calls its capability, and writes the result into the head's output wires:
   exactly the value a hard read of the corresponding virtual entry returns (`net.virtual_kv(head, [(addr,
   payload)])`), so every wire downstream sees the same integers;
2. otherwise the head reads the context as usual (no virtual entries exist).

The result lands in the same forward pass that asked for it: latency 0, no page-in step, no request / response
tokens, no virtual KV.

**The filesystem's read port** (`fs_port`). Head `copy`; region the mounted files' virtual blocks VB + 512 k + 1 + i
(VB = 16384); trigger `last_mark`'s DATA output (the latest marker is `<|fs_data|>`: a read is being answered). The
address gives (file k, offset i); `disk.read(k, i)` returns that token of the image's file, or `<|fs_end|>` just past
its text. An overwritten mounted file's source is a context position, so its reads never hit the region and are
copied from the context as before; a deleted one never gets `<|fs_data|>`. Nothing in fs_net.tern changed: the
address, the trigger and the head are the exported net's own wires.

**Fetch v2's tape port** (`fetch2_port`, the optional network op). Head `copy` of fetch2_net.tern; its address is
VB + pos − d, d the latest `<|h_send|>`. The first position that addresses a new send's tape (the `<|h_send|>` token's
own position) runs `net.send(scheme, HOST:PORT, request bytes)`, the request block read from the context before it as
the token-level runtime reads it, and keeps the response tape for the positions after; each position's head output is
its tape window. In fetch v2 the request bytes are tokens the net forces (that is its design: the allowlist applies to
exactly what is sent), so this op removes the page-in step, not the request tokens. It is here to show the mechanism
behind the network capability, and is tested only against a local server.

## Capabilities: the safety boundary

The op can only do what its capability allows, and a decoder holds none unless given. With no capability an op is
**denied** (logged, `why: no capability`) and its result is the device's "nothing": a mounted file reads as empty
(`<|fs_data|> <|fs_done|>`), a send as a refused connection (the tape `[CFAIL]`, so `<|fetch_fail|>`).

- `DiskRead(image, files=None, max_tokens=2^20)`: read-only and bounded. It reads tokens of one TFS1 image's files:
  no other path, no write, no offset past the end of a file, only the indices in `files`, at most `max_tokens` tokens
  per run. A file's text is read from disk once, on its first token (counted in the image's `reads`, as page-ins are).
- `NetPipe(allow, max_bytes=8192, timeout=10, loopback=None)`: fetch v2's pipe (tfs/fetch2_rt.py), so its runtime
  checks are reused, not rewritten: an explicit non-empty allowlist (the constructor refuses an empty one), the target's
  origin on it, every resolved address public (no loopback, private, link-local, multicast, reserved), the connection
  to the checked address, a byte cap (then CUT) and a time cap. `loopback={target: port}` maps targets to 127.0.0.1
  and lifts the address check: the tests' flag, never set by the chat or any runtime. Off by default: nothing creates
  a NetPipe unless asked.

The net still applies its own rules (fetch v2's compiled allowlist, the filesystem's paths), but the boundary that
matters is the capability: it is the only code that touches the disk or the network, and it is small enough to audit.

## The I/O log

There are no tokens in the transcript for an in-forward op, so **every invocation is logged**, denied ones too. One
JSON line per op:

    {"i", "pos", "tool", "op", "args", "status": "ok" | "denied", "why"?, "result", "result_sha256", "prev", "sha256"}

`sha256 = SHA-256(prev + canonical JSON of the entry without it)`, `prev` the entry before's (64 zeros first): a hash
chain, so an edited, dropped or reordered entry breaks `verify`. The result itself is logged (a token id; a response's
bytes in hex), which makes **replay** possible: `IO(replay=log)` holds no capability, re-feeds the logged results in
order, and refuses (`ReplayMismatch`) any op whose position, op or args differ from the log's. A replayed run does no
I/O, needs neither the image nor the network, and gives the same tokens, the same logits and a log with the same chain
head.

## Never during training

A training forward pass must not touch the disk or the network: a teacher-forced batch would run every op it addresses,
and gradients would flow through whatever the outside world said. The guard:

- `with io_ops.training():` (or `@io_ops.guarded` on a function; or `TFS_IO_TRAINING=1` in the environment, for
  subprocesses) makes every live capability refuse with `IOGuardError`, at `attach` (a decoder cannot be built with
  one) and at every call (defense in depth). Replay is allowed: it does no I/O.
- It is on in `tfs/sleep.py` (`trainer` runs the tern trainer under it and sets `TFS_IO_TRAINING=1` in its
  environment; `build`, the sleep data) and `tfs/sft.py` (`build`, the SFT data).
- The teacher-forced `Net.forward` has no ports at all, and the tern trainers (`hybrid_int_train`) do not run the tool
  nets: the tools are merged beside the trained model, never inside its training forward. So the guard covers the
  Python paths that could build a decoder with a capability; the trainer cannot reach one.
- Evaluation and SFT scoring that decode with tools use token-level I/O unless given `io=`; scoring a logged run
  teacher-forced is done with `IO(replay=log)`.

## Measured

`scripts/research_tfs_io/measure.py` (runs under build/tfs_io/, 1 thread, `nice -n 10`, on a shared x86-64 Linux
container, so the timings are noisy). The fs net for V0 = 70; an image of mounted files; random sessions of reads of
mounted files (one in ten an overwrite, one a delete, one a missing path), each driven from the same model-written
tokens twice, every forced token followed: token-level (tfs/disk.py `Mount`, page-ins into the copy head) and
in-forward (`DiskRead` through the port), then once more replayed from the log.

| | small image (8 files, 20..300 tokens) | large image (32 files, 400..510 tokens) | merged decoder (4 files) | fetch v2 net op (local server) |
|---|---|---|---|---|
| sessions / positions | 6 / 7,116 | 2 / 17,052 | 3 / 1,921 | 1 call / 164 |
| forced tokens + fire bits equal to token-level | 6 / 6 sessions (and = the spec) | 2 / 2 (and = the spec) | tokens 3 / 3, logits bit for bit 3 / 3 | yes (the server got identical request bytes) |
| context positions | equal | equal | equal | equal |
| copy-head virtual KV entries, token-level / in-forward | 3,828 / 0 | 13,181 / 0 | | 59 / 0 |
| files read from disk, token-level / in-forward | 23 / 23 | 29 / 29 | | |
| ops logged (denied) | 6,410 (0) | 16,325 (0) | | 1 (0) |
| ms per step, token-level / in-forward / replay | 9.15 / 9.49 / 9.43 | 22.4 / 21.9 / 21.4 | 10.6 / 10.8 / | 16.4 / 18.9 / |
| replay identical (tokens, codes or logits, chain head) | 6 / 6 | 2 / 2 | 3 / 3 | yes, 0 connections |
| log size | 322 bytes per op | 325 bytes per op | | |

Commands: `measure.py --sessions 6 --merged`, `measure.py --sessions 2 --files 32 --text 400,510 --calls 24`,
`measure.py --sessions 1 --fetch2` (results in build/tfs_io/measure*.json).

- **Exactness**: in every session the in-forward run forces the same token with the same fire bit at every position as
  the token-level run, and both equal tfs/ref.py's spec. Through the merged decoder (a small hybrid checkpoint, the
  recipe of tests/test_tfs.py), the logits are equal bit for bit at every position.
- **Context positions**: the same. A read's text is its answer: the model has to see it, so it is forced into the
  context either way. What goes away is the copy head's virtual KV (the paged text of every file read, kept for the
  rest of the session) and the page-in step between positions.
- **Decode time**: no measurable gain. The copy head's softmax over a few thousand extra keys is small next to the
  net's ReGLU levels and its 50 other heads, and the op adds a JSON line and two SHA-256s per token read; the
  differences above (a few percent either way) are within this machine's noise. The fetch op was ~15% slower on its
  one 164-position call (a single short run, not a stable figure). The gain is structural (no virtual KV that grows
  with every file read, no page-in step), not speed, at these sizes.
- **Log / replay**: every replay was identical (tokens, codes, the chain head) with no capability.

## Trade-offs

| | token-level I/O (default) | in-forward I/O ops |
|---|---|---|
| audit trail | in the transcript: the call, the request (fetch v2) and the response are tokens anyone reading it sees | in the I/O log: every op with its args and result, hash-chained; the transcript shows only what the net forced from the results |
| purity / reproducibility | the transcript is the record: re-running it with the same paged entries reproduces the run | the forward pass is impure (it reads the world); reproducible offline only by replaying the log, which is therefore mandatory |
| training risk | none from the runtime (it is outside the forward; training data holds the tokens) | a training forward could do I/O: needs the guard (`training()`, `TFS_IO_TRAINING`), and nets with ports must never be trained through |
| speed / context | a page-in between positions; the paged text stays in the copy head's KV for the session | no page-in, no virtual KV; the same context positions for reads (the answer is forced either way); per-op logging cost; decode time measured the same within noise |
| where the safety boundary lives | the net (compiled allowlist, silence proofs) and the runtime's checks between positions | the capability object (`DiskRead`, `NetPipe`): the only code that touches the disk or the network |
| failure modes | visible: a refused call is a token (`<|fetch_deny|>`, `<|fs_none|>`) | silent in the transcript: a denied op reads as empty / refused; only the log says why |

**Recommendation.** Keep token-level I/O for anything that leaves the machine: network calls belong in the transcript,
where a reader (or a reviewer of the model's behaviour) sees what was asked and what came back, and where no forward
pass is impure. Use in-forward ops for local reads, where the data is already ours and immutable for the run (a pinned
image, a fetch cache): `DiskRead` gives the same tokens with no virtual KV and no page-in, the log makes the run
replayable, and the capability bounds it to one image's files.

## What is left

- The fetch cache (tfs/fetch_rt.py `PageCache`, a TFS1 image) is the natural second `DiskRead` user: v1's copy head
  over a cached page, served by the port instead of paging. Not done here.
- The chat backend (tfs/chat.py) does not offer `io=` yet (a `--fs-io` flag would be one line in the decoder call and
  the log path per conversation).
- Ports exist only in the Python decoders (tfs/net.py); the compiled tern decoders do not have them.
- The log is one line per token read (~300 bytes): a read of a 500-token file is ~150 KB of log. A per-read entry
  (file, offset range, the text's SHA-256) would be smaller, at the cost of a coarser replay check.
