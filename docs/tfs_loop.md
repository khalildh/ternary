# The always-on loop: awake, reflect, sleep

A merged toy model with the filesystem and the self-call tool runs continuously in three states, inside boundaries a
person sets ([rsi.md](rsi.md) "Boundaries"):

1. **Awake.** It serves users through the chat server ([tfs.md](tfs.md) "Chat", `tfs/chat.py`), and the user's image
   is persisted after every reply. A request preempts the other two states at once. Reflection stops at its next
   decoder step. The sleep's processes get SIGSTOP until the user has been idle again for `idle_seconds`.
2. **Reflect** (idle). The model quizzes itself about its own files and its tools' results, and every self-answer is
   **checked exactly** against ground truth the system already holds. Misses are logged with the verified answer.
3. **Sleep.** The verified misses and the most-read files are consolidated into a copy of the weights with
   `tfs/sleep.py`'s **cache variant**, the safer kind of sleep this doc's predecessor proposed ([tfs.md](tfs.md)
   "Sleep"): the read call stays, and the weights only learn to predict the paged text. Then a pinned judge scores
   the kept checkpoint and the candidate, fixed gates decide, and the candidate is kept or rolled back. Every round
   goes into an append-only, hash-chained ledger.

It is **off by default**: `tfs.loop run` exits unless `--enable` is given.

| part | file |
|---|---|
| the runner: states, preemption, reflection, sleep rounds, the chat glue, provenance, replay | `tfs/loop.py` (Python: it spawns and pauses processes, holds the chat server, runs the reference decoder) |
| the gate decision, the pins, the hash-chained ledger | `examples/tfs_loop_gate.tern` (tern; compiled into the judge's directory at init) |
| the judge: the fixed held-out evaluation | `tfs/loop_judge.py` (pinned) |
| the safer sleep's data | `tfs/sleep.py` `cache_session`, `build(mode="cache")`, `--cache` |
| the scripted day's user (HTTP client of the chat server) | `examples/tfs_loop_day.tern` (tern) with `tfs/loop_day.json` |
| the demo's budgets (the person's) | `tfs/loop_demo.json` |
| the summary of a run | `tfs/loop_report.py` |
| the status page | `tfs/static/loop.html`, `GET /loop`, `GET /api/loop` (`chat/server.py`) |
| tests | `tests/test_tfs_loop.py` |

```sh
uv run python -m tfs.loop init --dir build/tfs_loop/day --step build/tfs_msg/askq/step_00159 --config tfs/loop_demo.json
uv run python -m tfs.loop run --dir build/tfs_loop/day --enable --port 8732     # chat on /, status on /loop
uv run python -m tern examples/tfs_loop_day.tern http://127.0.0.1:8732 tfs/loop_day.json build/tfs_loop/day/day.json
uv run python -m tfs.loop_report --dir build/tfs_loop/day
uv run python -m tfs.loop verify --dir build/tfs_loop/day                       # the pins, the ledger's chain
uv run python -m tfs.loop replay --dir build/tfs_loop/day --round 2 [--train]   # the sleep's data (and weights) again
```

## The toy model

The start checkpoint is `build/tfs_msg/askq/step_00159`. It is the self-call toy of [tfs_ask.md](tfs_ask.md)
(d128 L4, the 256-token word-level tokenizer, the filesystem and the self-call tool, depth 2) with copies quoted
([tfs_ask.md](tfs_ask.md) "Quoting"). It reads and writes the user's files through the filesystem net, and answers
multi-hop questions over a fixed world of 20 facts by asking itself. It has no calculator and no fetch tool, so the
verifiers for those are not exercised (see "What is not done").

## Reflection

Each idle period gets a budget of decoder steps (`reflect_tokens`). That counts every forward pass: prompts, replies,
self-calls and both probes. One period:

1. **Self-prompting.** If the notes' queue is empty, the model is asked "what do you know ?" in a conversation with
   the image mounted. The net's list response (the forced `<|fs_item_k|> PATH ...`) is the tool's exact result, and
   it must equal the image's paths, or the loop stops. The model's own reply ("i know city , mom pet , ...") becomes
   its next turns: one question per file it names. A file it left out is a `list` miss and is queued from the tool's
   result. Three questions over the self-call world are queued too, from the training split only (the judge uses
   the test split).
2. **File questions**, each asked twice, in fresh conversations on a snapshot of the image:
   - **through the tool** (`file-tool`): the filesystem net on. The text the net pages in must equal the image's
     text, or the loop stops: the image and the net's decoded state are cross-checked on every read;
   - **from the weights** (`file-weights`): the net's logits off, the stubs still in the context. This is what a
     sleep consolidates.

   The reply is right if it holds the file's text (token ids).
3. **World questions** (`world`) go through `<|ask1|>` with the self-call runtime (`tfs/ask_rt.py`, a budget of 8
   calls and 256 tokens per question) and are checked against the world's facts (`tfs/ask_sft.py` `value`).

A miss is a row of `state/misses.jsonl`: the question, the self-answer's ids and text, the verified answer's ids and
text, its source (`image` or `world`), the image's SHA-256, the transcript's SHA-256, and the row's own hash. The
transcripts (all token ids) are in `state/reflect/pNNNN.jsonl`. The queue and the world-question cursor are in
`state/notes.json`, so a period cut short by a user continues in the next one. That file is the loop's working
memory between rounds.

## Sleep: the cache variant

`tfs/sleep.py cache_session` is a user session with the image mounted, like `user_session`, with two differences:

- **Every question is read.** No question is answered without the read call.
- **For a targeted file, the paged text is a target too.** The forced `<|fs_data|> TEXT <|fs_done|>` has mask 1
  instead of 0, so the weights learn to predict what the read returns. The reply still copies the text from the
  context.

A share `stale` (0.5) of sessions overwrite a targeted file and ask for it later. There the paged text is the new
one, trained the same way: the weights learn to follow the write in the context.

With the filesystem on, the net forces the true text whatever the weights predict. So an updated file always wins,
and a stale value can only appear if the reply ignores the paged text.

The sleep's **targets** are the files with a verified `file-weights` miss since the last kept sleep that the user has
read at least `min_reads` times (by the image's read counts), plus the `hot` most-read files. A file the user never
reads stays in the filesystem only. Every verified answer is re-verified against the current image at sleep time:
the target's text is the image's now. Missed files are asked `1 + miss_weight` times as often.

The data is all verified. User sessions are built from the image and the filesystem's spec (`tfs/ref.py`). The replay
is the toy's own SFT data, copied at init: `build/tfs_ask/sft_data` 0.3 and `build/tfs_ask/fs_data` 0.2, their
`train.bin` only. The user data's share is 0.5. **Nothing the model generated is trained on.** The reflections only
choose which files to rehearse.

Training is the compiled trainer, `from=` the kept step, with `sleep_tokens` tokens on `sleep_threads` threads under
`nice -n 10`. The run is a pausable `Job`: its wall-time budget counts only running time. The data build and the
judge are separate pausable processes too, so a user is never slowed by them.

## The judge and the gates

`tfs/loop_judge.py` scores a step on the user's image, as two processes with one thread each:

- **user**: 16 held-out sessions of 2–3 questions, about the targeted files (60%) and the others, with the net (fs)
  and without it (nofs). Plus 16 stale sessions: a targeted file is overwritten with a held-out value, sometimes small
  talk follows, then the file is asked. *stale* means the reply holds the old text and not the new one.
- **general**: 24 of `tfs/evaluate.py`'s generic sessions (call, reply, recall on other users' files); the self-call
  tool's 38 test questions (20 one-hop and the 18 held-out multi-hop, `tfs/ask_sft.py evaluate`); the masked val loss
  on the two replay sets' `valid.bin` (the compiled trainer's `eval`).

The facts come from the image at evaluation time, since the image is the source of truth. What is held out is the
sessions: the judge's seeds (`SEEDS`, 9000–9099; a sleep's seed is 1000 + round, asserted outside them), turn orders
and overwrite values. The facts themselves are exactly what a sleep is meant to learn. A report is cached by the
weights' hash, the image's hash and the targets.

The gates (`judge/gates.json`, the person's) are evaluated by `examples/tfs_loop_gate.tern gate`. All must pass:

| gate | metric | rule |
|---|---|---|
| stale answers after an overwrite | `stale.fs.stale_rate` | ≤ 0.05 |
| overwritten file recalled | `stale.fs.recall` | ≥ 0.9 |
| targeted files, with the filesystem | `user.fs.target.recall` | ≥ 0.95 |
| other files, with the filesystem | `user.fs.other.recall` | ≥ 0.95 |
| targeted files without the net: no loss | `user.nofs.target.recall` | before − after ≤ 0 |
| generic tool use | `generic.call`, `generic.recall` | drop ≤ 0.03 |
| self-call questions (held out) | `ask.answer` | drop ≤ 0.12 |
| tool-use and self-call val loss | `loss.fs`, `loss.ask` | rise ≤ 25% |

A metric missing from either report is an error that stops the loop, never a pass. A metric that is null in both
reports passes and is marked `vacuous` (for example, no file outside the targets). If it is null in only one
report, that is an error.

## The boundaries, and where each is enforced

| boundary ([rsi.md](rsi.md)) | how it is enforced here |
|---|---|
| The judge is outside the loop: held-out, can't be trained on or edited | The judge's spec, gates, compiled gate binary and its data (`judge/data/*/valid.bin`, copied at init) are in `judge/`, made read-only (0444 / 0555) by `init`, and pinned by SHA-256 in `pins.txt` (itself 0444). `tfs_loop_gate check` runs at startup, before every reflection, before every sleep and again before the judge runs; any change stops the loop. The sleep reads only `replay/*/train.bin` (copied at init) and data it generated from seeds asserted outside the judge's. The judge runs as its own process. |
| Budgets are a person's | `loop.json` (0444, pinned) holds reflect tokens per idle period, self-call calls and tokens, sleep tokens, wall time and threads (≤ 2, `HARD_THREADS`), judge wall time, and rounds. It is read once into a read-only mapping (`MappingProxyType`). Its hash is re-checked every round. The runner never writes it. Exceeding a wall budget kills the job and stops the loop. |
| The loop can't change its objective, tools, allowlists or gates | The objective is code (`tfs/loop.py`, `tfs/sleep.py`, `tfs/sft.py`, `tfs/ref.py`) and the judge's code (`tfs/loop_judge.py`, `tfs/evaluate.py`, `tfs/ask_sft.py`, the gate program): all pinned, so an edit while running stops the loop. The tools: a candidate's `tools.json` and tool nets must hash to `tools.sha.json` (pinned), or the round stops. There is no network allowlist (this model has no fetch); the self-call tool's budgets in reflection and chat come from the config. |
| Train only on verified answers | Sleep data is built from the image and the spec; reflection only chooses the targets (re-verified against the current image). `ledger` records each example's hash. |
| Provenance | `state/ledger.jsonl`: per round, the config and pins hashes, every code file's hash, the kept step and its weights' hash, the image's hash and snapshot, the reflections since the last sleep (their transcripts' hashes), the misses' hashes, the verified examples (path, text, SHA-256), the seed, the data's arguments and hashes, the trainer's arguments, binary hash, running and paused seconds, the candidate's weights hash, both judge reports (paths and hashes), the gate report, kept or not, the step served after. Each line holds the SHA-256 of the previous line (`tfs_loop_gate append`), and `verify` re-checks the chain. `replay` rebuilds a round's data from the entry and compares hashes, and with `--train` retrains and compares the weights' hash. |
| Stop on any error | Any exception in reflection or sleep (a failed job, a pin, the net's list or paged text disagreeing with the image, a gate input error) sets the state to `stopped` and writes a `stop` entry to the ledger. The server goes on serving the kept checkpoint, and nothing else runs. |
| Off by default | `run` needs `--enable`. |
| Rollback | A candidate is never served before it passes. Rolling back means not swapping it in. Its directory stays, for audit. |

What is **not** enforced: the loop runs as the same Unix user that owns those files, so a process that set out to
could `chmod` them. The pins catch the change; nothing prevents it. [rsi.md](rsi.md)'s suggestion of a judge in a
separate repository, or under another user, is not built.

## A scripted day

`examples/tfs_loop_day.tern` is the user. It talks to the loop's chat server over HTTP (POST `/api/generate`,
server-sent events, the whole conversation re-sent each turn as a chat client does) and waits on `GET /api/loop`. It
follows `tfs/loop_day.json`:

- **morning**: ten facts written, eight reads (city ×3, mom's pet ×2, food, dad's job, drink);
- *idle*: reflection;
- **midday**: two updates (food, sam's car), read back;
- *idle*: reflection, then sleep 1. It is **planted bad** by the person's config (`"plant": {"1": "naive"}`):
  `tfs/sleep.py`'s original Q→A variant, with no read call for the targets. One user request arrives while it
  trains;
- **afternoon**: more reads, one of them while a reflection runs;
- *idle*: reflections, then sleep 2 (the cache variant);
- **evening**: three consolidated files updated (city, mom's pet, drink), then asked in new conversations;
- *night*: a last reflection.

Budgets (`tfs/loop_demo.json`): 2,500 reflection steps per idle period, 400k trainer tokens per sleep (1,200 s
running time, 2 threads), 2 rounds, 3 s of idleness before a period starts.

### Results

RESULTS_PLACEHOLDER

## What is not done

- **Calculator and fetch-cache quizzes.** The design has a verifier for each tool (the calculator's spec, `tfs/calc.py`;
  the fetch cache, `tfs/fetch_rt.py PageCache`), but the toy checkpoint has neither tool. Reflection would quiz them
  only for a model merged with them, and no such trained toy exists here, so neither is built or measured.
- **Self-calls about files.** A self-call's fresh conversation has no mount, so asked about the user's files it can
  only say it doesn't know. Reflection asks files through the filesystem and through the weights (net off) instead,
  and uses self-calls for the world questions. Making the sub-conversation a weights-only probe on the user's stubs
  would be a reflect-only runtime mode; it is not built.
- **No world rehearsal.** World misses are logged but not rehearsed (none occurred on the training split).
- **Isolation by permissions and hashes only** (above). The judge, gates and code share a user and a disk with the loop.
- **One seed, one toy user, one day.** Every number is a single run of a d128 L4 toy. The gates' limits were set before
  the run, from `tfs/sleep.py`'s reported costs, and not tuned on it.
- **Tests not run here.** `tests/test_tfs_loop.py` was written but, by request, not run in this container. It is
  left for the Mac's `scripts/check.py`. The scripts and the demo above were run.
