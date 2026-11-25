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

Budgets (`tfs/loop_demo.json`, as used on day 2; day 1's replay shares were 0.3 / 0.2): 2,500 reflection steps per idle period, 400k trainer tokens per sleep (1,200 s
running time, 2 threads), 2 rounds, 3 s of idleness before a period starts.

### Results

The day was run twice: `build/tfs_loop/day`, then `build/tfs_loop/day2`. Each run is about 45 minutes on 2 threads
of the shared 4-core container (`uv run python -m tfs.loop_report --dir ...`). Between the two runs, the person (me)
changed one thing in the config: the replay shares. On day 1 the cache sleep was rejected, and day 2 is the same
day with shares chosen in response. That is a recipe chosen after seeing a judge report, which is the overfitting
risk [rsi.md](rsi.md) warns about. It is one adjustment, made in the person's config, with the gates unchanged.

**Reflection** (2,500 steps per idle period; a period uses about 1,700 when nobody interrupts it):

- **Before any sleep** (day 2, periods 1, 2, 5): 13 questions per period (10 files, 3 world questions). Every file
  was right through the filesystem (0 `file-tool` misses in all periods of both days). All 10 were missed from the
  weights (`file-weights`). Asked with the net off, the model reads, then writes "do not know your city ." or
  continues as a write ("paris <|fs_end|> ok , i saved ..."). The world questions through `<|ask|>` were 3 of 3
  right each time. Every period also found a `list` miss: asked "what do you know ?", the model's reply names fewer
  files than the net's exact list. The omitted files were queued from the tool's result instead.
- **After the kept sleep** (period 6): 3 weights misses. They are exactly the 3 files the user never read (alex's
  book, flower, song), which were not targeted. The 7 consolidated files are now predicted by the weights.
- **After the evening's updates** (period 7): 6 weights misses, the same 3 plus the 3 updated files. With the net
  off, the weights predict the old text (`<|fs_read|> city <|fs_end|> <|fs_data|> oslo`), and each miss is logged
  with the image's new text (paris, max, milk) as the verified answer, for the next sleep. Over the same evening the
  served answers were all new (below), because the read pages the new text.

**The two sleeps of day 2.** Before / after are the judge's reports on the kept checkpoint and the candidate, on the
same image and targets. The image has 10 files. Sleep 1 had 6 targets, sleep 2 had 7 (the misses read at least
once, and the 4 most read; food's target text is the updated "rice"). The judge asked 19 questions about the targets
and 17 about the other files per mode, 16 stale sessions, 82 generic turns, and 38 self-call questions.

| | kept (start) | sleep 1: naive, planted | sleep 2: cache variant |
|---|---:|---:|---:|
| **stale answers after an overwrite (fs)** | 0% | **69%** (gate ≤ 5%: fail) | **0%** |
| overwritten file recalled (fs) | 100% | 25% (fail) | 100% |
| overwritten file recalled (nofs) | 0% | 0% | 31% |
| targeted files, fs | 100% | 100% | 100% |
| **targeted files, nofs (consolidation)** | **0%** | 100% | **100%** |
| other files, fs / nofs | 100% / 0% | 100% / 0% | 100% / 0% (no bleed) |
| generic sessions: call / recall | 100% / 100% | 96.3% / 95.2% (fail, fail) | 100% / 100% |
| self-call questions, held out | 94.7% | 97.4% | 100% |
| tool-use val loss | 0.0394 | 0.0550, +40% (fail) | 0.0473, +20% |
| self-call val loss | 0.0217 | 0.0244, +12% | 0.0267, +23% |
| decision | | **rolled back** (5 gates) | **kept** |
| trainer | | 204 s, 400k tokens | 197 s, 400k tokens |

- **The planted bad sleep is rejected.** The naive variant (`tfs/sleep.py`'s original user sessions, no read call for
  the targets) consolidates as well as the cache variant (nofs 0 → 100%). But after an overwrite it answers the old
  value 69% of the time, through the filesystem. That repeats `tfs/sleep.py`'s 83% at this scale. It also costs
  general tool use. On day 1 the same planted sleep was rejected on the two stale gates (75% stale).
- **The cache variant consolidates without staleness.** Without the net, recall on the 7 targeted files goes from 0
  to 100%. The 3 untargeted files stay at 0% (no bleed), and with the filesystem everything stays at 100%. After an
  overwrite: 0% stale, 100% recall. Without the net, the weights alone pick up the new value from the write in the
  context 31% of the time. The costs: the tool-use val loss +20% and the self-call val loss +23%, both inside the
  25% gates (the self-call one close to its limit). Generic tool use is unchanged, and the held-out self-call
  questions went from 36 to 38 of 38.
- **Day 1's cache sleep was rejected.** It had the same consolidation (nofs 0 → 100%), 0% stale, generic 100%, and
  held-out self-call 100%, but its self-call val loss rose 28% (0.0217 → 0.0278), over the 25% gate. Its replay
  shares were 0.3 self-call SFT and 0.2 filesystem SFT; day 2 used 0.4 and 0.1. The tool-use loss rose only 2.5% on
  day 1, which is why the filesystem share could give way. On day 1 nothing was kept, so the day ended on the start
  checkpoint, still 21 of 21 right in the chat.

**The day's chat** (day 2, the tern client over HTTP): 21 turns with an expected answer, 21 right, 0 stale. That
includes the 2 midday updates, the 3 evening updates of consolidated files (city, mom's pet, drink, each asked in a
new conversation), and the 2 unchanged consolidated files after the sleep. Day 1: also 21 / 21, 0 stale.

**Preemption.** A request sent while a reflection ran stopped it 6.5 ms after the request arrived (day 2). On day 1
it was 2.5 s: the mount prefix of a new probe conversation (about 50 decoder steps) did not check for a user. Day 2
ran with that check added. The request sent during sleep 1 arrived while the data was being built: that process got
SIGSTOP within 0.1 ms of the request (measured on day 1) and stayed stopped for 4.5 s (in sleep 2, 2.6 s: another request arrived during its data
build), and its running-time budget did not count the pause. No request arrived while a trainer
ran in these runs; SIGSTOP on the trainer is the same code path (`Job`).

**Provenance and replay.** Both ledgers verify (`tfs.loop verify`: pins ok 25, ledger ok 2). `tfs.loop replay
--round 2 --train` on day 2 rebuilt the sleep data from the ledger entry: train.bin and the mask have the same
SHA-256. It retrained for 3 min 22 s on 2 threads, and **the candidate's weights hash equals the ledger's**, so the
kept checkpoint is bit-reproducible from its entry. Day 1's round-2 data also replayed to the same hashes.

**The pins.** Editing `judge/gates.json` (a limit raised from 0.05 to 0.9) makes `tfs.loop run --enable` refuse to
start: `the pinned files changed: changed .../judge/gates.json`. The same check runs before every reflection and every
sleep, so an edit while running stops the loop. Code edits are caught the same way: the smoke run's pins also
flagged `tfs/loop.py` and `tfs/loop_judge.py`, edited after it was set up.

After the runs, the code got lint fixes and a clean refusal message at startup: those two directories' pins now flag
`tfs/loop.py` and `tfs/loop_judge.py`, as they should. The ledgers record the hashes of the code the runs used.
The run directories (`build/tfs_loop/day`, `day2`) hold everything: the ledger, the reports, the misses, the
transcripts, the snapshots, and the candidates (git-ignored).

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
