# Recursive self-improvement (RSI) in ternary: design

Status: proposal. Nothing here is built yet.

## Goal

A loop that improves the integer ternary model and the code that trains it, measured by a judge the loop can't
touch. It starts with agents as the improvers and hands parts of the work to the model as the model gets good enough
at them.

## Who improves what

The current checkpoints can't yet write a good trainer, kernel or circuit. If the model were the only improver, the
loop would stall. So there are two layers.

**Layer 1: an automated research loop (possible now).** Agents propose a change to the trainer, data mix,
architecture or a compiled circuit. A fixed benchmark scores it, and it's kept only if it wins by more than the
noise. The repo already does small versions of this:

- `python -m tern.tune` picks a whole-program configuration by measurement (`docs/adapt.md`);
- `TERN_RULES_MEASURE` keeps proved compiler rewrites only when they're measured faster (LANGUAGE.md §34);
- `learn` blocks fit knobs against specs.

The first real step is generalizing from "pick a setting" to "propose a code change".

**Layer 2: the model as improver (the long game).** The model takes over parts of the work, one kind of proposal at
a time:

- choosing training data;
- writing tern that `wire` compiles into new tools (`docs/wire.md`, `examples/wire/calc_net.tern`);
- proposing trainer changes.

Each kind moves from agent to model only when the model measurably does it as well, on the same judge, blind to
which side proposed. The loop becomes recursive when a better model is a better improver of the next model.

## Why this repo is a good place to try it

Most RSI attempts drown in noisy evaluations. Here several things are exact:

- **Training is bit-reproducible integer arithmetic,** so a change's effect can be replayed and verified.
- **Compiled circuits can be tested exhaustively or proved.** The filesystem and calculator nets already carry
  theorems and fuzz-against-spec tests (`docs/tfs.md`, `docs/tfs_tools.md`); `wire`'s `w_ref` evaluates a circuit
  one wire at a time, so a net can be checked against its program.
- **Proved rewrites are correct by construction** (`TERN_RULES`).
- **Replay with hashes makes every kept improvement auditable.** Crowd training's replay (`docs/crowd_training.md`)
  and the tfs certificates (`docs/tfs_proofs.md`) are the precedents.

Bit-reproducibility removes run-to-run noise but not seed noise. "Beyond noise" has to mean beyond the spread over
several seeds or data orders, fixed in advance. The one measurement so far: at d768 over 6 crowd rounds, two seeds
of the same arm were 0.0015–0.006 nats apart at the same round (`docs/crowd_training.md`, outer Nesterov). That is
two seeds; stage 1 measures it properly first. Wall-clock timings on the shared machine are noisy, so judge on
tokens, bits and counts, not seconds.

## Boundaries, built in from the start

These aren't there to slow the loop down. They keep it measuring real progress instead of gaming itself.

1. **The judge stays outside the loop.** The held-out evaluations, gate thresholds and scoring code live where the
   loop can't write. The judge's code and data are pinned by hash, and every round checks the hash. If the loop can
   edit its own grader, it will "improve" the grader.
2. **Fixed compute and network budgets per round,** set by a person. Nothing in the loop can buy, request or acquire
   more compute, credentials or network access.
3. **Changes to the loop itself go through a person.** That covers its objective, budgets, sandbox, allowlist and
   the judge. The loop can propose them; it can't apply them.
4. **Compiling a new circuit into the model goes through a person,** even after automatic keeps are trusted. It is
   the first kind of change that adds a capability rather than knowledge or quality, so it stays in the same class as
   changing the allowlist.
5. **Full provenance.** Every kept change records its diff, its evaluation report, the data it trained on (by hash)
   and a replay hash. Any regression can be traced to the change that caused it and rolled back.
6. **Sandboxing.** Proposals run in isolated worktrees with no secrets (no HF token, no `gh` credentials), and with
   no network beyond the round's allowlist. A proposal that touches files outside its declared scope is rejected
   without being scored.

## Keeping the judge honest

A frozen judge is necessary but not enough: a loop that makes hundreds of keep decisions against the same held-out
set will overfit it, even with no one cheating. Each decision leaks a little about the set.

- **Two tiers.** A *dev judge* scores every proposal, and the proposers see its numbers. A *sealed test set* is never
  shown to the loop. A person scores the current best on it at milestones (say every 20 keeps). If dev keeps
  improving while sealed stalls, the loop is fitting the dev judge, and the dev set is rotated.
- **Confirm before keeping.** A proposal that passes on the selection seeds is re-run on fresh seeds it was never
  selected on. Only a win that holds there is kept. With many proposals per day, some will pass by luck: the keep
  margin has to account for how many were tried, not just the noise of one.
- **Budget by compute, not only tokens.** "Fixed token budget" can be won by spending more compute per token: wider
  layers, more steps per batch. The budget is a token count and an operation count computed from the shapes (exact,
  so no timing noise). A proposal that changes the operation count is compared at equal operations.
- **Check that keeps compose.** Kept changes are judged against the current best one at a time, but they interact.
  Every so often the whole current best is rebuilt from scratch on fresh seeds, and its score has to match the
  ledger's.
- **Contamination.** A teacher or a converted model (`docs/smollm_conversion.md`) can have seen the judge's sources.
  SmolLM2's training data overlaps those of `data/mix-next/valid.bin`. The sealed set should be text from sources no
  teacher saw.

## Stage 1: the research loop on one small target

The parts:

- **Proposer:** agents write a change as a branch, each with a stated hypothesis.
- **Runner:** trains or builds under the round's fixed budget, on each of the pinned seeds.
- **Judge:** frozen benchmark, pinned by hash, scores against the current best.
- **Keep rule:** the change must win on the mean over seeds by more than a preset margin, confirmed on fresh seeds,
  with no regression on a fixed guard suite (tool-use evals, `modelbench`, chat checks).
- **Ledger:** an append-only record of every proposal, kept or not, with its report and hashes. It gives an
  "improvements per day" curve, and the rejected proposals count too: they show what the loop tried.

There are two candidate targets:

| Target | Good | Bad |
|---|---|---|
| **d768 bpb at a fixed budget** | Cleanest metric. Directly the thing we care about. Tests the loop machinery on real training. | Expensive per proposal; needs the Mac (Metal) for d768. Seed noise has to be measured first. |
| **Tool circuits** (fewer wires/levels at proven equivalence, or new tools checked against a spec) | Judged exactly: equivalence is proved or tested exhaustively, so there's no noise. Cheap. The model could take this over soonest. | "Better" is narrower: size and depth, or coverage, not model quality. |

**Recommendation:** start with bpb at a fixed budget, because it exercises everything the loop needs (budgets,
seeds, the guard suite, rollback) on the metric that matters. Run the circuit track alongside it as the cheap, exact
one, and use it to rehearse handing work to the model. On the circuit track, the spec and its test generator are the
judge, pinned like the bpb judge; a smaller circuit is kept only when it is proved equivalent or checked on every
input of the stated range.

**On this Mac:** one heavy process at a time (MLX training, a d768 run and a modelbench eval never together), MLX
capped with `mx.set_memory_limit` / `set_cache_limit`, and a memory watchdog that stops the round's job below 25%
free. The 2026-11-03 kernel panic came from two heavy jobs at once. The runner queues rounds; it never runs two.

## Stage 2: hand data selection to the model

Data selection is the cheapest kind of proposal for the model to take over. The model ranks or filters candidate
training data, and the same judge scores the result against the agents' choice. It takes over only when it matches
or beats them over several rounds.

This connects to the fetch tool, in progress:

- fetched pages become files in the disk image (`docs/tfs.md`);
- sleep (`tfs/sleep.py`) can consolidate the most-read ones into the weights.

Rules for training on fetched data:

- **The filesystem stays the source of truth** and the weights are a cache of it (built for the toy, with these boundaries, as the always-on loop: [tfs_loop.md](tfs_loop.md)). Use the safer kind of sleep: the
  model keeps making the read call and the weights only learn to predict the paged text, so an updated page always
  wins. The naive version answered stale values 83% of the time after an overwrite (`docs/tfs.md`, "Sleep").
- **Train only on pages from allowlisted hosts that are read often,** each logged by its certificate hash in the
  checkpoint's provenance.
- **Measure stale answers and general skill** before and after every sleep, as gates.
- **Remember that poisoning in the weights is permanent.** It affects every conversation, and untraining isn't exact,
  so rolling back the checkpoint is the only clean undo.
- **Licensing:** training on fetched pages raises copyright and terms-of-service questions that reading them doesn't.
  Restrict to hosts whose terms allow it.

## Stages of autonomy

Each step happens only after the previous one's reports show the gates catch problems:

1. **Keeps a person approves:** the loop prepares a candidate checkpoint and a report, and a person accepts or
   rejects it.
2. **Automatic keeps behind the gates,** with automatic rollback on any regression.
3. **The model choosing what to fetch,** if ever, within a fixed budget and allowlist.

There's a feedback risk at step 3: the model trains on what it chose, which shapes what it chooses next. It can
drift, narrow its interests, or be steered by one poisoned page toward fetching more like it. Loops that only train
on what users asked for are much safer.

One way to show the gates catch problems before trusting step 2: plant known-bad proposals (a change that leaks the
dev set into training, one that regresses the guard suite, one that edits a file outside its scope) and check each is
rejected.

## Explicitly out of scope

- Any version of the loop that can edit its own oversight: the judge, the gates, the budgets, the allowlist, or this
  document's boundaries.
- Any version that can acquire more compute, credentials or network access.
- Compiling new circuits into the model without a person's approval.
- Training on fetched data without per-page provenance.

## Open questions for review

1. Stage 1's target: bpb at a fixed budget, or tool circuits first?
2. The keep margin and the number of seeds. This needs a noise measurement on the target first, at four or more
   seeds.
3. Where the judge lives so the loop truly can't write it. Suggestion: a separate private repository the proposers'
   worktrees don't clone, with the runner checking its hash before each round.
4. What compute stage 1 gets per round on the Mac, given MLX training and other agents share it.
5. Who approves stage-1 keeps at first, and what report they need to see.
6. How often the sealed set is scored, and who rotates the dev set when they diverge.
