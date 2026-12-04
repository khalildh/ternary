# Merging branches

Agents work on their own branches (git worktrees locally, branches in cloud containers) and land
their work through a PR, which they merge themselves once CI (GitHub Actions, run on request, below) has run
`scripts/check.py` on its head commit and passed.

## The check

```sh
uv run python scripts/check.py               # what the branch's changes can affect (tiers, below)
uv run python scripts/check.py --full        # everything: all tests, GC-stress tests, forward check, benchmarks
uv run python scripts/check.py --quick       # only the normal pytest run (fast iteration)
uv run python scripts/affected.py --why      # which tier, which test files, and how each was reached
uv run python scripts/check.py --no-bench    # skip benchmarks
uv run python scripts/check.py --no-stress   # skip the TERN_GC_STRESS=1 run
uv run python scripts/check.py --stress-all  # GC-stress every compiled test (default: a 5% sample)
uv run python scripts/check.py --stress-seed N  # repeat a printed sample (--stress-fraction F: another share)
uv run python scripts/check.py --full-stress # GC-stress every test, not only those running compiled code
uv run python scripts/check.py --no-history  # don't append to benchmarks/history.jsonl
```

### Tiers

The files the branch changes (against the merge base with `origin/main`, plus uncommitted and untracked
files) decide how much runs (`scripts/affected.py`):

| tier | when | runs |
|---|---|---|
| full | a change under `tern/` (language, runtime, compilers, std), `tests/conftest.py`, `tests/nogpu/`, `pyproject.toml`, `uv.lock`; a run on `main`; `--full` | every step below |
| targeted | anything else that reaches a test | those test files, all their compiled tests GC-stressed; no forward check or benchmarks |
| none | nothing reaches a test (docs, results tables) | nothing: the check passes |

A changed file reaches a test file through Python imports (transitively; `python -m pkg` in a test's
subprocess counts), tern imports between programs, a string naming the file (`"chat_int.tern"`, an
example's stem `"forward"`, a path), a directory the code globs (every part of the directory named), and its
experiment directory (a test naming `wire_stark` is reached by any file in `wire_stark/`, except text, tables
and images: a results table or README runs nothing unless code names it). Comments and
docstrings don't count, chains end at test files and never pass through `tern/`. The rules over-include
rather than miss, but a dependency no source names can't be seen: when in doubt, `--full`, and the full
tier runs on `main` (a check on `main` changes nothing, so it is full).

Steps, each printing one `PASS` / `FAIL` / `SKIP` line:

1. `pytest -q tests` (parallel via xdist): counts and duration.
2. The same with `TERN_GC_STRESS=1` (collect on every allocation in compiled programs), on the
   tests that can be affected: only the compiled runtime reads `TERN_GC_STRESS`, so the normal
   pass records which tests run a compiled program (`tests/conftest.py` classifies every
   subprocess a test or its fixtures start: an executable containing the string
   `TERN_GC_STRESS`, a `python -m tern.compiler` / other non-interpreter Python command, a shell
   or script; build tools and `python -m tern` don't count), and the stress pass deselects the
   rest, plus the tests whose compiled runs all set `TERN_GC_STRESS` themselves. A test missing
   from the record (new, renamed) stays in. If the normal pass fails, or with `--full-stress`,
   every test runs under stress.

   **By default the stress pass runs a sample**: a random 5% of the compiled tests, plus every
   compiled test in a test file the branch changes (against its merge base with `origin/main`),
   plus every new or unrecorded test. It prints the size and the seed (`stress sample: 72 of 1437
   compiled tests (5%, seed 83121; ...)`), and the history line records `fraction`, `seed` and
   `sampled`; `--stress-seed 83121` repeats that sample. The full pass took 18 minutes on a loaded
   machine (2026-10-19): use `--stress-all` when a branch changes the runtime (`tern/rt*.c`,
   `rt*.m`), the collector, or code generation (`tern/compiler.py`, `tern/tc/gen.tern`). GC bugs in
   widely used runtime code break many tests, so a 5% sample catches them; a bug only one test
   reaches is caught by about one check in twenty. Stress timings are compared only with earlier
   runs of the same share.
3. Forward check: `examples/forward.tern` compiled natively, run on `data/check/forward/`
   (outputs go to a temp dir; the data dir is only read), its 20 tokens compared with
   `tests/data/forward_tokens_ref.npy` (the interpreter's output). SKIP if the data is missing:
   run `uv run python -m phase0.check_forward`, or in a worktree
   `ln -s /Volumes/PRO-G40/Code/ternary/data data` (don't commit the symlink).
4. Benchmarks, best of 3: forward tokens/s (prompt + generated decoder steps, model load
   excluded) and a Collatz loop (1M iterations, expected output 52396000).
5. One JSON line appended to `benchmarks/history.jsonl` (time, commit, dirty flag, branch, test
   counts and durations, tokens/s, Collatz seconds, per-step status), compared with the latest
   earlier values. More than 15% slower, or fewer tests passing, prints `WARN regression`.

The exit code is 1 if any step FAILs. Regression warnings don't fail the check, because the
machine is shared (MLX training on the GPU, other agents on the CPU) and timings are noisy:
rerun once, and investigate if a slowdown persists. Every subprocess has a hard timeout.

Compiled test programs come from a cache of linked executables keyed by their assembly and
runtime objects (tern/README.md "Build caches"), so the stress pass and later runs skip most
links; a compiler or runtime change can't be served a stale binary. `TERN_NO_BINARY_CACHE=1`
turns it off.

`benchmarks/history.jsonl` uses git's `union` merge driver (`.gitattributes`), so lines appended
on different branches merge without conflicts.

## CI

GitHub Actions runs the check, and **only when asked**, on the commit to be merged: nothing runs on push, on
opening a PR or on a schedule.

```sh
gh workflow run ci.yml --ref <branch>               # the tiered check on the branch's head commit
gh workflow run ci.yml --ref <branch> -f full=true  # the full tier whatever changed
gh run watch $(gh run list -w ci.yml -b <branch> -L1 --json databaseId -q '.[0].databaseId')
gh pr checks <n> --watch                            # the same run, on the PR (its checks are the head commit's)
gh workflow run full.yml --ref <branch>             # the full check on the Mac too (runtime / collector / codegen)
```

In the GitHub UI, the `run-ci` label on a PR does the same as the first line (`ci-label.yml` starts `ci.yml` on the
PR's branch and removes the label, so adding it again runs again).

`ci.yml`:

| job | runner | runs |
|---|---|---|
| `plan` | ubuntu-24.04-arm | `scripts/affected.py --ci`: the tier, and the test files that need the Mac |
| `linux (K/N)` | ubuntu-24.04-arm | `check.py --no-history --no-bench` on the tier: targeted in one job; full in 4 shards (`--shard K/4`), with the GC-stress sample |
| `macos` | macos-15 | `pytest` on the selected test files that need the Mac (`affected.MAC_MARKERS`: MLX, Metal, darwin, ternc, Mach-O) |
| `ci-ok` | ubuntu-24.04-arm | passes when every job above passed or had nothing to do: **the merge gate** |

Linux ARM64 runs the same ARM64 code as the Mac (compiled with compiler.py: ternc runs only on macOS) and bills at
1x; macOS bills at 10x, so the Mac runs only what Linux can't. The branch's changes are measured from its merge base
with `origin/main`, as locally. Changes under `.github/` reach no test.

`full.yml`: `check.py --full` (every test, the 5% GC-stress sample; `-f stress_all=true` for all) in 4 shards on
Linux ARM64 and on Linux x86-64 (tern/x86.py's translation), and on macos-15 (`-f macos=false` to leave it out).
Use it for a branch that changes the runtime, the collector or code generation.

What CI can't run: tests needing `data/`, `runs/` or trained checkpoints skip (no data on the runners; the forward
check SKIPs), `real_checkpoint` tests are off, and nothing uses Hugging Face weights or a token. The macos-15 runner
has a Metal device (Apple Paravirtual device, ~15 GB) and MLX runs on it.

## Procedure

Work lands through a PR, and the agent that did the work lands it. CI is the gate: nobody runs the
full `scripts/check.py` on the shared Mac.

1. **Open a PR** for the branch (`gh pr create`; a draft is fine while iterating, not required).
   Locally, run only quick targeted tests (`uv run pytest -q -n 4 tests/test_x.py`;
   `uv run python scripts/affected.py` shows which), never the full check on the Mac.
2. **When the work is finished, merge the latest `main` into the branch** (`git fetch origin && git merge
   origin/main`), resolve conflicts yourself, keeping both sides' features (you understand your change best),
   and push.
3. **Run CI once, on that final commit**: `gh workflow run ci.yml --ref <branch>`, then
   `gh pr checks <n> --watch`. Fix what fails, push, and run it again: every push needs a new run.
   - A FAIL that `main` already has (the test run on `origin/main`) is not the PR's fault: say so in the PR, with
     the output.
   - The known flakes (CLAUDE.md) pass on a rerun: `gh run rerun <run> --failed`.
4. **Write in the PR** what CI couldn't cover (data/, checkpoints; a runtime change wants `full.yml`).
5. **Merge the PR** (`gh pr merge --merge`) only when that run's `ci-ok` is green **and its commit is the PR's
   head**: `gh pr checks <n>` shows the head commit's checks, or compare
   `gh run list -w ci.yml -b <branch> -L1 --json headSha,conclusion` with `gh pr view <n> --json headRefOid`.
   Never push to `main` directly, and don't merge on red.

One PR, one check: a PR may combine several branches, but a FAIL in its check must be fixed
before it merges.

### GPU coordination on the shared Mac

When a full check has to run on the Mac after all (a GPU result CI's runner can't show), first append
`<date> selfhost check start (...)` to `runs/night.log`, and after it
`<date> selfhost check done (...)`. Don't start a full check while the log's last GPU job (a
`start` line with no matching `done`) is running. Other sessions don't start GPU training inside
a check window.

## For agents

Paste into agent instructions:

> Work on your own branch and push it after committing, so the work is not lost with the worktree
> or container. Open a PR (`gh pr create`). If you add syntax that binds names, teach the module resolver
> (tern/modules.py) about it; if you add or change language features, update docs/LANGUAGE.md (its code blocks
> run as tests). While iterating, run only quick targeted tests locally, never the full `scripts/check.py` on the
> shared Mac. When the work is finished, merge the latest `main` into the branch, resolve any conflicts yourself
> (keeping both sides' features), push, and run CI once on that commit: `gh workflow run ci.yml --ref <branch>`,
> then `gh pr checks <n> --watch`. If you push again, run it again. Merge the PR yourself with
> `gh pr merge --merge` only when `ci-ok` is green on the PR's head commit. Never push to `main` directly. If you
> change the output of `examples/forward.tern` on purpose, regenerate `tests/data/forward_tokens_ref.npy` from
> the interpreter and say so.
