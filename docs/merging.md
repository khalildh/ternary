# Merging branches

Agents work on their own branches (git worktrees locally, branches in cloud containers) and land
their work through a PR, which they merge themselves after running `scripts/check.py` on it as
fully as their environment allows (below).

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

## Procedure

Work lands through a PR, and the agent that did the work lands it. There is no CI on GitHub:
`scripts/check.py` is the gate, run by whoever merges, on the PR branch with the latest `main`
merged in.

1. **Open a PR** for the branch (`gh pr create`) and push fixes to the same branch.
2. **Merge the latest `main` into the PR branch** (`git fetch origin && git merge origin/main`) and
   resolve conflicts yourself, keeping both sides' features. You understand your change best.
3. **Run the check on the PR branch**, as fully as the environment allows:
   `uv run python scripts/check.py --no-history`. Its tier follows from what the branch changes; a
   change to `tern/` runs everything.
   - On this Mac (Apple Silicon, Metal, `data/`) everything runs. The machine is shared: follow
     the GPU coordination in `runs/night.log` below, and use `TERN_NO_GPU=1` for runs that must
     stay off the GPU.
   - In a cloud container, on Linux or on x86, run it anyway. Tests that need Apple Silicon,
     Metal or `data/` skip, and so do the forward check and the GPU benchmarks.
   - Every step must be PASS or SKIP. A FAIL that `main` already has (run the same test on
     `origin/main`) is not the PR's fault: say so in the PR, with the output.
4. **Write the result in the PR**: what ran, the `RESULT:` line, any `WARN regression` lines,
   and what couldn't run here and why (for example "no Metal: 410 GPU tests skipped").
5. **Merge the PR** (`gh pr merge --merge`). Never push to `main` directly, and don't merge
   failures the PR caused. If the check couldn't cover the PR's own change (a GPU kernel changed
   in a container without Metal), say so in the PR and ask for a run on the Mac before merging.

One PR, one check: a PR may combine several branches, but a FAIL in its check must be fixed
before it merges.

### GPU coordination on the shared Mac

Before a full check, append `<date> selfhost check start (...)` to `runs/night.log`, and after it
`<date> selfhost check done (...)`. Don't start a full check while the log's last GPU job (a
`start` line with no matching `done`) is running. Other sessions don't start GPU training inside
a check window.

## For agents

Paste into agent instructions:

> Work on your own branch and push it after committing, so the work is not lost with the worktree
> or container. When the work is ready, open a PR (`gh pr create`), merge the latest `main` into
> the branch and resolve any conflicts yourself, keeping both sides' features. If you add syntax
> that binds names, teach the module resolver (tern/modules.py) about it; if you add or change
> language features, update docs/LANGUAGE.md (its code blocks run as tests). Then run
> `uv run python scripts/check.py --no-history` on the branch (`--quick` while iterating), as fully
> as your environment allows: outside this Mac the steps that need Apple Silicon, Metal or `data/`
> skip. If `data/` is missing on the Mac, run `ln -s /Volumes/PRO-G40/Code/ternary/data data`
> first and don't commit the symlink. Every step must be PASS or SKIP. Put the `RESULT:` line, any
> `WARN regression` lines, and what couldn't run in the PR, then merge it yourself with
> `gh pr merge --merge`. Never push to `main` directly. If you change the output of
> `examples/forward.tern` on purpose, regenerate `tests/data/forward_tokens_ref.npy` from the
> interpreter and say so.
