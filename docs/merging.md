# Merging branches

Agents work on their own branches (git worktrees). Merging into `main` is done by one person or
agent at a time, one branch at a time, and every merge is gated by `scripts/check.py`.

## The check

```sh
uv run python scripts/check.py               # full: tests, GC-stress tests, forward check, benchmarks
uv run python scripts/check.py --quick       # only the normal pytest run (fast iteration)
uv run python scripts/check.py --no-bench    # skip benchmarks
uv run python scripts/check.py --no-stress   # skip the TERN_GC_STRESS=1 run
uv run python scripts/check.py --stress-all  # GC-stress every compiled test (default: a 5% sample)
uv run python scripts/check.py --stress-seed N  # repeat a printed sample (--stress-fraction F: another share)
uv run python scripts/check.py --full-stress # GC-stress every test, not only those running compiled code
uv run python scripts/check.py --no-history  # don't append to benchmarks/history.jsonl
```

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

For each branch, one at a time:

1. On `main` with a clean tree: `git merge --no-ff <branch>`. Resolve conflicts if any.
2. `uv run python scripts/check.py`.
3. On `RESULT: PASS`: read any `WARN regression` lines, then commit the new history line
   (`git commit -m "Check after merging <branch>" benchmarks/history.jsonl`) and go on to the
   next branch.
4. On `RESULT: FAIL`: never push. Fix on `main` and rerun, or undo the merge
   (`git reset --hard ORIG_HEAD` before anything else is committed) and send the branch back to
   its author with the FAIL output.
5. Push only after the last merge's check passed.

Never merge several branches and then check once: a failure must point at exactly one branch.

## For agents

Paste into agent instructions:

> Before you report a task as done, first merge the latest `main` into your branch
> (`git merge main` in your worktree; worktrees share the repository, so no pull is needed) and
> resolve any conflicts yourself, keeping both sides' features. `main` moves while you work, and
> you understand your change best. If you add syntax that binds names, teach the module resolver
> (tern/modules.py) about it; if you add or change language features, update docs/LANGUAGE.md
> (its code blocks run as tests). Report what conflicted and how you resolved it. Then
> run `uv run python scripts/check.py --no-history` in your
> worktree (`--quick` while iterating; the full run takes about a minute on an idle machine).
> If `data/` is missing, run `ln -s /Volumes/PRO-G40/Code/ternary/data data` first and don't
> commit the symlink. Every step must be PASS or SKIP; include the final `RESULT:` line and any
> `WARN regression` lines in your report. Push your own branch so the work is not lost with the
> worktree or container, but never push to `main`, and never merge into `main` yourself: the
> merger runs the full check on `main` after each merge. If you change the output of
> `examples/forward.tern` on purpose, regenerate `tests/data/forward_tokens_ref.npy` from the
> interpreter and say so.
