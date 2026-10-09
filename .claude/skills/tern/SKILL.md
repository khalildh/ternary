---
name: tern
description: Write, read, debug, run or compile programs in the tern language (.tern files), or work on the tern interpreter / ARM64 compiler / runtime in this repo. Use whenever a .tern file is created, edited or run, when tern syntax or semantics (balanced ternary ints, trits, logic true/unknown/false, tvec, tfloat/rational/decimal) come up, or before merging tern changes.
---

# tern

tern is a ternary-native language with **no training data**: don't guess syntax from Python /
Rust / C. The complete reference, with tested examples, is `docs/LANGUAGE.md` — read its
Pitfalls section (§1) before writing tern code, and look up builtins in §13.

## Commands

```sh
uv run python -m tern prog.tern                  # interpreter (positioned runtime errors + hints)
uv run python -m tern.check prog.tern            # type-check only (compiler's checker), fix hints
uv run python -m tern.check prog.tern --json     # [{file, line, col, message, hint, severity}]
uv run python -m tern.compiler prog.tern --run   # native ARM64 build + run (prog next to the file)
perl -e 'alarm 60; exec @ARGV' ./prog            # cap a compiled program's run time
uv run pytest -q tests                           # all tests (parallel); -n0 to debug one
TERN_GC_STRESS=1 uv run pytest -q tests          # collect on every allocation in compiled code
```

Loop for writing a program: write → `tern.check` (fix every error; read the hint) → run in the
interpreter → run compiled → compare outputs. A program must behave the same in both.

## Pitfalls (the ones that bite most)

- Comments are `#`. One statement per line. Newlines are ignored inside `( )` / `[ ]` (trailing
  commas OK) and after an operator ending a line (`a +⏎ b`); a line **starting** with an operator
  does not continue. `} else {` on one line. `()` is the unit value.
- `if` / `while` take **logic** only (`true`/`false`); no truthiness (`n != 0`). `unknown` as a
  condition is a runtime error → `match`.
- `a <=> b` is a **trit** `'-' '0' '+'`, for `match`; not a condition, not an int.
- Logic ops are `&` `|` `-` (no `&&` `||` `!` `not`), and they **don't short-circuit**.
- Int `/` rounds to nearest (`7 / 2 == 3`, `8 / 3 == 3`); `%` is balanced (`8 % 3 == -1`):
  test odd with `n % 2 != 0`, never `== 1`.
- Ints are 40-trit and wrap at ±6078832729528464400 (`INT_MAX`).
- No implicit numeric conversion (`1 + 1.5` is an error): `float(n)`, `int(x)` (rounds).
  No exponent float literals (`1e5` is an error).
- `a[i] = v` works on lists/ints/floats (shared by aliases) and tvec variables (value semantics: rebinds v); slices `a[lo..hi]` (half-open, new value); no `+=`, no lambdas. Loops: `while`, `for i in lo..hi` (half-open), `for x in xs` (list/ints/floats/tvec/str bytes; length taken at loop start), `break`/`continue` (statements only, not in parallel bodies). Strings: `+`, `==`,
  byte indexing, `str`/`format`; math, files, args, random, time are builtins (README "Standard library").
- Compiled code can't `print` a list (print elements). Functions return only via `return expr`.
- `match` must be exhaustive (`_` for ints).

## Working on the implementation

- Layout: `tern/lexer.py` → `tern/parser.py` (AST) → `tern/interp.py` (reference semantics) and
  `tern/compiler.py` (Checker: type inference with let-polymorphism; CodeGen: ARM64 asm) +
  C runtimes `tern/rt*.c`. Diagnostics/hints: `tern/diagnostics.py`, CLI `tern/check.py`.
- The interpreter defines the semantics; compiled output must match it exactly
  (`tests/test_compiler.py` is differential). Add a test for every behavior change.
- Changing language behavior? Update `docs/LANGUAGE.md` (its ```tern blocks run in
  `tests/test_docs.py`: `# expect: line` asserts output, ```tern error + `# error: text` asserts
  failure, tags `interp` / `compiled` restrict to one implementation), and add a hint in
  `tern/diagnostics.py` for any new error message agents may hit.

## Merging

Agents work in their own git worktree/branch, commit there, and never push or merge to `main`.
Before reporting done:

```sh
ln -s /Volumes/PRO-G40/Code/ternary/data data    # in a worktree, if data/ is missing; never commit it
uv run python scripts/check.py --no-history      # --quick while iterating
```

Every step must be PASS or SKIP; report the `RESULT:` line and any `WARN regression` lines.
The merger merges one branch at a time on `main` and runs the full check after each
(`docs/merging.md`). Never commit `data/`, `runs/` or `build/`.
