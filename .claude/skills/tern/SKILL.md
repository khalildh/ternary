---
name: tern
description: Write, read, debug, run or compile programs in the tern language (.tern files), or work on the tern interpreter / ARM64 compiler / runtime in this repo. Use whenever a .tern file is created, edited or run, when tern syntax or semantics (balanced ternary ints, trits, logic true/unknown/false, tvec, tfloat/rational/decimal) come up, or before merging tern changes.
---

# tern

tern is a ternary-native language with **no training data**: don't guess syntax from Python /
Rust / C. The complete reference, with tested examples, is `docs/LANGUAGE.md` — read its
Pitfalls section (§1) before writing tern code, and look up builtins in §14 (strings §11,
modules §15, C FFI §16, tasks/channels §17, parallel loops §18, model kernels §19, error
messages §26, runnable idioms §27; maps §22, Result and `?` §23).

## Commands

```sh
uv run python -m tern prog.tern [args]          # interpreter (positioned runtime errors + hints)
uv run python -m tern.check prog.tern            # type-check only (compiler's checker), fix hints
uv run python -m tern.check prog.tern --json     # [{file, line, col, message, hint, severity}]
uv run python -m tern.compiler prog.tern --run [-- args]   # native ARM64 build + run (prog next to the file)
perl -e 'alarm 60; exec @ARGV' ./prog            # cap a compiled program's run time
uv run pytest -q tests                           # all tests (parallel); -n0 to debug one
TERN_GC_STRESS=1 uv run pytest -q tests          # collect on every allocation in compiled code
```

Loop for writing a program: write → `tern.check` (fix every error; read the hint) → run in the
interpreter → run compiled → compare outputs. A program must behave the same in both.
(`tern.check` runs the type checker and code generation, so it reports every compile error,
including more than 8 arguments, floats in a `gpu parallel for` and missing `extern` symbols.)

## Pitfalls (the ones that bite most)

- Comments are `#`. One statement per line. Newlines are ignored inside `( )` / `[ ]` (trailing
  commas OK) and after an operator ending a line (`a +⏎ b`); a line **starting** with an operator
  does not continue. `} else {` on one line. `()` is the unit value.
- `if` / `while` take **logic** only (`true`/`false`); no truthiness (`n != 0`). `unknown` as a
  condition is a runtime error → `match`.
- `a <=> b` is a **trit** `'-' '0' '+'`, for `match`; not a condition, not an int.
- Logic ops: `&&` `||` short-circuit (logic only: `i < len(l) && l[i] > 0`); `&` `|` `-` (also on
  trits / ints / tvecs) **don't short-circuit**; no `!` `not`. All Kleene (`unknown && true` is unknown).
- `< <= > >=` on Options are lifted: unknown if either is `None`; `==` on Options stays structural
  (`None == None`), `opt_eq` / `opt_ne` are the lifted equality (LANGUAGE.md §23).
- Int `/` rounds to nearest (`7 / 2 == 3`, `8 / 3 == 3`); `%` is balanced (`8 % 3 == -1`):
  test odd with `n % 2 != 0`, never `== 1`.
- Ints are 40-trit and wrap at ±6078832729528464400 (`INT_MAX`).
- No implicit numeric conversion (`1 + 1.5` is an error): `float(n)`, `int(x)` (rounds).
  No exponent float literals (`1e5` is an error).
- `a[i] = v` works on lists / ints / floats (aliases see it) and tvec variables (value
  semantics: rebinds v); slices `a[lo..hi]` (half-open, a new value); no `+=`, no lambdas. Loops: `while`,
  `for i in lo..hi` (half-open), `for x in xs` (list/ints/floats/tvec/str bytes; length taken at
  loop start), `break` / `continue` (statements, not in parallel bodies). Maps / sets are
  builtins (`map_new`, `map_set`, `map_get` → Option; no `m[k]`).
- Runtime errors can't be caught: use `try_parse_int` / `try_read_file` / `try_get` (Result /
  Option) and `x?` inside functions; `unwrap`, `expect`, `panic` stop the program.
- Strings are UTF-8 **bytes**: `+`, comparisons, `len`/`s[i]` (an int byte), `substr`, `str(x)`,
  `format("{}", x)`, `split`/`join`; math, files, args/env/exit, random, time are builtins.
- `rand_int`/`rand_float`/`shuffle` are OS-seeded (differ every run) unless the program calls
  `rand_seed(n)` or runs with `TERN_SEED=n`; `secure_int(lo, hi)` / `secure_bytes(n)` are never seedable.
- Compiled code can't `print`/`str` a function or `()` (lists / maps / sets print: `["a"]`,
  `{"k": 1}`, `{1, 2}`). Functions return only via
  `return expr`; every compiled call (to any function) passes at most 8 arguments.
- `match` must be exhaustive (`_` for ints). `try_recv`/`recv_timeout` results: `r.ok` only as
  `match r.ok { true => r.value, unknown => ..., false => ... }`. Spawned tasks may not
  capture mutable variables or lists (pass them as arguments).
- Tensors (§31): `tensor[int8, 2]` — dtype and rank static, shape at run time. Dtypes / shapes /
  ranks are literals: `zeros("int8", [r, c])`, `cast(t, "int64")`, `load_tensor(p, "trit", 2)`.
  `+ - * /` broadcast (scalar of the element type ok), `@` matmul (integer → int64), int8..int32
  **saturate** at every op (to keep a tensor narrow, compute on `cast(t, "int64")` in one expression and
  cast back: the casts fuse), int64 wraps, integer `/` rounds to nearest (`floordiv` floors, `rshr` rounds half
  up). Index / slice / transpose / reshape are views (writes show through). Reductions `tsum`
  `tmax` `tmin` `targmax` are over the last axis. `==` / `!=` compare **whole** tensors (logic);
  elementwise comparisons are functions `lt le gt ge eq ne` → a 0/1 trit mask, for `where(m, a, b)`
  (or `tsum(cast(m, "int64"))` to count). Also `isqrt`, `bitlen`, `iexp` (Q16 ≤ 0 → Q30),
  `scatter_add(t, idx, src)` (adjoint of `take`), `rand32([shape], seed, ctr)` (the trainer's PRNG).
  `ptrit`: trits packed in the matmul kernels' layout (rank 1-2; `cast(t, "ptrit")`, `packed(w)` shares a
  `trits` value's storage): `@` runs the BitLinear kernels on it as it is, index / slice / transpose are views,
  `assign(dst, src)` writes in place; every other op reads it as a trit copy and returns trit tensors.
  Sums beyond int64 (e.g. of int32 squares): `tsum(cast(x, "int128"))` (exact, one fused pass), then
  int128 arithmetic (`+ - * floordiv shl rshr isqrt bitlen` compare / `where`) and `cast(.., "int64")`
  once it fits; int128 elements read as ints wrap to 40 trits, and int128 has no `@` / floats / files.
  Elementwise chains fuse only within one expression (not across `let`s or calls), and a `tsum` /
  `tmax` / `tmin` of a chain folds it without storing it; `rand32` fuses (never stored). Several results
  from ONE pass: `let (a, n) = fused { let u = ...; assign(dst, f(u)); (g(u), tsum(h(u))) }` (lets shared,
  `assign` in place, reductions on the side; LANGUAGE.md §31). Integer model training with tensors
  (the trainer): `examples/int_tensor.tern` (ops, `tgpu_*` GPU entry points), `examples/int_tensor_trainer.tern`
  (`train()`, GPU batches), `examples/train_int_tensor.tern`, the parameter rule `examples/int_params.tern`, the
  trit update `examples/trit_update.tern` (`U.state` / `U.update` on ptrit weights: the only trit update, no C
  builtins; data-parallel: `let r = bitlinear_grad_dp(W, E, s, X, workers)` → `{dx, g}`, then
  `U.update(W, st, r.g, eta, gamma)`, docs/data_parallel.md). Inside `gpu_batch_begin()` .. `gpu_batch_end()` don't index results of
  queued `tgpu_*` calls before the end.
- GPU kernels (§32): `gpu kernel k(x: buf[int64], n: uint32) group 256 { ... }`, `launch(k, groups, ...)`.
  Inside, integers are fixed-width (`int64 uint32 ...`) and **wrap**; no implicit conversions (`int64(i)`),
  no integer `/` `%` `<<` `>>` (`floordiv` `quot` `floormod` `rem` `bit_shl` `bit_shr`); `shared` arrays +
  `barrier()`, `simd_*`, `mat_*`. Test kernels in the interpreter: it reports races, divergent barriers
  and inexact matrix sums, which the GPU silently gets wrong.
- User-defined types (§20), optional annotations `let x: int`, `fn f(n: int) -> str` (§21): `type P = { x: int }`, `type S = A(int) | B`, tuples `(a, b)`;
  records are immutable (`P { x: 1, ..p }`); in patterns Uppercase = constructor, lowercase
  binds. A missing value is `None` (`Option`), errors are `Err(e)` (`Result`), not `unknown`.
- Don't hand-roll sorting / queues: the prelude has `sort(l)` (in place, stable; `sorted(l)` for
  a copy), `sort_by(l, cmp)` (cmp returns a trit), `sort_key`, `binary_search` (→ Option),
  `map` / `filter` / `fold` / `range` / `sum` / `zip` / `slice` / `concat` / `has` / `list_eq`,
  `deque_*` and `heap_*`, builtin `pop(l)` (LANGUAGE.md §24). `<=>` doesn't order tuples:
  `sort_by` with `cmp_then(a.0 <=> b.0, a.1 <=> b.1)`. Lists have no `==` (`list_eq`).

## Writing tests in tern

A test file (`test_*.tern` or `*_test.tern`) has top-level `fn test_<name>()` functions (no
parameters) using `assert(cond, "msg")`, `assert_eq(a, b)`, `assert_ne(a, b)`,
`assert_list_eq(a, b)` (lists) or `panic("msg")`; failures report `file:line:col` and both values.

```sh
uv run python -m tern.test path/to/tests/            # interpreter: PASS / FAIL per test, exit 1 on failure
uv run python -m tern.test --compiled path/to/tests/ # the same, natively compiled; -k NAME, -v for output
```

A failing test ends only itself (the runner reruns the file's top-level code for the remaining
tests), so keep top-level statements to setup without side effects. Run both modes: they must
report the same results (LANGUAGE.md §25).

## Working on the implementation

- Layout: `tern/lexer.py` → `tern/parser.py` (AST) → `tern/interp.py` (reference semantics) and
  `tern/compiler.py` (Checker: type inference with let-polymorphism; CodeGen: ARM64 asm) +
  C runtimes `tern/rt*.c`. Diagnostics/hints: `tern/diagnostics.py`, CLI `tern/check.py`.
- Builtins written in tern live in `tern/std/*.tern` (maps/sets, string utilities; the prelude
  library is `tern/std/prelude.tern`): ONE implementation for both interpreter and compiler. Prefer
  adding a builtin there (on the `prim.*` primitives) over writing it twice in C and Python —
  tern/README.md "Standard library written in tern".
- The interpreter defines the semantics; compiled output must match it exactly
  (`tests/test_compiler.py` is differential). Add a test for every behavior change.
- Changing language behavior? Update `docs/LANGUAGE.md` (its ```tern blocks run in
  `tests/test_docs.py`: `# expect: line` asserts output, ```tern error + `# error: text` asserts
  failure, tags `interp` / `compiled` restrict to one implementation), and add a hint in
  `tern/diagnostics.py` for any new error message agents may hit.

## Merging

Agents work in their own git worktree/branch, commit there, and push that branch
(`git push -u origin <branch>`: unpushed work dies with a cloud container or a cleaned-up worktree).
They land their work through a PR, which they merge themselves once CI is green (`docs/merging.md`):
open it (`gh pr create`), and when the work is finished merge the latest `main` into the branch, push, and run
CI once on that commit (`gh workflow run ci.yml --ref <branch>`, then `gh pr checks <n> --watch`; CI runs only on
request: `scripts/check.py`'s tiers on Linux ARM64, and on macOS the test files that need the Mac). Fix what
fails; every push needs a new run. Merge with `gh pr merge --merge` only when `ci-ok` is green on the PR's head
commit. Never push to `main` directly, and don't merge on red.

While iterating, run only quick targeted tests locally (`uv run pytest -q -n 4 tests/test_x.py`); never the full
`scripts/check.py` on this shared Mac: CI runs it. A failure `main` already has is not the PR's: show it
fails on `main` too (the test run on `origin/main`). Never commit `data/`, `runs/` or `build/`.
