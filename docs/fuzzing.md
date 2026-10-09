# Differential fuzzing

tern has two implementations that must agree exactly: the interpreter (`tern/interp.py`, the
reference semantics) and the ARM64 compiler (`tern/compiler.py` + the C runtimes).
`tern/fuzz/` generates random **well-typed, terminating** tern programs, runs them both ways
and reports any difference in stdout, exit code or runtime error message. A mismatch is
minimized automatically and saved under `fuzz/findings/`.

```sh
uv run python -m tern.fuzz -n 200 --seed 1 --jobs 3              # default feature set
uv run python -m tern.fuzz -n 2000 --preset rotate --mode mixed --minutes 45 --log fuzz.jsonl
uv run python -m tern.fuzz --features int,logic,control -n 50     # a subset of features
uv run python -m tern.fuzz --mode gc -n 50                        # compiled side with TERN_GC_STRESS=1
uv run python -m tern.fuzz --mode threads --preset parallel -n 50 # TERN_THREADS=1, 2 and 8
uv run python -m tern.fuzz --show 17 --preset types               # print the program of one seed
uv run python -m tern.fuzz --repro fuzz/findings/<dir>/min.tern   # rerun a reproducer, show both outputs
uv run python -m tern.fuzz --list                                 # feature flags, presets, --avoid names
```

Program `i` of a run uses seed `--seed + i`, and generation is deterministic in (seed,
features, `--size`, `--avoid`), so `--show SEED` with the same flags reprints any program.

## Flags

| flag | meaning |
|---|---|
| `-n N`, `--seed S` | N programs with seeds S, S+1, ... |
| `--jobs J` | worker processes (default 3; the machine is shared, keep it modest) |
| `--features a,b,c` | exactly these feature flags (see below); overrides `--preset` |
| `--preset NAME` | a named feature set (`default`, `int`, `logic`, `float`, `funcs`, `lists`, `strings`, `tvec`, `numbers`, `types`, `parallel`, `tasks`, `loops`, `maps`, `try`, `errors`, `all`), or `rotate` to cycle through them program by program |
| `--mode` | `normal`; `gc` runs the executable with `TERN_GC_STRESS=1` (collect on every allocation); `threads` runs it with `TERN_THREADS=1`, `2` and `8` and compares each run; `mixed` uses `threads` for the `parallel` preset and `normal` otherwise |
| `--size K` | top-level statements per program (default 40) |
| `--minutes M` | stop submitting new programs after M minutes (running ones finish) |
| `--no-minimize`, `--min-seconds T`, `--max-findings F` | minimization off / time limit per finding (default 600 s) / stop minimizing after F findings (later ones are saved unminimized) |
| `--avoid a,b` / `--avoid all` | steer the generator around known, already-reported bugs (`gen.KNOWN`) so a campaign finds new ones |
| `--log FILE` | one JSON line per program (seed, features, result, time) |

Every program is capped: the interpreter by a 15 s `SIGALRM` in the worker, the executable by
a 15 s subprocess timeout. A program on which the interpreter times out is skipped; one that
only the compiled side times out on is a finding (`compiled-timeout`). For manual runs of a
reproducer: `perl -e 'alarm 30; exec @ARGV' ./prog`.

## What is compared

1. The compiler's type checker must accept the program (`Checker().program`). If it does not,
   the generator made an ill-typed program (`invalid`, printed as a generator bug; a checker
   crash is reported as `checker-crash`).
2. The interpreter runs it in-process: stdout lines, exit code (0 or 1 for a `TernError`), and
   the error message including its `line:col:` position (compiled runtime errors carry the
   same position, docs/debugging.md, so positions are compared too). A Python exception other than
   `TernError` is an `interp-crash` finding.
3. The program is built (`tern.compiler.build`) and run: stdout, exit code and the `error: ...`
   line on stderr. Kinds: `build-error` (codegen raised a TernError after the checker passed),
   `asm-error` (clang rejected the assembly), `build-crash`, `compiled-signal` (segfault etc.),
   `compiled-timeout`, `stdout`, `exit`, `errmsg`.
4. If a worker process dies (the interpreter runs in-process, so a crash in a C extension or
   a C stack overflow kills it), the jobs that were in flight are rerun one per process and
   the culprit is reported as `worker-crash`.

## Minimization and findings

On a mismatch the worker shrinks the program's tree (`tern/fuzz/minimize.py`): delete chunks
of statements in every block (halving the chunk size, ddmin style), unwrap `if` / `while` into
their bodies, and replace every expression by the simplest expression of its type or by one of
its sub-expressions of the same type. A candidate is kept only if the checker still accepts it
and it still produces the same kind of mismatch (for build errors and error messages, also the
same message shape), so the reproducer stays well-typed and on the same bug. Loop counters,
recursion guards and `return`s are never removed, so candidates still terminate.

Each finding goes to `fuzz/findings/<kind>-s<seed>-<hash>/`: `orig.tern` (the generated
program), `min.tern` (minimized) and `info.json` (seed, features, mode, summary of the first
difference before and after minimizing, the command to rerun it). Triage: decide from
`docs/LANGUAGE.md` which side is wrong, then add the minimized program to
`tests/test_fuzz_findings.py` as an `xfail` with the issue described, and, if it keeps
recurring, add an entry to `gen.KNOWN` with a matching workaround in the generator so later
campaigns can `--avoid` it. When a bug is fixed, its xfail starts passing (`XPASS`, which is
strict, so the test fails): remove the `xfail` mark and the `KNOWN` entry.

`tests/test_fuzz_findings.py` also has a smoke test: 30 programs with a fixed seed through the
whole pipeline (default features, `--avoid all`), part of the regular test suite.

## The generator and its features

`tern/fuzz/gen.py` builds a tree of `Stmt` / `Expr` nodes; every `Expr` knows its tern type,
and expressions are generated **for a requested type** (`Gen.expr(scope, ty)` picks one of the
productions for that type), so the result is well-typed by construction. Types are strings
(`"int"`, `"trit"`, `"logic"`, `"float"`, `"str"`, `"tfloat"`, `"rational"`, `"decimal"`,
`"FzP"`, `"FzS"`) or tuples (`("list", T)`, `("tvec", n)`, `("opt", T)`, `("res", T)`,
`("box", T)`, `("tup", (A, B))`, `("fn", params, ret)`).

Termination and few runtime errors are by construction too: `while` loops only count a private
counter to a constant ≤ 4; recursion goes through a depth parameter `n` guarded by
`if n <= 0 { return ... }` and called with a literal ≤ 5; functions only call functions defined
before them; a cost budget (`Gen.budget`, charged per statement times the enclosing loop trip
counts, and per call with the callee's cost) bounds the work; `for` ranges have constant
bounds, and `push` is guarded by `if len(l) < 40` so a `for x in l` over a list that called
functions push to cannot grow exponentially. Divisors are `(e | 1)` (the
lowest trit is then `+`, so never zero), indices go through `fz_idx(i, len(l))`, and conditions
are comparisons (never `unknown`) unless the `errors` feature is on.

| flag | covers |
|---|---|
| `int` | int arithmetic incl. `INT_MAX` edges and wraparound, balanced `/` and `%`, shifts, `& \| rot`, `0t` literals |
| `logic` | trit and logic values, Kleene operators, comparisons, `<=>`, `sign`, `logic()` / `trit()` |
| `float` | float arithmetic, `float()` / `int()`, `abs` / `min` / `max` |
| `control` | `if` / `else`, bounded `while`, `match` on ints, trits, logic (and on user types / tuples / options with `types` / `option`) |
| `funcs` | top-level functions with 0-3 parameters, calls |
| `recursion` | recursive functions with a depth parameter |
| `closures` | nested functions that capture and assign outer variables; counter makers returning closures; function values |
| `generics` | prelude helpers `fz_id`, `fz_twice`, `fz_compose`, `fz_pick`, `fz_swap` instantiated at many types |
| `lists` | list literals, `push`, `l[i]`, `l[i] = v`, `len`, aliasing through `let b = a` |
| `strings` | `+`, comparisons, `str`, `format`, `len`, bytes, `tern`, `trim`, `replace`, `parse_int`, `starts_with` ... |
| `tvec` | `tvec`, `tvec_of`, `& \| - rot`, `tvec_get`, `tvec_count`, `tvec_all` / `tvec_any`, `tvec_int`, `tvec_list` |
| `numbers` | `tfloat`, `rational`, `decimal`: arithmetic, comparisons, conversions, string constructors |
| `types` | records (literal, update, field, record patterns), sum types, a generic `FzBox[t]`, tuples, `match` with guards |
| `option` | `Some` / `None` / `Ok` / `Err`, `unwrap_or`, `result_or`, `map_option`, `ok`, `is_some` ... |
| `parallel` | `parallel for` writing `ints` / lists, `parallel sum / min / max / all / any`, parallel-safe ("pure") functions |
| `for` | `for i in lo..hi`, `for x in` a list / string / tvec, `for (a, b) in` a list of tuples, `break`, `continue` (only in `for`: our `while` counts at the end of its body) |
| `maps` | `map_of`, `set_of`, `map_set`, `set_add`, `map_get`, `map_get_or`, `map_has`, `set_has`, `map_remove`, `set_remove`, `len`, printing via `map_items` / `set_items` |
| `try` | `e?` on a Result / Option inside functions that return one |
| `tasks` | `spawn`, `join`, channels with one sender (`send` / `recv`) — off by default |
| `errors` | lets runtime errors happen (zero divisors, bad indices, `unknown` conditions) — off by default |

Programs print often (`print` statements with up to 4 values, results of calls, closure
counters, every element after a `parallel for`), so the first differing line localizes a bug.

### Adding a feature

1. Add a flag to `FEATURES` (and to `DEFAULT_OFF` if it should be opt-in) and to a preset in
   `tern/fuzz/run.py` (`PRESETS`, `ROTATE`).
2. New value type: add it to `Gen.value_types()` when the flag is on, a literal in
   `Gen.literal()`, the simplest value in `Gen.simplest()` (for the minimizer), and its
   printability / equality in `is_printable` / `has_eq`. New expression form: a production in
   `Gen.productions()` under the result type, guarded with `add(weight, fn, "flag")`; generate
   operands with `E(type)` so they are well-typed. Respect `self.pure` (parallel bodies and
   pure functions: only int / float / trit / logic, no allocation) and use `self.spend(cost)`
   for anything that loops.
3. New statement form: a branch in `Gen.stmt()`; mark lines the program needs to stay valid
   or terminating as `fixed=True` so the minimizer keeps them.
4. Check validity quickly: `uv run python -m tern.fuzz --features ...,newflag -n 50
   --no-minimize` prints "generator produced an ill-typed program" for checker rejections;
   fix those before running a campaign.
