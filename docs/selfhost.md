# Moving tern's implementation into tern

tern starts in Python: the lexer, parser, tree-walking interpreter (the reference semantics) and the ARM64
compiler are Python (`tern/*.py`). The C / Objective-C runtime stays native, and the standard library is already
tern (`tern/std/*.tern`). This document tracks moving the rest into tern, in three tracks:

1. **The prover and the rewrite pass in tern** (done, below). `theorem` checking and the compiler's rule pass
   reimplemented normal forms and rule checking that `tern/std/sym.tern` already has. They moved to tern
   (`tern/std/prove.tern`, `tern/std/rulepass.tern`); Python keeps only the hooks that hand the program to them.
2. **The lexer and parser in tern.** A tern program that reads tern source and produces the same AST as
   `tern/parser.py`, checked against it on every tern file in the repository.
3. **The compiler in tern.** A type checker and ARM64 code generator written in tern, checked against
   `tern/compiler.py`: the same verdicts, and byte-identical assembly (`python -m tern.compiler -S`) for a
   growing subset of programs. It's compiled by the Python compiler first and then by itself, on a Mac.

The Python interpreter stays as the reference semantics and the bootstrap.

## The AST interchange format

Until track 2 replaces the Python parser, tern code reads programs as data through one shared format:
`python -m tern.astdump prog.tern [--linked]` (tern/astdump.py) writes the parsed program as an s-expression,
and `tern/std/sexpr.tern` reads it (`sexpr.parse(text)` gives an `SX` tree; `kind`, `line`, `col`, `field`,
`marker`, `items`, `str_of`, `int_of`). Each node is `(Kind@line:col field ...)` with the fields of the
parser's dataclass in order. The parser in tern (track 2) produces this same tree, so tracks 1 and 3 can switch
from the dump to it without changes.

The reader is correct on the repository's programs but slow in the interpreter (about 10 KB of AST per second,
reading piece by piece; the first, byte-by-byte version read 6 KB); compiled, that cost goes away.

## Track 1: the prover and the rewrite pass (done)

**In tern now** (one implementation each, no Python transcription):

- `tern/std/prove.tern`: all of theorem checking. It converts the handed-over AST (sexpr's `SX`) into its own
  expression / statement types once, then runs the functions symbolically: values are `sym.Poly` polynomials over
  Z/3^40 (sym's normal forms, now computed by sorted merges, with `poly_subst` / `poly_eval` / `poly_vars` /
  `poly_as_var` added), paths for `if` / `else`, inlined calls, lists of known length (literals, `len`, known
  indices, `push` / `a[i] = v` without aliasing, `for x in xs`, constant-bound loops unrolled), `for` / `while`
  loops by induction on `invariant` lines (`decreases` for `while`), recursion by functional induction on the
  theorem's `decreases`. Path conditions: intervals with `!=` tightening, variable equalities, Fourier-Motzkin
  over exact rationals (the constraints outgrow 40 trits) with the wrap-aware use of comparisons, finite-range
  checking. Counterexamples come from a small concrete evaluator with the executor's semantics (variables in
  slots, ints, lists with identities). Messages and positions are the old ones, word for word.
- `tern/std/rulepass.tern` (on `sym`): loading and re-proving a rule database (the same rejections), the
  cost-lowering rewrite search with pure bindings (`sym.rewrite_once` now takes the cost function and the first
  opaque variable), the end-to-end proof of each rewrite, the verdict on a measured rewrite (at most 97% of the
  time) and the report lines.
- `tern/std/sexpr.tern` reads the AST text piece by piece (`split` at spaces, then brackets / head / string /
  atom per piece) instead of byte by byte: the same trees and errors, about 3x faster in the interpreter.

**Still Python, and why:**

- `tern/prove.py`: parsing and lowering `theorem` / `invariant` / `decreases` (the parser is track 2), and
  `check_theorems`: it dumps the theorems and only the functions they reach (calls, transitively) with
  `astdump.dump`, runs `prove.check_text` in-process and raises its verdict (`"LINE COL message"`) as a
  `TernError` at the node's full position (file included). Verdicts are deterministic, so they are cached by
  a hash of the text and of what runs the prover (prove / sym / sexpr / the std modules they use / interp.py):
  in memory, and in `~/.cache/tern/proofs` (`TERN_PROOF_CACHE`: another directory, or `off`).
- `tern/inproc.py`: one `Interpreter` per process, created on first use, imports the module from `tern/std/`
  (whatever the current directory or `TERN_PATH` hold) and calls its functions with the interpreter's values
  (recursion limit raised as `run` does). A file without theorems never imports it.
- `tern/rules.py`: finding the int regions needs the Python compiler's internals (`checker.types`, the instance
  dry run of code generation), and so does splicing the result back into the AST and building the native
  benchmark. It encodes each region in sym's printed form (program variables `V(0..n-1)`, opaque leaves
  `V(n..)`), and decodes the rewrite.
- `tern/tune.py` / `tern/run.py`: they spawn processes (the interpreter, native builds, each configuration) and
  time them; tern has no process-spawning builtin.

**Cost.** Interpreted tern is far slower than the Python it replaces (a tern call is several microseconds), so:

- the prover's interpreter starts once per process (about 0.8 s: parsing and checking prove / sym / sexpr);
- a typical theorem file takes 0.1-1 s to prove (the Python prover: a few ms);
- a concrete run gives up after 5000 statements (the Python prover allowed 200000): a probe input that needs a
  longer run decides nothing. A theorem the prover gives up on whose functions loop up to a huge probe (3^20,
  INT_MAX) costs 2-4 s, about twice the Python prover's time on the same theorem.

Measured on this x86 container (shared with other agents, load 8-12; best of 2 alternating runs, verdict cache off unless noted):

| | before (Python prover) | after (tern prover) | after, warm verdict cache |
|---|---|---|---|
| `pytest -q tests/test_prove.py` (xdist) | 9.5 s | 20.0 s | 5.9 s |
| `pytest -q -n0 tests/test_prove.py` | 8.2 s | 18.2 s | |
| `python -m tern examples/learn_demo.tern` (one theorem) | 8.0 s | 7.3 s | 6.5 s |
| `python -m tern examples/demo.tern` (no theorem) | 0.34 s | 0.35 s | |

(learn_demo is dominated by its learn blocks; the noise of the shared machine is larger than the prover's share.
Of test_prove's cold time, two tests whose theorems loop up to the step limit at huge probes take about 4 s each.)

On 54 programs with theorems (tests/test_prove.py, LANGUAGE.md §34, examples/learn_demo.tern and 27 new
cases: fractions in messages, three variables, nested loops, mutual recursion, aliasing, wrap-around, ...) the
tern prover gives the Python prover's verdicts, messages and positions exactly.
