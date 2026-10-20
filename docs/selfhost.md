# Moving tern's implementation into tern

tern starts in Python: the lexer, parser, tree-walking interpreter (the reference semantics) and the ARM64
compiler are Python (`tern/*.py`). The C / Objective-C runtime stays native, and the standard library is already
tern (`tern/std/*.tern`). This document tracks moving the rest into tern, in five tracks:

1. **The prover and the rewrite pass in tern** (done, below). `theorem` checking and the compiler's rule pass
   reimplemented normal forms and rule checking that `tern/std/sym.tern` already has. They moved to tern
   (`tern/std/prove.tern`, `tern/std/rulepass.tern`); Python keeps only the hooks that hand the program to them.
2. **The lexer and parser in tern.** A tern program that reads tern source and produces the same AST as
   `tern/parser.py`, checked against it on every tern file in the repository.
3. **The compiler in tern.** A type checker and ARM64 code generator written in tern, checked against
   `tern/compiler.py`: the same verdicts, and byte-identical assembly (`python -m tern.compiler -S`) for a
   growing subset of programs. It's compiled by the Python compiler first and then by itself, on a Mac. With
   its front end in tern (parsing, linking, the static checks) it goes from `.tern` source to assembly
   without Python.
4. **The assembler in tern** (below). The compilers' ARM64 assembly to a Mach-O object file, byte-identical to
   `clang -c`'s, so clang is no longer needed to assemble.
5. **The linker in tern** (below). Objects (tern's and the C runtime's) to a signed macOS executable, so clang
   is no longer needed to link either; it still builds the C runtime's objects.

The Python interpreter stays as the reference semantics and the bootstrap. The compiler in tern is packaged as
`ternc` ([ternc.md](ternc.md)): compile, assemble and link in one command, the standard library embedded, the
runtime as one library, versioned releases. It is **the default compiler** on macOS arm64: `python -m
tern.compiler` and `compiler.build()` (the tests, the tools) run it; `TERN_COMPILER=python` switches back to
compiler.py, which stays the reference (`compiler.compile_source`, what ternc is checked against) and the compiler
on Linux, for `-g` and for stage 0 of the bootstrap ([ternc.md](ternc.md), "The default compiler").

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

**Still Python, and why** (for the Python pipeline only: the tern front end runs the prover itself, track 3's
"Theorems"):

- `tern/prove.py`: parsing and lowering `theorem` / `invariant` / `decreases` for tern/parser.py, and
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

## Track 2: the lexer and parser in tern

`tern/std/tlex.tern` and `tern/std/tparse.tern` read tern source and give exactly what `tern/lexer.py` +
`tern/parser.py` give, as the `SX` tree of the interchange format:

```text
import tparse
match tparse.parse(src, "prog.tern") {           # Parser.program() + check_jumps, like parser.parse()
    Ok(ast) => print(tparse.dump_program(ast))   # byte for byte `python -m tern.astdump prog.tern`
    Err((msg, line, col)) => ...                 # the TernError's message and position
}
```

`parse_program(src, file)` is `Parser.program()` alone (what astdump dumps); `dump(x)` writes one value;
`tlex.lex(src)` gives the tokens (parallel lists: kind, value text, int value, line, col). `file` (`""` for none)
only appears where Python puts the position tuple itself into the tree (`from m import a`'s names). The tree is the
one `sexpr.parse(astdump.dump_program(src))` reads, so tracks 1 and 3 can take it from `tparse.parse` instead of
the dump. The command `uv run python -m tern examples/tparse_dump.tern [--jumps] [--file] prog.tern` prints the dump
(or `error: L:C: message`).

**Design.** The lexer works line by line (the interpreter's string indexing and slicing cost grows with the string,
so it never indexes the whole source), with byte-class tables instead of character tests; it reproduces the Python
lexer's positions exactly: columns count characters, not bytes; a comment does not advance the column; a string
literal spanning lines does not advance the line counter (so positions after it lag, as in Python); newlines inside
`( )` / `[ ]` and after a continuing operator are dropped. Identifiers may hold Unicode letters / numbers as with
Python's `isalpha` / `isalnum` (classes from `tern/std/unicode_classes.tern`); error messages quote values with
Python's `repr` (`tlex.py_repr`). The parser is recursive descent over the same grammar, with precedence climbing for
the binary operators (one call per operand instead of one per level; same trees, same "comparisons don't chain"
error position), the token arrays padded with end-of-file tokens so lookahead never needs Python's clamping, and a
state record (token index, block depth, the `if`-header flag that disables `fused {`, counters). Every function
returns a `Result`, so the first error wins, as Python's exceptions do. Nodes are built directly as `SX`
(`SNode(kind, line, col, fields, markers)`, fields in dataclass order; match patterns as `STuple`s; `Arm` with no
position). The checks the Python parser makes while parsing are ported: int literal range (decimal and `0t`, compared
as digit strings since tern ints wrap), escapes, trit literals, unclosed brackets, exhaustiveness of literal
matches, fused-block contents, `check_jumps`, and `learn.check_writes` (knob writes after a learn block).

**Lowerings.** The constructs the Python parser lowers while parsing are lowered the same way, by the same method:
the generated tern source (the same text as in Python) is parsed by the tern parser and its placeholders replaced by
the user's subtrees, every generated node at the construct's position. `invariant` / `decreases` become the marked
`assert` calls (the marker text is the tokens' values joined by spaces, as Python writes them); `theorem` blocks are
collected and appended after the statements, and proved by the prover the parser is given (below); `auto
[gpu] parallel for` and auto reductions (tern/autofor.py) with the `_lrn_backend` import; `learn` blocks
(tern/learn.py: knobs, clauses, the miss / score / gradient / claims / holds functions, reverse-mode gradients with
the same fresh-name order, finite differences, sym claims, knob markers) with the `_lrn_adapt` / `_lrn_sym` imports.

**Equations** (`equations [backward] { ... }`, tern/equations.py). The equations lowering builds AST nodes, not
source text, with each node at its own position (a factor's, a constant's, the block's), so it is transcribed
instead of rendered and re-parsed. tparse reads the block's statements: objects, sparse declarations, `grad`,
facts, rules, queries and equations, with index names (`p'`, accepted only in index positions and rejected
elsewhere as in Python). `tern/std/tequations.tern` (3,300 lines) then does what equations.py's `resolve`,
`Program` and `Lowering` do, on SX trees: the right-hand sides in an arena of nodes indexed by id (Python's object
identity, which the projection points depend on), the same order of fresh names (`_tlN_k`, the Program's and the
Lowering's counters), projection points, contractions as batched `@`, sparse relations and joins, fixpoints for
cycles, backward chaining with specialized copies, the tape and the reverse sweep (through fixpoints), the queries'
answers, and every error message and position. Python sets are only used for membership there, so lists in
insertion order give the same output. One Python bug turned up: the lowering reused nodes (a temporary's `Name` in
every expression that reads it), and the module resolver renames in place, so a block at the top level of an
imported module failed ("undefined name 'rel._tl1_1'"). `equations.parse_block` now unshares its statements;
the dumps are unchanged.

**Theorems.** `tparse.parse_with(src, file, prover)` / `parse_program_with` run `prover(theorems, stmts)` where
`Parser.program()` runs `prove.check_theorems`: after the learn write check, before the learn twins, so the first
error is the same one. `parse` / `parse_program` pass none (the parser corpus leaves the prover's verdicts out).
The front end in tern passes `prove.check_program` (track 3).

**Not ported.** Non-ASCII decimal digits (`٣`), which Python's lexer reads as an int,
are an "unexpected character"; the repr of unprintable non-ASCII characters in messages covers the usual ones
(controls, NBSP, Unicode spaces and format characters), not every unassigned code point.

**Coverage** (`uv run python scripts/tparse_corpus.py`: every `examples/**/*.tern`, `tern/std/*.tern`,
`tests/**/*.tern` and the program blocks of LANGUAGE.md for dumps; for errors, every input the Python parser rejects
among LANGUAGE.md's error blocks, the string literals of `tests/*.py` (the diagnostics / errors tests' snippets and
any other string: every input must give the same error) and the corpus files):

| inputs | identical | differing | unsupported |
|---|---|---|---|
| corpus files + LANGUAGE.md program blocks: 488 programs, 2711 KB | 488 | 0 | 0 |
| programs embedded in tests/*.py that Python accepts: 5232, 298 KB | 5232 | 0 | 0 |
| rejected inputs (error parity): 4216 | 4215 same error | 1 | 0 |

(Before equations, on the smaller corpus of the time: 289 of 302, 4294 of 4312 and 3301 of 3323 the same, with 13,
18 and 21 unsupported (equations); the interpreted run takes 136 s for the dumps on 2 processes.) The one differing
error is a test string with an Arabic-Indic digit (`٣`), which Python's lexer reads as the int 3 (`str.isdigit`)
and the tern lexer rejects. Left out of the error count: 29 theorem-prover verdicts (the parser corpus runs tparse
without a prover: they are scripts/tprove_corpus.py's, track 3) and 2 strings with NUL bytes (not tern text).

`tests/test_tparse.py` runs a subset in the interpreter (the learn and auto demos, std modules, GPU kernels, a
snippet per construct, ~55 rejected programs, three equation programs and ten rejected ones, the API from tern, the
tokens against tern/lexer.py; 8 s at `-n 2`).
`scripts/tparse_diff.py prog.tern` / `-e 'source'` compares single files or snippets.

**Speed.** In the interpreter (machine load 6 on 4 cores, so roughly halve these on an idle
machine): `examples/attn_model.tern` (28.8 KB, 7932 tokens) lexes in 2.0 s, parses in 2.4 s more and dumps in 1.0 s,
about 5 KB/s end to end; the whole corpus run (2.2 MB, interpreter startup included) took 324 s on 3 processes,
2.3 KB/s per process. The Python parser does about 350 KB/s (the dumps of the 221 corpus files in 5.5 s), so the
interpreted tern parser is ~70x slower; most of the time is the interpreter's per-node cost (1-2 µs per evaluated
node; the lexer evaluates ~25 nodes per source byte, the parser ~45). Compiled (`tern.check` passes on all three
files; native runs need the Mac) that cost goes away.

**Python parser behaviors reproduced, not fixed** (exact parity; reported for whoever owns tern/parser.py):
newlines inside a string literal don't advance the line counter, so every position after a multi-line string is
off by the string's line count (`let s = "a⏎b"⏎let y = 1` puts `y` on line 2); `for () in xs` and `for (5) in xs`
crash the Python parser (AttributeError: a tuple pattern has no `pos`); `X {` at the end of the input crashes it
(IndexError in `at_record_lit`, which peeks past the last token unclamped; learn and auto detection also index
`toks[i + k]` unclamped). These crash inputs are left out of the error parity counts. Unrelated to the parser but
found here: a module's private top-level function with the name of a prelude private (`_extend`) replaces the
prelude's in compiled code, so prelude functions (`concat`) then use it ("type mismatch" in the prelude).

**`TERN_PARSER=tern` (not done).** Making the Python front end use the tern parser would run it in the interpreter
for every parse, including the prelude and every std module each program loads: at the speed above that is seconds
per program (the Python parser does ~350 KB/s), so the test suite would take hours. It becomes practical once the
parser is compiled (track 3): then the front end can call the compiled `tparse` binary and read the dump.

**Compiled.** compiler.py compiles `examples/tparse_dump.tern` (tlex, tparse, sexpr) in about 1 s, and the native
parser gives the same results on the whole corpus as the interpreted one (`scripts/tparse_corpus.py --native`;
the corpus has grown since the table above). With equations (before them: 13, 18 and 21 unsupported): 488 of 488
corpus programs identical, 5212 of 5212 programs embedded in tests/*.py identical, 4213 of 4214 rejected inputs the
same error (the Arabic-Indic digit differing), 0 unsupported. The equation programs lower in under 10 ms each,
process start included (`examples/tensor_logic/slides.tern`, nine blocks: 10 ms; Python's parser: 26 ms in
process). On this Mac (M-series, shared with other jobs), over the 395 corpus
files Python parses (2.5 MB), in one process each: the native tern parser takes 1.0 s (about 2.5 MB/s, dumping
included), Python's parser and astdump 2.6 s (about 970 KB/s on this machine): 2.6x faster than Python, and
roughly 500x faster than interpreted. `examples/attn_model.tern` (28.8 KB) takes 12 ms.

## Track 3: the compiler in tern (`tern/tc`)

`tern/tc/*.tern` is a type checker and ARM64 code generator written in tern: a transcription of
`tern/compiler.py`'s `Checker` and `CodeGen` that emits **byte-identical assembly** to
`python -m tern.compiler -S` and fails with **the same error messages at the same positions**.

    uv run python -m tern.astdump prog.tern --linked > prog.ast
    uv run python -m tern tern/tc/main.tern prog.ast "$(realpath prog.tern)" "$PWD" . > prog.s
    uv run python -m tern.compiler -S prog.tern | diff - prog.s     # (run from the repository root)

(On Linux `-S` prints the ELF dialect of `tern/target.py`; the tern compiler writes the Apple dialect
that `compiler.compile_source` returns, which is what `tests/test_tc.py` compares with.)

Output: the assembly, or `ERROR <the TernError's text>` (exit status 1), or `UNSUPPORTED <construct>
(<position>)` (exit status 2) for what it does not cover yet. `tests/test_tc.py` checks it.

### Architecture

| file | what | compiler.py counterpart |
|---|---|---|
| `ast.tern` | reads the dump into a flat node store (parallel lists indexed by node id: kind, name, int, children, position, file); recovers each statement's file (the dump has none); `read_sx`, a faster reader of the same SX tree as `std/sexpr.tern` (`load_sx` takes a tree from either, or from track 2's parser); walks; errors | `parser.py` dataclasses, `walk`, `own_nodes`, `TernError` |
| `types.tern` | type terms `TC(ground) / TV(var) / TL(head, comps) / TA(user type, args)`, union-find variables (rigid ones for declared type parameters), `show`, `ftv`, `subst` | `TVar`, `find`, `show_type`, ... |
| `check.tern` | the checker: unification, deferred constraints, definition groups (Tarjan over `free_names`), generalization and instantiation, captures and boxes, nested functions declared at block entry, annotations, user types, patterns, builtins, std bindings, tasks (`check_spawns`), parallel loops, extern, tensors (every `tensor[dtype, rank]` rule), `launch` | `Checker`, `TensorChecker` |
| `par.tern` | the body rules of parallel loops | `parallel.analyze` |
| `ranges.tern` | interval analysis deciding which `+ - * <<` skip the overflow check (exact bounds as rationals) | `ranges.py` |
| `gen.tern` | code generation: storage and registers, monomorphized instances, closures, ints with the fast / slow paths, constant folding, division by constants, user types and their print / == / hash helpers, maps (std functions), tasks and copy descriptors, safepoints, parallel bodies and their Metal kernels (`msl.py`), extern calls, tensors (rt_tensor.c calls, fused elementwise passes and `fused { }` blocks), `launch`, peephole, the position table and DWARF | `CodeGen`, `DataGen`, `TensorGen`, `FuseBuild`, `peephole`, `msl.py`, `kernels.py` |
| `fzk.tern` | the native kernels of fused tensor programs: their C source (carried in the assembly as `// FZK` lines), value ranges exact as rationals (Python's ints there reach 2^126) | `fzk.py` |
| `gpuk.tern` | `gpu kernel` / `gpu fn`: the checker (fixed-width types, arrays, simdgroup operations, call order) and the Metal source a launch carries | `gpuk.py` (`Checker`), `gpuk_msl.py` |
| `ptx.tern` | the PTX a launch carries instead when the target is Linux (`TERN_TARGET_OS`, else the host's, as `target.py`): the CUDA driver API's module (docs/cuda.md); `main.tern --ptx` prints it (`test_same_ptx`) | `gpuk_ptx.py` |
| `front.tern` | the front end: parsing (track 2's tparse), linking imports, builtin-value wrappers, the std functions used, the prelude (below) | `load_program`, `modules.py`, `builtin_values`, `std.with_std`, `datatypes.with_prelude` |
| `statics.tern` | the static checks: type declarations, annotations, patterns, exhaustiveness, `?` placement; the AST walks | `datatypes.check_program`, `TypeEnv` |
| `fronttab.tern` | generated (`scripts/gen_tfront_tables.py`): the builtin names, which builtins are values and their arity, the std bindings, the type names | `interp.builtins`, `builtin_arity`, `std.BINDINGS` |
| `main.tern` | the driver, from the dump or from source (also `--types`: every node's type, `--reader`; `--linked`: the linked dump; `--x86`: print the x86-64 translation; `--ptx`: the gpu kernels' PTX) | `compile_source` |
| `x86.tern` | the x86-64 translation of the ARM64 assembly (docs/linux.md "x86-64"), byte-identical to `x86.to_x86` (`tests/test_tc_x86.py`) | `tern/x86.py`, `target._line` |

It follows compiler.py's *order of work* exactly, since the output depends on it: label and instance
numbers, string labels, file numbers of the line table, the order constraints are solved in (which
decides what is generic), register allocation. Where Python short-circuits (`and` / `or`, `any()`)
around calls with side effects (`generic_ref` creates instances), the tern code nests `if`s.

The input is the **linked** program (prelude, std modules, builtin-value wrappers and imported modules
already joined: `compiler.load_program`): either the dump `astdump --linked` writes, or the same tree from
the front end in tern (below) when tc is given the source. The tree carries no file names; `ast.load_sx` recovers them per top-level statement: prelude functions by name and line (scanned
from `tern/datatypes.py`'s PRELUDE and `tern/std/prelude.tern`), std code by its `std.<module>.` prefix,
an imported module's members by their `<module>.` prefix (located like the linker does); a module's
statements that define nothing go with the definitions around them (a module that *ends* with such a
statement would attribute it to the main file: none in the repository does).

### The front end in tern

`tern/tc/front.tern` and `tern/tc/statics.tern` do what `compiler.load_program` does before the checker,
in the same order, on the `SX` tree of the interchange format:

    build/tc prog.tern CWD [ROOT] > prog.s       # the assembly of `python -m tern.compiler -S prog.tern`
    build/tc prog.tern [CWD [ROOT]] --linked     # the text of `python -m tern.astdump prog.tern --linked`

(`build/tc`: tern/tc/main.tern compiled, as in "Bootstrap" below, or ternc, `$(uv run python -m tern.ternc --path)`
([ternc.md](ternc.md)); CWD defaults to `$PWD`, ROOT, the repository, to `.`. `tc prog.tern` alone is ternc's
driver, which builds an executable. In the interpreter: `uv run python -m tern tern/tc/main.tern prog.tern ...`.)

1. **Parse** the main file with `tparse.parse_with(src, file, prove.check_program)`: equations lowered, theorems
   proved (below) and then set aside (they go after the statements in the dump). Each module is parsed the same
   way.
2. **Link** (`tern/modules.py`): the import search (next to the importing file, the main file's directory,
   `TERN_PATH`, the standard library), module names and their unique prefixes, the load order (depth
   first, each module once, after its imports), cycles, the import and definition bindings of each file,
   and the resolver: every reference to a module member renamed to its mangled name, `alias.member`
   replaced, with Python's scoping (parameters, block-level `fn`s, `let`s in order, pattern variables of
   an arm, loop variables), type names in annotations and declarations, and gpu fns. The tree is rebuilt
   instead of changed in place; where Python's in-place renaming shows through a shared node (the
   `:invariant` / `:decreases` markers are the assert's own argument nodes) the rebuilt markers follow it.
3. **Builtin-value wrappers** (`compiler.builtin_values`), numbered in the walk's order.
4. **The std functions** the program can call (`std.with_std`: each std module parsed and resolved with its
   `prim.*` scope, then the functions reachable from the bindings used).
5. **The prelude** (`datatypes.with_prelude`): its text is the one in `tern/datatypes.py` (read out of that
   file, as `ast.prelude_lines` already did) followed by `tern/std/prelude.tern`.
6. **The static checks** (`datatypes.check_program`, statics.tern): type declarations (names, parameters,
   fields, constructors), annotations (known types and arities, tensor dtypes and ranks, C types, type
   parameters), constructors that are bound, pattern checks, exhaustiveness of general `match`es and of `let`
   patterns (Maranget's usefulness, the same witnesses), `?` outside a function or in a parallel body.

Errors are the `TernError`'s text, `file:line:col: message` (`line:col: message` in the main file, which
`load_program` parses without a name); tc prints them as `ERROR <text>` with exit status 1, like its own.
Paths are spelled as pathlib does (`str(Path(p))`), and `Path.resolve()` follows symbolic links as Python's
does (`tern/tc/paths.tern`, shared with gen.tern's `.file` names: the C library's `realpath` through `extern`, for
the part of the path that exists; an `extern` declaration rather than a new builtin, so the interpreter, compiler.py
and tc all call the same libc function with no new runtime code). The
facts the linker takes from the Python implementation (every builtin's name; the builtins that are function
values and their wrapper's arity; the std bindings; the ground and container type names, C types, tensor
dtypes) are in `tern/tc/fronttab.tern`, generated from it by `scripts/gen_tfront_tables.py` (`--check`: up to
date; a test runs it).

**Coverage** (`uv run python scripts/tfront_corpus.py`: the compiled tc with `--linked` against `astdump --linked`,
or against `load_program`'s error, on every corpus program of track 2: examples, std, tests, LANGUAGE.md's blocks,
and the strings of tests/*.py the Python parser accepts):

| inputs | identical | (of them the same error) | differing | unsupported | with theorems: identical (rejected by the prover) |
|---|---|---|---|---|---|
| corpus files: 397 | 397 | 8 | 0 | 0 | 6 (0) |
| LANGUAGE.md program blocks: 150 | 150 | 21 | 0 | 0 | 3 (1) |
| programs embedded in tests/*.py: 5249 | 5249 | 227 | 0 | 0 | 39 (28) |

(Before equations and theorems: 387, 137 and 5052 identical; 8, 12 and 19 unsupported (equations); the prover's
verdicts were left out, and the strings of tests/*.py that Python rejects only for a theorem were not in the
corpus. The script now includes them.)

`tests/test_tfront.py` adds multi-file programs (link order, packages, a module's sibling import, std modules,
scoping and shadowing, builtin values and annotations across modules, gpu kernels and parallel loops in a module,
`TERN_PATH`, a relative main path) and the errors: the linker's (cycles, missing modules, undefined names,
syntax errors in a module, the name errors of tests/test_modules.py, qualified type names) and check_program's
(35 single-file cases, and some in modules); equations (in the main file, at the top level of a module, std
`tlogic`, an error in a module); theorems (proved, false, unprovable, in a module); and source to assembly on ten
programs, two of them errors (one a false theorem), one with an equations block (scalars: no tensors).
All of `tests/tc_corpus` (31 programs, 105 errors) and tc itself give compiler.py's assembly from source.

**Theorems.** `prove.check_program(theorems, stmts)` (tern/std/prove.tern) does what `prove.check_theorems` does
without the dump: it picks the theorems' functions (the names reached from requires / ensures / decreases through
the file's top-level functions, transitively, walked as `P_walk` walks them; the last definition of a name, in the
order of the first) and runs check_text's checking on the SX tree. A failing theorem is the TernError's message and
position (`file:line:col` in a module), as for a syntax error in that file. tc rejects a failing theorem the way
`python -m tern.compiler` does, and compiles a proved one. There is no verdict cache: compiled, the prover decides
the 33 programs with theorems of `scripts/tprove_corpus.py` in 0.2 s in all, with each process's start, the front
end and the prelude included. Python's prover takes 6.6 s on the same programs with its cache off (it runs in the
interpreter). `scripts/tprove_corpus.py` compares tc's `--linked` output with Python's on every program
tests/test_prove.py parses that holds a theorem (collected by running those tests with the parser hooked, so the
programs they build by concatenation are included), the LANGUAGE.md blocks and the corpus files with one:

| inputs | programs with theorems | the same | of them rejected by the prover | differing |
|---|---|---|---|---|
| tests/test_prove.py | 27 | 27 | 21 | 0 |
| LANGUAGE.md blocks (§34) | 3 | 3 | 1 | 0 |
| corpus files (examples/learn_demo.tern, ...) | 3 | 3 | 0 | 0 |

Not covered: the rule pass (`TERN_RULES`). A known divergence, found
reading the code and not seen in the corpus: a builtin used as a value inside an `invariant` condition (Python
walks the marker a second time and fails on the renamed name; the tern front end wraps it once).

**Speed** (native, this Mac, shared): the front end on tern/tc itself (457 KB of tc source plus the std modules
it imports; a 2.0 MB linked dump) takes 0.33 s, process start and the prelude included, against 1.1 s for
`load_program` (`astdump --linked`: 1.4 s). A small program (`examples/demo.tern`) goes from source to assembly
in under 10 ms (`python -m tern.compiler -S`: 0.11 s, mostly Python's start). Compiling tc from source takes
18-20 s, against 26-28 s from its dump: reading the 2 MB dump (`ast.read_sx`) costs more than parsing and linking
the source. Interpreted, the front end links `tests/tc_corpus/imports.tern` in 2.1 s. `tests/test_tfront.py`
takes about 6 s at `-n 4` (each worker compiles tc once); under `TERN_GC_STRESS=1` (a collection per allocation:
`print(1)` alone takes 3 s, with the prelude's tree live) only the small cases inherit it and the rest pin it
off: 44 s.

### Coverage

Everything compiler.py compiles: ints (fast and slow paths, folding, `/ % << >>` by constants,
the range analysis), trits / logic, floats, strings, lists, ints / floats vectors, tvec, closures and
generic functions, records / sum types / tuples / patterns / guards, Option / Result / `?` (also on
logic), Kleene `&&` / `||`, `< <= > >=` on Options, the trit algebra (`gf3_*`, `consensus`, `accept`),
int digits and tfloat parts, the tvec builtins, maps and
sets, the prelude and std modules, annotations, imports, tasks and channels, parallel loops on the CPU
and the GPU, the model and integer builtins, tensors (`tensor[dtype, rank]`: the types and their errors,
every operator and builtin, ptrit decoding, fused elementwise passes and trailing reductions with their
native kernels' C source, `fused { }` blocks; `tensor_types.py`, `fzk.py`), `gpu kernel` / `gpu fn` /
`launch` (`gpuk.py`, and the Metal source of `gpuk_msl.py` the launch carries, or on Linux the PTX of `gpuk_ptx.py`), extern C functions (the library
loaded and the symbol looked up with dlopen / dlsym while checking, through `extern` itself: tern/tc/clib.tern,
as compiler.py does; tests/test_tc.py and test_tfront.py still stub compiler.py's lookup for containers without
libSystem). One
input is UNSUPPORTED: `@` with a scalar operand, on which compiler.py crashes (tensor_rule unpacks a None).

Measured (byte-identical assembly, or the same error; `uv run python scripts/tc_corpus.py --exe
"$(uv run python -m tern.ternc --path)" [--snippets] [-v] [files...]`: the compiled tc from source against `compiler.compile_source`):

- `tests/tc_corpus`: 31 programs (`tensors.tern`, `fused.tern`, `gpu_kernels.tern` among them) and 105
  programs with type errors (tensor rules, gpu kernel checks, launch), all the same (the test).
- examples (246 `examples/**/*.tern`): 244 the same assembly, 2 the same error, none differ (the 11 programs
  that reach `examples/trit_update.tern` through the symbolic link `examples/wire/trit_update.tern` differed in a
  `.file` name or the DWARF directory until tc's paths followed links as `Path.resolve()` does). This includes
  the tensor, model, attention, hybrid and training programs (`attn_model`, `hybrid_int_train`,
  `train_int_tensor`, `int_tensor_trainer`, `grpo`, ...), their native fused kernels and their Metal kernels,
  and the `equations` examples.
- the ```tern blocks of `docs/LANGUAGE.md` (150): 102 the same, 48 the same error (one a false theorem),
  none differ.
- the programs embedded in `tests/*.py` that mention tensors, fused blocks or gpu kernels (441, `--snippets`):
  263 the same, 177 the same error, none differ; 1 crashes compiler.py.
- **itself**: `tern/tc/main.tern` compiled by itself in the interpreter gives compiler.py's assembly
  byte for byte.

### Speed

In the interpreter it is slow: ~1.5 s to start (parsing its 9,800 lines), then roughly 50-100 source
lines per second (the 270-line `examples/algorithms/nulldb.tern`: ~25 s; compiling itself, a 780 KB
dump: about 10 minutes on a loaded 4-core Linux machine; `tests/test_tc.py` takes ~2.5 minutes there, and
3 minutes at `-n 2` on this Mac under load 8 with the tensor and gpu kernel programs). `ast.read_sx` reads the dump about 1.5x faster than `std/sexpr.tern` in the
interpreter (fewer interpreted steps per byte; same tree, `main.tern --reader` checks it). Compiled, it
is native: compiling itself takes ~16 s (x86-64, translated: most of it in the collector), against
~5 s for compiler.py.

### Bootstrap

`uv run python scripts/bootstrap.py` runs it natively, on an ARM64 Mac or Linux machine or an x86-64 Linux
one (where tc emits x86-64 with `--x86`, tern/tc/x86.tern, [linux.md](linux.md#x86-64)):

1. **Stage 0.** compiler.py builds tern/tc into `tc0`.
2. **Stage 1.** `tc0` compiles tern/tc. Its assembly must equal compiler.py's, and it is linked with the C
   runtime into `tc1`.
3. **Stage 2.** `tc1`, the compiler compiled by itself, compiles tern/tc again. Its output must equal
   stage 1's: the fixed point.
4. **Stage 3.** `tc1` compiles tern/tc from its source with its own front end: no AST dump, no Python. Its
   output must equal stage 1's again.

On a loaded 4-core x86-64 Linux machine, stage 0 takes about 7 s, and stages 1 and 2 about 16 s each.
On this Mac (shared): stage 0 5.6 s, stages 1 and 2 27 s each, stage 3 18 s; peak RSS 300 MB. With the prover
(prove, sym) and the equations lowering (tequations) in the front end, tc is larger (its assembly 12.5 MB, was
9.1 MB) and compiling it takes longer: stage 0 8.2 s, stages 1 and 2 66-68 s, stage 3 43 s at load 4-5. At the
same load tc1 compiles the previous tc source in 24 s and the current one in 41 s.
With everything in it (front end, prover, equations, tensors, gpu kernels, assembler, linker), measured on the
combined branch at load 7-8 with `--tasm --tlink`: stage 0 14 s, stages 1 and 2 115 s each, stage 3 84 s.
Run in the interpreter, the same work takes 10 minutes or more.

`--tasm` assembles the stages with tern's assembler (track 4) and `--tlink` links them with tern's linker
(track 5): with both, tc1 is built with no clang step after the C runtime's objects, and tc1 links itself
again from stage 2's object into the same executable.

By hand (on a Mac):

1. Compile the compiler in tern with the Python compiler: `uv run python -m tern.compiler
   tern/tc/main.tern -o build/tc` (its imports resolve next to `main.tern`).
2. Use it: `uv run python -m tern.astdump prog.tern --linked > prog.ast; build/tc prog.ast
   "$(realpath prog.tern)" "$PWD" . > prog.s`; `diff` with `python -m tern.compiler -S prog.tern`.
3. Self-compilation: `uv run python -m tern.astdump tern/tc/main.tern --linked > tc.ast; build/tc tc.ast
   "$(realpath tern/tc/main.tern)" "$PWD" . > tc.s`. `tc.s` must equal `python -m tern.compiler -S
   tern/tc/main.tern`: the compiler compiled by itself is then the same program as the one compiled by
   Python (the fixed point; checked in this container by running step 3 in the interpreter).
4. Or from source: `build/tc prog.tern "$PWD" . > prog.s`, and `build/tc tern/tc/main.tern "$PWD" .`
   for the self-compilation. Python is then needed only to build `build/tc` the first time (stage 0);
   the C runtime's build is clang's.
5. Or all of it in one step: `build/tc prog.tern -o prog --rt LIB` (ternc's driver; [ternc.md](ternc.md)), or
   `uv run python -m tern.ternc prog.tern`, which builds and caches a ternc for the checkout.

`--dist DIR` packages the result as ternc (`DIR/bin/ternc` with the standard library embedded,
`DIR/lib/libtern_rt.a`); `--quick --dist DIR` does stage 0 only, then packages it (the repository's ternc);
`--seed TERNC` builds stage 0 with a released ternc instead of compiler.py ([ternc.md](ternc.md)).

### What's missing for a self-hosted compiler

- On Linux, `launch` carries PTX (`gpuk_ptx.py`, `rt_cuda.c`) instead of Metal: tc writes the Metal source
  (the Mac's `-S`); there is no tern port of `gpuk_ptx.py`.
- Still Python around the front end: the stage-0 build (compiler.py compiles tc once; after that tc compiles
  itself), `fronttab.tern`'s facts (generated from the Python builtin tables, checked in), the prelude's
  header (the text in `tern/datatypes.py`, read by tern code as data). Theorems and `equations` blocks are the
  tern front end's now.
- The rule pass (`TERN_RULES`, track 1) is not looked at (its default is assumed); `TERN_FUSE=0` and
  `TERN_FZK=0` are read at compile time as compiler.py does.
- clang builds the C runtime's objects (and fused kernels' C); assembling and linking are tern's (tracks 4 and 5,
  `scripts/bootstrap.py --tasm --tlink`, and ternc for every program, the default compiler). With
  `TERN_COMPILER=python`, compiler.py's `build()` still assembles and links with clang.
- Speed in the interpreter (the corpus test keeps to small programs).

## Track 4: the assembler (`tern/tc/asm.tern`)

`tern/tc/asm.tern` assembles the ARM64 assembly the compilers write (Apple's dialect: `compiler.py -S`, tc's
output) into a Mach-O object file (MH_OBJECT, arm64), **byte-identical** to what `clang -c` writes for the same
text: section contents, relocations, symbol and string tables, load commands, and the DWARF line table that
clang's assembler builds from `.file` / `.loc`. The tern compiler's binary does it (`main.tern` imports it):

    build/bootstrap/tc1 --asm prog.s prog.o [--comp-dir DIR] [--minos 26.0]

DIR is the directory clang would run in, as `getcwd` gives it (the line table's directory 0; default `$PWD`), and
the version is LC_BUILD_VERSION's minimum macOS (clang's default deployment target; default
`$MACOSX_DEPLOYMENT_TARGET`, else 26.0). An error is `ERROR prog.s:LINE: message` (exit status 1), with no
object; everything clang rejects in the tests is rejected (the messages are not clang's).

### Design

One pass over the text (as bytes: indexing a long `str` is slow in compiled code, since `rt_str_get` takes its
`strlen`; names are cut from the current line) appends each section's bytes and leaves a fixup wherever a symbol's
value is needed. Every instruction is 4 bytes and nothing relaxes, so all offsets are final in that pass. Then the
line table is appended to `__debug_line`, the sections are laid out, the fixups resolved, and the file written.
What decides the bytes is LLVM MC's behavior, reproduced:

- **Sections** in creation order (`__text` first: the assembler starts there), each at the next multiple of its
  alignment (the largest `.p2align` in it), with file offset = header + load commands + address. Known sections
  keep MC's type whatever the directive says (`__TEXT,__cstring` is S_CSTRING_LITERALS); `__text` gets
  S_ATTR_SOME_INSTRUCTIONS once it holds one. Code alignment pads with nops.
- **Symbols** in the order MC registers them: first mention, label or reference. Each section outside `__DWARF`
  gets a linker-private `ltmpN` label at its first use. `L` labels are temporary (not in the table);
  `l_` ones are listed. The table is the locals in registration order, then the external definitions and
  the undefined symbols, each sorted by name. The string table follows `llvm::StringTableBuilder`: names
  sorted on their reversed bytes (greater first, a suffix after the names ending with it, so it shares their
  bytes), a leading NUL, padded to 8.
- **Fixups.** Branches (`b bl b.cond cbz tbz adr`) to a label of the same section are resolved in place (no
  `.subsections_via_symbols`, so even calls between functions need no relocation). `bl` / `b` elsewhere:
  ARM64_RELOC_BRANCH26; `@PAGE` / `@PAGEOFF`: PAGE21 / PAGEOFF12, always; `.quad sym`: UNSIGNED. A relocation
  names a symbol (extern); a temporary label goes through its atom (the last listed label before it in its
  section, at worst the `ltmp`), with the offset as an ARM64_RELOC_ADDEND on code or as the stored value on
  data; in `__DWARF` sections they are section-relative with the address stored. Each section's relocations
  are written in reverse order, as MC does. `.set` differences of labels in one section are absolute.
- **Instructions**: the forms the compilers emit and their neighbors (32-bit registers, other access sizes,
  the aliases), with MC's choices where the text leaves one: `mov #imm` is movz, else movn, else orr with a
  logical immediate; a negative add / sub / cmp / cmn immediate flips the operation, a multiple of 4096 takes
  `lsl #12`; a load / store offset that isn't a scaled 12-bit one is ldur / stur; `mov` with sp is `add #0`.
  Immediates are kept as 64-bit halves where they can pass a tern int (`#0xaaaaaaaaaaaaaaaa`).
- **The line table**: MC's DWARF 5 table. Every `.loc` gets a row, at the next instruction or the next `.loc`,
  whichever comes first (two `.loc`s in a row give two rows at one address); a section switch drops a pending
  one. The header lists the compilation directory, each `.file`'s directory (absolute paths split at the last
  `/`) and the files, file 0 a copy of file 1, as `__debug_line_str` offsets; the program is
  `MCDwarfLineAddr::encode` (line base -5, range 14, opcode base 13, special opcodes, `const_add_pc`, an
  end-of-sequence at the section's end) with a section-relative `DW_LNE_set_address`.

Coverage: the instructions are mov movz movk movn, add adds sub subs cmp cmn neg negs (immediate, shifted and
extended register, `@PAGEOFF`), and orr eor ands bic orn eon bics tst mvn (register and logical immediate), lsl
lsr asr ror, sxtw sxth sxtb uxth uxtb, mul madd msub mneg smulh umulh sdiv udiv, csel csinc csinv csneg cset csetm
cinc cinv cneg, ccmn ccmp, b bl b.cond cbz cbnz tbz tbnz br blr ret brk nop adrp adr, ldr str ldrb strb ldrh strh
ldrsb ldrsh ldrsw ldur stur ldurb sturb (X W Q D S registers; unsigned / unscaled / pre / post / register-offset
with shifts and extends / `@PAGEOFF`), ldp stp (X W Q D S, all three modes), and the vector and fp ones: movi,
add / sub / and / orr / eor / mov on vectors, tbl tbx, saddw(2) uaddw(2), sshll(2) ushll(2) sxtl(2) uxtl(2), ld1 st1
(1-4 registers, post-index), fadd fsub fmul fdiv fmax fmin fnmul, fabs fneg fsqrt frint*, fcmp fcmpe, fmov,
fcvt, scvtf ucvtf, fcvtzs fcvtzu fcvtms fcvtps fcvtns fcvtas. Directives: .text .data .section (types regular /
cstring_literals ..., attributes debug / pure_instructions / no_dead_strip), .globl, .p2align / .align, .quad
.long .short .byte (numbers, symbols, `sym+n`), .asciz .ascii (C escapes), .zero, .set, .file, .loc. Comments
`//` and `;`.

### Verification

The oracle is `clang -c` on the same text (Apple clang 17, `scripts/tasm_check.py`; `scripts/macho_cmp.py a.o b.o`
compares two objects part by part and names what differs):

- **tc itself**: the assembly of `tern/tc` (stage 1, 5.1 MB, 310k lines) gives clang's object byte for byte.
  `scripts/bootstrap.py --tasm` assembles stage 1 with tc0 (compared with clang's object), links tc1 from it,
  and has tc1 assemble stage 2: the same object again, and tc1 reaches the fixed point.
- **Programs**: of the 273 `tests/tc_corpus` and `examples/**` programs, 270 assembled to clang's object byte for
  byte, 2 don't compile with compiler.py, and 1 (`examples/tensor_logic/slides.tern`) was rejected by both: its
  frame (`sub sp, sp, #4432`) was beyond the 12-bit immediate. Since the compilers split large frames
  (`sub sp, sp, #1, lsl #12` then `sub sp, sp, #336`), it and `tc_corpus/big_frame.tern` assemble identically
  too. Linked with the runtime, the tc_corpus programs and test_tc's examples (37) run as clang's do (the same
  output, except for timings).
- **Instruction forms**: 1000 rounds of random operands for every form (422 instructions a round, with data
  directives, relocations of every kind and a line table around them): all identical, instruction by
  instruction.
- So there is no difference to explain: the files are equal byte for byte, not only part by part (no
  ordering where clang's choice is arbitrary is left to chance).

`tests/test_tasm.py` (~8 s with `-n 4`, macOS only): three rounds of the forms, the directives, the relocations,
shifted (`lsl #12`) immediates, 19 rejected inputs, `tc_corpus/strings.tern` and `big_frame.tern` end to end (assembled, linked, run, compared with the interpreter),
the assembler run in the interpreter (the same bytes), and tc compiling asm.tern to compiler.py's assembly.

### Speed

Compiled (tc1, best of 3 on this Mac at load 13): tc's own 5.1 MB assembly in 0.19 s (173 MB RSS), against
1.5 s for `clang -c`; a 2,500-line program in 0.02 s. In the interpreter, about 500 lines a second (the 2,500
lines in 8 s, loading tc's modules included).

### What's left

- **Linking**: track 5.
- A `.subsections_via_symbols` input, zerofill sections, CFI, and `.file` numbers with gaps are refused.
- ELF / x86-64 (Linux) are not covered: there, the system assembler stays.

## Track 5: the linker (`tern/tc/link.tern`)

`tern/tc/link.tern` links arm64 Mach-O objects (tern's assembler's, and clang's C and Objective-C runtime objects)
into a macOS executable (MH_EXECUTE, PIE, two-level namespace), against the SDK's dylibs, with a linker-signed
ad-hoc code signature. The tern compiler's binary does it (`main.tern` imports it):

    build/bootstrap/tc1 --link out a.o b.o ... [-framework X] [-lX] [--sdk DIR] [--minos VERSION]

Libraries are looked up in the SDK (DIR: default `$SDKROOT`, else Xcode's or the command line tools' SDK; Python
callers pass `xcrun --show-sdk-path`): `-framework X` is `System/Library/Frameworks/X.framework/X.tbd`, `-lX`
`usr/lib/libX.tbd`. The minimum OS defaults to the first object's. An error is `ERROR <message>` (exit 1, no
executable): an undefined symbol names the object referring to it, as ld64 does.

### Design

One pass per step, over flat lists (the style of asm.tern):

1. **Read** every object: its sections, symbols (with their resolution to fill in) and, later, its relocations
   straight from the file's bytes.
2. **Resolve** symbols: external definitions (a weak one gives way to a strong one; two strong ones are an
   error), then commons (`int x;` in C: the largest size and alignment, in a `__common` zerofill section), then
   imports. `_objc_msgSend$sel` references become objc_msgSend stubs.
3. **Scan** the relocations for what they need: a stub for each import called with BRANCH26, a GOT slot for each
   GOT_LOAD / TLVP_LOAD / POINTER_TO_GOT target (an import: a bind; a definition: a rebase), and the compact unwind
   entries' personalities (a GOT slot each).
4. **Imports** are looked up in the SDK's `.tbd` stubs (TAPI v4 YAML), in command-line order, each library with
   its re-exported ones (inline documents, as in libSystem's and Accelerate's stubs, or other stubs in the SDK);
   only the `arm64-macos` export lists count. A symbol found in a re-exported library that a program may link
   directly (`/usr/lib/x.dylib`, a top-level framework) binds to that library, which is added to the load
   commands: Foundation brings CoreFoundation and libobjc, as with ld64; one found in a private one
   (`/usr/lib/system/*`, an umbrella's subframework) binds to the library named on the command line. The stubs
   rather than a checked-in symbol table: they are what ld64 reads, they cover every library a program names
   (`extern "m"`, `extern framework`), and nothing goes stale when the runtime or the SDK changes. Reading them
   costs ~45 ms per link, mostly Foundation's 5.6 MB stub (lines split by the C string builtins; a token is kept
   only when it names an import).
5. **Lay out** `__PAGEZERO`; `__TEXT` (the header and load commands, `__text`, `__stubs` (12 bytes: adrp, ldr,
   br x16), `__objc_stubs` (32 bytes: the selector reference into x1, then objc_msgSend from the GOT), the
   read-only input sections in input order, `__objc_methname`, `__unwind_info`, `__eh_frame`); `__DATA` (`__got`,
   the writable input sections, `__objc_selrefs`, `__thread_vars`, then the zerofill sections: `__thread_bss`,
   `__bss`, `__common`); `__LINKEDIT`. 16 KB pages from 0x100000000. Input sections are concatenated (each at its
   alignment), nothing is dead-stripped or merged, except the objc image info, kept once.
6. **Copy and relocate**: BRANCH26 (to the stub of an import), PAGE21 / PAGEOFF12 (the offset scaled by the
   access size the instruction encodes, 16 for q registers), with ARM64_RELOC_ADDEND, GOT_LOAD and TLVP_LOAD
   pairs (to the GOT slot: a thread-local variable's descriptor is a rebased slot), UNSIGNED pointers (a rebase,
   or a bind with its addend for an import; in `__thread_vars`, the variable's offset in the thread's block),
   SUBTRACTOR / UNSIGNED differences (`__eh_frame`), POINTER_TO_GOT (32-bit, pc-relative: the LSDA type tables of
   Objective-C exceptions).
7. **Unwind information**: the `__LD,__compact_unwind` entries become `__unwind_info` (version 1, regular
   second-level pages of up to 511 entries, a personality array of GOT slot offsets, LSDA descriptors); code
   without entries (tern's) gets an encoding-0 entry at its section's start, and a DWARF-mode entry the offset of
   its FDE in `__eh_frame`, found by reading the copied `__eh_frame`'s CIEs and FDEs.
8. **`__LINKEDIT`**: chained fixups (LC_DYLD_CHAINED_FIXUPS: `DYLD_CHAINED_PTR_64_OFFSET`, a chain per 16 KB
   page of `__DATA` with 4-byte strides, imports as `DYLD_CHAINED_IMPORT`), the export trie (`__mh_execute_header`
   and every external definition), the symbol table (named locals, external definitions, imports with their
   library ordinals), the indirect symbols of `__stubs` and `__got` (for `otool -tV`), the strings.
9. **Load commands**: LC_SEGMENT_64 ×4, LC_DYLD_CHAINED_FIXUPS, LC_DYLD_EXPORTS_TRIE, LC_SYMTAB, LC_DYSYMTAB,
   LC_LOAD_DYLINKER, LC_UUID, LC_BUILD_VERSION (the SDK version from its `SDKSettings.json`), LC_MAIN, an
   LC_LOAD_DYLIB per library (versions from the stubs), LC_CODE_SIGNATURE. The header's flags are ld64's
   (NOUNDEFS, DYLDLINK, TWOLEVEL, PIE, and HAS_TLV_DESCRIPTORS when there are thread locals).
10. **Signature**: a SuperBlob with one CodeDirectory (version 0x20400, flags adhoc | linker-signed, the
    identifier the file's name, the executable segment `__TEXT`), a SHA-256 per 4 KB page up to the signature.
    SHA-256 is tern (`tern/tc/sha256.tern`); the pages are hashed in a `parallel for` (the state and the message
    schedule's window as scalars, since a parallel body allocates nothing). The UUID is the hash of the page
    hashes, taken with the UUID zero; page 0 is hashed again after it is written. So the output depends only on
    the inputs: linking the same objects twice gives the same bytes.

What the runtime's objects use, and so the linker covers (18 runtime objects, from `scripts/tlink_check.py`'s
inventory): relocations UNSIGNED (extern and section-relative), BRANCH26, PAGE21, PAGEOFF12, GOT_LOAD_PAGE21 /
PAGEOFF12, TLVP_LOAD_PAGE21 / PAGEOFF12, ADDEND, and (in the fused kernels' objects and Objective-C code)
SUBTRACTOR and POINTER_TO_GOT; sections `__text`, `__cstring`, `__const` (both segments), `__literal8`,
`__literal16`, `__gcc_except_tab`, `__data`, `__bss`, `__thread_vars`, `__thread_bss`, `__mod_init_func`,
`__cfstring`, `__objc_classrefs`, `__objc_imageinfo`, `__compact_unwind`, `__eh_frame`; commons; weak definitions;
214 imports from libSystem, libobjc, Foundation, CoreFoundation, Metal and Accelerate (with 50
`_objc_msgSend$sel` stubs).

### Verification

The oracle is behavior: ld64's layout is not copied (it merges literals, moves `__got` / `__const` /
`__cfstring` to `__DATA_CONST`, turns `__mod_init_func` into `__init_offsets`, writes compressed unwind pages
and LC_FUNCTION_STARTS / LC_DATA_IN_CODE / LC_SOURCE_VERSION). `scripts/tlink_check.py compare a b` lists the
differences in load commands, sections and bound symbols between two executables:

- **tc itself**: `scripts/bootstrap.py --tasm --tlink` assembles stage 1 with tc0, links tc1 with tc0's linker,
  and tc1 (no clang step after the C runtime's objects) compiles tern/tc to the fixed point (stages 2 and 3);
  tc1 then links itself again from stage 2's object: the same executable, byte for byte. It binds the same 159
  symbols from the same 6 dylibs as ld64's tc1.
- **Programs**: `scripts/tlink_check.py corpus`: the 272 `tests/tc_corpus` and `examples/**` programs that
  compile (2 don't), linked with the runtime by clang and by the linker, run with the same output (10-11 print
  run-dependent output, timings or threads, and differ between two runs of clang's executable as well); 36 of
  them link a fused-kernel object with `__eh_frame`. Every tern-linked executable passes `codesign -v`. The
  272 links take 20.0 s, against 24.1 s for clang's.
- **Exceptions and unwinding**: an Objective-C exception thrown five frames down is caught (`@try` / `@catch` /
  `@finally`, the personality and LSDA through `__unwind_info`, the type table through a GOT slot), and
  `_Unwind_Backtrace` counts the same frames as in clang's link.
- `dyld_info -fixups` names the same bound symbols and libraries as for ld64's output; `otool -l` / `-tV` read
  the outputs (stubs named by the indirect symbol table).

`tests/test_tlink.py` (~17 s with `-n 2`, 3 minutes with `TERN_GC_STRESS=1`; macOS only): a libSystem-only program from tern's assembler (one
dylib, a stub, deterministic output, a changed byte breaks the signature), a C program with thread locals,
commons, GOT loads, binds, rebases, an initializer, a switch and a backtrace, the Objective-C program, errors
(undefined and duplicate symbols, a missing library or object, no `_main`), `tc_corpus/strings.tern` with no
clang step after the runtime's objects (compiler.py's assembly, tern's assembler, tern's linker; the output
the interpreter prints), the linker run in the interpreter (the same bytes), and tc compiling link.tern to
compiler.py's assembly.

### Speed

Compiled (best of 3 on this Mac, shared, load 4-5): tc (2.8 MB out, 18 runtime objects in) in 0.10 s wall, 0.22 s
CPU, against 0.09-0.11 s for ld64 through clang; `tc_corpus/strings.tern` with the runtime in 0.07 s (clang:
0.10 s); a libSystem-only program in 0.01 s (clang: 0.03 s). Of the 0.10 s for tc: reading the objects 6 ms,
resolving and scanning 6 ms, the `.tbd` stubs 45 ms, relocating 15 ms, the signature 15 ms (SHA-256 of 2.8 MB across
the cores; 105 ms on one). In the interpreter, a libSystem-only program links in 7 s (most of it SHA-256 and the
libSystem stub). Executables are about as large as ld64's (tc: 2.80 MB against 2.92 MB; no function starts, no
literal merging).

### What's left

- clang still compiles the C / Objective-C runtime into objects, and compiler.py's `build()` still links with
  clang (the linker is used by the bootstrap, the tests, `tc --link` and ternc).
- Static archives are read whole (every object member is linked, not only the ones that resolve something: what
  libtern_rt.a needs), and their symbol tables ignored; dylibs given by path (`extern "/path/libx.dylib"`) are read
  for their install name, versions, re-exports and export trie (not their dependencies).
- Not implemented: `.a` paths in `extern` (`tlink_check.py` skips such programs; there are none in the corpus),
  TAPI v5 (JSON) stubs, dead stripping and
  literal merging, `__DATA_CONST` (read-only after fixups), LC_FUNCTION_STARTS / LC_DATA_IN_CODE, the debug
  map (N_OSO stabs: `dsymutil` can't find the object files, so `tern.compiler -g` needs ld64), other output
  kinds (dylibs, bundles), arm64e, x86-64 and ELF.
- Refused with an error: scattered and other relocation kinds, section-relative SUBTRACTOR pairs, pointers
  outside `__DATA`, 32-bit absolute pointers, more than three personalities, segments other than `__TEXT` /
  `__DATA` / `__DATA_CONST`.
