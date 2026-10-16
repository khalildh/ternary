# Moving tern's implementation into tern

tern starts in Python: the lexer, parser, tree-walking interpreter (the reference semantics) and the ARM64
compiler are Python (`tern/*.py`). The C / Objective-C runtime stays native, and the standard library is already
tern (`tern/std/*.tern`). This document tracks moving the rest into tern, in three tracks:

1. **The prover and the rewrite pass in tern.** `theorem` checking (`tern/prove.py`) and the compiler's rule pass
   (`tern/rules.py`) reimplement normal forms and rule checking that `tern/std/sym.tern` already has. They move
   to tern; Python keeps only the hook that hands the program to them.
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

The reader is correct on the repository's programs but slow in the interpreter (about 6 KB of AST per second);
compiled, that cost goes away.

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
collected and appended after the statements (they are not proved: the prover is tern/prove.py, track 1); `auto
[gpu] parallel for` and auto reductions (tern/autofor.py) with the `_lrn_backend` import; `learn` blocks
(tern/learn.py: knobs, clauses, the miss / score / gradient / claims / holds functions, reverse-mode gradients with
the same fresh-name order, finite differences, sym claims, knob markers) with the `_lrn_adapt` / `_lrn_sym` imports.

**Not ported.** `equations { ... }` (tern/equations.py, ~2200 lines): the tern parser stops with "equations { ... }
blocks are not supported by the tern parser yet" at the block. Index names (`p'`) are lexed and rejected outside
equations as in Python. Theorem proofs (`prove.check_theorems`, run by `Parser.program()`) are not run: a program
whose theorem fails to prove parses in tern. Non-ASCII decimal digits (`٣`), which Python's lexer reads as an int,
are an "unexpected character"; the repr of unprintable non-ASCII characters in messages covers the usual ones
(controls, NBSP, Unicode spaces and format characters), not every unassigned code point.

**Coverage** (`uv run python scripts/tparse_corpus.py`: every `examples/**/*.tern`, `tern/std/*.tern`,
`tests/**/*.tern` and the program blocks of LANGUAGE.md for dumps; for errors, every input the Python parser rejects
among LANGUAGE.md's error blocks, the string literals of `tests/*.py` (the diagnostics / errors tests' snippets and
any other string: every input must give the same error) and the corpus files):

| inputs | identical | differing | unsupported (equations) |
|---|---|---|---|
| corpus files + LANGUAGE.md program blocks: 302 programs, 1955 KB | 289 | 0 | 13 |
| programs embedded in tests/*.py that Python accepts: 4312, 259 KB | 4294 | 0 | 18 |
| rejected inputs (error parity): 3323 | 3301 same error | 1 | 21 |

The one differing error is a test string with an Arabic-Indic digit (`٣`), which Python's lexer reads as the int 3
(`str.isdigit`) and the tern lexer rejects. Left out of the error count: 21 theorem-prover verdicts (tern/prove.py
rejects the program after parsing it) and 2 strings with NUL bytes (not tern text).

`tests/test_tparse.py` runs a subset in the interpreter (the learn and auto demos, std modules, GPU kernels, a
snippet per construct, ~55 rejected programs, the API from tern, the tokens against tern/lexer.py).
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
