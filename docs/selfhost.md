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
