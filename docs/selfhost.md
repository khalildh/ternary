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

## Track 3: the compiler in tern (`tern/tc`)

`tern/tc/*.tern` is a type checker and ARM64 code generator written in tern: a transcription of
`tern/compiler.py`'s `Checker` and `CodeGen` that emits **byte-identical assembly** to
`python -m tern.compiler -S` and fails with **the same error messages at the same positions**.

    uv run python -m tern.astdump prog.tern --linked > prog.ast
    uv run python -m tern tern/tc/main.tern prog.ast "$(realpath prog.tern)" "$PWD" . > prog.s
    uv run python -m tern.compiler -S prog.tern | diff - prog.s     # (run from the repository root)

Output: the assembly, or `ERROR <the TernError's text>` (exit status 1), or `UNSUPPORTED <construct>
(<position>)` (exit status 2) for what it does not cover yet. `tests/test_tc.py` checks it.

### Architecture

| file | what | compiler.py counterpart |
|---|---|---|
| `ast.tern` | reads the dump into a flat node store (parallel lists indexed by node id: kind, name, int, children, position, file); recovers each statement's file (the dump has none); `read_sx`, a faster reader of the same SX tree as `std/sexpr.tern` (`load_sx` takes a tree from either, or from track 2's parser); walks; errors | `parser.py` dataclasses, `walk`, `own_nodes`, `TernError` |
| `types.tern` | type terms `TC(ground) / TV(var) / TL(head, comps) / TA(user type, args)`, union-find variables (rigid ones for declared type parameters), `show`, `ftv`, `subst` | `TVar`, `find`, `show_type`, ... |
| `check.tern` | the checker: unification, deferred constraints, definition groups (Tarjan over `free_names`), generalization and instantiation, captures and boxes, nested functions declared at block entry, annotations, user types, patterns, builtins, std bindings, tasks (`check_spawns`), parallel loops, extern | `Checker` (+ the scalar part of `TensorChecker`) |
| `par.tern` | the body rules of parallel loops | `parallel.analyze` |
| `ranges.tern` | interval analysis deciding which `+ - * <<` skip the overflow check (exact bounds as rationals) | `ranges.py` |
| `gen.tern` | code generation: storage and registers, monomorphized instances, closures, ints with the fast / slow paths, constant folding, division by constants, user types and their print / == / hash helpers, maps (std functions), tasks and copy descriptors, safepoints, parallel bodies and their Metal kernels (`msl.py`), extern calls, peephole, the position table and DWARF | `CodeGen`, `DataGen`, `peephole`, `msl.py`, `kernels.py` |
| `main.tern` | the driver (also `--types`: every node's type, `--reader`) | `compile_source` |

It follows compiler.py's *order of work* exactly, since the output depends on it: label and instance
numbers, string labels, file numbers of the line table, the order constraints are solved in (which
decides what is generic), register allocation. Where Python short-circuits (`and` / `or`, `any()`)
around calls with side effects (`generic_ref` creates instances), the tern code nests `if`s.

The input is the **linked** dump (prelude, std modules, builtin-value wrappers and imported modules
already joined: `compiler.load_program`), so the tern compiler does no linking. The dump carries no file
names; `ast.load_sx` recovers them per top-level statement: prelude functions by name and line (scanned
from `tern/datatypes.py`'s PRELUDE and `tern/std/prelude.tern`), std code by its `std.<module>.` prefix,
an imported module's members by their `<module>.` prefix (located like the linker does); a module's
statements that define nothing go with the definitions around them (a module that *ends* with such a
statement would attribute it to the main file: none in the repository does).

### Coverage

Everything but tensors (`tensor[dtype, rank]`, fused blocks: `tensor_types.py`, `fzk.py`) and `gpu
kernel` / `gpu fn` / `launch` (`gpuk.py`): ints (fast and slow paths, folding, `/ % << >>` by constants,
the range analysis), trits / logic, floats, strings, lists, ints / floats vectors, tvec, closures and
generic functions, records / sum types / tuples / patterns / guards, Option / Result / `?`, maps and
sets, the prelude and std modules, annotations, imports, tasks and channels, parallel loops on the CPU
and the GPU, the model and integer builtins (not their tensor variants), extern C functions (assumed to
resolve: compiler.py also looks the symbol up with dlsym while checking, which tern code can't).

Measured (byte-identical assembly, or the same error):

- `tests/tc_corpus`: 26 programs and 67 programs with type errors, all the same (the test).
- examples: all 31 of the 124 `examples/**/*.tern` that use no tensors, fused blocks or gpu kernels
  (among them `chat_int`, `tokenize`, `train_tokenizer`, `learn_demo`, `adapt_demo`, the `wire/vmc_*`
  compiler). 88 use those (UNSUPPORTED), and 5 don't compile with compiler.py on Linux (4 load a C
  library, 1 has a type error).
- the ```tern blocks of `docs/LANGUAGE.md`: of the 110 that compile with compiler.py, 81 are the same,
  29 are UNSUPPORTED (25 tensors, 4 `gpu fn`), and none differ.
- **itself**: `tern/tc/main.tern` compiled by itself in the interpreter gives compiler.py's assembly
  byte for byte.

### Speed

In the interpreter it is slow: ~1.5 s to start (parsing its 9,800 lines), then roughly 50-100 source
lines per second (the 270-line `examples/algorithms/nulldb.tern`: ~25 s; compiling itself, a 780 KB
dump: about 10 minutes on a loaded 4-core Linux machine; `tests/test_tc.py` takes ~4-6 minutes there). `ast.read_sx` reads the dump about 1.5x faster than `std/sexpr.tern` in the
interpreter (fewer interpreted steps per byte; same tree, `main.tern --reader` checks it). Compiled, it
should be about as fast as compiler.py.

### Bootstrap (on a Mac)

1. Compile the compiler in tern with the Python compiler: `uv run python -m tern.compiler
   tern/tc/main.tern -o build/ternc` (its imports resolve next to `main.tern`).
2. Use it: `uv run python -m tern.astdump prog.tern --linked > prog.ast; build/ternc prog.ast
   "$(realpath prog.tern)" "$PWD" . > prog.s`; `diff` with `python -m tern.compiler -S prog.tern`.
3. Self-compilation: `uv run python -m tern.astdump tern/tc/main.tern --linked > tc.ast; build/ternc tc.ast
   "$(realpath tern/tc/main.tern)" "$PWD" . > tc.s`. `tc.s` must equal `python -m tern.compiler -S
   tern/tc/main.tern`: the compiler compiled by itself is then the same program as the one compiled by
   Python (the fixed point; checked in this container by running step 3 in the interpreter).
4. Then the Python compiler is only needed for `astdump` (the parser, until track 2 replaces it) and
   for linking imports and the prelude (`load_program`), which the tern side does not do yet.

### What's missing for a self-hosted compiler

- Tensors and fused programs (`tensor_types.py` ~1,350 lines, `fzk.py`), `gpu kernel`s (`gpuk.py`,
  `gpuk_msl.py`): UNSUPPORTED today; most of `examples/` uses tensors.
- Linking in tern: imports, the prelude and the std modules a program uses, builtin-value wrappers and
  `datatypes.check_program`'s static checks (exhaustiveness, ...) are done by Python before the dump.
- The rule pass (`TERN_RULES`, track 1) and `TERN_FUSE=0` are not looked at (their defaults are assumed).
- Assembling and linking (`compiler.build`: clang and the C runtime) stay outside.
- Speed in the interpreter (the corpus test keeps to small programs).
