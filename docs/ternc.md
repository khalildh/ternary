# ternc: the tern compiler as one command

`ternc` is the tern compiler written in tern (`tern/tc/`, [selfhost.md](selfhost.md)) packaged as a versioned
compiler: one process parses, links modules, type-checks, generates ARM64 code, assembles it (`tern/tc/asm.tern`)
and links and signs the executable (`tern/tc/link.tern`). No Python, and no clang except for the native kernels of
fused tensor expressions (below).

    ternc prog.tern                  # builds ./prog (a signed arm64 macOS executable), next to prog.tern
    ternc prog.tern -o out           # ... named out
    ternc prog.tern --run [-- args]  # builds, then runs it with args
    ternc prog.tern -S               # prints the assembly (the text of `python -m tern.compiler -S prog.tern`)
    ternc prog.tern -c [-o prog.o]   # writes the object file only
    ternc --version                  # e.g. `ternc 1.0.0 (1a2b3c4d5e6f, macos-arm64)`

In the repository, `uv run python -m tern.ternc ...` runs the ternc of your checkout (below, "The repository's
ternc"); a release is a tarball with `bin/ternc` and `lib/libtern_rt.a` ("Releases").

Options: `--root DIR` (or `TERN_ROOT`) reads the standard library and the prelude from the repository `DIR` instead
of the copy inside ternc; `--rt LIB` (or `TERN_RT`) names the runtime library (default `../lib/libtern_rt.a` from
the directory ternc is in); `--sdk DIR` the macOS SDK to link against (default `$SDKROOT`, else Xcode's, else the
command line tools'). `MACOSX_DEPLOYMENT_TARGET` sets the minimum macOS of the output (default 26.0, what clang
writes on this Mac); `TERN_CC` the C compiler for fused kernels (default `clang`). `TERN_PATH` adds module
directories, as for the other implementations.

## Same as `python -m tern.compiler`

ternc is the reference compiler's behavior, not a dialect of it: `-S` prints byte for byte the assembly
`python -m tern.compiler -S` prints, the executables run with the same output, and a program the reference rejects
is rejected with the same error:

    $ ternc bad.tern
    bad.tern:2:9: error: type mismatch: int vs str
         2 | print(x + "a")
           |         ^

(`file:line:col: error: message`, the source line, a caret; in an imported module the module's file; on stderr,
exit status 1). What differs: the `hint:` line that `python -m tern.compiler` adds for some messages
(`tern/diagnostics.py`'s table, regular expressions over Python's messages) is not printed; `python -m tern.check`
shows it. Runtime errors of `--run` are rendered the same way (the program writes its error to `TERN_ERROR_FILE`,
as for compiler.py), and `--run` exits with the program's status.

Extern declarations are checked as compiler.py checks them: the library must load and the C symbol must be there
(`dlopen` / `dlsym` with `tern/ffi.py`'s candidates, `cannot load library 'x'` / `cannot find C function 'f'` at
the declaration). The libraries they name are linked: `extern "m"` as `-lm`, `extern framework "X"` as
`-framework X` (the SDK's `.tbd` stubs), `extern "/path/libx.dylib"` by its path (tern's linker reads the dylib's
install name and export trie).

`tests/test_ternc.py` checks all of it against compiler.py: programs plain, importing std modules, with extern
libraries (a dylib built by the test, libm, a framework) and with fused tensors; `-S`; seven errors (type, syntax,
in a module, missing module, C function and library, a runtime error under `--run`).

## How it is built

    tern/tc/main.tern     the entry point: ternc's command line (driver.tern), or tc's step modes (below)
    tern/tc/driver.tern   the command line, the build steps, --run
    tern/tc/vfs.tern      the standard library's files: embedded, or on disk
    tern/tc/diag.tern     errors as compiler.py renders them
    tern/tc/ar.tern       static archives (libtern_rt.a)
    tern/tc/clib.tern     the C functions tc calls (each declared once; only ones libSystem and glibc both have)

A build: the front end (`front.tern`: parse, link imports, the std functions used, the prelude, the static
checks), the checker (`check.tern`) and the generator (`gen.tern`) give the assembly; `asm.tern` assembles it in
memory (what `clang -c` would write); the fused kernels' C source, which the assembly carries as `// FZK` lines
(`tern/fzk.py`, `fzk.tern`), is compiled by clang with compiler.py's flags (`-O2 -ffp-contract=off`), if the
program has any; `link.tern` links the program's object, the kernels' and the runtime library with the frameworks
the runtime needs (Accelerate, Metal, Foundation), the extern libraries and libSystem, and signs the result.
`print(1)` builds in about 0.1 s; most of it is reading Foundation's SDK stub.

tc's step modes stay for the tests and the bootstrap: `ternc prog.tern CWD ROOT` (the assembly, `ERROR <text>`
on an error), `ternc prog.ast PATH CWD ROOT` (from the AST dump), `--linked`, `--types`, `--asm in.s out.o`,
`--link out objs... libs...` ([selfhost.md](selfhost.md)). A command line is one of them when its second word is
not an option; `ternc prog.tern` alone is the driver.

## Layout: the standard library embedded, the runtime as one library

An installed ternc is two files:

    bin/ternc            the compiler, with tern/std/*.tern and the prelude inside it
    lib/libtern_rt.a     the C runtime: its 18 objects and a manifest

**The standard library is embedded** in the executable rather than installed next to it. A program's
`import json` and the std functions every program may call (`tern/std/*.tern`, read through `std.with_std`'s
rules), and the prelude (the text in `tern/datatypes.py`, then `tern/std/prelude.tern`) are 630 KB of text that
must match the compiler that reads them exactly: the front end's tables (`fronttab.tern`) and the checker are
generated from the same commit. Embedding makes that a property of the file: there is no std directory to lose,
mix up between versions or find, and a copied ternc works from anywhere. The cost is 630 KB in a 4.6 MB
executable. How: `ternc --embed-object out.o --root DIR` writes an object with one symbol, `tern_embedded_files`, a
NUL-terminated text blob (`TERNC-FILES 1`, then `@path bytes` + the text per file, `!key value` facts: the version,
commit, build id and the directory the files are named under) in `__TEXT,__tern_files`; the build links it into
ternc. At startup ternc finds it with `dlsym` (the linker exports every global of an executable) and `vfs.tern`
serves those paths from it; the front end reads `tern/std` and the prelude through `vfs`, so the same front end
reads files from disk in tc0, the interpreter and with `--root`. The files are named under the repository they came
from (so the repository's ternc writes the same `.file` names and `cannot find module` messages as compiler.py),
or, in a release, under `/ternc-embedded`, which is never read from disk.

**The runtime is one static archive**, `libtern_rt.a`: the objects of every `tern/rt*.c` / `.m` that
`compiler.RUNTIMES` lists (built by clang; the Metal shaders are inside `rt_metal.o` already, `#embed`ded at
build time), plus a text member `tern_rt.manifest`:

    tern runtime library
    version 1.0.0
    commit 1a2b3c4d5e6f
    id 8bc45249d536fab7c217
    link -framework Accelerate,-framework Metal,-framework Foundation,-lSystem

ternc refuses a runtime library whose `id` (the build identity, below) is not its own, naming both, and takes the
libraries every program links from the manifest. tern's linker links every object member of an archive (the
runtime needs all of them; nothing is dead-stripped). It is an ordinary BSD `ar` archive (`ar t` lists it) without
a symbol table, so ld64 would not take it as it is. The fused-kernel object is not in it: its C is generated per
program, so ternc compiles it per build. `ternc --rt-lib out.a [--version V] [--commit C] [--id K] [-framework X]
[-lX] objs...` writes the archive.

## The repository's ternc

    uv run python -m tern.ternc prog.tern --run
    uv run python -m tern.ternc --path               # where it is

`tern/ternc.py` keeps one ternc per *key*, the hash of what ternc is built from: `tern/tc/**/*.tern`,
`tern/std/**`, the runtime's C / Objective-C sources with the headers and Metal shaders they include,
`tern/datatypes.py` (the prelude) and clang's version (`ternc.build_key()`, 80 files, 0.1 s). They live in the main
checkout's `build/ternc-cache/<key>/` (`bin/ternc`, `lib/libtern_rt.a`: the installed layout; `TERNC_CACHE`
moves it), shared by its worktrees: checkouts with the same sources use the same ternc, and a branch that changes
tern/tc (or std, or the runtime) gets a key of its own, built once, without disturbing the others. A key nobody has
built yet is built first: `scripts/bootstrap.py --quick --dist` (stage 0, compiler.py building tc, 15 s; then tc0
writes the runtime library and the embedded object and links ternc, 0.3 s), under `<key>.lock` (several processes,
pytest-xdist workers or worktrees, wait for one build) into a temporary directory renamed into place. No binary is
committed. Entries unused for 14 days are removed when another is built. The quick build's code is compiler.py's
assembly of tern/tc, which the bootstrap checks is tc's own fixed point; `TERNC_REBUILD=1` forces a build. Its
version is `dev-<the first 12 digits of the key>`. The wrapper sets `TERN_ROOT` to the checkout, so the standard
library is read from it rather than from the copy embedded by whichever checkout built the shared binary (the same
text, but named under that checkout).

## The default compiler

`python -m tern.compiler` and `compiler.build()` (what the tests, the tools and `tern.test --compiled` compile with)
use this ternc on macOS arm64, and compiler.py elsewhere:

    TERN_COMPILER=ternc     ternc (an error where it can't run)
    TERN_COMPILER=python    compiler.py, exactly as before ternc
    (unset)                 ternc on macOS arm64 (falling back to compiler.py, with a warning, if it can't be built);
                            compiler.py on Linux and x86-64

A debug build (`-g`, `build(..., debug=True)`) is always compiler.py's (ternc writes no debug map yet).
`compiler.compile_source` is always compiler.py's: it is the reference ternc is checked against
(tests/test_tc.py, test_tfront.py, the bootstrap's stage 1), and stage 0 of the bootstrap and the tc builds of the
tasm / tlink / tfront tests use `compiler.python_build`.

`build(src, out, path)` runs `ternc [path] --source F --asm-out S --root <checkout> -o out`: `--source` gives the
text (which need not be path's: path names the program, for its imports and positions, and may be None, as
compiler.py names such a program `<input>`), and `--asm-out` writes the assembly, which build() returns (byte for
byte compile_source's). When ternc rejects a program, compiler.py builds it, which raises its error as it always
has (the same TernError text and position, the hint lines of `python -m tern.compiler`, `link_error`); if
compiler.py builds it, the disagreement is a ternc bug and build() raises it (`TERN_COMPILER=python` gets past it).
ternc runs without `TERN_GC_STRESS` (it is a tern program; the programs it builds run with the environment as it
is), and `--run` runs the program from Python as before. ternc has no binary cache: it links in-process (0.1 s for
`print(1)`), which is what compiler.py's cache saved; that cache stays for `TERN_COMPILER=python`.

Where ternc and compiler.py came apart after ternc became the default (each now has a regression test):

- **gpu kernel literals.** tern/tc/gpuk.tern folded a kernel's literal expressions in tern's 40-trit ints, so an
  int64 / uint64 constant past `INT_MAX` (`3074457345618258602 * 2 + 1`) wrapped in the Metal source while gpuk.py
  folds exactly: ternc-built kernels computed other integers than the interpreter
  (tests/test_gpu_kernels.py::test_kernels_interpreter_equals_metal). The checker's range test and the emitter now
  use the exact value, a `rational` (`exact()`); tests/tc_corpus/gpuk_wide_literals.tern and
  errors/gpuk_literal_past_int64.tern.
- **The trainer.** A ternc build of examples/hybrid_int_train.tern was reported failing with
  `examples/int_params.tern:34:27: reshape() needs a tensor, got TVar` (a polymorphic `fn col(v)`), so runs used
  `TERN_COMPILER=python`. It builds on main (and at 47a6d57 and ccae83c, so the report came from another
  branch's checker), byte-identical to compiler.py: tests/test_ternc.py::test_trainer_assembly compares the whole
  trainer's `-S`, and tests/tc_corpus/tensor_poly_reshape.tern covers tensor builtins on type variables. Every
  program importing int_params.tern (modelbench_hybrid, int_tensor_trainer, hybrid_int_model, hybrid_int_kernels,
  edit_eval_hybrid, train_int_tensor) builds with ternc. The trainer no longer needs `TERN_COMPILER=python`.

Compile times (`build()`, warm; the suite's numbers are in the merge notes of the change that made ternc the
default):

TIMINGS

## Releases

    uv run python scripts/release.py 1.0.0

1. The bootstrap with tern's assembler and linker (`scripts/bootstrap.py --tasm --tlink --dist`): compiler.py
   builds tc0; tc0 compiles tern/tc (the same assembly as compiler.py's), assembles and links tc1; tc1 compiles,
   assembles and links itself again to the same assembly, object and executable (the fixed point), and from source
   (stage 3). Then tc1 packages itself: the runtime library, the embedded object (the version, the commit, the build
   id; the std files named under `/ternc-embedded`), and `bin/ternc` linked from its stage-2 object. 5-6 minutes.
2. A smoke test: the packaged ternc, copied to a temporary directory, builds and runs a program importing a std
   module with the repository's `tern/` unreadable (`sandbox-exec`), so nothing comes from the checkout.
3. `dist/tern-VERSION-macos-arm64.tar.gz` (and its `.sha256`): `tern-VERSION/bin/ternc`, `lib/libtern_rt.a`,
   `README.md` (use, requirements), `COMMIT`, `VERSION`; owners and times fixed (the commit's time).

It refuses a checkout with uncommitted changes (`--allow-dirty` marks the commit `-dirty`). It creates no tag and
publishes nothing: a release is reviewed first, then tagged `vVERSION` on its commit and the tarball attached to a
GitHub release by hand. `dist/` is git-ignored.

**Versions** are `MAJOR.MINOR.PATCH`: MAJOR for a change that breaks programs (the language or the runtime's
behavior), MINOR for additions, PATCH for fixes. `ternc --version` prints the version and the commit; the build id
(`ternc.build_key()` of the commit's sources) ties ternc to its runtime library, so a mismatched pair is caught at
link time rather than as a crash.

**Requirements** of a release: an arm64 Mac with the macOS SDK (Xcode or `xcode-select --install`: the linker
reads its `.tbd` stubs) and clang for programs with fused tensor kernels. Executables need macOS 26.0 or later
(the deployment target of the build machine's clang; `MACOSX_DEPLOYMENT_TARGET` at build time changes it).

## A release as the bootstrap's seed

Stage 0 of the bootstrap is compiler.py compiling tern/tc. A released ternc can take its place:

    uv run python scripts/bootstrap.py --seed ~/tern-1.0.0/bin/ternc [--tasm --tlink]

runs `ternc tern/tc/main.tern -o tc0 --root <the repository>` (the seed's own runtime library; `--root`, because
tern/tc imports std modules, which must be this checkout's, not the seed's embedded ones), and the stages after it
as before: tc0 compiles tern/tc, its assembly compared with compiler.py's; tc1 reaches the fixed point. A seed
compiles a later tern/tc as long as the language tern/tc is written in has not changed under it; when it has, the
seed is the release before the change, then the new release built from it. With a seed, Python is still used for
the AST dump of stages 1-2, the C runtime's build (clang) and the stage-1 comparison; stage 3 and ternc's builds
use none of it.

## What's left

- macOS on arm64 only: the linker writes Mach-O, and ternc has no x86-64 / ELF output (the bootstrap on Linux uses
  clang to assemble and link, docs/linux.md).
- No `-g` (the linker writes no debug map for dsymutil; `python -m tern.compiler -g` does).
- clang still compiles the C runtime (at build time) and fused kernels (per program).
- The rule pass (`TERN_RULES`) is not run (docs/selfhost.md); no `hint:` lines in errors.
