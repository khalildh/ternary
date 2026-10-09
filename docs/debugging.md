# Debugging compiled tern programs

## Runtime errors

Compiled programs report runtime errors at the same source position as the interpreter:

```sh
$ uv run python -m tern.compiler prog.tern --run     # same text as `python -m tern prog.tern`
prog.tern:2:14: error: index 7 out of range for length 3
     2 |     return xs[i] + 1
       |              ^
  hint: indices run from 0 to len-1 ...
$ ./prog                                              # the bare executable
error: 2:14: index 7 out of range for length 3
```

An error inside an imported module names that module's file (`error: lib/util.tern:2:14: ...`).
Errors in `parallel for` bodies, tasks and the GPU loops' CPU fallback are located the same
way; an error in a task is reported at its position in the task's function.

How (no cost while the program runs): every call the compiler emits for a node with a position
gets a label at its return address, listed with the node's line / column / file in
`_tern_pos_table`. `rt_error` (tern/rt.c) walks the frame-pointer chain and reports the first
return address in the table, i.e. the innermost tern call site: the builtin call, operator,
index or condition the interpreter blames. Inline checks (unknown conditions, FFI range checks,
division by zero) branch to per-site cold stubs, so they are found the same way. With
`TERN_ERROR_FILE=path` the error is written to that file instead of stderr (`--run` uses it to
render the diagnostic).

## lldb

`-g` writes DWARF line information next to the executable (`prog.dSYM`, via `dsymutil`), so
lldb maps instructions to tern lines and columns:

```sh
uv run python -m tern.compiler prog.tern -g
lldb ./prog
(lldb) breakpoint set -f prog.tern -l 2       # or: b prog.tern:2
(lldb) run
(lldb) bt                                     # frames show tern file:line:col
(lldb) breakpoint set -n rt_error             # stop at any runtime error, then `bt` / `up`
```

Batch mode (scripts, agents; cap it, launching under a loaded machine can take a while):

```sh
perl -e 'alarm 120; exec @ARGV' lldb -b -o "b prog.tern:2" -o run -o bt -o kill ./prog
```

```
* thread #1, queue = 'com.apple.main-thread', stop reason = breakpoint 1.1
  * frame #0: 0x0000000100000c30 d`f_sq_0 at d.tern:2:5
    frame #1: 0x0000000100000b88 d`main at d.tern:8:15
```

Function symbols are the generated names: `main` (top-level code), `f_<name>_<n>` (functions
and generic instances), `tern_par<n>` (outlined `parallel for` bodies). There is no variable
information: tern values live in callee-saved registers and the frame (see `tern/README.md` for
encodings); `register read`, `disassemble -l` (source interleaved) and `frame select` work.
The line table covers statements and every call; the runtime C code has no debug info
(`TERN_RUNTIME_CACHE` objects are built `-O2` without `-g`).
