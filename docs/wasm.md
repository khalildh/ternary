# tern on WebAssembly

Goal: compiled tern programs running in a browser, first of all the crowd-training worker
([crowd_training.md](crowd_training.md)), so a volunteer can train the model by opening a web page. Results must be the
same bits as the native build's, so the coordinator can verify a browser's job by replaying it natively.

**Status: working end to end.**
- **Programs:** tern programs compile to WebAssembly (`python -m tern.wasm prog.tern --run`) and print what the
  interpreter prints (`tests/test_wasm.py`).
- **Training:** a training job of the crowd-training tool gives the native build's bytes.
- **Browser:** a page of the coordinator (`/train`) trains in the browser. In a test with headless Chromium, the
  coordinator replayed the browser's first jobs natively and the SHA-256s matched (`tests/test_crowd.py`).

```sh
uv run python -m tern.wasm prog.tern --run [args]       # prog.js + prog.wasm, run under Node 24+
uv run python -m tern.wasm prog.tern --web -o out.js    # for a page: TernProgram(), in-memory files, callMain
uv run python -m crowd.server ...                       # serves /train (the browser worker) when the toolchain is here
```

## Design

### wasm64, through Emscripten

- **The target is wasm64** (the memory64 proposal: 64-bit addresses). Compiled tern code reads the runtime's
  structs at fixed offsets that assume 8-byte pointers. For example, `fmat_t {rows, cols; double *v; float *f}`
  has `f` at offset 24, and on 32-bit WebAssembly it would be at 20. With 64-bit memory every layout is ARM64's,
  and the translator never rewrites an offset. Chrome (133+), Firefox (134+) and Node 24 run wasm64.
- **The toolchain is Emscripten** (4.0.23 here). It brings a C library for wasm64 (Ubuntu's `wasi-libc` is 32-bit
  only), an in-memory file system, and the JavaScript glue for Node and browsers. SIMDe gives the runtime's NEON
  kernels WebAssembly SIMD versions, as it gives them SSE / AVX versions on x86-64.
- **`tern/wasm.py` drives the build:**
  - `available()` says what is missing;
  - `runtime_objects()` builds the runtime, cached like the native objects;
  - `link(sources, out)` links C code with the runtime;
  - `run(js)` runs a linked program under Node.
- **Settings:** `TERN_EMCC`, `TERN_EM_CONFIG`, `TERN_WASM_NODE`, `TERN_SIMDE_INCLUDE`.
- **Environment:** `tern/wasm_pre.js` passes Node's environment to the program (`TERN_GC_STRESS`, `TERN_SEED`, ...).
  In a browser, a page sets `Module.tern_env`.

### One thread

WebAssembly threads need cross-origin isolation (SharedArrayBuffer), which a volunteer's page shouldn't depend on.
So the runtime is single-threaded under `__EMSCRIPTEN__`:
- `rt_default_threads()` is 1, so `dispatch_apply_f` and every parallel kernel run on the caller. The results are
  the same, since every kernel is exact and independent of the thread count.
- `spawn` reports "tasks are not supported in WebAssembly".
- The stack bounds are Emscripten's shadow stack (`tern/rt_platform.h`).

### The heap

Emscripten's anonymous `mmap` allocates and zero-fills real memory, and linear memory only grows. So the 64 GB
address-space reservation of the native collector becomes a 512 MB block (`RT_WASM_HEAP_MB`) taken from fresh memory
with `malloc`. Fresh memory is already zero, and only touched pages cost RAM. There is no page-locked arena.

### The collector only runs at tern safepoints

C's local variables live in WebAssembly locals, which nothing can scan. The native collector finds a C function's
pointers in its registers (spilled by `setjmp`) and on its stack. Binaryen's `--spill-pointers` pass would move
them to the shadow stack, but it doesn't support 64-bit memory. So on WebAssembly a collection never runs inside a C
call:
- When one is due, `alloc_locked` only raises `rt_gc_stop`, and the heap grows until it runs.
- Compiled tern code polls `rt_gc_stop` at loop back-edges already (for multi-threaded stop-the-world), and the
  translator adds a poll at every function entry. The poll calls `rt_gc_safepoint`, which runs the collection.
- At that point every live pointer is in a place the collector scans: the tern register file, the tern stack, the
  shadow stack (C's address-taken locals) and the globals.
- C frames below a safepoint are only the trampolines that call into tern code. They push their pointer arguments
  onto a root stack beside the register file (`tern/rt_wasm.c`).
- A runtime call that allocates a lot grows the heap instead of collecting, until it returns to tern code.

### The translation (`tern/wasm.py`)

The compilers (compiler.py and ternc, which emit the same text) write ARM64 assembly. As `tern/x86.py` translates it
to x86-64, `tern/wasm.py` translates it to C, and Emscripten compiles the C and links it with the runtime.
Translating to C, not straight to WebAssembly, lets clang turn the assembly's jumps into WebAssembly's structured
control flow and do the register allocation.

- **One C function for the whole program.** `tern_run` holds every tern function. A tern call stores the return
  point's id in x30 and jumps to the callee. `ret` jumps through a switch on x30, and id 0 returns to C.
  WebAssembly's own call stack is small (fewer than 10,000 nested calls with one C function per tern function).
  Here tern frames live only on the tern stack, so recursion goes as deep as natively: 100,000 calls is tested, and
  deeper reports "stack overflow (recursion too deep)" as native code does.
- **Registers.** x0..x30 live in `tern_wr` and v0..v31 in `tern_wv` (16 bytes each; d and s are the low bytes),
  in `tern/rt_wasm.c`. The collector scans `tern_wr` and a root stack after it.
  - `sp` is x31, the tern stack: its own 16 MB block, scanned by the collector. Every function entry checks its
    bound and polls `rt_gc_stop`.
  - NZCV are locals, computed exactly from each `cmp` / `adds` / `ccmn` / `tst` / `fcmp`, and clang drops the
    unused ones.
- **Functions as values.** A tern function's address is an id, `TERN_FN_TAG | index` with tag 0x7e57 in the top 16
  bits, never a C function pointer (a small table index).
  - **C calling tern code** goes through `tern/rt_wasm.c`'s trampolines, which enter `tern_run` by id
    (`tern_enter`): `rt_wasm_call` for `parallel for` bodies and reductions (`tern/rt_par.c`), `rt_call_closure`
    for function values (`on_error`).
  - **Printers** may be either kind (`rt_print_int` is C, a record's printer is tern): `rt_wasm_print` looks at the
    tag (`rt_print_list`, `rt_print_entries`, `rt_show_via`).
- **Calls to the runtime.** Arguments come from the register file by the ARM calling convention: integers and
  pointers in x0..x7, floats in d0..d7, then the stack at natural alignment (Apple's rule). The result goes to x0
  or d0. Each function's exact WebAssembly signature is read from the runtime's own objects: the type, import,
  function and linking sections (`object_symbols`).
- **Data.** Each data section becomes a packed C struct: byte runs, plus address fields for `.quad sym`. A new
  struct starts at each global symbol, so `tern_pos_table` and its neighbours keep their names, and
  `tern_globals_start..end` stays contiguous.
  - Code labels referenced from data are call-site ids. `tern_pos_table` maps them to source lines, and `rt_error`
    starts its frame walk from {x29, x30} (`rt_wasm_frame`), so errors report the native positions.
  - The fused kernels' C (the `// FZK` lines) is included as is; the runtime calls them through pointers.
- **The matvec kernel** (hand-scheduled NEON in the compiled code) is dropped. `tern/rt_matvec_c.h` has it in C,
  shared with x86-64.
- **`rt_show_via`** captures a printer's output by pointing file descriptor 1 at a file of the in-memory file system,
  since Emscripten's `stdout` is a constant `FILE *`.
- **The GPU entry points' stubs** (`tern/rt_nogpu.c`) have their callers' real prototypes. A definition whose type
  differs from its callers' traps in WebAssembly.
- **Two link modes:** `node` uses Node's file system (`NODERAWFS`: tests, tools), and `web` builds a module factory
  (`TernProgram`) with in-memory files and `callMain`.

### Speed

| | WebAssembly (Node 24) | native x86-64 |
|---|---|---|
| a 128×784 by 784×128 product, packed trits / int8 | 2.5 / 3.3 ms | 0.42 / 0.67 ms |
| a 200-step training job, crowd_tool (2 layers of 128, batch 128; with loading 55k images) | 7.0 s | 1.8 s |
| the same, 16 steps (most of it loading) | 1.8 s | 0.6 s |

About 4× native for training, from two sources:
- **The runtime's integer kernels** go through SIMDe's NEON-to-WebAssembly-SIMD translation, where native uses
  AVX2. WebAssembly-specific kernels (i16x8 dot products, relaxed-SIMD int8 dots) are the next step.
- **The translated code** keeps every register in memory. Keeping registers in locals between calls (they need to
  be in memory only at calls, where collections can run) would be the second.

## The browser worker

`crowd_tool replay` is a whole training job: checkpoint and job in, trained checkpoint out. The coordinator
(`crowd/server.py`) builds it for the web at startup and serves:
- `/train`, a page (`crowd/static/train.html`);
- its Web Worker (`crowd/static/train_worker.js`);
- the program (`/web/crowd_tool.{js,wasm}`);
- the training data (`/data/{xtr,ytr}.npy`).

The worker loops: ask for a job, fetch the round's checkpoint and check its SHA-256, run the job in a fresh instance
of the program (the data and checkpoint in its in-memory files), and upload the result. The coordinator treats it
like any worker: it replays a share of the jobs natively and compares SHA-256s, and a mismatch bans the worker.
Headless Chromium, as the only worker, trained a 3-round run: six jobs of 1–1.6 s, three verified by native replay,
all matching.

## Limits

- **One thread.** No `spawn`; parallel loops run on the caller.
- **The C foreign-function interface (`extern`) isn't supported**, and GPU kernels aren't either (no WebGPU back
  end).
- **Heap.** A collection waits for the next safepoint, so a single runtime call that allocates a lot grows the heap
  instead of collecting. The heap is 512 MB.
- **Speed.** About 4× native (above).
- **Tested** on the programs of `tests/test_wasm.py` and the crowd-training tool, not yet on the whole differential
  suite of the compilers.

## Running the tests

```sh
uv run pytest -q tests/test_wasm.py tests/test_crowd.py   # skip without Emscripten / SIMDe / Node 24+ (wasm.available())
```

On this cloud container the toolchain was Emscripten's release build for 4.0.23 in `/opt/emsdk`, configured by
`/opt/emsdk/em_config` (`LLVM_ROOT`, `BINARYEN_ROOT`, `NODE_JS` = Node 24), and `apt install libsimde-dev`. The browser
test uses Node's playwright with its Chromium.
