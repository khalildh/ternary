# tern on WebAssembly

Goal: compiled tern programs running in a browser, first of all the crowd-training worker
([crowd_training.md](crowd_training.md)), so a volunteer can train the model by opening a web page. Results must be the
same bits as the native build's, so the coordinator can verify a browser's job by replaying it natively.

**Status.**
- **Step 1 is done: the C runtime builds for WebAssembly** and gives the same results as the native runtime, under
  Node 24 and in Chromium (`tests/test_wasm.py`).
- **Step 2 is next: the translator** from the compilers' ARM64 assembly to WebAssembly (`tern/wasm.py`, as
  `tern/x86.py` does for x86-64).
- **Step 3 follows: the browser worker.**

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
address-space reservation of the native collector becomes a 1 GB block (`RT_WASM_HEAP_MB`) taken from fresh memory
with `malloc`. Fresh memory is already zero, and only touched pages cost RAM. There is no page-locked arena.

### The collector only runs at tern safepoints

C's local variables live in WebAssembly locals, which nothing can scan. The native collector finds a C function's
pointers in its registers (spilled by `setjmp`) and on its stack. Binaryen's `--spill-pointers` pass would move
them to the shadow stack, but it doesn't support 64-bit memory. So on WebAssembly a collection never runs inside a C
call:
- When one is due, `alloc_locked` only raises `rt_gc_stop`, and the heap grows until it runs.
- Compiled tern code polls `rt_gc_stop` at loop back-edges already (for multi-threaded stop-the-world), and the
  translator will add a poll at function entries. The poll calls `rt_gc_safepoint`, which runs the collection.
- At that point every live pointer is in a place the collector scans: the tern register file, the shadow stack
  (tern frames and C's address-taken locals) and the globals.
- C frames below a safepoint are only the trampolines that call into tern code. They push their pointer arguments
  onto a root stack beside the register file (`tern/rt_wasm.c`).
- A runtime call that allocates a lot grows the heap instead of collecting, until it returns to tern code.

### What the translator needs from the runtime (`tern/rt_wasm.c`)

- **The register file.** `tern_wr[0..30]` holds x0..x30, and `tern_wv` holds v0..v31 (16 bytes each; a d register
  is the low 8 bytes). The collector scans `tern_wr` and the root stack after it (`XREGS` in `tern/rt_gc.c`).
  - `sp` is Emscripten's `__stack_pointer`, shared with C, so the shadow stack holds both C and tern frames.
- **Calling convention.** Every translated function has the WebAssembly type `() -> ()`, with its arguments and
  results in the register file, as on ARM.
  - **Tern calling C:** a call to a C runtime function loads the arguments from the register file and stores the
    result into x0 (or d0). The signatures come from the runtime's objects.
  - **C calling tern:** an indirect call needs the callee's exact type, so these calls go through the trampolines:
    - `rt_wasm_call(fn, a, b)` for `parallel for` bodies and reductions (`CALL_BODY` / `CALL_VALUE` in
      `tern/rt_par.c`) and for `rt_show_via`'s printers;
    - `rt_call_closure` for function values: `on_error`, and tasks, which aren't supported.
- **Error positions.** Return addresses are small integers the translator assigns per call site (also in
  `tern_pos_table`). Before each call, the call site's id goes into x30. `rt_error` starts its frame walk from
  `rt_wasm_frame()` = {x29, x30}, the record rt_error's own frame has on ARM. The walk then follows the tern frame
  records in the shadow stack.
- **`tern_matvec_kernel`** (hand-scheduled NEON in the compiled code) is the C version shared with x86-64
  (`tern/rt_matvec_c.h`).
- **`rt_show_via`** captures a printer's output by pointing file descriptor 1 at a file of the in-memory file system,
  since Emscripten's `stdout` is a constant `FILE *`.
- **The GPU entry points' stubs** (`tern/rt_nogpu.c`) have their callers' real prototypes. A definition whose type
  differs from its callers' traps in WebAssembly.

### Speed

The integer products run about 5–6× slower than native x86-64. For example, a 128×784 by 784×128 product (one
layer of the crowd-training model) takes 2.5 ms (packed trits) and 3.3 ms (int8) on WebAssembly, against 0.42 /
0.67 ms natively with the AVX2 kernels. The WebAssembly side runs NEON code through SIMDe. WebAssembly-specific
kernels (i16x8 dot products, relaxed-SIMD int8 dots) are a later step.

## Step 2: the translator (next)

`tern/wasm.py` will translate the compilers' ARM64 assembly (`compiler.py` and ternc, which emit the same text), as
`tern/x86.py` does:
- **Functions:** each tern function becomes a WebAssembly function of type `() -> ()`. Its basic blocks become the
  arms of a `loop` + `br_table` dispatcher, since WebAssembly has no arbitrary jumps.
- **Registers and stack:** registers are loads and stores of `tern_wr` / `tern_wv`, and `sp` is the
  `__stack_pointer` global.
- **Data:** data sections become data segments.
- **Labels:** a label's address becomes its offset in memory (data) or a table index (functions).
- **Entry:** the program's `_main` is exported with C's `main` signature.

Output goes to WebAssembly text, assembled and linked with the runtime by Emscripten's LLVM tools. Tests: every
differential test of the compiler that runs compiled code, run again on WebAssembly under Node.

## Step 3: the browser worker

`crowd_tool replay` is already the whole job: checkpoint and job in, trained checkpoint out. In the browser it runs
on Emscripten's in-memory file system: the page writes the checkpoint, the job and the data shard into it, calls
`main`, and reads the result. The page's JavaScript does the networking (fetch, WebTorrent); the tern code does all
the computing. The coordinator replays a share of the browser's jobs natively and compares SHA-256s, as for native
workers.

## Running the step 1 tests

```sh
uv run pytest -q tests/test_wasm.py      # skips without Emscripten / SIMDe / Node 24+ (tern/wasm.py available())
```

On this cloud container the toolchain was Emscripten's release build for 4.0.23 in `/opt/emsdk`, configured by
`/opt/emsdk/em_config` (`LLVM_ROOT`, `BINARYEN_ROOT`, `NODE_JS` = Node 24), and `apt install libsimde-dev`.
