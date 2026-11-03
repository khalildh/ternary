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

### Threads: the runtime's kernels, not the tern code

The runtime is built with Emscripten's threads (`-pthread`: Web Workers sharing the memory, which a page can use only
when it is cross-origin isolated).
- **The C kernels use them.** `rt_default_threads()` is the core count, capped at the 8 threads started with the
  program (`-sPTHREAD_POOL_SIZE=8`, `RT_WASM_POOL`). The results are the same for any thread count, since every
  kernel is exact.
- **The tern code runs on one thread,** which owns the register file. `parallel for` bodies run in order on it
  (`rt_par_mode` is sequential), and `spawn` reports "tasks are not supported in WebAssembly".
- The stack bounds are Emscripten's shadow stack (`tern/rt_platform.h`).
- **A page that runs a program must be cross-origin isolated**, served with `Cross-Origin-Opener-Policy:
  same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. The crowd coordinator does this for `/train` and
  what it loads.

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

A 200-step training job of crowd_tool (2 layers of 128, batch 128, with loading the 55k training images), 4 cores:

| | time | vs native, 4 threads |
|---|---|---|
| native x86-64, 4 threads (AVX2 / VNNI kernels) | 2.2 s | 1× |
| native x86-64, 1 thread | 3.5 s | 1.6× |
| WebAssembly, first version: one thread, NEON kernels through SIMDe | 7.0 s | 3.2× |
| + its own int8 dot kernel (`sdot_cols` on `i32x4.dot_i16x8`) | 6.5 s | |
| + `-O3` | 6.1 s | |
| **+ threads for the runtime's kernels** | **3.6 s** | **1.6×** |

What the profiles showed:
- **The translated tern code itself costs nothing.** `tern_run` took 0.3% of the time, so keeping the registers in
  memory doesn't matter. The time is in the runtime's kernels.
- **The int8 dot products were a third of it.** They are the kernel under every integer matmul. SIMDe emulated
  NEON's pairwise widening adds lane by lane. The WebAssembly kernel widens int8 to int16 and sums pairs with
  `i32x4.dot_i16x8`: exact, and 2.7× faster (3.1 → 1.2 s; native VNNI: 0.8 s). Relaxed SIMD's int8 dot product would
  be faster, but its results may differ between machines, so it isn't used.
- **Threads are the rest.** Native uses all cores, and a single-threaded WebAssembly build can't.
- **What remains is ordinary C running about 1.5× slower than native:** the fused element-wise pass (`fz_seg`),
  gathers, scans.

In the browser, an 8-step job of the test run takes 0.8 s: one program instance per page, so its threads start and
the training data is written into its files once.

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
The page keeps one instance of the program, so its threads start and the training data is written into its files
once, and each job calls `main` again. Headless Chromium, as the only worker, trained a 3-round run: six jobs of
0.8 s, three verified by native replay, all matching.

## Limits

- **Tern code on one thread.** No `spawn`, and `parallel for` bodies run in order. The runtime's kernels use
  threads, which need a cross-origin isolated page.
- **The C foreign-function interface (`extern`) isn't supported.**
- **GPU: integer matmuls of 1-byte operands only** (WebGPU, below). `gpu kernel`s and the trainer's GPU batches have
  Metal and CUDA back ends only.
- **Heap.** A collection waits for the next safepoint, so a single runtime call that allocates a lot grows the heap
  instead of collecting. The heap is 512 MB.
- **Speed.** About 1.6× native for the training job, on the same cores (above).
- **Tested** on the programs of `tests/test_wasm.py` and the crowd-training tool, not yet on the whole differential
  suite of the compilers.

## WebGPU

The runtime's big integer matmuls can run on the browser's GPU (`tern/wasm_webgpu.js`, `rt_wasm_mm_gpu` in
`tern/rt_wasm.c`). The results stay exact, so a GPU-trained job is still verified by native replay.

- **What runs on the GPU.** Products whose operands are both 1-byte (int8, trits, and packed trits, which are
  decoded first) and whose size is at least `TERN_WEBGPU_MIN` multiply-adds (default 2^22).
  - The runtime packs the operands into contiguous int8 rows (any strides and batch axes), with B transposed.
  - A WGSL kernel sums 4 int8 lanes per u32 into i32, and the runtime widens the result to int64.
  - It is exact: |a·b| ≤ 2^14 and K < 2^17, so no i32 sum overflows. Larger K, int64 operands, and floats stay on
    the CPU.
- **WebAssembly waits for the GPU through JSPI.** The call is an `EM_ASYNC_JS` import, and the build links with
  `-sJSPI` (Chrome 137+, Node 24). Without a device the call returns "not done" at once, and the CPU computes the
  product.
- **A page turns it on** with `await mod.ternGPU.init()`. That runs a self-test, a random int8 product checked
  against JavaScript, and keeps the GPU only if every sum is right. A GPU or driver that got integers wrong would
  have its results rejected by the coordinator's replay, and the volunteer banned.
- **The crowd model keeps its small operands int8** (`examples/crowd_net.tern`: images, trit activations, the output
  error in [−9, 1]). Those products are the same integers, so checkpoints are byte-identical to before. The first
  layer's forward product (128×784 by 784×128) is the one above the threshold.
- **Tested:**
  - `tests/test_wasm.py test_webgpu_matmuls`: `tests/wasm_gpu_mm.tern`'s products in headless Chromium on
    SwiftShader (a software Vulkan, so no GPU is needed) equal the CPU's and the interpreter's.
  - `/train` in Chromium on SwiftShader trained jobs on WebGPU, and the coordinator verified them by native replay
    (`tests/test_crowd.py`).
- **Not measured: speed on a real GPU.** This container has none, and SwiftShader runs on the CPU. Each product
  allocates its buffers and copies its operands, which is overhead on top of the GPU's work. For this small model,
  the CPU kernels are about as fast. The GPU pays off for large products (the language model's).

What isn't done:
- **Other GPU kernels.** WGSL has no 64-bit integers, so the int64 products (the backward pass's large errors)
  need u32-pair arithmetic or limb splits.
- **tern's `gpu kernel`s and the trainer's GPU batches** have no WGSL back end. A `gpuk_wgsl.py` beside
  `gpuk_msl.py` / `gpuk_ptx.py` would be the next step for them.
- **No matrix units or subgroups** are used (WGSL has neither in core).

## Running the tests

```sh
uv run pytest -q tests/test_wasm.py tests/test_crowd.py   # skip without Emscripten / SIMDe / Node 24+ (wasm.available())
```

On this cloud container the toolchain was Emscripten's release build for 4.0.23 in `/opt/emsdk`, configured by
`/opt/emsdk/em_config` (`LLVM_ROOT`, `BINARYEN_ROOT`, `NODE_JS` = Node 24), and `apt install libsimde-dev`. The browser
test uses Node's playwright with its Chromium.
