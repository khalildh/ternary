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
- **Settings:** `TERN_EMCC`, `TERN_EM_CONFIG`, `TERN_WASM_NODE`, `TERN_SIMDE_INCLUDE`; `TERN_WASM_OPT` (default `-O3`), `TERN_WASM_JOBS` (C files compiled at once, default 4), `TERN_WASM_TRANSLATOR` (`tern`, or `python`: the reference).
- **Environment:** `tern/wasm_pre.js` passes Node's environment to the program (`TERN_GC_STRESS`, `TERN_SEED`, ...).
  In a browser, a page sets `Module.tern_env`.

### The 32-bit build: Safari and iPhones

For browsers that reject Memory64, use `build(..., bits=32)` or
`python -m tern.wasm prog.tern --wasm32`. Detect browser capabilities rather than
assuming them from a phone model or browser name.
- **The same code, lowered.** Emscripten's `MEMORY64=2` compiles C with 64-bit
  pointers and struct layouts, then lowers memory addressing to 32 bits. Compiled
  Tern's offsets stay unchanged. Emscripten 6.0.13 still supports this mode but
  warns that it is deprecated; replacing it requires preserving those layouts.
- **Memory and GPU suspension are independent.** The legacy 32-bit default stays
  CPU-only, capped at 1 GiB. Set `TERN_WASM_ASYNC=asyncify` to enable the existing
  WebGPU runtime without native JSPI. Set `TERN_WASM_ASYNC=jspi` when the browser
  supports JSPI, or `none` to disable GPU suspension explicitly.
- **Asyncify must be optimized at link time.** The builder uses `-O2` for the
  generated unwind/rewind code. Optimized C objects alone were insufficient:
  the full trainer exhausted V8's compiler arena even on a missing-file error
  path. The post-JS wrapper waits for every suspension before `callMain` resolves.
- **Optional smaller generated functions.** `TERN_WASM_SPLIT_BYTES=32768` splits
  large translated functions at labels before compiling C. This targets browser
  JIT compilation overhead; it does not change model tensors or their arithmetic.
  Local chunk transitions carry ARM condition flags explicitly, while original
  function IDs and resume IDs remain unchanged. Resume tables avoid rebuilding a
  large sparse switch in the wrapper. The setting is a C-source byte target, not
  a hard cap on final machine code: one indivisible label block can exceed it.
  It defaults to 0 (disabled); enabled values range from 1024 to 1048576.
- **Memory is still limited.** `TERN_WASM_MAX_MB` sets the 32-bit linear-memory
  ceiling (64–4096 MiB, default 1024). `TERN_WASM_HEAP_MB` reserves the Tern heap
  within that ceiling. Neither setting guarantees that a phone can supply that
  much RAM; model state, GPU buffers and browser storage staging must also fit.
- **Addresses above 2 GiB need unsigned JS indices.** Emscripten 6.0.13 omits
  `MEMORY64=2` from its `CAN_ADDRESS_2GB` calculation. For a 32-bit limit above
  2048 MiB, `wasm_unsigned.py` runs the installed Emscripten `unsignPointers`
  AST pass before growable-heap instrumentation. `wasm_unsigned_atomics.cjs`
  also fixes heap indices passed to `Atomics`, which that pass omits. Signed
  tensor values are unchanged. This fixes Asyncify metadata and pthread waits
  at high addresses without modifying the installed toolchain.
- **SIMD only where Binaryen can lower it.** Binaryen 125 (Emscripten 4.0.23, as here) can't lower wasm64's SIMD
  loads (`load_splat`, `load_zero`, `load_lane`, `store_lane`), which SIMDe's kernels use, though Binaryen's current
  source can.
  - `simd_lowers()` probes the installed Emscripten once and caches the answer, so the 32-bit build has SIMD when
    it can.
  - Without SIMD, a 200-step crowd job takes 4.6 s against the 64-bit build's 3.1 s, here under Node.
- **Results are the same bytes.** `tests/test_wasm.py` runs its programs, GC stress, deep recursion, error
  positions and the crowd job against native on both builds, and checks the 32-bit build's memory is 32-bit.
- **The coordinator builds both.** `/train` picks `/web/` (64-bit, WebGPU) where the browser has 64-bit memory and
  JSPI, else `/web32/`. `/train?wasm32=1` forces the 32-bit build, to try what iPhones get on any browser.
  This is the small crowd-tool page, **not** the full M5c `/train-agent` campaign.
  The latter still serves its existing pinned Memory64 build.

The full M5c memory32/Asyncify qualification, memory reductions, reproduction
commands and remaining phone limitations are in [m5c_webgpu_mobile.md](m5c_webgpu_mobile.md).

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

- **One C function per tern function, driven by a loop.** Each function of the assembly becomes a C function
  `U f(U e)` that runs until the tern code calls, returns or tail-calls, and returns where it goes next to the driver
  loop `tern_run`:
  - a call stores the return point's id in x30 and returns `TERN_FN_TAG | k` (the callee's id); `blr` returns the
    function value's id (checked for the tag);
  - `ret` returns x30: a return point's id, or 0, which ends `tern_run` (back to C);
  - a tail call (`b` to another function) returns its id with x30 untouched; a branch into a label of another
    function returns that label's id;
  - a return point's id (a small odd number, `16 (j + 1) + 1`) names its function (`tern_sites[j]`), which jumps to
    it from a `switch (e)` at its top; id 0 enters at the start (the stack check and the GC poll).
  WebAssembly's own call stack stays flat: only `tern_run` and one function are on it. Tern frames live only on the
  tern stack, so recursion goes as deep as natively: 100,000 calls is tested, and deeper reports "stack overflow
  (recursion too deep)" as native code does (with a C call per tern call, WebAssembly's call stack would end before
  10,000). NZCV are locals of each function: the compiled code never reads flags across a call or a return.
- **Files compiled in parallel.** The functions go into files of about 1 MB of C (`u0.c`, `u1.c`, ...); `main.c` holds
  the data, the fused kernels' C, the tables and `tern_run`. `compile_units` compiles them `TERN_WASM_JOBS` at a time
  (default 4) and caches each object by a hash of its text and the flags, so a rebuild compiles only what changed.
  (The first version put the whole program in one C function, `tern_run` with every tern function inside: clang's
  optimizer is superlinear on a function that size and runs on one core, so `examples/hybrid_int_train.tern`, 29 MB
  of C in one function, took ~50 minutes at `-O1` and hours at `-O3`. Now it takes seconds; "Build time" below.)
- **The translator is written in tern:** `tern/tc/wasm.tern` (with tern/tc/x86.tern's assembly parser), run as the
  program `tern/tc/wasmc.tern` that `wasm.translator()` builds once per change of its sources. `tern/wasm.py` keeps
  what tern can't do (spawning emcc and Node, the caching) and the reference translation `ToC` / `ToCUnits`
  (`TERN_WASM_TRANSLATOR=python`), which the tern one matches byte for byte
  (`tests/test_wasm.py::test_tern_translator_matches_python`; on the trainer: 0.7 s, Python 2.2 s).
- **Registers.** x0..x30 live in `tern_wr` and v0..v31 in `tern_wv` (16 bytes each; d and s are the low bytes),
  in `tern/rt_wasm.c`. The collector scans `tern_wr` and a root stack after it.
  - `sp` is x31, the tern stack: its own 16 MB block, scanned by the collector. Every function entry checks its
    bound and polls `rt_gc_stop`.
  - NZCV are locals, computed exactly from each `cmp` / `adds` / `ccmn` / `tst` / `fcmp`, and clang drops the
    unused ones.
- **Functions as values.** A tern function's address is an id, `TERN_FN_TAG | index` with tag 0x7e57 in the top 16
  bits, never a C function pointer (a small table index).
  - **C calling tern code** goes through `tern/rt_wasm.c`'s trampolines, which run `tern_run` from an id
    (`tern_enter`): `rt_wasm_call` for `parallel for` bodies and reductions (`tern/rt_par.c`), `rt_call_closure`
    for function values (`on_error`).
  - **Printers** may be either kind (`rt_print_int` is C, a record's printer is tern): `rt_wasm_print` looks at the
    tag (`rt_print_list`, `rt_print_entries`, `rt_show_via`).
- **Calls to the runtime.** Arguments come from the register file by the ARM calling convention: integers and
  pointers in x0..x7, floats in d0..d7, then the stack at natural alignment (Apple's rule). The result goes to x0
  or d0. Each function's exact WebAssembly signature is read from the runtime's own objects: the type, import,
  function and linking sections (`object_symbols`).
- **Data.** Each data section becomes a packed C struct: byte runs (C string literals, which clang reads far
  faster than lists of numbers), plus address fields for `.quad sym`. A new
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

### Build time

`examples/hybrid_int_train.tern` (264k lines of assembly, 605 functions) on the M4 Pro, shared with other jobs; the
runtime's objects cached:

| | C | `-O1` | `-O3` |
|---|---|---:|---:|
| one C function for the whole program (the first translator) | 43 MB, 29 MB of it in one function | 40.7 min, 1 core (5.3 GB) | hours (not run) |
| one C function per tern function, 10 files, 4 jobs | 22 MB (the strings as literals) | **2.9 s** (10 s CPU, 3.5 cores) | **3.5 s** (12 s CPU) |
| the same, 1 job | | | 11 s |

The whole build (`python -m tern.wasm ... `) adds compiler.py's assembly (3.2 s), the translation (0.8 s) and the link
(0.5 s). Splitting the function is what matters (clang's optimizer is superlinear in a function's size); the parallel
files only divide the seconds left.

Running the program is as fast as before: the next6-l8 LoRA job below (3 steps of seq 256, `lora=16`, Node, 2
threads) trains in 13.9 s with either translator at `-O1`, and in 7.0 s at `-O3`, which the first translator could
not build in practice (native: 3.5 s). The checkpoint (1009 files) is the native run's, byte for byte, in every build.
The WebGPU check ("Training on WebGPU": 16 steps of next6-l8, full weights) gives 437 / 437 files identical with the
new build, at the same 338 ms per step.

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
- the program (`/web/crowd_tool.{js,wasm}`, and the 32-bit build's `/web32/crowd_tool.{js,wasm}`, above);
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
- **GPU** (WebGPU, below): integer matmuls, and `gpu kernel`s with exact soft floats. Kernels with `simd_*`
  operations need a device with 32-lane subgroups. Float matmuls and the trainer's GPU batches stay on the CPU.
- **Heap.** A collection waits for the next safepoint, so a single runtime call that allocates a lot grows the heap
  instead of collecting. The heap is 512 MB.
- **Speed.** About 1.6× native for the training job, on the same cores (above). The 32-bit build without SIMD is
  about 1.5× slower again.
- **Safari / iPhones:** memory32 with optional Asyncify WebGPU (above); actual GPU
  features and memory limits still need device qualification. Full M5c is untested
  on a real iPhone. Use a cross-origin-isolated HTTPS page; a LAN `http://` address
  is insufficient.
- **Tested** on the programs of `tests/test_wasm.py` and the crowd-training tool, not yet on the whole differential
  suite of the compilers.

## WebGPU

Two things run on the browser's GPU: the runtime's big integer matmuls (`rt_wasm_mm_gpu` in `tern/rt_wasm.c`) and
tern's `gpu kernel`s (`tern/gpuk_wgsl.py`, launched by `rt_gpuk_launch` in `tern/rt_wasm.c`). Both are run by
`tern/wasm_webgpu.js`. The results stay exact, so a GPU-trained job is still verified by native replay.

Results are exact on every device. WGSL has no 64-bit integers, so they are built from 32-bit ones, and floats are computed in integers.

### Matmuls

- **What runs on the GPU.** Integer products (int8, trits and packed trits, which are decoded first, and int64) with
  K < 2^17 and at least `TERN_WEBGPU_MIN` multiply-adds (default 2^22).
  - The runtime packs the operands into contiguous rows (any strides and batch axes), with B transposed.
- **1-byte operands.** A WGSL kernel sums 4 int8 lanes per u32 into i32 (unpacked by shifts, so no WebGPU feature is needed). It is exact: |a·b| ≤ 2^14
  and K < 2^17, so no i32 sum overflows.
- **int64 operands** (the backward pass's large values) are split into balanced base-128 digits in [−64, 63].
  - An operand gets only as many digit planes as its largest value needs, and int8 operands keep one.
  - Each digit-plane pair is an exact int8 product as above.
  - The kernel adds the pair's sums, shifted by 7·(i + j), into a 64-bit total held in a pair of u32s, which wraps
    like int64.
- **Floats stay on the CPU**, and so does K ≥ 2^17.
- **The crowd model keeps its small operands int8** (`examples/crowd_net.tern`: images, trit activations, the output
  error in [−9, 1]). Those products are the same integers, so checkpoints are byte-identical to before.

### `gpu kernel`s

`tern/wasm.py` compiles a program's kernels to WGSL, one module per kernel (`gpuk_wgsl.py`, beside
`gpuk_msl.py` / `gpuk_ptx.py`). Buffers can't be shared with the CPU, unlike Metal's: a launch's tensors get device
copies, and a launch outside a GPU batch copies back the ones the kernel writes before it returns; inside a batch the
copies stay on the GPU until its end (below, "Training on WebGPU").
- **64-bit integers** are `vec2<u32>` (low, high). Every operation is a function of the prelude: wrapping + − *,
  mulhi, shifts, divisions with the kernels' rules, compares, clz, and conversions.
- **Floats are exact on every device: the GPU's float unit is never used** for the kernels' float arithmetic (the
  simdgroup matrices' integers excepted, below).
  - A float32 value is its bits (u32). + − × ÷, `sqrt`, conversions, float16 rounding, compares and min / max are
    integer arithmetic: the `sf_*` functions of the WGSL prelude, after Berkeley SoftFloat 3's float32 routines.
  - The results are IEEE 754 binary32 with round to nearest even and subnormals, the same bits as the interpreter's
    numpy float32 and Metal's safe math mode.
  - Why: WGSL lets a device flush subnormals, fold `x * 0.0` to +0, round integer → float conversions and float16
    either way, and compute ÷ and `sqrt` to within 2.5 ulp. SwiftShader did the first three.
  - float16 values are float32 bits rounded to half after every operation. With 24 ≥ 2·11 + 2 bits, that is the
    correctly rounded half result. A buffer of halves holds half bits, so no `shader-f16` feature is needed.
  - NaNs: an operand's NaN is passed on, quieted. An invalid operation gives 0x7fc00000.
  - ÷ and `sqrt` start from the device's estimate. The device's float divide or `sqrt` runs on the significands
    alone, values in [1, 4), so no subnormals or special values reach it. Integer arithmetic then checks the
    estimate exactly (`0 ≤ remainder < divisor`, `0 ≤ m − q² ≤ 2q`) and corrects it: one step on the exact
    residual, then ±1 steps.
    - If the estimate is too far off for that, the bit-by-bit loops (long division, digit-by-digit `sqrt`) compute
      the result. So the result never depends on the device, even one outside WGSL's 2.5 ulp. The test spoils the
      estimates on purpose to check this.
  - The cost: a soft-float operation is tens of integer operations. Measured on SwiftShader (a CPU, so only a
    rough guide), with a chain of 256 dependent operations per thread:
    - a soft add / multiply / divide / `sqrt` takes about 50× the device's own float operation;
    - the estimate-and-correct ÷ and `sqrt` are about 1.7× faster than the bit-by-bit loops alone. Unpacking,
      rounding and packing now dominate.
    - Real GPUs aren't measured. Integer kernels don't pay any of this.
- **`simdgroup` matrices** (`mat_*`) rely on the matrix exactness rule (integer elements, every partial sum within
  2^24, checked by the simulation), so any exact arithmetic gives the float accumulators' result.
  - On a device with 32-lane subgroups a kernel's mats arrays take roles: one used only as the first operand of
    products holds each lane's row of its matrices, one used only as the second the lane's two columns, the others
    the lane's two elements (Metal's layout). A product is then 16 f32 multiply-adds per lane and no shuffle (an
    operand in another form is gathered by `subgroupShuffle`), and loads read the role's elements from memory, 8
    halves as 4 words. f32 arithmetic is exact here: the values are integers below 2^24, and WGSL rounds f32 + and ×
    correctly (so contraction or reordering change nothing). Loops over matrices with constant bounds are unrolled,
    which keeps the arrays in registers.
  - Elsewhere (SwiftShader) each thread holds the whole 8×8 matrix as i32 and computes the product: a module
    `NAME#nosg`, for kernels with no other subgroup operation.
  - `simdgroup_barrier` becomes `workgroupBarrier`.
- **32-bit signed arithmetic** is done on u32 bits, so + − × and shifts wrap. A constant i32 expression that overflows
  would be a compile error in WGSL.
- **Narrow buffers** (int8, uint8, int16, uint16, float16) are arrays of u32 words. A store is an atomic and / or on
  its word, so neighbouring threads don't overwrite each other.
- **`simd_*` operations** use WebGPU's subgroups, and only on a device whose subgroups are exactly 32 lanes, as tern's
  semantics are. On another device such a launch fails with "its simdgroup operations need subgroups of exactly 32
  lanes" (SwiftShader's subgroups are 4).
- **Errors are the native runtimes' errors**: argument checks, `gpu_fail`, and WGSL the browser rejects (with its
  messages).

### Turning it on, and testing

- **WebAssembly waits for the GPU through JSPI.** The calls are `EM_ASYNC_JS` imports, and the build links with
  `-sJSPI` (Chrome 137+, Node 24). Without a device a matmul returns "not done" at once, and the CPU computes it. A
  kernel launch fails with an error instead, as on a native build without a GPU.
- **A page turns it on** with `await mod.ternGPU.init()`.
  - It requests the adapter's limits and its subgroups.
  - It runs self-tests: int8 and multi-digit products checked against JavaScript's BigInt. It keeps the GPU only if
    every sum is right.
  - A GPU or driver that got integers wrong anyway would have its results rejected by the coordinator's replay, and
    the volunteer banned.
- **Tested** in headless Chromium on SwiftShader (a software Vulkan, so no GPU is needed):
  - `tests/test_wasm.py test_webgpu_matmuls`: `tests/wasm_gpu_mm.tern`'s int8, trit and int64 products equal the
    CPU's and the interpreter's.
  - `test_webgpu_softfloat`: the prelude's soft floats against JavaScript's IEEE arithmetic, bit for bit
    (`tests/webgpu_softfloat.js`). The inputs are random and edge-case bit patterns: subnormals, near overflow,
    float16's range, ties, specials. It covers + − × ÷ `sqrt`, float16 rounding and bits, compares, min / max and
    the integer conversions. During development the same check passed 2,000,000 cases with no mismatch.
  - `test_webgpu_gpu_kernels`: `tests/wasm_gpu_kernels.tern` (integers), `tests/gpu_kernels.tern` and
    `tests/gpu_ptx_paths.tern` print the interpreter's output. Together they cover 64- and 32-bit ops, float32 /
    float16 arithmetic and conversions, NaNs and signed zeros, narrow and float16 buffers, atomics, shared and local
    arrays, matrices, and 2-D and 3-D groups.
    - A `simd_*` kernel's launch is checked to fail on SwiftShader's 4-lane subgroups, and that program is then
      checked without it. On a 32-lane device the kernel runs: the trainer's kernels on the M4 Pro ("Training on
      WebGPU").
  - `test_webgpu_batches`: `tests/wasm_gpu_batch.tern` (batches; below) prints the interpreter's output, with and
    without residency and packed modules.
  - `/train` in Chromium trained jobs on WebGPU, and the coordinator verified them by native replay
    (`tests/test_crowd.py`).
- **Speed on a real GPU**: the LLM trainer's, below. For the crowd's small model the CPU kernels are about as fast.

What isn't done:
- **Float matmuls and the tensor trainer's GPU batches** (`rt_gpu_batch.m`, the `tgpu_*` entries) have no WebGPU
  path; `gpu kernel` launches batch (below).
- **Fast floats.** An inexact mode on the device's float unit, for kernels that don't need exact results, isn't
  offered.
- **Matrix units** aren't used: WGSL has none in core.
- **Subgroups of other sizes** aren't used. A kernel's `simd_*` semantics are 32 lanes.

## Training on WebGPU

Goal: the integer hybrid LLM's trainer (`examples/hybrid_int_train.tern`) runs its step on a volunteer's GPU inside a
browser, with the native trainer's integers, so the coordinator can still verify a job by native replay
([crowd_training.md](crowd_training.md) "Training the LLM").

### Why: where a step goes

next6-l8 (`runs/next6-l8/step_03973`: d768, 12 layers, V 177147 with the two-level head, 225M parameters), full
weights, a crowd job's options (`seq=256 batch=1 etrit=1 mixed=4 ...`, `crowd/llm_jobs.py`), M4 Pro shared with other
jobs:

| | s / step | tokens / s |
|---|---:|---:|
| native, CPU, 2 threads (`TERN_DEVICE=cpu`) | ~11 (4 steps, with step 1's extra work) | ~23 |
| WebAssembly, CPU (PR #209's build) | ~4× native | ~6-9 |
| native, Metal (`TERN_DEVICE=gpu`, one batch per step) | ~0.25 GPU-busy | ~1000 at batch 1 × 256 |

The CPU step, sampled natively (macOS `sample`, 150 s over steps 1-4 with their eval and checkpoint; shares of the
main thread's time):

| op group (the tern functions) | share |
|---|---:|
| BitLinear and cube GEMMs (`lin`, `lin_dx`, `lin_dw`, `cube_acc`: the int8 kernels) | 18% |
| trit E's update (`trit_update.step_frac`, `etrit_step`: element-wise over the 136M E entries) | 18% |
| gradient clamps (`clampc`, `satc`: element-wise) | 15% |
| the parameter rule (`int_params.update_m`, `finish16`, the hashes, `rdiv127`: element-wise over all parameters) | 14% |
| backward, other (zeroing, fused element-wise, `scatter_add`, sums of squares) | 10% |
| head backward (`head_dw`) | 9% |
| eval (the block-diffusion bound), checkpoint writing | 7%, 4% |
| attention forward and backward | 4% |

So the CPU path is mostly element-wise passes over the 225M parameters (the rule, E's trit update, the clamps), not
products: a browser's CPU (one tern thread, ~4× slower than native) can't help pretrain. On the GPU path every one
of these is a gpu kernel of `examples/hybrid_int_kernels.tern`, and the whole step (forward, backward, the rule, E's
update) is one GPU batch. Its kernels on Metal (`TERN_GPU_BATCH_PROF=2`, the same 3-step job; shares of the GPU time):

| kernel | share | | kernel | share |
|---|---:|---|---|---:|
| `immh` (the GEMMs, 8 × 8 matrix units) | 43% | | `attn_v` (P v) | 4.1% |
| `attn_r` (attention backward products) | 7.5% | | `rule16m` | 3.5% |
| `dw_conv` (the dW rescale) | 7.5% | | `w2h` (weights to halves) | 2.3% |
| `etrit_row` (E's trit update) | 6.2% | | `attn_s` (scores) | 2.2% |
| `rule16` (the rule) | 4.9% | | 36 others | 19% |

### The design: the trainer's GPU path, on WebGPU

The trainer already has a GPU path whose step is one batch of `gpu kernel` launches; Metal and CUDA run it. WebGPU
runs the same kernels: `tern/gpuk_wgsl.py` compiles them to WGSL, and the WebAssembly runtime launches them through
`tern/wasm_webgpu.js`. Nothing of the model is re-implemented, so the integers are the kernels' (the interpreter's
simulation defines them; Metal, CUDA and the CPU path are checked against it).

- **Batches with device-resident buffers** (`tern/rt_wasm.c`, `tern/wasm_webgpu.js`; the design of `tern/rt_cuda.c`'s
  CUDA batches, since a WebGPU buffer, like CUDA's, is not the host's memory):
  - Inside `gpu_batch_begin` / `gpu_batch_end` a launch is only *queued*: the tensors' device copies are GPU buffers
    keyed by their host bytes [lo, hi), uploaded at their first use; the dispatches go into compute passes,
    submitted every 64 launches, so the GPU works while WebAssembly encodes the rest. No launch waits, so none needs
    JSPI's suspension.
  - The batch's end waits once and copies back what the kernels wrote. `TERN_GPU_RESIDENT=1` (CUDA's mode) keeps the
    device copies for the next batch too: the model, its optimizer state and the step's buffers stay on the GPU, and
    only what the host reads crosses back: tern/rt_tensor.c's read barrier (`rt_batch_writes` → `rt_batch_sync_range`
    downloads the dirty copies a tensor op reads) and write barrier (`rt_batch_invalidate` drops the copies of what a
    tensor op writes).
  - The tensors holding device copies are GC roots while they do (CUDA's `keep_add`).
  - A launch outside a batch is a batch of one: its results are back when it returns.
  - A kernel's `gpu_fail` flags are read at the batch's end; the first failing launch in program order raises the
    native message.
- **WGSL that WebGPU takes** (`tern/gpuk_wgsl.py`), found by compiling all 156 kernels of the trainer in Chrome on the
  Mac's GPU:
  - *Uniformity.* WGSL requires a barrier in workgroup-uniform control flow and checks it statically. The kernels'
    workgroup ids were private variables, which the analysis treats as non-uniform, so they are now the entry's
    parameters, passed on to every gpu fn; a shared-memory load at a constant index inside a construct that holds a
    barrier (which the simulation proves uniform) is a `workgroupUniformLoad`; subgroup operations get
    `diagnostic(off, subgroup_uniformity)` (the simulation checks that all 32 lanes take part).
  - *`attn_v`* looped over a per-simdgroup count of pieces with `simdgroup_barrier`s inside; WGSL has no simdgroup
    barrier, only the workgroup's, so the count is now the threadgroup's maximum (more pieces sum to the same
    integers; the simulation tests pass unchanged).
  - *Binding limits.* WebGPU guarantees 8 storage buffers per stage (Chrome on Apple GPUs gives 10); `rule16` has 15.
    The scalars moved to a uniform buffer, and a kernel with more than 8 storage bindings also gets a module
    `NAME#pk` whose buffers of one WGSL type and access share a binding at element offsets passed with the scalars;
    the host copies the members in and out of the packed buffer around the dispatch (GPU-side copies).
  - *Matrices.* The simdgroup matrices were emulated with every lane holding the whole 8 × 8 matrix and computing
    the whole product: 32 times the work, and 64 registers per matrix. On a device with 32-lane subgroups the mats
    arrays now take roles (the A operands' rows, the B operands' columns, the accumulators' two elements per lane,
    exact f32 arithmetic on integers: "`gpu kernel`s" above), and their loops are unrolled. `immh` at the qkv shape
    (256 × 2304 × 768) on the M4 Pro: 1.6 ms with each lane's two elements and shuffles, 0.69 ms with roles and
    unrolling (657 G multiply-adds/s; Metal's matrix units: ~3000). The whole-matrix emulation stays as `NAME#nosg`
    for devices without 32-lane subgroups (SwiftShader).
  - *Grids.* WebGPU takes at most 65535 workgroups per axis and the E kernels launch 177147: the host dispatches the
    grid flattened and each kernel rebuilds `group_id` / `grid_groups` / `global_id` from the extents passed with its
    scalars (CUDA's runtime flattens its grids too).
  - *Aliased buffers.* WebGPU takes no buffer bound read-only and writable in one dispatch, nor two overlapping
    writable bindings; the trainer passes one dummy tensor for several unused outputs. A read-only binding of a copy
    another binding writes reads a scratch copy; a second writable binding over the same bytes writes a scratch copy
    whose changed words are merged back after the dispatch.
  - *A generator bug* fixed on the way: a narrow store `x[i] = f(x[i])` cleared the element's bits before reading it.
- **What a device needs.** 32-lane subgroups (the kernels' `simd_*` operations: Apple, NVIDIA, Intel Xe in SIMD32,
  AMD in wave32; SwiftShader's are 4), so the trainer's step runs on real GPUs, and the tests on SwiftShader cover
  the batch machinery with kernels without subgroup operations.
- **Memory.** The CPU path of a full-weight next6-l8 job doesn't fit WebAssembly at all: under Node with a 12 GB heap
  it runs out of memory loading the state (the collector runs only at tern safepoints, so a run of tensor ops over
  E's 136M entries holds all their temporaries; natively the job peaks at ~15 GB). The GPU path needs a 12 GB heap
  (`TERN_WASM_HEAP_MB=12288`; 6 GB runs out in `is_trit_mat` over E at load) and keeps ~4 GB of device copies on the
  GPU.

### Results

All on the M4 Pro (Apple GPU, Metal), headless Chrome 156 (`--headless=new`: WebGPU on the Mac's GPU, 32-lane
subgroups, 10 storage buffers per stage), the machine shared with other agents' jobs.

**Bit identity.**
- `tests/test_hybrid_int.py`'s small model (3 steps) and its d768-F80 model (2 steps), `steps DIR S`: the step lines
  and every state file (79/79, 45/45) equal to the native CPU run's, with device copies dropped at each batch's end,
  kept across batches (`TERN_GPU_RESIDENT=1`), and every kernel on its packed module (`TERN_WEBGPU_PACK=1`).
- next6-l8, a crowd job (full weights, seq 256, batch 1, `etrit=1 mixed=4 dlen=128 ...`): 3 steps, all 437 files of
  the checkpoint byte for byte the native CPU run's (train 3.801708735251913, val 1.5882440515466638, vald
  3.17543575235082, as natively); 16 steps (32 windows), 437/437 the native Metal run's (which equals the CPU's: the
  3-step checkpoints of the two are identical).
- `tests/wasm_gpu_batch.tern` on Metal and on SwiftShader, four modes: the interpreter's output.

**Speed** (next6-l8, the 16-step job; per step at seq 256, batch 1):

| | ms / step | tokens / s |
|---|---:|---:|
| WebAssembly, CPU (Node, 12 GB heap) | runs out of memory | — (PR #209's LoRA job: ~4× native) |
| native, CPU, 2 threads | ~10,000 | ~25 |
| **WebGPU in Chrome, `TERN_GPU_RESIDENT=1`** | **~330** between batch ends; the trainer's own figure 517 tokens/s | **~520-770** |
| native, Metal | ~90 | ~2800 (the trainer's figure) |

So a browser on this GPU trains ~20-30× faster than native CPU training and at ~1/4-1/5 of native Metal. Per step,
the GPU is busy ~300 of the ~330 ms (encoding overlaps it; the transfers are ~1 MB a step once the state is
resident; the first step uploads 3.9 GB, the checkpoint at the end downloads 2.7 GB). Where the GPU time goes
(timestamps per dispatch, `ternGPU.prof`): `immh` 51%, `attn_r` 11%, `attn_s` 5%, `dw_conv` 4.5%, `etrit_row` 4%,
`rule16` / `rule16m` 8%, the rest < 2.5% each.

**What remains** (all on the GPU now; nothing of the step runs on the CPU but the data and the tern code between
batches):
- `immh` at ~1/5 of Metal's matrix units: no matrix units in core WGSL (Chrome's experimental subgroup matrices
  would be the way), and every operand is read from device memory (no shared-memory tiling in the kernel).
- int64 arithmetic is emulated (two u32): `attn_r`, `dw_conv`, the rule and `etrit_row` pay it.
- The first step's upload (3.9 GB through `writeBuffer`, ~0.5 s here) and the checkpoint's download.

### Running it

`scripts/webgpu_train/`: `serve.py` serves a job (the web build, the state, the job's data, the kernels' WGSL from
this checkout, the native checkpoint's hashes) and `index.html` runs it on the browser's GPU and compares the result
file by file; `headless.js` drives it in headless Chrome.

```sh
# the web build (~10 s; take runs/wasm_build.lock first on the shared Mac)
TERN_WASM_HEAP_MB=12288 uv run python -m tern.wasm examples/hybrid_int_train.tern --web -o build/webgpu/hybrid_int_train.js
# a job's data (the crowd tool) and the native reference (Metal; or TERN_DEVICE=cpu)
crowd_llm_tool jobdata data/next-pile2c/train.bin build/job32 32 256 9 data/next-pile2c/valid_chat.bin 256
TERN_DEVICE=gpu hybrid_int_train train build/ref from=runs/next6-l8/step_03973 from_opt=1 data=build/job32 \
    starts=build/job32/starts.npy batch=1 seq=256 tokens=4096 sched=wsd warmup_tokens=0 ckpt_every=16 eval_tokens=256 \
    resume_dir=0 seed=1 etrit=1 mixed=4 dlen=128 dblock=16 mask_id=8 lr=26843
uv run python scripts/webgpu_train/serve.py --build build/webgpu --state runs/next6-l8/step_03973 --job build/job32 \
    --steps 16 --ref build/ref/step_00016 [--host 0.0.0.0]
node scripts/webgpu_train/headless.js http://127.0.0.1:8790/     # or open the URL in Chrome
```

**On another machine** (the RTX 2080 Super under Windows, an M4 Pro): serve from the Mac with `--host 0.0.0.0` and
open `http://MAC_IP:8790/` in Chrome started with
`chrome.exe --unsafely-treat-insecure-origin-as-secure=http://MAC_IP:8790 --user-data-dir=C:\tmp\chrome-webgpu`
(WebGPU and SharedArrayBuffer need a secure context; the flag makes that origin one), then press "run 16 steps". The
page shows the adapter (it needs subgroups of 32: NVIDIA's are), the steady ms per step and tokens/s, the trainer's
lines, and "checkpoint vs native: 437 / 437 files identical". Memory: here the headless Chrome's processes peaked at
~10 GB resident (the WebAssembly heap, the state and the result in its in-memory files, and, on this unified-memory
Mac, the GPU buffers); the device copies are ~4 GB (the first step uploads 3.9 GB), so a GPU with 8 GB holds them.
Chrome 137+ (JSPI).

**In the crowd.** The LLM crowd's volunteer page (`/train-llm`, [crowd_training.md](crowd_training.md) "In a
browser") runs its full-weight jobs this way: one fresh trainer instance per job (one instance running `main` again
runs out of the 12 GB heap by the third job), the round's state kept in memory across rounds, every result checked by
the coordinator's native replay.

## Running the tests

```sh
uv run pytest -q tests/test_wasm.py tests/test_crowd.py   # skip without Emscripten / SIMDe / Node 24+ (wasm.available())
```

On this cloud container the toolchain was Emscripten's release build for 4.0.23 in `/opt/emsdk`, configured by
`/opt/emsdk/em_config` (`LLVM_ROOT`, `BINARYEN_ROOT`, `NODE_JS` = Node 24), and `apt install libsimde-dev`. The browser
test uses Node's playwright with its Chromium.
