# gpu kernels on NVIDIA: PTX and the CUDA driver API

**Status: provisional** — first run on a real NVIDIA GPU 2026-10-21 (RTX 2080 SUPER, sm_75, driver 572.16, WSL2 / Ubuntu 24.04, `TERN_PTX_ARCH=sm_75`): `ptxas -arch=sm_75` accepts all six kernel modules, 7 of the 8 `tests/test_gpu_ptx.py` real-GPU programs match the interpreter, and `examples/hybrid_int_train.tern` trains with `TERN_DEVICE=gpu` producing **the CPU path's losses bit for bit** over 100 steps (d192 L4 V8192, 944 tok/s vs 597 on the CPU). One divergence remains: `paths` (`tests/gpu_shift_add_repro.tern`). Earlier, checked without one. Checked without one (x86-64 Linux, 2026-10-19): `ptxas` 12.9 (from the `nvidia-cuda-nvcc-cu12` wheel) accepts the PTX of every gpu kernel program for sm_90, and the ptxsim and fake-driver tests pass (`tests/test_gpuk_ptx_emit.py`, `test_gpu_ptx.py`, `test_ptxsim.py`: 225 passed, 8 skipped for want of a GPU). Whether a real driver and GPU give the same bits is untested. See [research_status.md](research_status.md).

Step 2 of [porting_plan.md](porting_plan.md). On Linux, tern compiles `gpu kernel`s (docs/LANGUAGE.md §32,
tern/gpuk.py) to **PTX** (NVIDIA's documented virtual ISA) and launches them through the **CUDA driver API**
(`libcuda.so.1`, loaded with dlopen at the first launch). There is no CUDA C++, no nvcc and no NVRTC. The
interpreter's simulation (tern/gpuk_sim.py) still defines the semantics, and PTX must produce the same
results, as the Metal kernels do.

This page is the contract between the parts:

| part | file | what it does |
|---|---|---|
| emitter | tern/gpuk_ptx.py | checked gpu kernel program → PTX text |
| simulator | tern/ptxsim.py | runs PTX (the subset below) on the CPU, from the PTX ISA's definitions; the test oracle while no NVIDIA GPU is at hand |
| host runtime | tern/rt_cuda.c | `rt_gpuk_launch` / `rt_gpu_available` on Linux, through the driver API |
| test driver | tests/fake_cuda/fake_cuda.c | a `libcuda.so.1` stand-in that runs each launch through tern/ptxsim.py |

## Speed on NVIDIA (sm_75, 2026-10-21)

RTX 2080 SUPER, WSL2 / Ubuntu 24.04, `examples/hybrid_int_train.tern`, d192 L4 H4 F40 V8192,
batch 8 x seq 256, 100 steps, random tokens. Every figure below keeps the CPU path's losses bit
for bit.

| | tok/s |
|---|---|
| `TERN_DEVICE=cpu` | ~600 |
| GPU, a launch at a time | ~940 |
| GPU, batched (buffers stay on the device within a batch) | ~4000-6000 |

**Read those with the spread in mind.** Repeats of identical code range 4189-7407 tok/s, so a
single run says little and an unpaired comparison cannot see a 20 % effect. Measure A against B
interleaved. (An early single run of 6099 was quoted in the commit message of the batching change
as if it were the steady state; it is the top of the range, not the middle.)

Where a step goes, from `TERN_GPU_LOG=1` (which prints per batch: buffers resident, MB resident,
the wait on `CtxSynchronize`, and the download):

    buffers resident 190, resident 264.1 MB, wait 0.6 ms, download 264.1 MB in 88.5 ms

0.6 ms of kernel execution against 88.5 ms of copying back, plus the matching upload. **The
kernels are not the cost; the transfers are.** Two consequences:

- `mma.sync` / tensor cores ("step 3" above) would optimise the 0.6 ms. Not worth doing at this
  size, whatever the GEMM looks like in isolation.
- The device allocation pool (`TERN_GPU_POOL_MB`, default 1024) is worth ~19 %, because
  `cuMemFree` synchronises the device and a step frees ~190 buffers.

Larger shapes, vocab 32768, batch 4 x seq 256, codeq 45, 40 steps:

| | GPU | CPU |
|---|---|---|
| d384 L6 H6 F60 | 1429 tok/s | 177 tok/s |
| d768 L12 H8 F80 | 373 tok/s | (over 1500 s) |

Peak device memory at d768 L12 was 1062 MiB of 8192, so 8 GB is not the constraint at seq 256.

### Why buffers are not kept on the device across batches

Tempting -- it would remove the download and the upload both -- and unsafe. tern/rt_gc.c reuses
an object's address after a sweep, and the trainer makes a fresh tensor every step
(`tensor_of(TI)`, examples/hybrid_int_train.tern), so a cached range is very likely handed to a
different live tensor next step: the kernel would read the previous step's bytes and the flush
would write them back over the new ones, silently. The `tbuf_t` version cannot detect it either
(a fresh buffer is zeroed, so its version is 0, and the `tbuf_t` is a separate allocation that is
also recycled), and nothing in the runtime reports a host write to the GPU layer. Metal needs no
such mechanism because it never copies at all: unified memory and persistent
`newBufferWithBytesNoCopy` windows over the GC heap (rt_metal.m), so `rt_batch_out` /
`rt_batch_writes` there track *when* queued work has run, not *where* the bytes are.

What is left to try, none of it needing a coherence mechanism: a dirty sub-range per resident
entry instead of one sticky bit over a merged group; `cuMemcpyHtoDAsync` / `DtoHAsync` on a
stream over pinned memory (`rt_gc_heap()` already exposes the heap for exactly this, as
rt_metal.m uses it); and putting several steps inside one batch.

## A ptxas miscompilation of shr.s64 next to shl (fixed in CUDA 13.3)

From -O1 up, ptxas rewrites `add.s64(shr.s64(x, k), shl.b64(x, 64 - k))` into a 64-bit rotate left by
64 - k. That is right for `shr.u64` -- the operands share no bits, so `+` is `|` and the pair is a
rotate -- and wrong for `shr.s64`, whose replicated sign bits the rotate drops, leaving the result 2
too high for every x < 0. The two spellings assemble to byte-identical SASS, so the `.s` is simply
ignored. Triggers on `add` and `sub`, not on `or` or `xor`; needs the amounts to constant-fold and sum
to 64; 64-bit only (the 32-bit form is a correct `LEA.HI.SX32`).

| ptxas | k_add |
|---|---|
| 12.0, 12.9, 13.2.86 | rotate (wrong) |
| 13.3.73, 13.4.92 | correct |

So it is fixed upstream, and there is nothing to report to NVIDIA. It still matters here because
nothing in this backend runs ptxas: tern/rt_cuda.c loads PTX with `cuModuleLoadData`, so the compiler
is the **driver's** JIT, which ships with the driver and not with any toolkit installed beside it.
Driver 572.16 (a 12.8-era JIT) miscompiles it on hardware. A driver from the 13.3 generation or later
is the real fix; until then tern/gpuk_ptx.py's `shift` emits a no-op `and.b64 r, r, -1` after every
64-bit arithmetic right shift, which costs nothing (the repro kernel is 16 SASS instructions with and
without it) but works by perturbing pass ordering rather than semantically.

## Known divergence on real hardware (sm_75, 2026-10-21)

`tests/gpu_shift_add_repro.tern` (reduced from `tests/gpu_ptx_paths.tern`'s `conv` kernel, `out[o + 13]`):

```
out[i * 4]     = bit_shr(x, -1)                     # -1 for x < 0, on every executor
out[i * 4 + 3] = bit_shr(x, -1) + bit_shl(x, int32(65)) + select(bit_not(uint64(x)) == 0, 1, 0)
```

Stored on its own the shift is right everywhere. Summed, a real GPU's total is **+2** off whenever
`bit_shr(x, -1)` is -1 (it contributes +1, as a logical shift would), for every x < 0 and no other
delta. The interpreter and tern/ptxsim.py agree with each other on the same PTX text, and the emitted
PTX reads correctly (`shr.s64` -> `add.s64` -> `add.s64` -> `st.global.s64`), so this is the emitter or
ptxas disagreeing about something the PTX does not guarantee, not a shift-amount or signedness bug in
gpuk_ptx.shift (which masks the amount with width - 1 as it should). Suspect: registers reused across
statement boundaries (`%r27` in the dump) against ptxas's liveness assumptions. Not yet root-caused.
It does not reach the trainer: the six production kernel modules all match, and a 100-step
hybrid_int_train run is bit-identical between TERN_DEVICE=gpu and cpu.

Not in this round: `gpu parallel for` on CUDA (it runs on CPU cores, as it does now on Linux), the
runtime's own GPU builtins (rt_metal.m's matmul / tmm / imma / attention / head and the GPU batches:
they stay "no GPU" on Linux), and tensor cores (the matrices use ordinary instructions; using
`mma.sync` is step 3).

## PTX module

- Header: `.version 7.8`, `.target sm_90`, `.address_size 64`. CUDA 12.0+ drivers accept 7.8.
  `ptxas -arch=sm_90 file.ptx` must accept every module the emitter writes.
- `gpuk_ptx.source(prog, prefix="")` returns the module text for a checked program (`gpuk.check`).
  It holds every gpu fn and kernel, with the same signature as `gpuk_msl.source`. Kernels are
  `.visible .entry` named `prefix + gpuk_msl.ident(name)`. gpu fns may be `.func`, or inlined.
- **Kernel parameters**, one PTX parameter per tern parameter, in order:
  - a `buf[...]` is `.param .u64`: the global-memory address of element 0 of a contiguous array
    (a generic address that `cvta.to.global` accepts; the fake driver's pointers are host addresses);
  - the scalars `int64` / `uint64` / `int32` / `uint32` / `float32` are `.param .s64` / `.u64` /
    `.s32` / `.u32` / `.f32`. The host passes a float32 already rounded from the float.
  - There are no structs, unlike MSL's packed scalar runs.
- **Threadgroup:** the kernel's `group (tx, ty, tz)` is the CUDA block: emit `.reqntid tx, ty, tz`.
  `launch(k, groups)` is the grid: groups per axis (`group_id` = `%ctaid`, `local_id` = `%tid`,
  `global_id` = `%ctaid * %ntid + %tid`, `grid_groups` = `%nctaid`, `group_size` = `%ntid`).
- **SIMD groups are warps** (32 lanes on both). `local_index` is the linear thread index in the block,
  x fastest: `tid.x + tid.y*ntid.x + tid.z*ntid.x*ntid.y`. `simd_id = local_index / 32`, and
  `lane_id = local_index % 32` (= `%laneid`). Metal numbers simdgroup lanes the same way.
- Threadgroup memory is static `.shared` arrays. Local arrays are `.local`, or registers when
  every index is constant.

## The PTX subset

The emitter writes only these instructions, and the simulator implements at least these. Each one
must follow the PTX ISA (version 7.8) definition, including widths, wrapping, saturation and
rounding modifiers, and the result for a zero divisor where the ISA defines one. Anything else
is an error in the simulator, not a guess.

- **State spaces and moves:** `.reg` (`.b8`/`.b16`/`.b32`/`.b64`/`.s*`/`.u*`/`.f16`/`.f32`/`.pred`),
  `.param`, `.global`, `.shared`, `.local`; `ld`, `st` (`.param` / `.global` / `.shared` / `.local`, any
  scalar type; `.v2`/`.v4` optional); `mov` (registers, immediates, special registers `%tid`, `%ntid`,
  `%ctaid`, `%nctaid`, `%laneid`, `%warpid`, the address of a `.shared` / `.local` / `.global` variable);
  `cvta`, `cvta.to`.
- **Integers** (`.s16 .u16 .s32 .u32 .s64 .u64`, and `.b*` where the ISA allows): `add`, `sub`,
  `mul.lo`, `mul.hi`, `mul.wide`, `mad.lo`, `div`, `rem`, `neg`, `abs`, `min`, `max`, `and`, `or`,
  `xor`, `not`, `shl`, `shr`, `clz`, `popc`, `brev`, `bfe`, `bfi`, `prmt`, `cnot`.
- **Floats** (`.f32`; `.f16` only for `cvt` / `ld` / `st`): `add.rn`, `sub.rn`, `mul.rn`, `div.rn`,
  `sqrt.rn`, `neg`, `abs`, `min`, `max`, `fma.rn` (only where the tern program asks for a fused
  operation: never by contraction), `testp`.
- **Conversions:** `cvt` between every pair of integer and float types, with the rounding (`.rn`,
  `.rz`, `.rni`, `.rzi`, `.rmi`, `.rpi`) and `.sat` modifiers.
- **Comparisons and selection:** `setp` (`eq ne lt le gt ge lo ls hi hs`, and the float ordered /
  unordered forms) with `.and` / `.or` / `.xor` predicate combining, `selp`, `slct`, and the predicate
  logic `and.pred` / `or.pred` / `xor.pred` / `not.pred`.
- **Control:** `@p` / `@!p` guards on any instruction, `bra` (`.uni` optional), `call` / `ret` (for
  `.func`), `exit`, `trap` (a fault: `gpu_fail` emits it, so a broken precondition fails the launch). Branches may
  diverge inside a warp. The simulator runs each thread's control
  flow on its own and reconverges as the ISA allows (independent thread scheduling, sm_70+).
- **Collectives:** `bar.sync 0` / `barrier.sync 0` (the whole block), `bar.warp.sync membermask`,
  `shfl.sync.{bfly,idx,up,down}.b32` (with membermask, clamp and the predicate output), and
  `vote.sync.{all,any,uni,ballot}`. A 64-bit shuffle is two `.b32` ones. A collective must name
  in its membermask exactly the lanes that execute it; anything else is an error in the simulator.
- **Atomics:** `atom.{global,shared}.{add,and,or,xor,min,max,exch,cas,inc,dec}` on `.u32` / `.s32`
  (`.u64` / `.s64` for add / exch / cas), `red.{global,shared}.*`, and `ld.relaxed` / `st.relaxed` /
  `fence` / `membar` as the emitter needs them.

## Running PTX in the simulator

```python
from tern import ptxsim
ptxsim.run(ptx_text, entry, grid=(gx, gy, gz), block=(tx, ty, tz), params=[...])
```

Each item of `params` matches one PTX parameter of the entry. A buffer is a numpy array, which the
simulator updates in place. A scalar is a Python int, or a float for `.f32`. The simulator gives
each buffer an address and passes it as the `.u64`. Out-of-range accesses, unaligned accesses,
unsupported instructions and collective misuse raise `ptxsim.PtxError` with the instruction and
thread.

Command line (used by the fake driver): `python -m tern.ptxsim run DIR`. DIR holds `module.ptx` and
`launch.json`:

```json
{"entry": "tk_scale", "grid": [4, 1, 1], "block": [256, 1, 1],
 "params": [{"kind": "buf", "file": "p0.bin"}, {"kind": "s64", "value": -3}, {"kind": "f32", "value": 0.5}]}
```

A buffer parameter may also carry `"offset": N`. Parameters that name the same file are views of
one array, starting at their offsets, so they alias as on the GPU: the fake driver writes one file
per device allocation. The buffers are raw little-endian bytes. The simulator overwrites each `p*.bin` with its contents
after the launch. It exits 0 on success, or 1 with the error message on stderr.

Notes from the implementation (tern/ptxsim/, tests/fake_cuda):

- **launch.json.** Scalar kinds are `s64`, `u64`, `s32`, `u32` and `f32`. An `f32` value is
  written as the exact float32 value (`%.17g`), and may be `NaN`, `Infinity` or `-Infinity`
  (Python's json accepts these). Buffer files are `p<i>.bin`, where `i` is the parameter's
  index, so the scalars leave gaps. The simulator rewrites each file with exactly its original
  byte count.
- **PTX validity.** `atom.add.s64` isn't valid PTX, so use `.u64`. `ld.param` of a call's return
  value can't be predicated.
- **Partial warps.** In a block whose size isn't a multiple of 32, a collective in the last warp
  names only the lanes that exist, never `0xffffffff`.
- **`bar.sync` (`.aligned`).** Every thread of a block must reach it at the same instruction. A
  barrier reachable from several sites is `barrier.sync`.
- **Errors in the simulator** (`PtxError`) for behaviour the ISA leaves undefined: an integer
  div/rem by zero, `div.s` of MIN / -1, a shuffle reading a lane outside the membermask, a
  membermask naming exited or nonexistent lanes, an out-of-bounds or unaligned access, and
  deadlocks. Shared memory and registers start as 0xA5 bytes, so reading uninitialized memory
  shows up as a mismatch.
- **Not supported:** the `.rz` / `.rm` / `.rp` roundings on add/sub/mul/fma, approximate
  div/sqrt/rcp, f16 arithmetic, recursion, indirect calls, `bar.sync` with a thread count. The
  emitter needs none of these.

## Host runtime (tern/rt_cuda.c)

- **Loading the driver.** It dlopens `$TERN_LIBCUDA`, or `libcuda.so.1` if that's unset, at the
  first `rt_gpu_available()` or `rt_gpuk_launch` call. It resolves the driver API entry points
  it uses itself (cuInit, cuDeviceGet, cuDevicePrimaryCtxRetain, cuCtxSetCurrent,
  cuModuleLoadData, cuModuleGetFunction, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyHtoD_v2,
  cuMemcpyDtoH_v2, cuLaunchKernel, cuCtxSynchronize, cuGetErrorString), so it builds without
  CUDA headers. Four more are optional, resolved but not required: cuEventCreate, cuEventRecord,
  cuEventSynchronize and cuEventElapsedTime, for `TERN_GPU_BATCH_PROF` below. A driver without
  them loads as before and prints that it is not profiling. With no driver, both functions behave as rt_nogpu.c's do now:
  `rt_gpu_available` returns 0, and a launch reports
  `launch NAME: no CUDA device (gpu kernels need the GPU)`.
- **The launch.** `rt_gpuk_launch(src, mname, sig, argv, groups, groups_list)` takes the same
  arguments as tern/rt_gpu_lang.m's, with `src` now the PTX module text. It does the same argument
  checks with the same messages: groups shape, contiguous buffers, and scalar ranges per signature
  code. It loads each distinct module once and caches functions per name. A buffer is copied to a
  device allocation before the launch and back after it (every buffer may be written). Buffers whose host
  bytes overlap (a tensor passed twice, views of one tensor) share one allocation over the union of their ranges. Scalars go
  as their PTX types. `cuLaunchKernel` takes the grid g[0..2] and the block from `sig`.
  Errors are reported as `launch NAME: the GPU command failed: <cuGetErrorString>`.
- **The profile.** `TERN_GPU_BATCH_PROF=1` prints the GPU time per gpu kernel at exit, `=2` per kernel and
  grid as `NAME[gxxgyxgz]`, `=3` also the source lines of the three innermost tern call sites, as
  `attn_v[1x8x4]@3703<3656<3595`. The keys are tern/rt_gpu_batch.m's, so a CUDA table and a Metal one can be
  read side by side. The call sites are bare line numbers: rt_pos_line returns the position's line and drops
  the file index packed in its col_file, as the Metal path does, so in a program spanning several modules a
  number has to be matched to the right file by hand -- the three above are examples/hybrid_int_model.tern's,
  not the kernels file's. A pair of CUDA events brackets each `cuLaunchKernel`, so the figure is the kernel's
  own GPU time and not the host's enqueue time: inside a batch nothing waits, which is why `TERN_GPU_LOG`'s
  per-launch microseconds are not kernel times there. Two things the table is not. Reading the event pair
  makes the host wait for the kernel, so a batch is serialized and **the column sums to more than an
  unprofiled run's wall clock** (Metal's `=1`, one op per command buffer, distorts the same way). And the
  bytes behind the GB / GB/s columns are the host ranges of the launch's distinct buffers, so they are traffic
  only for a kernel that reads and writes each buffer once: `embed`, which touches a few rows of a
  full-vocabulary E, reports a rate above the card's bandwidth. It is a scale for dense kernels such as
  `dsoft`, not a hardware figure. Profiling changes no integer: over a 3-step d192 run, 162 of 163 checkpoint
  arrays are bit-identical with it on and off, and the one that differs is `state.npy`, in its
  elapsed-nanoseconds field alone.
- **Linking.** tern/compiler.py links rt_cuda.c on Linux, and rt_nogpu.c no longer defines those two
  functions. On Linux, compiled code passes `gpuk_ptx.source(prog, prefix="tk_")` as the module.

## Tests (tests/test_gpu_ptx.py)

1. **ptxas** accepts the PTX of every gpu kernel program in the repo: tern/gpu/*.tern,
   tests/gpu_*.tern, examples/*.tern with gpu kernels, and the docs examples. Skipped without `ptxas`.
2. **Simulator vs interpreter.** tests/gpu_kernels.tern (and the other gpu test programs) run in
   ptxsim give exactly the interpreter's output (gpuk_sim). The harness drives the launches from
   the interpreter.
3. **End to end.** A compiled program with `TERN_LIBCUDA` pointing at the built fake driver
   (tests/fake_cuda) prints the same output as the interpreter.
4. **On a real GPU** (skipped without one), the same programs run with the real `libcuda.so.1`.

## A page-locked GC heap (tern/rt_pinheap.c)

The backend is transfer-bound, so the host side of a copy matters. Measured here with a standalone
probe (an RTX 2080 SUPER on WSL2; one 256 MB buffer, best of five, `cuMemcpyHtoD_v2` /
`cuMemcpyDtoH_v2` with a synchronise around each):

| host memory | bulk HtoD | bulk DtoH | in 1.4 MB pieces, HtoD | DtoH |
|---|---:|---:|---:|---:|
| the GC heap, before | 7.31 GB/s | 6.68 GB/s | 4.95 GB/s | 4.60 GB/s |
| `malloc` | 7.57 GB/s | 7.21 GB/s | | |
| `cuMemHostAlloc` | 12.43 GB/s | 10.20 GB/s | 7.86 GB/s | 6.80 GB/s |
| **the GC heap, after** | **12.61 GB/s** | **10.33 GB/s** | **8.01 GB/s** | **7.22 GB/s** |

So 1.7x on a bulk copy and 1.45x in the ~1.4 MB pieces a training step actually moves: the heap
now copies at the speed of driver-allocated page-locked memory, which is the ceiling. (Those runs
shared the machine with a training job, so the absolute figures are a little low; the four host
memories are measured interleaved in one process, so comparing them is sound.) Every tensor a
kernel reads is in the GC heap, so what was needed is for the heap's pages to *be* page-locked.

**Locking the existing heap does not work, and is not an omission.** The heap is one 64 GB
reserved mapping that is mostly never committed. `cuMemHostRegister` over the whole of it fails
with out of memory; over 2 MB chunks of it, the registration appears to succeed and the driver
then rejects copies elsewhere in the same mapping with "invalid argument", because a partially
registered VMA is left inconsistent (`tests/gpu_batch_check.tern` catches it). Staging through a
`cuMemAllocHost` bounce buffer is not a way round either: a 12 GB/s DMA behind a 10 GB/s memcpy is
~5.5 GB/s, worse than the 7 GB/s pageable path.

**So the pages come from the driver already locked.** tern/rt_gc.c grew a second heap region: an
arena it asks for through the optional hook `rt_gc_pin_hook`, which this file installs (a
constructor, as tern/rt_nogpu.c installs `rt_matvec_hook`) and backs with `cuMemHostAlloc`. The
collector then prefers the arena for *atomic* (pointer-free) allocations, which is what a tensor's
payload is, and leaves pointer-bearing objects, which no kernel ever sees, in the reserved range.
rt_gc.c itself never mentions CUDA; without this file, or on macOS, the hook is null and the
collector is exactly what it was. The driver is dlopened here as everywhere else, so nothing links
against libcuda.

Policy, and why:

- **One arena, bounded** (`TERN_GPU_PIN_MB`, default 512 MB, 0 turns it off). Page-locked memory is
  committed by construction, so a 64 GB reservation of it is not possible; and it is slow to
  allocate -- measured on this machine, roughly linear at ~1 GB/s: 73 ms for 64 MB, 243 ms for
  256 MB, 790 ms for 1 GB, 2.35 s for 2 GB (4 GB is the largest that succeeded), plus ~100 ms per
  GB to zero it. So it must happen once, not per growth step.
- **Asked for late**: at the first atomic allocation after the heap passes 8 MB. A program that
  allocates almost nothing, or only pointer structures, never pays for an arena; and by then a
  program that picks its device at run time (examples/hybrid_int_train.tern sets `TERN_DEVICE`)
  has picked, so the hook's `TERN_DEVICE` test sees the right answer. The cost is that the first
  8 MB of the heap stays pageable.
- **Overflow is not an error.** What does not fit in the arena is allocated in the reserved range
  and copies at the speed it did before. The integer hybrid at d192 L4 V8192 (batch 8 x seq 256)
  has a heap high-water of 395 MB, so 512 MB covers it; a larger model wants a larger
  `TERN_GPU_PIN_MB`, at the price of that much memory locked for the run. On a small machine that
  price, not the allocation time, is the real constraint.

`TERN_GC_STATS=1` reports how much of the arena the run used.
