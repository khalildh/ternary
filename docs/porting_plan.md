# Porting tern off macOS: audit and plan

The goal: train on rented NVIDIA hardware (GH200: an ARM64 Grace CPU attached to an H100) with tern itself,
instead of a separate PyTorch trainer. That needs one kernel source for both GPU backends, and results
that match the interpreter bit for bit. This page lists what is macOS-specific and what each step costs.
Step 1 is done (see [linux.md](linux.md)).

## Audit: what was macOS-only

| area | macOS-only piece | where | Linux status |
|---|---|---|---|
| codegen | Mach-O assembly: `_` symbol prefix, `@PAGE`/`@PAGEOFF`, `__TEXT,__cstring`-style sections, DWARF sections for dsymutil | tern/compiler.py (≈160 sites) | text rewrite `tern.target.to_elf` (no codegen change); `-g` not yet |
| codegen | calling convention | — | none needed: Apple ARM64 and AAPCS64 differ only for variadic and some small-struct args, and generated code calls no variadic C function. x18 (reserved on Apple) is never used |
| C runtime | Grand Central Dispatch: `dispatch_apply_f`, blocks in `dispatch_apply`, `dispatch_once_f`, semaphores, groups | rt.c, rt_par.c, rt_dp.c, rt_train.c, rt_int.c | pthread shim in tern/rt_platform.h; rt_par.c's blocks rewritten as functions (both platforms) |
| C runtime | `pthread_get_stackaddr_np` / `_stacksize_np` (GC stack scanning, overflow detection) | rt.c, rt_gc.c | `pthread_getattr_np` |
| C runtime | `sysctlbyname("hw.perflevel0.physicalcpu")` | rt.c | `sysconf(_SC_NPROCESSORS_ONLN)` |
| C runtime | `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` | rt_train.c | `CLOCK_MONOTONIC` |
| C runtime | `arc4random*` | rt_std.c | `getrandom` (glibc < 2.36 has no arc4random) |
| C runtime | Accelerate `vvexp` (float `silu`) | rt.c | libm `exp` loop |
| C runtime | `st_mtimespec` | rt_tensor.c | `st_mtim` |
| C runtime | `char` signedness (signed on Apple, unsigned on AArch64 Linux) | everywhere | `-fsigned-char` |
| C runtime | Mach-O symbol name in inline asm (`_rt_call_closure`) | rt_conc.c | `__USER_LABEL_PREFIX__` |
| GPU host | Metal + Foundation, Objective-C with ARC: 3,151 lines | rt_metal.m, rt_gpu_batch.m, rt_gpu_lang.m | replaced by rt_nogpu.c ("a Mac with no GPU"); CUDA host is step 2 |
| GPU kernels | Metal Shading Language: 6,805 lines in tern/metal/*.metal, 6 of the files generated from tern/gpu/*.tern (2,479 lines) by tern/gpuk_msl.py; matmul.metal and twsum.metal hand-written only | tern/metal, tern/gpu | step 2 |
| build | `-framework Accelerate/Metal/Foundation`, `.m` runtimes, `dsymutil` | tern/compiler.py | target-dependent (tern/target.py) |
| FFI | default library libSystem; `extern framework` | tern/ffi.py | libc + libm on Linux (framework: macOS only) |
| tests | gate `platform.machine() == "arm64" and platform.system() == "Darwin"` in 62 files | tests/ | `tern.target.RUNS_COMPILED` / `tern.target.METAL` |

Some things were already portable: the NEON kernels (`arm_neon.h`), the hand-scheduled NEON matvec
kernel the compiler emits, the GC (mmap), tasks and channels (pthreads), the signal-based
stack-overflow report (sigaltstack), and every Python part (the interpreter, checker and MLX-free
references).

## Plan and cost

Effort is in agent-days: one agent working, including the time to verify the work.

### 1. Linux ARM64 runtime, no GPU (done)

What changed: tern/target.py (toolchain, Mach-O→ELF), tern/rt_platform.h, tern/rt_nogpu.c, small edits
to 9 runtime files, and the test gates. It was tested on an x86-64 Linux host under qemu-user
(aarch64-linux-gnu sysroot via binfmt); see [linux.md](linux.md) for the suite's results.
Still to do:

- **Check on a Mac** that the macOS build is unchanged. The edits are platform-neutral or guarded by
  `#ifdef __APPLE__`, but the macOS build was not compiled here (no SDK). This is about 1 hour:
  `scripts/check.py` on the Mac.
- **Run natively** on real ARM64 Linux (a Graviton or a GH200 Grace core) for timing and for any
  flakiness that qemu hides (memory ordering in the GCD shim and the GC). About 0.5 day.
- **Pool the threads.** The GCD shim's `dispatch_apply_f` creates threads on every call (about
  20–50 µs each), while GCD reuses its workers. Results are the same. Only small kernels just above
  `TERN_PAR_MIN` get slower. A persistent pool takes about 0.5 day.
- **Default thread count:** online CPUs, versus macOS's performance cores. For a 72-core Grace, add a
  cap or NUMA awareness when benchmarking.
- **`-g` on Linux:** emit ELF `.debug_line` (about 0.5 day).
- **Deduplicate** rt_nogpu.c's copy of rt_metal.m's CPU matmul / matmul_t, once a Mac can verify the
  refactor (about 0.25 day).

**Found while testing:** the integer hybrid model's programs (examples/hybrid_int_model.tern and
hybrid_int_decode.tern, which the chat backend, SAE dumps and GRPO run) launch their own `gpu kernel`s
even on the CPU path. So on Linux they need a GPU backend, and their tests skip for now. A cheap
intermediate (about 1–1.5 days) is gpuk_c.py: gpu kernels compiled to C that runs threadgroups on CPU
cores. That needs barriers between the threads of a group (fibers, or one OS thread per lane) and
simd ops over 32 lanes. It would run these programs on any Linux box and give a third
implementation to check CUDA against.

### 2. NVIDIA backend: PTX + the CUDA driver API (estimate: 5–8 agent-days)

tern drives the GPU the way it drives the CPU. It emits the kernels itself, as PTX (NVIDIA's
documented virtual ISA, the analogue of the ARM64 assembly compiler.py writes), and calls the
driver API (`libcuda.so.1`, about 20 functions: the analogue of the Metal API). The driver
compiles PTX to the GPU's machine code at load time. No CUDA C++, nvcc or NVRTC is involved.
The contract between the parts is in [cuda.md](cuda.md).

- **2a. `gpu kernel`s (done, verified in the simulator; not yet run on a real GPU).** This has four parts. tern/gpuk_ptx.py emits PTX from the
  checked kernel AST. tern/ptxsim.py is a PTX simulator written from the ISA's definitions: the
  test oracle without an NVIDIA GPU, checked against gpuk_sim.py. tern/rt_cuda.c is the launch
  through the driver API. tests/fake_cuda is a stand-in `libcuda` that runs launches in the
  simulator, so compiled programs are tested end to end. `ptxas -arch=sm_90` (from NVIDIA's pip
  wheel) checks every module. The matrices use ordinary instructions and warp shuffles for now.
  Status: ptxas accepts the PTX of all 26 gpu kernel programs in the repo. In the simulator, the
  PTX output equals the interpreter's on tests/gpu_kernels.tern, tests/gpu_ptx_paths.tern and the
  six tern/gpu kernel drivers. Compiled programs match through the fake driver too.
  `TERN_REAL_CUDA=1 pytest tests/test_gpu_ptx.py` on an NVIDIA machine is the first check on
  hardware. Not optimized yet: local and matrix arrays live in `.local`, loops aren't unrolled, and
  each launch copies its buffers in and out.
- **2b. The runtime's GPU builtins.** These are rt_metal.m's matmul / tmm / imma / attention / head
  host functions and the GPU batches. They run kernels from tern/gpu/*.tern, which gpuk_ptx
  compiles, plus matmul.metal and twsum.metal, which get rewritten in tern first. About 2–3 days.
  The 3,151 lines of Objective-C are the template. Buffers over the GC heap: on GH200 the GPU
  reads coherent host memory, so cuMemHostRegister the mmap'd heap instead of copying.
- **2c. Tensor cores.** The `mat_*` intrinsics (Apple's 8×8 simdgroup matrices) map onto
  `mma.sync` m16n8k16 f16 or m16n8k32 s8 tiles. Their sums are exact integers under the existing
  bound checks, so results stay bit-identical. This merges into step 3's tuning.

### 3. Trainer on CUDA (estimate: 2–4 agent-days plus rented time)

- Run examples/train_int_tensor.tern / int_tensor_trainer.tern with TERN_DEVICE=gpu on CUDA. Compare
  checkpoints bit for bit with the current Mac run's (docs/reproducibility.md: the trainer is
  bit-identical across CPU, GPU, threads and splits, so any difference is a bug). About 1 day,
  on top of step 2's tests.
- Speed test on a rented GH200, about 1 day. A 20–100× speedup needs the H100's int8 tensor
  cores (`mma.sync` s8, or cuBLASLt int8 GEMM). The Apple-tuned tile sizes and the half-precision
  tricks won't carry over. Tuning is 1–2 days of the estimate.

### 4. Later: x86-64 or portable C host code (estimate: 5–10 agent-days)

The code generator emits ARM64 directly: registers, NEON, and the hand-scheduled matvec kernel.
There are two options. An x86-64 backend is the larger codegen job and needs AVX2 versions of the
NEON runtime kernels. A portable-C backend (emit C, then let clang compile it) is slower but runs
anywhere, Windows included. The NEON intrinsics in the runtime need scalar or SIMDe fallbacks
either way.

## Risks

- **Bit-exactness on CUDA.** Metal's and CUDA's float32 sqrt/division are both IEEE when fast math
  is off, but this must be checked. The integer kernels have no such risk.
- **Memory model.** Apple GPUs share memory with the CPU. On GH200 the H100 can address host
  memory coherently, but slower than its HBM. Copying the hot tensors to HBM is a step 3
  optimization.
- **Stop-the-world with many threads.** Under qemu with oversubscribed cores, the 40-thread GC-stress test
  (tests/test_concurrency.py) went from 102 s alone to about 1,200 s with four copies running at once.
  The results were still correct. The collector waits for safepoints by spinning on `sched_yield` /
  `usleep`, so measure this on real many-core hardware: a 72-core Grace node.
- **qemu-only testing so far.** qemu-user models memory ordering strongly, so races in the
  pthread shim or the GC could stay hidden until run on real hardware.
