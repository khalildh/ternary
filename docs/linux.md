# tern on Linux (ARM64, x86-64)

The compiler and runtime also target **Linux on AArch64** (glibc) and **Linux on x86-64** (see
[x86-64](#x86-64) below), as well as macOS on Apple Silicon. On Linux there is no GPU backend yet:
everything runs on the CPU (NEON and multicore kernels as on a Mac). This is step 1 of the port plan in
[porting_plan.md](porting_plan.md).

## Running

Natively, on an ARM64 Linux machine (Graviton, Ampere, Grace / GH200, a Raspberry Pi 4/5, an ARM64 VM
or container on a Mac), with `clang` (and `lld` for cross-linking only):

```sh
uv run python -m tern.compiler prog.tern --run
uv run pytest -q tests
```

Cross-compiling on an x86-64 Linux host works too. tern/target.py sees the host isn't ARM64 and calls
`clang --target=aarch64-linux-gnu -fuse-ld=lld`. To run the result you need qemu-user and an AArch64
sysroot:

```sh
apt-get install qemu-user gcc-aarch64-linux-gnu libc6-dev-arm64-cross lld clang
```

Then register qemu with binfmt_misc so AArch64 executables run directly, which is how the tests start
them. The handler has to find the AArch64 dynamic loader, so either set
`QEMU_LD_PREFIX=/usr/aarch64-linux-gnu` in the environment, or register a small wrapper that sets it.
The tests check for `/proc/sys/fs/binfmt_misc/qemu-aarch64` (tern/target.py `RUNS_COMPILED`).
Under qemu, programs run about 5–20 times slower. That's fine for correctness, but not for timing.

Settings (tern/target.py):

| variable | effect |
|---|---|
| `TERN_TARGET_OS=linux\|darwin` | target platform (default: the host's) |
| `TERN_CC` | C compiler / assembler / linker driver (default `clang`) |

## What differs from macOS

- **Assembly.** The code generator still writes Apple's Mach-O dialect. `tern.target.to_elf` rewrites
  it as text into GNU-as ELF: it drops the leading `_` on C symbols, turns `sym@PAGE` /
  `sym@PAGEOFF` into `sym` / `:lo12:sym`, and maps the Mach-O sections to ELF ones. It also splits an
  `add` / `sub` of an immediate wider than 12 bits (`sub sp, sp, #4432` in a large frame) into a
  shifted and an unshifted instruction: LLVM 18's ELF assembler rejects the wide form. Otherwise the
  instructions don't change: compiled code only calls non-variadic C functions, so Apple's ARM64 ABI
  and AAPCS64 agree on every call it makes. `-S` prints the target's dialect.
- **C runtime.** `tern/rt_platform.h` holds the OS-specific services. On Linux it provides the
  subset of Grand Central Dispatch that the runtime uses (`dispatch_apply_f`, `dispatch_once_f`,
  semaphores, groups), built on pthreads. It also has thread stack bounds (`pthread_getattr_np`),
  the default thread count (online CPUs, where macOS uses performance cores), monotonic time,
  and OS randomness (`getrandom`, standing in for `arc4random`). The runtime is built with
  `-fsigned-char`, because `char` is signed on Apple ARM64 and unsigned on Linux AArch64. `silu`
  calls libm `exp` in a loop instead of Accelerate's `vvexp`.
- **No Metal.** The three Objective-C runtimes (`rt_metal.m`, `rt_gpu_batch.m`, `rt_gpu_lang.m`)
  are replaced by `tern/rt_nogpu.c`. It behaves like a Mac with no usable GPU: routed builtins and
  `TERN_DEVICE=auto` run on the CPU, GPU batches never open, `gpu parallel for` runs on CPU cores, and
  `TERN_DEVICE=gpu` matmuls and `gpu_batch` defers report that there's no Metal device. `gpu kernel`
  launches go through `tern/rt_cuda.c` instead: PTX through the CUDA driver API, loaded with dlopen
  (`libcuda.so.1`, or `TERN_LIBCUDA`), on an NVIDIA GPU when a driver is present, and
  `launch NAME: no CUDA device` otherwise ([cuda.md](cuda.md); tests/test_cuda_host.py runs them against a
  fake driver, tests/fake_cuda). The interpreter still simulates gpu kernels (tern/gpuk_sim.py).
- **FFI.** An `extern fn` without a library resolves against the C library and libm (the
  program links `-lm`). On macOS it resolves against libSystem. `extern framework` is macOS-only.
- **Not yet:** `tern.compiler -g`, since the DWARF line table is written for `dsymutil`. Runtime
  error positions still work, because they come from the program's own pc table, not DWARF.

## x86-64

On an x86-64 Linux host, compiled programs are native x86-64 executables (`TERN_TARGET_ARCH=x86_64|arm64`
overrides the default, the host's architecture). Needs `clang` and SIMDe (`apt-get install clang
libsimde-dev`); the CPU needs SSE4.1 (any x86-64 since 2008).

There is no second code generator. The compilers (tern/compiler.py and the self-hosted tern/tc) write
ARM64 assembly as everywhere else, and **tern/x86.py translates it**, instruction by instruction, into
x86-64 assembly (GNU as, AT&T syntax, ELF): a static binary translation of the compilers' own output.
`-S` prints the translation.

- **Registers.** x0-x5 live in the SysV argument registers (rdi, rsi, rdx, rcx, r8, r9), so calls into
  the C runtime need no shuffling; x9 in r10; the callee-saved x19-x23 in rbx, r12-r15; x29 in rbp; sp in
  rsp; d0-d7 in xmm0-xmm7. The other registers the code uses (x6, x7, x10, x15, x24-x28) live in a
  per-thread array (`tern_xr`, tern/rt_x86.c), addressed `%fs`-relative. C never touches it, so they keep
  their ARM meaning, and the collector scans each thread's array like its registers. rax, r11 and xmm15
  are the translation's scratch registers.
- **Calls and frames.** `bl` is `call`. The frame record `stp x29, x30, [sp, #-N]!` is rebuilt so that
  [fp] is the caller's fp and [fp + 8] the return address, as on ARM, which keeps runtime error positions
  working (rt_error walks that chain). `ret` copies x0 into rax, so C can call tern code (printers,
  loop bodies, rt_call_closure). After a C call, x0 = rax and x1 = rdx. The 7th and 8th integer
  arguments go on the stack for the runtime functions in `x86.STACK_ARGS` (checked against the C sources
  by tests/test_x86.py), and for any `extern fn` call whose x6 / x7 the code set.
- **Flags.** ARM's arithmetic leaves the flags alone, and x86's doesn't. A backward liveness pass finds
  flags that a later instruction reads, and instructions translated while flags are live use flag-free
  forms (lea, mov, cmov, not). Conditions map by what set the flags: ARM's carry after a subtraction is
  the inverse of x86's borrow, and a float compare (ucomisd) has its own mapping for the unordered (NaN)
  case.
- **Runtime.** The NEON intrinsics in the C runtime compile through SIMDe (tern/rt_neon.h, plus exact
  shims for the few that SIMDe 0.7 lacks). SIMDe's vector types index 64-bit lanes on x86, so the runtime
  never writes a vector lane by subscript. The hand-scheduled NEON matvec kernel (tern/kernels.py) is
  replaced by a C one in tern/rt_x86.c, as is rt_call_closure.

The self-hosted compiler builds the same way. `python -m tern.compiler tern/tc/main.tern -o tc` gives a
native x86-64 tern compiler, and it compiles itself to output byte-identical to `compiler.py`'s
([selfhost.md](selfhost.md)).

## Tests

`tern.target.RUNS_COMPILED` gates the tests that build and run compiled programs.
`tern.target.METAL` (macOS) gates the GPU tests (test_metal.py, test_gpu_*.py). A test that also
compares against Metal runs in a few files that are otherwise CPU-only, and skips there when
`METAL` is false.

Results under qemu-user on an x86-64 host (`pytest -n 4 tests`): 2,439 passed and 236 skipped. Every
remaining failure or error is an `import mlx` (MLX is Apple-only: the MLX references, phase0 / phase2,
the SAE trainers). Skipped there: the Metal tests, and the hybrid-model programs, which launch their
own gpu kernels even on the CPU path (they need a GPU backend, step 2 of the plan).
