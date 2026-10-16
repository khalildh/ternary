# tern on Linux (ARM64)

The compiler and runtime also target **Linux on AArch64** (glibc), as well as macOS on Apple Silicon. On
Linux there is no GPU backend yet: everything runs on the CPU (NEON and multicore kernels as on a Mac).
This is step 1 of the port plan in [porting_plan.md](porting_plan.md).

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

## Tests

`tern.target.RUNS_COMPILED` gates the tests that build and run compiled programs.
`tern.target.METAL` (macOS) gates the GPU tests (test_metal.py, test_gpu_*.py). A test that also
compares against Metal runs in a few files that are otherwise CPU-only, and skips there when
`METAL` is false.

Results under qemu-user on an x86-64 host (`pytest -n 4 tests`): 2,439 passed and 236 skipped. Every
remaining failure or error is an `import mlx` (MLX is Apple-only: the MLX references, phase0 / phase2,
the SAE trainers). Skipped there: the Metal tests, and the hybrid-model programs, which launch their
own gpu kernels even on the CPU path (they need a GPU backend, step 2 of the plan).
