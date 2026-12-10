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
  semaphores, groups), built on pthreads. Like GCD, `dispatch_apply_f` keeps its worker threads between
  calls (`rt_apply_pool`, tern/rt.c: they poll for the next call for 0.1 ms, then sleep on a condition
  variable); a call made while they are busy (from another thread, or nested in one of their items) starts
  threads of its own. Starting threads per call cost more than most kernels it ran, so the multicore kernels
  had gained little on Linux. It also has thread stack bounds (`pthread_getattr_np`),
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
  replaced by a C one in tern/rt_x86.c, as is rt_call_closure. The integer matrix products run on
  native kernels instead (below).

### x86 kernels

SIMDe emulates each NEON instruction with a few SSE ones: an int8 dot product (`vmull_s8` + `vpadalq_s16`)
costs several instructions per 8 products, and `-march=native` doesn't turn it into VNNI. The integer matrix
products, which take most of a model forward's time, have native x86 kernels instead (tern/rt_x86dot.h),
chosen at run time:

| level | needs | int8 dot products |
|---|---|---|
| `vnni` | AVX-512 F / BW / VL / VNNI, BMI2 | `vpdpbusd`: 64 products per instruction |
| `avx2` | AVX2, FMA | `vpmovsxbw` + `vpmaddwd`: 16 per instruction |
| `simde` | SSE4.1 | the NEON code through SIMDe, as before |

`rt_x86_level` (tern/rt_x86.c) picks the best the CPU and OS support. `TERN_X86_KERNELS=vnni|avx2|simde`
caps it (a level the CPU lacks falls back to the best below it; another value is an error), which is how the
tests run each path.

What runs natively, in tern/rt_tensor.c's `@` and tern/rt_int.c:

- **int8 / trit products with K contiguous** (`x @ transpose(W)`, a head's `E @ transpose(fq)`, quantized
  attention scores): blocks of 4 rows of a by 4 columns of b per kernel call, each column loaded once for the
  4 rows.
- **The limb path** (any other integer product, tern/rt_tensor.c "integer @ by int8 limbs": int16 × int8 as the
  hybrid's cube, int16 × int16 attention, int32 / int64 activations): the limb dot products. An int8 / trit b
  with K contiguous is read in place, with no limb copy (a decoder's `x @ transpose(W)` with a wide x, its keys).
- **The exact-double rows** (small K): AVX2 FMA, where SIMDe's `vfmaq_f64` is a libm `fma` per element.
- **`ihead`**, the integer transformer's tied head (tern/rt_int.c): 4 rows of E per kernel call.
- **`matvec`**, the packed-trit table-lookup kernel (`tern_matvec_kernel`, tern/rt_matvec_c.h; on ARM the NEON
  kernel of tern/kernels.py): each group of 3 columns has a 32-entry table of int16 sums (lo + 16 hi), looked up
  in registers, the pattern lookup of the inference-optimization library's "byte-permute register LUT decode". At
  `vnni`, AVX-512BW `vpermw` holds the whole table in one register and looks up 32 rows per instruction; at `avx2`,
  `vpshufb` on the two 16-entry halves, blended on bit 4 (NEON's two-register `TBL`). Sums stay in int16 lanes for
  64 groups (a group adds at most 408) and then move to int32. The tables themselves are built with `pshufb`
  (SIMDe's `vqtbl1q_s8` is a scalar loop without SSSE3). Measured on a 4-core Xeon (2.1 GHz, Sapphire Rapids
  class), one thread, 2048×2048 trits: the plain C kernel 870 µs, `avx2` 130 µs, `vnni` 55 µs; a compiled
  `matvec(W, x)` call 1190 µs → 150 / 100 µs (the rest: the activations' split and the output's allocation,
  about 7 µs each). Checked against the C kernel by tests/matvec_check.c.

The results are the NEON kernels' integers, bit for bit: every sum is exact, so only the widths matter.
`vpdpbusd` multiplies unsigned by signed bytes, so the kernel offsets one operand, u = y + 128 (y xor 0x80), and
subtracts 128 Σx (from `vpsadbw`, exact). Its int32 lanes gain less than 2^17 per instruction and move to int64
every 65536 elements, as the NEON kernels' do; `vpmaddwd` lanes gain at most 2^15. The K tail is a masked load
(VNNI) or plain C (AVX2). The double rows hold only exact integers below 2^53, fused or not.

Threads: the kernels use the runtime's threads as on ARM (rt_kernel_par), with two changes on x86. The work
estimate that `TERN_PAR_MIN` is compared with is divided by 16 (VNNI) or 8 (AVX2), their measured speed-up, so
small products stay on one thread. A product with fewer rows than threads (a decoder's matrix-vector products,
the head of one position) is split into 8 chunks of columns, its rows prepared once for all of them, so the
threads share it; on ARM such a product runs on one thread.

tests/test_x86_kernels.py checks the kernels against plain C (tests/x86dot_check.c: random and extreme values,
every K tail, the int32 chunks, strided rows), a program of products reaching each path against numpy under
every level and thread setting, and `ihead` against tern/intref.py.

Measured on a 4-core Xeon (AVX-512 VNNI) container shared with other jobs, so ±20%:

| | before (SIMDe) | `vnni` | |
|---|---|---|---|
| `TernHybridRef` on next6-l8 (lens/tern_forward.py), 60 tokens, all logits (1, 60, 177147) | 1.4-1.56 s | 0.54-0.81 s | 2.3x |
| ... the last position's logits | 0.66 s | 0.24-0.27 s | 2.6x |
| `examples/hybrid_int_gen.tern` on next6-l8, `TERN_DEVICE=cpu`, greedy, 64 new tokens | 6 tokens/s | 33 tokens/s | 5.5x |
| `TernIntRef` (an integer transformer: d256, 4 layers, vocab 32768), 60 tokens, all logits | 0.20 s | 0.07 s | 2.8x |
| int8 `E @ transpose(fq)`, (177147, 768) by (60, 768) | 619 ms | 102 ms | 6x |
| int16 × int8, (60, 6400) by (6400, 768) (the cube) | 62 ms | 12 ms | 5x |

The outputs (logits, every recorded site, the generated tokens) are equal to the previous runtime's. `avx2` runs
the same at about 60-70% of `vnni`'s speed. What remains of a hybrid forward is mostly elementwise int64 work
(casts, the two-level head's log-softmax: `iexp` through SIMDe).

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
