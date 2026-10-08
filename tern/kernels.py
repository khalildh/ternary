"""Hand-scheduled ARM64 kernels the compiler emits into every program."""


def _matvec_kernel():
    """NEON BitLinear: y[r] = sum_c w[r, c] * x[c] for trits w and int8 x, with no multiplies.

    x0 = p rows, x1 = n rows (bit c of a row set where w is + / -), x2 = 8 bit-planes of
    x (two's complement), x3 = rows, x4 = bytes per row (multiple of 16), x5 = out (int64).
    For each 128-trit chunk and each plane b: popcount(p & x_b) - popcount(n & x_b),
    accumulated pairwise into 16-bit lanes of v16+b; per row, sum lanes and apply
    plane weights 2^b (b < 7) and -2^7 with shifts."""
    k = [".globl _tern_matvec_kernel", ".p2align 4", "_tern_matvec_kernel:", "    cbz x3, Lmv_done", "Lmv_row:"]
    k += [f"    movi v{16 + b}.16b, #0" for b in range(8)]
    k += ["    mov x6, #0", "Lmv_chunk:", "    ldr q0, [x0, x6]", "    ldr q1, [x1, x6]", "    add x7, x2, x6"]
    for b in range(8):
        k += ["    ldr q2, [x7]", "    add x7, x7, x4",
              "    and v3.16b, v0.16b, v2.16b", "    and v4.16b, v1.16b, v2.16b",
              "    cnt v3.16b, v3.16b", "    cnt v4.16b, v4.16b",
              "    sub v3.16b, v3.16b, v4.16b", f"    sadalp v{16 + b}.8h, v3.16b"]
    k += ["    add x6, x6, #16", "    cmp x6, x4", "    b.lt Lmv_chunk", "    mov x9, #0"]
    for b in range(8):
        k += [f"    saddlv s5, v{16 + b}.8h", "    fmov w10, s5", "    sxtw x10, w10",
              f"    {'add' if b < 7 else 'sub'} x9, x9, x10, lsl #{b}"]
    k += ["    str x9, [x5], #8", "    add x0, x0, x4", "    add x1, x1, x4",
          "    subs x3, x3, #1", "    b.ne Lmv_row", "Lmv_done:", "    ret"]
    return k


MATVEC_KERNEL = _matvec_kernel()
