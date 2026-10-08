"""Hand-scheduled ARM64 kernels the compiler emits into every program."""

# Rows per block: every table load is reused for this many rows. At 32 rows the L1 table
# loads were the bottleneck; at 64 the kernel is ALU-bound (TBL + add + widen), and the
# 64 int16 lo + 64 hi accumulators fill v16-v31.
MATVEC_ROWS = 64
# Groups (of 3 columns) per int16 accumulation chunk: |lo|, |hi| <= 24 per group, so
# 1360 * 24 = 32640 still fits int16. Must be a multiple of 4 (groups per step).
MATVEC_CHUNK = 1360


def _matvec_kernel():
    """NEON BitLinear via table lookups (T-MAC style): y = W x for trits W, int8 x, no multiplies.

    Columns are taken in groups of 3, and each group's 3 trits of a row are one byte
    e = (t0+1) + 3(t1+1) + 9(t2+1) in 0..26. Each activation is split exactly as
    x = 16*h + l with l in [-8, 7] and h in [-8, 8], and for every group the runtime
    precomputes two 32-byte int8 tables lo[e] = t.l and hi[e] = t.h (|entry| <= 24).
    One TBL then evaluates a group for 16 rows at once; 4 groups are summed in int8
    (|sum| <= 96), widened into int16 lanes, and every MATVEC_CHUNK groups folded into
    the int64 output as 16*hi + lo.

    x0 = indices, laid out [block of 64 rows][group][64 rows] (bytes)
    x1 = tables, [group][lo 32 bytes, hi 32 bytes]
    x2 = row blocks (> 0), x3 = groups (multiple of 4, > 0)
    x4 = out (int64, 64 * row blocks, zeroed; results are added).

    v0-v3 tables, v4-v7 indices / TBL results, v8-v11 int8 lo sums (rows 16s..16s+15),
    v12-v15 int8 hi sums, v16-v23 int16 lo accumulators (rows 8q..8q+7), v24-v31 hi."""
    k = [".globl _tern_matvec_kernel", ".p2align 4", "_tern_matvec_kernel:", "Lmv_block:",
         "    mov x7, x3", "    mov x5, x1", "Lmv_chunk:"]
    k += [f"    movi v{16 + i}.16b, #0" for i in range(16)]
    k += [f"    mov x6, #{MATVEC_CHUNK}", "    cmp x7, x6", "    csel x6, x7, x6, lt", "    sub x7, x7, x6",
          "Lmv_step:"]
    for g in range(4):
        k += ["    ldp q0, q1, [x5]", "    ldp q2, q3, [x5, #32]", "    add x5, x5, #64"]
        for s in range(4):
            i, t = 4 + s % 2, 6 + s % 2  # index register, temp
            if s % 2 == 0:
                k += [f"    ldp q4, q5, [x0], #32"]
            lo, hi = (8 + s, 12 + s) if g == 0 else (t, i)
            k += [f"    tbl v{lo}.16b, {{v0.16b, v1.16b}}, v{i}.16b",
                  f"    tbl v{hi}.16b, {{v2.16b, v3.16b}}, v{i}.16b"]
            if g:
                k += [f"    add v{8 + s}.16b, v{8 + s}.16b, v{lo}.16b",
                      f"    add v{12 + s}.16b, v{12 + s}.16b, v{hi}.16b"]
    for s in range(8):  # widen the int8 sums into the int16 accumulators
        a = 16 + 2 * s  # sums v8..v15 -> v16/17 .. v30/31
        k += [f"    saddw v{a}.8h, v{a}.8h, v{8 + s}.8b", f"    saddw2 v{a + 1}.8h, v{a + 1}.8h, v{8 + s}.16b"]
    k += ["    subs x6, x6, #4", "    b.ne Lmv_step"]
    # fold: rows 8q..8q+7 = 16 * hi[q] + lo[q], added into out[8q..8q+7] as int64
    for q in range(8):
        lo, hi = 16 + q, 24 + q
        k += [f"    sxtl v0.4s, v{lo}.4h", f"    sxtl2 v1.4s, v{lo}.8h",
              f"    sshll v2.4s, v{hi}.4h, #4", f"    sshll2 v3.4s, v{hi}.8h, #4",
              "    add v0.4s, v0.4s, v2.4s", "    add v1.4s, v1.4s, v3.4s",
              "    ld1 {v4.2d, v5.2d, v6.2d, v7.2d}, [x4]",
              "    saddw v4.2d, v4.2d, v0.2s", "    saddw2 v5.2d, v5.2d, v0.4s",
              "    saddw v6.2d, v6.2d, v1.2s", "    saddw2 v7.2d, v7.2d, v1.4s",
              "    st1 {v4.2d, v5.2d, v6.2d, v7.2d}, [x4], #64"]
    k += [f"    cbz x7, Lmv_next", f"    sub x4, x4, #{8 * MATVEC_ROWS}", "    b Lmv_chunk",
          "Lmv_next:", "    subs x2, x2, #1", "    b.ne Lmv_block", "    ret"]
    return k


MATVEC_KERNEL = _matvec_kernel()
