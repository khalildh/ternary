"""Strassen-Winograd over the integers vs the plain product, at the cube's operand widths. CPU proxy only.

Operand widths (the trainer, docs/integer_hybrid.md / tern/intref_hybrid.py Cfg proofs):
  cube fwd:  A = xy16 (|.| <= 2025, CQ 45; one half piece), B = C8 (|.| <= 127), K = F^2 = 6400
  cube dX:   A = q8 (|.| <= 127), B = C8 (|.| <= 127), K = D = 768
  cube dW:   A = q8 (|.| <= 127), B = xy16 (|.| <= 2025), K = N = 4096 tokens (split <= 8192 per int32 sum)
Here: the "half pieces" are simulated by requiring every operand entry of every leaf product to stay within +-2048
(exact in fp16) and every leaf dot product (over the flushed slice) to stay < 2^24 (exact in fp32 accumulation).
"""
import sys, time
import numpy as np

rng = np.random.default_rng(0)


def winograd(A, B, levels, stats):
    """Strassen-Winograd (7 products, 15 additions) recursive on even dimensions; int64 throughout."""
    if levels == 0:
        stats["leaf_amax"] = max(stats["leaf_amax"], int(np.abs(A).max()))
        stats["leaf_bmax"] = max(stats["leaf_bmax"], int(np.abs(B).max()))
        stats["muls"] += A.shape[0] * A.shape[1] * B.shape[1]
        return A @ B
    m, k = A.shape
    n = B.shape[1]
    A11, A12, A21, A22 = A[:m//2, :k//2], A[:m//2, k//2:], A[m//2:, :k//2], A[m//2:, k//2:]
    B11, B12, B21, B22 = B[:k//2, :n//2], B[:k//2, n//2:], B[k//2:, :n//2], B[k//2:, n//2:]
    S1 = A21 + A22; S2 = S1 - A11; S3 = A11 - A21; S4 = A12 - S2
    T1 = B12 - B11; T2 = B22 - T1; T3 = B22 - B12; T4 = T2 - B21
    stats["adds"] += 4 * (m * k // 4) + 4 * (k * n // 4)
    P1 = winograd(A11, B11, levels - 1, stats)
    P2 = winograd(A12, B21, levels - 1, stats)
    P3 = winograd(S4, B22, levels - 1, stats)
    P4 = winograd(A22, T4, levels - 1, stats)
    P5 = winograd(S1, T1, levels - 1, stats)
    P6 = winograd(S2, T2, levels - 1, stats)
    P7 = winograd(S3, T3, levels - 1, stats)
    U1 = P1 + P2; U2 = P1 + P6; U3 = U2 + P7; U4 = U2 + P5
    U5 = U4 + P3; U6 = U3 - P4; U7 = U3 + P5
    stats["adds"] += 7 * (m * n // 4)
    C = np.empty((m, n), dtype=np.int64)
    C[:m//2, :n//2] = U1; C[:m//2, n//2:] = U5; C[m//2:, :n//2] = U6; C[m//2:, n//2:] = U7
    return C


def run(name, M, N, K, amax, bmax, levels, reps=2):
    A = rng.integers(-amax, amax + 1, size=(M, K), dtype=np.int64)
    B = rng.integers(-bmax, bmax + 1, size=(K, N), dtype=np.int64)
    # worst-case corners so the operand growth is actually exercised
    A[:4, :] = amax; A[4:8, :] = -amax; B[:, :4] = bmax; B[:, 4:8] = -bmax
    t0 = time.perf_counter(); R = A @ B; t_plain = time.perf_counter() - t0
    for _ in range(reps - 1):
        t0 = time.perf_counter(); A @ B; t_plain = min(t_plain, time.perf_counter() - t0)
    stats = {"leaf_amax": 0, "leaf_bmax": 0, "muls": 0, "adds": 0}
    t_w = 1e9
    for _ in range(reps):
        stats = {"leaf_amax": 0, "leaf_bmax": 0, "muls": 0, "adds": 0}
        t0 = time.perf_counter(); W = winograd(A, B, levels, stats); t_w = min(t_w, time.perf_counter() - t0)
    assert np.array_equal(R, W), name
    # the leaf flush slice: 64 terms for the one-pass pair code, 1024 for int8 x int8; the fp32 partial sum bound
    kslice = K >> levels
    fl = 64 if amax > 127 or bmax > 127 else 1024
    worst_term = stats["leaf_amax"] * stats["leaf_bmax"]
    ok_half = stats["leaf_amax"] <= 2048 and stats["leaf_bmax"] <= 2048
    # how many flush slices (of fl terms) still fit < 2^24 with the grown terms
    terms_ok = (1 << 24) // worst_term if worst_term else 10**9
    print(f"{name:10s} L={levels} {M}x{N}x{K}: exact OK; plain {t_plain*1e3:8.1f} ms, SW {t_w*1e3:8.1f} ms "
          f"(ratio {t_w/t_plain:5.2f}); muls {stats['muls']/(M*N*K):.3f}x, adds {stats['adds']/1e6:.1f}M; "
          f"leaf |A|<={stats['leaf_amax']} |B|<={stats['leaf_bmax']} half-exact={ok_half}; "
          f"term<=2^{np.log2(worst_term):.1f}, fp32 flush <= {terms_ok} terms (now {fl})")


if __name__ == "__main__":
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    # cube shapes (N tokens x D x F^2), scaled down by `scale` on N and K so the CPU run stays short
    N, D, K = 4096 // scale, 768, 6400 // scale
    for L in (1, 2):
        run("cube fwd", N, D, K, 2025, 127, L)       # xy16 C8^T
        run("cube dX", N, K, D, 127, 127, L)         # q8 C8  (M=N tokens, N=F^2, K=D)
        run("cube dW", D, K, N, 127, 2025, L)        # q8^T xy16 (M=D, N=F^2, K=N tokens)
        run("qkv fwd", N, 2304, 768, 127, 127, L)
        run("head fwd", N, 32768 // scale, 768, 127, 127, L)
