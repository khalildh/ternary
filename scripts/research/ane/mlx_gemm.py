"""float16 MLX matmuls at the model's GEMM shapes and the score product (the GPU reference for docs/ane.md).
  uv run python scripts/research/ane/mlx_gemm.py"""
import time
import mlx.core as mx


def bench(M, K, N, B=1, reps=20):
    a = mx.random.normal((B, M, K)).astype(mx.float16)
    b = mx.random.normal((B, K, N)).astype(mx.float16)
    mx.eval(a @ b)
    best = 1e9
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(reps):
            c = a @ b
            mx.eval(c)
        best = min(best, (time.perf_counter() - t) / reps)
    return best


if __name__ == "__main__":
    for name, (M, K, N, B) in {"qkv 4096": (4096, 768, 2304, 1), "o 4096": (4096, 768, 768, 1),
                               "xy 4096": (4096, 768, 160, 1), "cube 4096": (4096, 6400, 768, 1),
                               "qkv 16384": (16384, 768, 2304, 1),
                               "scores 8x1024x96x4096": (1024, 96, 4096, 8)}.items():
        t = bench(M, K, N, B)
        print(f"{name:24s} {t*1e3:8.3f} ms {B*M*K*N/t/1e12:6.2f} TMAC/s", flush=True)
