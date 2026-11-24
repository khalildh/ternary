"""gate.py SRC_K1 LOSSES DST STEPS: the teacher's soft target kept only where it beats next6 on the true token
(p* > q* = exp(-loss)), one-hot elsewhere."""
import numpy as np, sys, shutil
from pathlib import Path
src, losses, dst, S = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
dst.mkdir(parents=True, exist_ok=True)
shutil.copy(src / "starts.npy", dst / "starts.npy")
N = 2048
kept = soft = 0
for s in range(1, S + 1):
    a = str(src / f"step_{s:05d}")
    q = str(dst / f"step_{s:05d}")
    for x in (".tok.npy", ".ti.npy", ".ts.npy"):
        shutil.copy(a + x, q + x)
    P = np.load(a + ".tp.npy")
    A = np.load(a + ".ta.npy")
    qs = np.exp(-losses[(s - 1) * N: s * N] / 65536.0)[:, None]
    isoft = (P > 0) & (P < (1 << 24))
    gate = isoft & (P / 2**24 > qs)
    soft += int(isoft.sum())
    kept += int(gate.sum())
    P2 = np.where(isoft & ~gate, 1 << 24, P)
    A2 = np.where(isoft & ~gate, 0, A)
    np.save(q + ".tp.npy", P2)
    np.save(q + ".ta.npy", A2)
print(f"gated: {kept} of {soft} soft rows kept ({kept / max(soft, 1):.3f})")
