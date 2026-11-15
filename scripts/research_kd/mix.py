import numpy as np, sys, shutil
from pathlib import Path
src, dst, al = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
shutil.copy(src / "starts.npy", dst / "starts.npy")
for f in sorted(src.glob("step_*.ts.npy"))[:int(sys.argv[4])]:
    a = str(f)[:-7]
    q = str(dst / Path(a).name)
    for s in (".tok.npy", ".ti.npy", ".ts.npy"):
        shutil.copy(a + s, q + s)
    P = np.load(a + ".tp.npy").astype(np.float64) / 2**24
    nz = P > 0
    Pm = np.where(nz, 1 - al * (1 - P), 0)
    np.save(q + ".tp.npy", np.round(Pm * 2**24).astype(np.int64))
    np.save(q + ".ta.npy", np.where(nz, np.round(np.log(np.maximum(Pm, 1e-12)) * 65536), 0).astype(np.int64))
