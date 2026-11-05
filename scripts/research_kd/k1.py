import numpy as np, sys, shutil
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
shutil.copy(src / "starts.npy", dst / "starts.npy")
for f in sorted(src.glob("step_*.ts.npy")):
    p = str(f)[:-7]; q = str(dst / Path(p).name)
    I, P, A, tok = (np.load(p + s) for s in (".ti.npy", ".tp.npy", ".ta.npy", ".tok.npy"))
    k = np.argmax(P, axis=1)            # the one nonzero slot (the target)
    r = np.arange(len(k))
    np.save(q + ".tok.npy", tok); np.save(q + ".ti.npy", I[r, k][:, None].astype(np.int32))
    np.save(q + ".ta.npy", A[r, k][:, None]); np.save(q + ".tp.npy", P[r, k][:, None]); np.save(q + ".ts.npy", np.load(p + ".ts.npy"))
print("done")
