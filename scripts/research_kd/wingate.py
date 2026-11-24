"""wingate.py SRC LOSSES DST STEPS MARGIN: a cache's teacher rows kept only in windows (1024 rows) where the teacher's
mean -log p* over the soft rows is below next6's mean loss there by MARGIN nats; the other windows one-hot."""
import numpy as np, sys, shutil
from pathlib import Path
src, L, dst, S, margin = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
dst.mkdir(parents=True, exist_ok=True)
shutil.copy(src / "starts.npy", dst / "starts.npy")
N, T, Q = 2048, 1024, 1 << 24
kept = tot = 0
for s in range(1, S + 1):
    a, q = str(src / f"step_{s:05d}"), str(dst / f"step_{s:05d}")
    for x in (".tok.npy", ".ts.npy"):
        shutil.copy(a + x, q + x)
    I, P, A = np.load(a + ".ti.npy"), np.load(a + ".tp.npy"), np.load(a + ".ta.npy")
    tok = np.load(a + ".tok.npy")
    loss = L[(s - 1) * N: s * N] / 65536.0
    # the target slot: the row's id equal to its target (the largest p of a one-hot row; for soft rows p*)
    # (the trainer's tgt is the next token; the cache was written with v = target at its slot)
    pt = P.max(axis=1)
    for b in range(N // T):
        r = slice(b * T, (b + 1) * T)
        Pw = P[r]
        soft = (Pw.max(axis=1) < Q) & (Pw.sum(axis=1) > 0)
        tot += 1
        if soft.sum() > 0:
            # p* of a soft row: its target slot's p; alts rows have several nonzero slots, p* is not always the max:
            # use the teacher's own log p of the row's true token, kept in the alts cache as the slot whose id is
            # the next token (tok shifted by one within the window)
            ids = I[r]
            nxt = np.concatenate([tok[r][1:], [-1]])
            hit = ids == nxt[:, None]
            ps = np.where(hit, Pw, 0).sum(axis=1) / Q
            m = soft & hit.any(axis=1) & (ps > 0)
            tn = -np.log(ps[m]).mean() if m.any() else 99.0
            sn = loss[r][m].mean() if m.any() else 0.0
            if tn < sn - margin:
                kept += 1
                for x, v in ((".ti.npy", I), (".tp.npy", P), (".ta.npy", A)):
                    pass
                continue
        # one-hot this window: the slot of the true token gets 2^24, the rest 0
        nxt = np.concatenate([tok[r][1:], [-1]])
        hit = I[r] == nxt[:, None]
        onehot = np.where(hit, Q, 0)
        none = ~hit.any(axis=1)
        onehot[none] = np.where(P[r][none] == P[r][none].max(axis=1, keepdims=True), Q, 0) * (np.arange(P.shape[1]) == np.argmax(P[r][none], axis=1)[:, None])
        P[r] = onehot
        A[r] = 0
    np.save(q + ".ti.npy", I)
    np.save(q + ".tp.npy", P)
    np.save(q + ".ta.npy", A)
print(f"windows kept: {kept} of {tot} ({kept / max(tot, 1):.3f})")
