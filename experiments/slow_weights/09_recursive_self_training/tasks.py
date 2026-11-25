"""SYNTHETIC task families (shared by box outer training and Mac evaluation). NumPy only."""
import numpy as np
D, NOISE, T, N_HELD, N_TEST = 6, 0.05, 100, 64, 200          # T steps; each step = 1 train + 1 validation label (200 labels/task)
BASE_SPEC = np.geomspace(0.1, 2.5, D)                          # curvature ratio 25 (training family)
WIDE_SPEC = np.geomspace(0.05, 5.0, D)                         # curvature ratio 100 (unseen spectrum family)
K_TRAIN_GEOM = 8
def rot(rng, d=D): q, r = np.linalg.qr(rng.normal(size=(d, d))); return q * np.sign(np.diag(r))
def train_geometries(seed, k=K_TRAIN_GEOM):
    rng = np.random.default_rng(70_000 + seed); return [(rot(rng), rng.permutation(BASE_SPEC)) for _ in range(k)]
def eval_geometries(seed, train_geoms, cond, n):
    """matched: the training geometries; ood_rotation: new rotations, base spectrum; ood_spectrum: training rotations, wide spectrum."""
    rng = np.random.default_rng(80_000 + seed + 1000 * ["matched", "ood_rotation", "ood_spectrum"].index(cond)); out = []
    for k in range(n):
        R, s = train_geoms[k % len(train_geoms)]
        if cond == "ood_rotation": R, s = rot(rng), rng.permutation(BASE_SPEC)
        if cond == "ood_spectrum": s = rng.permutation(WIDE_SPEC)
        out.append((R, s))
    return out
def draw(rng, R, s, n, w): X = (rng.normal(size=(n, D)) * np.sqrt(s)) @ R.T; return X, X @ w + NOISE * rng.normal(size=n)
def make_task(R, s, task_seed, n_extra=N_TEST):
    """Returns dict: X,Y (T train), Xv,Yv (T validation), Xe,Ye (n_extra held-out/test; never used for updates)."""
    rng = np.random.default_rng(task_seed); w = rng.normal(size=D)
    X, Y = draw(rng, R, s, T, w); Xv, Yv = draw(rng, R, s, T, w); Xe, Ye = draw(rng, R, s, n_extra, w)
    return dict(X=X, Y=Y, Xv=Xv, Yv=Yv, Xe=Xe, Ye=Ye, w_star=w, Sigma=R @ np.diag(s) @ R.T)
