import numpy as np, time
rng = np.random.default_rng(0)
D, F = 768, 80
# BASELINE ONLY: random-init cube (Gaussian, int8 per-row absmax), not a trained C
Cf = rng.standard_normal((D, F*F)).astype(np.float32)
C = np.round(Cf / np.abs(Cf).max(1, keepdims=True) * 127).astype(np.float32)
T = C.reshape(D, F, F)
tot = (C**2).sum()
def stats(s2, name):
    e = s2 / s2.sum(); c = np.cumsum(e)
    er = np.exp(-(e[e>0]*np.log(e[e>0])).sum())
    out = {r: round(float(c[min(r, len(c))-1]), 3) for r in (16, 64, 128, 256, 512) if r <= len(c)}
    print(f"{name}: eff rank {er:.0f}/{len(s2)}, r90 {np.searchsorted(c,.9)+1}, energy at r: {out}")
s_d = np.linalg.eigvalsh(C @ C.T)[::-1]; stats(s_d, "mode-d unfolding D x F^2")
A1 = T.transpose(1, 0, 2).reshape(F, -1); s_a = np.linalg.eigvalsh(A1 @ A1.T)[::-1]; stats(s_a, "mode-a unfolding F x DF")
# Tucker (HOSVD) energy at (ra, rb, rd)
Ua = np.linalg.eigh(A1 @ A1.T)[1][:, ::-1]
B1 = T.transpose(2, 0, 1).reshape(F, -1); Ub = np.linalg.eigh(B1 @ B1.T)[1][:, ::-1]
Ud = np.linalg.eigh(C @ C.T)[1][:, ::-1]
for ra, rd in ((40, 256), (80, 256), (40, 768), (60, 512)):
    G = np.einsum('dij,ia,jb->dab', T, Ua[:, :ra], Ub[:, :ra]); G = Ud[:, :rd].T @ G.reshape(D, -1)
    print(f"Tucker ({ra},{ra},{rd}) energy {float((G**2).sum()/tot):.3f}  params {ra*ra*rd + 2*F*ra + D*rd}  MACs/token ~{2*F*ra + ra*ra + ra*ra*rd + rd*D}")
def kr(X, Y):  # khatri-rao, rows i*F+j
    return (X[:, None, :] * Y[None, :, :]).reshape(-1, X.shape[1])
def cpals(T, R, it=20, seed=0):
    r = np.random.default_rng(seed)
    Bf = r.standard_normal((F, R)).astype(np.float32); Cg = r.standard_normal((F, R)).astype(np.float32)
    X1 = T.reshape(D, -1); X2 = T.transpose(1, 0, 2).reshape(F, -1); X3 = T.transpose(2, 0, 1).reshape(F, -1)
    for _ in range(it):
        A = X1 @ kr(Bf, Cg) @ np.linalg.pinv((Bf.T@Bf)*(Cg.T@Cg))
        Bf = X2 @ kr(A, Cg) @ np.linalg.pinv((A.T@A)*(Cg.T@Cg))
        Cg = X3 @ kr(A, Bf) @ np.linalg.pinv((A.T@A)*(Bf.T@Bf))
    Rec = A @ kr(Bf, Cg).T
    return 1 - ((X1 - Rec)**2).sum() / tot, A, Bf, Cg
for R in (64, 256, 768):
    t = time.time(); fit, A, Bf, Cg = cpals(T, R, it=15)
    # FVU of y on isotropic unit codes a, b
    N = 4000; a = rng.standard_normal((N, F)); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.standard_normal((N, F)); b /= np.linalg.norm(b, axis=1, keepdims=True)
    y = np.einsum('dij,ni,nj->nd', T, a, b); yh = ((a @ Bf) * (b @ Cg)) @ A.T
    fvu = ((y - yh)**2).sum() / ((y - y.mean(0))**2).sum()
    print(f"CP-ALS R={R}: energy captured {fit:.3f}, FVU(y, isotropic codes) {fvu:.3f}, MACs/token {R*(2*F+D+1)} vs {D*F*F} ({D*F*F/(R*(2*F+D+1)):.1f}x), {time.time()-t:.0f}s")
# sanity: planted CP-256 + 10% noise, ALS recovers?
r = np.random.default_rng(1); Rp = 256
P = (r.standard_normal((D, Rp)) @ kr(r.standard_normal((F, Rp)), r.standard_normal((F, Rp))).T).astype(np.float32)
P += 0.3 * np.sqrt((P**2).mean()) * r.standard_normal(P.shape).astype(np.float32)
tot_save = tot; tot = (P**2).sum(); fit = cpals(P.reshape(D, F, F), Rp, it=15)[0]; print(f"sanity planted CP-256 + noise (energy 0.917 signal): ALS captures {fit:.3f}")
