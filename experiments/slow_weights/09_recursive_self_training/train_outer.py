"""OUTER PRETRAINING (box only; torch autograd = EXTERNAL gradient source). Learns the INITIAL phi0 of the updater.
kind 'rec': episodes run WITH recursive self-application (phi_t changes by U_phi_t inside the episode; BPTT through it).
kind 'frz': episodes with phi held constant (a learned frozen coordinatewise optimizer; identical exposure).
Objective: mean over all T steps of log10 MSE on 64 held-out points per task (never used by any in-episode update)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time, numpy as np, torch
import tasks as tk, urule as R
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
CFG = dict(outer_iters=300, batch=16, grad_clip=1.0, pmax=2.0, n_held=64)
A_t = torch.tensor(R.A)
def U(phi, s, p):
    B = phi.shape[0]; V = phi[:, :R.H * R.F].reshape(B, R.H, R.F); u = phi[:, R.H * R.F:]
    f = torch.stack([s, p, torch.ones_like(s)], -1); m = torch.relu(f @ A_t.T); h = m * torch.einsum("bnj,bkj->bnk", f, V)
    return torch.einsum("bnk,bk->bn", h, u), f, m, h
def step(w, phi, x, y, xv, yv, dmax, pmax, phis, self_update):
    g = ((x * w).sum(1) - y)[:, None] * x; dw, f, m, h = U(phi, g, w); wn = torch.clamp(w + dw, -R.WMAX, R.WMAX)
    e = ((xv * wn).sum(1) - yv)[:, None] * xv; u = phi[:, R.H * R.F:]
    HV = u[:, :, None] * torch.einsum("bi,bik,bij->bkj", e, m, f); Hu = torch.einsum("bi,bik->bk", e, h); Hp = torch.cat([HV.flatten(1), Hu], 1)
    if not self_update: return wn, phi
    dphi = U(phis, Hp, phi)[0]; return wn, torch.clamp(phi + torch.clamp(dphi, -dmax, dmax), -pmax, pmax)
def episode(phi0, batch, dmax, pmax, kind):
    X, Y, Xv, Yv, Xe, Ye = [torch.tensor(np.stack([t[k] for t in batch])) for k in ("X", "Y", "Xv", "Yv", "Xe", "Ye")]
    Bn = X.shape[0]; w = torch.zeros(Bn, tk.D); phi = phi0.expand(Bn, -1); losses = []
    for k in range(tk.T):
        w, phi = step(w, phi, X[:, k], Y[:, k], Xv[:, k], Yv[:, k], dmax, pmax, phi, kind == "rec")
        mse = (((Xe @ w[:, :, None])[..., 0] - Ye) ** 2).mean(1); losses.append(torch.log10(torch.clamp(mse, max=1e6)))
    return torch.stack(losses, 1), w, phi
def train(seed, kind, lr, dmax, geoms):
    phi_init = R.init_phi(np.random.default_rng(seed * 100 + 7)); phi0 = torch.tensor(phi_init.copy(), requires_grad=True)
    opt = torch.optim.Adam([phi0], lr=lr); curve, skipped = [], 0; t0 = time.perf_counter()
    for it in range(CFG["outer_iters"]):
        batch = [tk.make_task(*geoms[(it * CFG["batch"] + b) % len(geoms)], 100_000_000 + seed * 1_000_000 + it * 100 + b, CFG["n_held"]) for b in range(CFG["batch"])]
        L, _, _ = episode(phi0, batch, dmax, CFG["pmax"], kind); loss = L.mean()
        if not torch.isfinite(loss): skipped += 1; continue
        opt.zero_grad(); loss.backward()
        if not torch.isfinite(phi0.grad).all(): skipped += 1; continue
        torch.nn.utils.clip_grad_norm_([phi0], CFG["grad_clip"]); opt.step()
        with torch.no_grad(): phi0.clamp_(-CFG["pmax"], CFG["pmax"])
        if it % 10 == 0 or it == CFG["outer_iters"] - 1: curve.append((it, float(loss.detach())))
    n = CFG["outer_iters"] * CFG["batch"]
    return {"kind": kind, "lr": lr, "dmax": dmax, "phi_init": phi_init.tolist(), "phi0": phi0.detach().numpy().tolist(), "curve": curve, "skipped_nonfinite": skipped,
            "train_wall_s": time.perf_counter() - t0, "labels_seen": n * 2 * tk.T, "heldout_points_seen": n * CFG["n_held"], "learner_steps_unrolled": n * tk.T}
def reference_traj(phi0, seed, dmax, kind):
    """torch fixtures (rec or frozen) for Mac validation of the compiled circuit."""
    geoms = tk.train_geometries(seed); out = []
    for k in range(2):
        t = tk.make_task(*geoms[k], 900_000_000 + seed * 10 + k); w = torch.zeros(1, tk.D); phi = torch.tensor(np.asarray(phi0))[None]; rec = {}
        for s in range(tk.T):
            w, phi = step(w, phi, *[torch.tensor(t[q][s:s + 1]) for q in ("X", "Y", "Xv", "Yv")], dmax, CFG["pmax"], phi, kind == "rec")
            if s + 1 in (1, 2, 3, 10, 50, 100): rec[str(s + 1)] = {"w": w[0].tolist(), "phi": phi[0].tolist()}
        out.append({"task_seed": 900_000_000 + seed * 10 + k, "geom": k, "traj": rec})
    return out
