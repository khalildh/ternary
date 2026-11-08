"""OUTER TRAINING (box only; PyTorch autograd, float64). This is the fixed outermost procedure: it is NOT part of the
deployed circuit and does not satisfy any 'neural compiled self-update' claim by itself. It changes only level-2
parameters (phi, or beta for the hand rule, or a fixed B for the fixed-P control) between deployments.
Objective (multi-step, actual): mean over all T=100 steps of log10 held-out MSE of the learner w_t, through the full
unrolled trajectory of w and B (full BPTT, no truncation); held-out points are separate from the 200 labels used for updates."""
import os, json, time, math, sys
import numpy as np, torch
import tasks as tk
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
CFG = dict(eps=0.01, bmax=1.0, b0=0.2, outer_iters=300, batch=16, lr=3e-3, grad_clip=1.0, init_scale=0.1, beta_init=0.3)

def batch_tasks(seed, it, geoms, n):
    rng = np.random.default_rng([seed, it, 7]); ts = [tk.make_task(*geoms[rng.integers(len(geoms))], 100_000_000 + seed * 1_000_000 + it * 100 + b, tk.N_HELD) for b in range(n)]
    return {k: torch.tensor(np.stack([t[k] for t in ts])) for k in ("X", "Y", "Xv", "Yv", "Xe", "Ye")}

def rollout(params, kind, data, dmax, eps, bmax, b0, keep=None):
    nb, T, d = data["X"].shape; w = torch.zeros(nb, d); B = (b0 * torch.eye(d)).expand(nb, d, d).clone(); I = torch.eye(d).expand(nb, d, d)
    losses = []; kept = []
    if kind == "fixedP": Bf = params["B"].expand(nb, d, d)
    for t in range(T):
        x, y, xv, yv = data["X"][:, t], data["Y"][:, t], data["Xv"][:, t], data["Yv"][:, t]
        g = ((w * x).sum(-1) - y)[:, None] * x
        if kind == "fixedP":
            w = w - torch.einsum("bij,bkj,bk->bi", Bf, Bf, g) - eps * g
        else:
            v = torch.einsum("bij,bi->bj", B, g); z = torch.einsum("bij,bi->bj", B, xv)
            w = w - torch.einsum("bij,bj->bi", B, v) - eps * g; ev = (w * xv).sum(-1) - yv
            f1 = (ev[:, None] * xv)[:, :, None] * v[:, None, :]; f2 = (ev[:, None] * g)[:, :, None] * z[:, None, :]
            if kind == "hand": Dl = torch.exp(params["log_beta"]) * (f1 + f2)
            else:
                S = torch.stack([f1, f2, B, I], -1); p = params
                Dl = (torch.relu(S @ p["Wg"].T + p["bg"]) * (S @ p["Wv"].T + p["bv"])) @ p["u"] + p["c"]
            B = torch.clamp(B + torch.clamp(Dl, -dmax, dmax), -bmax, bmax)
        losses.append(torch.log10(((torch.einsum("bnd,bd->bn", data["Xe"], w) - data["Ye"]) ** 2).mean(-1)))
        if keep is not None and t + 1 in keep: kept.append((t + 1, w.detach().clone(), B.detach().clone()))
    return torch.stack(losses, 1), kept

def init_params(kind, seed, H, c):
    g = torch.Generator().manual_seed(seed * 100 + H + (0 if kind == "learned" else 50))
    if kind == "learned":
        r = lambda *s: c["init_scale"] * torch.randn(*s, generator=g)
        return {"Wg": r(H, 4), "bg": r(H), "Wv": r(H, 4), "bv": r(H), "u": 0.1 * r(H), "c": torch.zeros(())}
    if kind == "hand": return {"log_beta": torch.tensor(math.log(c["beta_init"]))}
    return {"B": c["b0"] * torch.eye(tk.D)}

def to_json(p): return {k: v.detach().numpy().tolist() for k, v in p.items()}

def train(seed, kind, dmax, H=0, c=CFG, geoms=None, log=None):
    geoms = geoms or tk.train_geometries(seed); p = init_params(kind, seed, H, c); p0 = to_json(p)
    for v in p.values(): v.requires_grad_(True)
    opt = torch.optim.Adam(list(p.values()), lr=c["lr"]); curve = []; skipped = 0; t0 = time.perf_counter()
    for it in range(c["outer_iters"]):
        data = batch_tasks(seed, it, geoms, c["batch"]); L, _ = rollout(p, kind, data, dmax, c["eps"], c["bmax"], c["b0"]); loss = L.mean()
        opt.zero_grad()
        if not torch.isfinite(loss): skipped += 1; continue
        loss.backward(); torch.nn.utils.clip_grad_norm_(list(p.values()), c["grad_clip"]); opt.step()
        if it % 10 == 0 or it == c["outer_iters"] - 1: curve.append((it, float(loss.detach())))
    return {"kind": kind, "dmax": dmax, "H": H, "phi0": p0, "phi": to_json(p), "curve": curve, "skipped_nonfinite": skipped,
            "train_wall_s": time.perf_counter() - t0, "labels_seen": c["outer_iters"] * c["batch"] * 2 * tk.T, "heldout_points_seen": c["outer_iters"] * c["batch"] * tk.N_HELD,
            "learner_steps_unrolled": c["outer_iters"] * c["batch"] * tk.T}

def reference_traj(res, seed, c=CFG):
    """Torch float64 trajectories for 2 fixture tasks (for the Mac compiled-circuit equality check)."""
    geoms = tk.train_geometries(seed); ts = [tk.make_task(*geoms[k], 900_000_000 + seed * 10 + k, tk.N_HELD) for k in range(2)]
    data = {k: torch.tensor(np.stack([t[k] for t in ts])) for k in ("X", "Y", "Xv", "Yv", "Xe", "Ye")}
    p = {k: torch.tensor(v) for k, v in res["phi"].items()}
    with torch.no_grad(): _, kept = rollout(p, res["kind"], data, res["dmax"], c["eps"], c["bmax"], c["b0"], keep={1, 10, 50, 100})
    return {"task_seeds": [900_000_000 + seed * 10 + k for k in range(2)], "geom_index": [0, 1], "steps": [k[0] for k in kept],
            "w": [k[1].numpy().tolist() for k in kept], "B": [k[2].numpy().tolist() for k in kept]}
