"""OUTER PRETRAINING (box only; torch autograd = EXTERNAL gradient source). Learns the INITIAL phi0 only.
kind 'rec': episodes run WITH recursive self-application (BPTT through phi_t); kind 'frz': phi constant in the episode.
Episodes: random windows of the Austen TRAIN split; objective = mean over the T steps of CE on a 512-token held-out window of the
train split immediately after the episode (never used by in-episode updates). Fixed budget: 150 iters x 8 episodes per arm."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time, numpy as np, torch
import lm, urule_lm as R
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
CFG = dict(outer_iters=150, batch=8, grad_clip=1.0, n_held_train=512, pmax=R.PMAX)
A_t = torch.tensor(R.A)
def onehot_feats(c):
    p1, p2, y = c; n = len(y); X = np.zeros((n, lm.NF)); X[np.arange(n), p1] = 1; X[np.arange(n), lm.V + p2] = 1; X[:, -1] = 1
    Y = np.zeros((n, lm.V)); Y[np.arange(n), y] = 1; return X, Y
def U(phi, s, p):
    Bn = phi.shape[0]; V_ = phi[:, :R.H * R.F].reshape(Bn, R.H, R.F); u = phi[:, R.H * R.F:]
    f = torch.stack([s, p, torch.ones_like(s)], -1); m = torch.relu(f @ A_t.T); h = m * torch.einsum("bnj,bkj->bnk", f, V_)
    return torch.einsum("bnk,bk->bn", h, u), f, m, h
def grad(W, X, Y):
    Z = X @ W.reshape(-1, lm.NF, lm.V); P = torch.softmax(Z, -1); return (X.transpose(1, 2) @ (P - Y) / X.shape[1]).reshape(W.shape[0], -1)
def ce(W, X, Y):
    Z = X @ W.reshape(-1, lm.NF, lm.V); return -(torch.log_softmax(Z, -1) * Y).sum(-1).mean(-1)
def step(W, phi, Xt, Yt, Xv, Yv, dmax, phis, self_update):
    G = grad(W, Xt, Yt); dW, f, m, h = U(phi, G, W); Wn = torch.clamp(W + dW, -R.WMAX, R.WMAX)
    if not self_update: return Wn, phi
    Gv = grad(Wn, Xv, Yv); u = phi[:, R.H * R.F:]
    HV = u[:, :, None] * torch.einsum("be,bek,bej->bkj", Gv, m, f); Hu = torch.einsum("be,bek->bk", Gv, h); Hp = torch.cat([HV.flatten(1), Hu], 1)
    d = U(phis, Hp, phi)[0]; return Wn, torch.clamp(phi + torch.clamp(d, -dmax, dmax), -CFG["pmax"], CFG["pmax"])
def batch_tensors(eps):
    T_ = lambda a: torch.tensor(np.stack(a))
    Xt, Yt, Xv, Yv = [], [], [], []
    for k in range(lm.T):
        a = [onehot_feats(e["steps"][k][0]) for e in eps]; b = [onehot_feats(e["steps"][k][1]) for e in eps]
        Xt.append(T_([q[0] for q in a])); Yt.append(T_([q[1] for q in a])); Xv.append(T_([q[0] for q in b])); Yv.append(T_([q[1] for q in b]))
    h = [onehot_feats(e["held"]) for e in eps]; return Xt, Yt, Xv, Yv, T_([q[0] for q in h]), T_([q[1] for q in h])
def episode_loss(phi0, eps, dmax, kind):
    Xt, Yt, Xv, Yv, Xh, Yh = batch_tensors(eps); n = len(eps); W = torch.zeros(n, lm.NW); phi = phi0.expand(n, -1); L = []
    for k in range(lm.T):
        W, phi = step(W, phi, Xt[k], Yt[k], Xv[k], Yv[k], dmax, phi, kind == "rec"); L.append(ce(W, Xh, Yh))
    return torch.stack(L, 1), W, phi
def train_episodes(tokens, rng, n):
    out = []
    for _ in range(n):
        s = int(rng.integers(2, len(tokens) - lm.EPI_LEN - lm.N_HELD - 2)); e = lm.episode(tokens, s, s + lm.EPI_LEN)
        e["held"] = lm.chunk(tokens, np.arange(s + lm.EPI_LEN, s + lm.EPI_LEN + CFG["n_held_train"])); out.append(e)
    return out
def train(seed, kind, lr, dmax, tokens):
    phi_init = R.init_phi(np.random.default_rng(seed * 100 + 7)); phi0 = torch.tensor(phi_init.copy(), requires_grad=True)
    opt = torch.optim.Adam([phi0], lr=lr); rng = np.random.default_rng(1_000_000 + seed); curve, skipped = [], 0; t0 = time.perf_counter()
    for it in range(CFG["outer_iters"]):
        eps = train_episodes(tokens, rng, CFG["batch"]); L, _, _ = episode_loss(phi0, eps, dmax, kind); loss = L.mean()
        if not torch.isfinite(loss): skipped += 1; continue
        opt.zero_grad(); loss.backward()
        if not torch.isfinite(phi0.grad).all(): skipped += 1; continue
        torch.nn.utils.clip_grad_norm_([phi0], CFG["grad_clip"]); opt.step()
        with torch.no_grad(): phi0.clamp_(-CFG["pmax"], CFG["pmax"])
        if it % 10 == 0 or it == CFG["outer_iters"] - 1: curve.append((it, float(loss.detach())))
    n = CFG["outer_iters"] * CFG["batch"]
    return {"kind": kind, "lr": lr, "dmax": dmax, "phi_init": phi_init.tolist(), "phi0": phi0.detach().numpy().tolist(), "curve": curve, "skipped_nonfinite": skipped,
            "train_wall_s": time.perf_counter() - t0, "episode_tokens_seen": n * lm.EPI_LEN, "heldout_tokens_seen": n * CFG["n_held_train"], "learner_steps_unrolled": n * lm.T}
def fixtures(phi0, dmax, kind, tokens, seed):
    out = []
    for k in range(2):
        s = 7 + 20_000 * k + 1000 * seed; e = lm.episode(tokens, s, s + lm.EPI_LEN); Xt, Yt, Xv, Yv, _, _ = batch_tensors([e])
        W = torch.zeros(1, lm.NW); phi = torch.tensor(np.asarray(phi0))[None]; rec = {}
        for t in range(lm.T):
            W, phi = step(W, phi, Xt[t], Yt[t], Xv[t], Yv[t], dmax, phi, kind == "rec")
            if t + 1 in (1, 2, 3, 10, 25, 50): rec[str(t + 1)] = {"W_absmax": float(W.abs().max()), "W_sum": float(W.sum()), "W_first16": W[0, :16].tolist(), "phi": phi[0].tolist()}
        out.append({"start": s, "traj": rec})
    return out
