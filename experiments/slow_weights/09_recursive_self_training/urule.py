"""PLAIN-NUMPY REFERENCE of the recursive coordinatewise updater (tests / validation / pilot scoring only;
never imported by evaluate.py). Same math is compiled into the circuit (compile_rst.py) and mirrored in torch (train_outer.py).

U_phi(s, p) = sum_k u_k relu(A_k . f) (V_k . f),  f = (s, p, 1), A fixed (5 gates: 1, s, -s, p, -p), phi = (V[5x3], u[5]) -> 20 numbers.
One step (all from the CURRENT phi_t; then both commits):
  g = (x.w - y) x                          train-label gradient (learner signal)
  dw_i = U_phi(g_i, w_i);  w' = clip(w + dw, +-WMAX)
  e = (xv.w' - yv) xv                      validation-label residual signal at w'
  H = dLv/dphi of Lv = 0.5 (xv.w' - yv)^2 through w' (exact ONE-STEP truncated hypergradient, w_t held fixed):
      H[V_kj] = sum_i e_i u_k m_ik f_ij,  H[u_k] = sum_i e_i h_ik     (m = relu(A f), h = m * (V f))
  dphi_q = U_phis(H_q, phi_q)              SAME function U; phis = phi (recursive) or phi0 copy (feedback ablation)
  phi' = clip(phi + clip(dphi, +-dmax), +-pmax)"""
import numpy as np
H = 5; F = 3; NPHI = H * F + H; WMAX = 30.0   # WMAX: fixed safety clip on w (hypergradient exact only while inactive)
A = np.array([[0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)
def unpack(phi): phi = np.asarray(phi, float); return phi[:H * F].reshape(H, F), phi[H * F:]
def U(phi, s, p):
    V, u = unpack(phi); f = np.stack([s, p, np.ones_like(s)], -1); m = np.maximum(f @ A.T, 0.0); b = f @ V.T; h = m * b
    return h @ u, f, m, h
def step(w, phi, x, y, xv, yv, dmax, pmax, phis=None, self_update=True):
    phis = phi if phis is None else phis
    g = (x @ w - y) * x; dw, f, m, h = U(phi, g, w); wn = np.clip(w + dw, -WMAX, WMAX)
    e = (xv @ wn - yv) * xv; V, u = unpack(phi)
    HV = u[:, None] * np.einsum("i,ik,ij->kj", e, m, f); Hu = e @ h; Hp = np.concatenate([HV.ravel(), Hu])
    dphi = U(phis, Hp, phi)[0] if self_update else np.zeros(NPHI)
    phin = np.clip(phi + np.clip(dphi, -dmax, dmax), -pmax, pmax)
    return wn, phin, dict(dw=dw, H=Hp, dphi=dphi)
def init_phi(rng, scale=0.01, lr0=0.1):
    """'initial U' (before any outer training): U ~ -lr0 * s plus small seeded noise."""
    phi = scale * rng.normal(size=NPHI); V, u = phi[:H * F].reshape(H, F), phi[H * F:]
    V[0] += np.array([-lr0, 0, 0]); u[0] += 1.0; return phi
def random_phi(rng, scale=0.3): return scale * rng.normal(size=NPHI)
def run_task(t, phi0, dmax, pmax, mode="rec", T=None):
    """mode: rec (commit phi'), frozen (no self-update), fixed_self (self-update weights = phi0 copy)."""
    w = np.zeros(t["X"].shape[1]); phi = np.array(phi0, float); out = []; phis = phi.copy() if mode == "fixed_self" else None
    for k in range(T or len(t["Y"])):
        w, phin, _ = step(w, phi, t["X"][k], t["Y"][k], t["Xv"][k], t["Yv"][k], dmax, pmax, phis=phis, self_update=(mode != "frozen"))
        if mode != "frozen": phi = phin
        out.append(float(np.log10(np.mean((t["Xe"] @ w - t["Ye"]) ** 2))) if np.all(np.isfinite(w)) else 6.0)
    return np.array(out), w, phi
