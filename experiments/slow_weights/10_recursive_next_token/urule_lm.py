"""PLAIN-NUMPY REFERENCE (tests / validation / pilot scoring only; never imported by evaluate.py).
U_phi(s, p) = sum_{k<5} u_k relu(A_k.f) (V_k.f), f = (s, p, 1), A fixed gates {1, s, -s, p, -p}; phi = (V 5x3, u 5): 20 numbers.
Step t (all from phi_t; then commits):
 1 G  = dCE_train/dW at W_t                  [EXTERNAL fixed softmax gradient]
 2 W' = clip(W_t + U_phi(G_e, W_e), +-WMAX)   [circuit]
 3 Gv = dCE_val/dW at W'                       [EXTERNAL fixed softmax gradient]
 4 H  = sum_e Gv_e dU_phi(f_e)/dphi           [circuit: per-coordinate terms + fixed sum]  (exact one-step hypergradient of CE_val(W'))
 5 dphi_q = U_phis(H_q, phi_q)                 [circuit, SAME U; phis = phi (recursive) or phi0 copy (feedback cut)]
 6 phi' = clip(phi + clip(dphi, +-dmax), +-pmax)"""
import numpy as np
import lm
H = 5; F = 3; NPHI = H * F + H; WMAX = 30.0; PMAX = 5.0
A = np.array([[0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)
def unpack(phi): phi = np.asarray(phi, float); return phi[:H * F].reshape(H, F), phi[H * F:]
def U(phi, s, p):
    V_, u = unpack(phi); f = np.stack([s, p, np.ones_like(s)], -1); m = np.maximum(f @ A.T, 0.0); h = m * (f @ V_.T); return h @ u, f, m, h
def hyper(phi, G, W, Gv):
    _, f, m, h = U(phi, G, W); V_, u = unpack(phi)
    return np.concatenate([(u[:, None] * np.einsum("e,ek,ej->kj", Gv, m, f)).ravel(), Gv @ h])
def step(W, phi, ch_tr, ch_va, dmax, phis=None, self_update=True, pmax=PMAX):
    phis = phi if phis is None else phis
    G = lm.grad(W, ch_tr); Wn = np.clip(W + U(phi, G, W)[0], -WMAX, WMAX)
    if not self_update: return Wn, phi, None
    Gv = lm.grad(Wn, ch_va); Hp = hyper(phi, G, W, Gv); d = U(phis, Hp, phi)[0]
    return Wn, np.clip(phi + np.clip(d, -dmax, dmax), -pmax, pmax), {"H": Hp, "dphi": d}
def init_phi(rng, scale=0.01, lr0=1.0):
    phi = scale * rng.normal(size=NPHI); phi[0] -= lr0; phi[H * F] += 1.0; return phi
def run_episode(e, phi0, dmax, mode="rec"):
    W = np.zeros(lm.NW); phi = np.array(phi0, float); phis = phi.copy() if mode == "fixed_self" else None; preq = []
    for tr, va in e["steps"]:
        preq.append(lm.ce_acc(W, tr)[0]); W, phin, _ = step(W, phi, tr, va, dmax, phis=phis, self_update=(mode != "frozen"))
        preq.append(lm.ce_acc(W, va)[0])
        if mode != "frozen": phi = phin
    return float(np.mean(preq)), lm.ce_acc(W, e["held"]), W, phi
