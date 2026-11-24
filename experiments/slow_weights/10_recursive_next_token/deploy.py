"""DEPLOYED STEP (Mac). Boundary per step t:
  EXTERNAL fixed: G = lm.grad(W_t, train chunk); Gv = lm.grad(W', validation chunk)   (softmax CE gradients, NumPy)
  LAYOUT I/O (copies only): place G, W, Gv, H, phi into circuit input rows; read output rows; reshape c terms for the reduce circuit
  CIRCUIT (generic ReGLU evaluator): U on all 1596 learner coordinates (W'), hypergradient terms, their sum H, U on the 20 phi
  coordinates (self-update proposal and clipped phi'), with the SAME U-circuit arrays; commit = copy of the circuit's phi' output.
cS is the circuit whose active array supplies the self-update weights: cS is cU (recursive) or a phi0-copy circuit (feedback cut)."""
import numpy as np
import lm
def w_update(cU, W, G):
    S = cU.forward({"s": G[None], "p": W[None], "gv": 0.0}, W.size); return cU.get(S, "pw")[0]
def hyper(cU, cR, W, G, Gv):
    S = cU.forward({"s": G[None], "p": W[None], "gv": Gv[None]}, W.size); c = cU.get(S, "c")
    return cR.get(cR.forward({"c": c.reshape(-1, 1)}, 1), "H")[:, 0]
def self_update(cS, phi_cur, H):
    S = cS.forward({"s": H[None], "p": phi_cur[None], "gv": 0.0}, H.size); return cS.get(S, "pc")[0], cS.get(S, "d")[0]
def step(cU, cR, W, tr, va, mode="rec", cS=None, ext=None):
    """mode: rec | discard (compute, no commit) | frozen (no self-update path) | ext (external optimizer writes phi from H)."""
    G = lm.grad(W, tr); Wn = w_update(cU, W, G); info = {}
    if mode == "frozen": return Wn, info
    Gv = lm.grad(Wn, va); H = hyper(cU, cR, W, G, Gv); info["H"] = H
    if mode == "ext": cU.commit(ext(cU.theta.copy(), H)); return Wn, info
    phin, d = self_update(cS if cS is not None else cU, cU.theta.copy(), H); info.update(dphi=d, phi_next=phin)
    if mode == "rec": cU.commit(phin)
    return Wn, info
