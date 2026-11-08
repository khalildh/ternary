"""REFERENCE (plain NumPy) of the three levels, used for validation, tests and the pilot ONLY.
Level 0 learner w; level 1 update-rule parameters B (P = B B^T + eps I); level 2 higher-rule params phi (fixed at deployment).
One step: g=(w.x-y)x; v=B^T g; z=B^T xv; w'=w-Bv-eps g; ev=w'.xv-yv;
features per entry (i,j): f1=ev xv_i v_j, f2=ev g_i z_j, f3=B_ij, f4=[i==j];
hand rule: D=beta(f1+f2)   (= -beta dLv/dB, the stage-07 one-step hypergradient)
learned rule: D=u.(relu(Wg f+bg)*(Wv f+bv))+c  (shared per-entry ReGLU network, H hidden units)
B'=clip(B+clip(D,+-dmax),+-bmax)."""
import numpy as np
def features(w, B, x, y, xv, yv, eps):
    g = (w @ x - y) * x; v = B.T @ g; z = B.T @ xv; wn = w - B @ v - eps * g; ev = wn @ xv - yv
    return wn, np.outer(ev * xv, v), np.outer(ev * g, z)
def delta(rule, f1, f2, B):
    if rule["kind"] == "hand": return rule["beta"] * (f1 + f2)
    if rule["kind"] == "none": return np.zeros_like(B)
    p = rule["phi"]; S = np.stack([f1, f2, B, np.eye(B.shape[0])], -1)
    return (np.maximum(S @ np.asarray(p["Wg"]).T + p["bg"], 0.0) * (S @ np.asarray(p["Wv"]).T + p["bv"])) @ np.asarray(p["u"]) + p["c"]
def step(w, B, x, y, xv, yv, rule, eps, dmax, bmax):
    wn, f1, f2 = features(w, B, x, y, xv, yv, eps)
    return wn, np.clip(B + np.clip(delta(rule, f1, f2, B), -dmax, dmax), -bmax, bmax)
def run_task(task, rule, B0, eps, dmax, bmax, ckpts=(25, 50, 100)):
    w = np.zeros(B0.shape[0]); B = B0.copy(); out = {}; traj = []
    for t in range(len(task["Y"])):
        w, B = step(w, B, task["X"][t], task["Y"][t], task["Xv"][t], task["Yv"][t], rule, eps, dmax, bmax)
        if t + 1 in ckpts: out[t + 1] = float(np.log10(np.mean((task["Xe"] @ w - task["Ye"]) ** 2)))
        traj.append((w.copy(), B.copy()))
    return out, traj
