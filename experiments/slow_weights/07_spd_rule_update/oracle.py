"""VALIDATION ONLY: analytic references."""
import numpy as np
def spd_step(w, B, x, y, xv, yv, beta, dmax, bmax, eps):
    g = (w @ x - y) * x; v = B.T @ g; z = B.T @ xv; wn = w - B @ v - eps * g; ev = wn @ xv - yv
    m = beta * ev * (np.outer(xv, v) + np.outer(g, z))
    return wn, np.clip(B + np.clip(m, -dmax, dmax), -bmax, bmax)
def spd_val_loss(w, B, x, y, xv, yv, eps):
    g = (w @ x - y) * x; wn = w - (B @ B.T + eps * np.eye(len(w))) @ g; return 0.5 * float(np.ravel(wn @ xv - yv)[0] ** 2)
def general_step(w, Pm, mask, x, y, xv, yv, beta, dmax, pmax):
    g = (w @ x - y) * x; wn = w - Pm @ g; ev = wn @ xv - yv; m = beta * ev * np.outer(xv, g) * mask
    return wn, np.where(mask, np.clip(Pm + np.clip(m, -dmax, dmax), -pmax, pmax), 0.0)
