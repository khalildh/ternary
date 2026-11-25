"""VALIDATION ONLY: analytic reference for one call of the general circuit."""
import numpy as np
def step(w, Pm, mask, x, y, xv, yv, beta, dmax, pmax):
    g = (w @ x - y) * x; wn = w - Pm @ g; ev = wn @ xv - yv
    m = beta * ev * np.outer(xv, g) * mask
    return wn, np.where(mask, np.clip(Pm + np.clip(m, -dmax, dmax), -pmax, pmax), 0.0)
def val_loss(w, Pm, x, y, xv, yv):
    g = (w @ x - y) * x; return 0.5 * float(np.ravel((w - Pm @ g) @ xv - yv)[0] ** 2)
