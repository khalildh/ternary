"""VALIDATION ONLY: analytic reference for one call of the composite rule circuit."""
import numpy as np
def step(w, A, x, y, xv, yv, beta, dmax, amin, amax):
    g = (w @ x - y) * x; wn = w - A * g; ev = wn @ xv - yv
    m = beta * ev * xv * g                                   # = -beta dLv/dA
    return wn, np.clip(A + np.clip(m, -dmax, dmax), amin, amax), m
def val_loss(w, A, x, y, xv, yv):
    g = (w @ x - y) * x; return 0.5 * float(np.ravel((w - A * g) @ xv - yv)[0] ** 2)
