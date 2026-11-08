"""VALIDATION ONLY. Analytic reference SGD for both learners (never used by experiment.py)."""
import numpy as np
def readout_loss(W, x, y, E, s_f):
    f = np.maximum(s_f * (E @ x), 0); return 0.5 * np.sum((W @ f - y) ** 2)
def readout_step(W, x, y, E, s_f, lr):
    f = np.maximum(s_f * (E @ x), 0); return {"W": W - lr * np.outer(W @ f - y, f)}
def twolayer_loss(W1, W2, x, y, g):
    z = W1 @ x; return 0.5 * np.sum((W2 @ (g * z * z) - y) ** 2)
def twolayer_step(W1, W2, x, y, g, lr):
    z = W1 @ x; h = g * z * z; e = W2 @ h - y
    dW2 = np.outer(e, h); dz = 2 * g * z * (W2.T @ e); dW1 = np.outer(dz, x)
    return {"W1": W1 - lr * dW1, "W2": W2 - lr * dW2}
