"""ORDINARY-OPTIMIZER BASELINES (plain NumPy, NOT neural circuits; used only as comparison arms)."""
import numpy as np
class NLMS:
    def __init__(self, d, mu): self.w, self.mu = np.zeros(d), mu
    def step(self, x, y): e = self.w @ x - y; self.w = self.w - self.mu * e * x / (x @ x + 1e-12)
class Adam:
    def __init__(self, d, lr, b1=0.9, b2=0.999, eps=1e-8): self.w, self.lr, self.b1, self.b2, self.eps = np.zeros(d), lr, b1, b2, eps; self.m = np.zeros(d); self.v = np.zeros(d); self.t = 0
    def step(self, x, y):
        s = (self.w @ x - y) * x; self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * s; self.v = self.b2 * self.v + (1 - self.b2) * s * s
        mh, vh = self.m / (1 - self.b1 ** self.t), self.v / (1 - self.b2 ** self.t); self.w = self.w - self.lr * mh / (np.sqrt(vh) + self.eps)
class SGD:
    def __init__(self, d, lr): self.w, self.lr = np.zeros(d), lr
    def step(self, x, y): self.w = self.w - self.lr * (self.w @ x - y) * x
FLOPS_PER_UPDATE = {"SGD": 4 * 6, "NLMS": 6 * 6 + 2, "Adam": 14 * 6}   # approximate multiply-adds per labelled update (d=6)
def ols(X, Y): return np.linalg.lstsq(X, Y, rcond=None)[0]           # information/compute reference, not an online learner
