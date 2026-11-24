"""ORDINARY BASELINES (plain NumPy, NOT circuits): SGD and Adam on W of the SAME log-linear model, and an interpolated
add-alpha character trigram COUNT model (joint trigram context: more expressive than the log-linear model). All causal."""
import numpy as np
import lm
class SGDm:
    def __init__(self, lr): self.W, self.lr = np.zeros(lm.NW), lr
    def update(self, c): self.W = self.W - self.lr * lm.grad(self.W, c)
class Adamm:
    def __init__(self, lr): self.W, self.lr, self.m, self.v, self.t = np.zeros(lm.NW), lr, np.zeros(lm.NW), np.zeros(lm.NW), 0
    def update(self, c):
        g = lm.grad(self.W, c); self.t += 1; self.m = 0.9 * self.m + 0.1 * g; self.v = 0.999 * self.v + 0.001 * g * g
        self.W = self.W - self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
class Count:
    def __init__(self, a): V = lm.V; self.a, self.c3, self.c2, self.cb, self.c1, self.u = a, np.zeros((V, V, V)), np.zeros((V, V)), np.zeros((V, V)), np.zeros(V), np.zeros(V)
    def probs(self, c):
        p1, p2, y = c; V = lm.V; P1 = (self.u + 1) / (self.u.sum() + V)
        P2 = (self.cb[p1] + self.a * P1) / (self.c1[p1] + self.a)[:, None]; return (self.c3[p2, p1] + self.a * P2) / (self.c2[p2, p1] + self.a)[:, None]
    def ce_acc(self, c): P = self.probs(c); y = c[2]; return float(-np.mean(np.log(P[np.arange(len(y)), y]))), float(np.mean(P.argmax(1) == y))
    def update(self, c):
        p1, p2, y = c; np.add.at(self.c3, (p2, p1, y), 1); np.add.at(self.c2, (p2, p1), 1); np.add.at(self.cb, (p1, y), 1); np.add.at(self.c1, p1, 1); np.add.at(self.u, y, 1)
FLOPS_PER_CHUNK_GRAD = lm.B * (3 * lm.V + 4 * lm.V) + 2 * lm.NW     # approx: logits gather/add, softmax, scatter-add, update
