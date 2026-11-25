"""VALIDATION ONLY (never used to produce experimental updates): analytic reference SGD for
squared error 0.5||Wx - y||^2 on features x = relu(scale*E c)."""
import numpy as np
def features(E, scale, c): return np.maximum(scale * (E @ c), 0.0)
def sgd_step(W, x, y, lr): return W - lr * np.outer(W @ x - y, x)
