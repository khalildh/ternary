"""RUNTIME: pack learner state + input + target into stream columns, call graph, read slots."""
import numpy as np
from evaluator import run

def _sl(man, name):
    o, shape = man["layout"]["slots"][name]; return o, o + int(np.prod(shape)), tuple(shape)

def pack(man, learner, X, Y):
    n = X.shape[0]; S = np.zeros((man["layout"]["dim"], n))
    for name, A in learner.items():
        a, b, _ = _sl(man, name); S[a:b, :] = A.reshape(-1, 1)
    a, b, _ = _sl(man, "x"); S[a:b, :] = X.T
    a, b, _ = _sl(man, "y"); S[a:b, :] = Y.T
    return S

def call(blocks, man, learner, x, y):
    """One forward call (single example): returns (p computed with incoming learner, learner_next)."""
    out = run(blocks, pack(man, learner, x[None, :], y[None, :]))[:, 0]
    nxt = {}
    for name in man["learner_slots"]:
        a, b, shape = _sl(man, name); nxt[name] = out[a:b].reshape(shape).copy()
    a, b, _ = _sl(man, "p")
    return out[a:b].copy(), nxt

def predict(blocks, man, learner, X):
    """Batched predictions; each column carries the same learner; W_next outputs are discarded."""
    out = run(blocks, pack(man, learner, X, np.zeros((X.shape[0], man["V"]))))
    a, b, _ = _sl(man, "p"); return out[a:b, :].T
