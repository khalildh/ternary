"""RUNTIME loop helpers. Only packs inputs into the stream, calls the generic evaluator,
and reads output slots. No learning arithmetic happens here."""
import numpy as np
from evaluator import run

def pack(man, W, c, y):
    L = man["layout"]; s = np.zeros(L["dim"])
    s[L["W"][0]:L["W"][1]] = W.ravel(); s[L["c"][0]:L["c"][1]] = c; s[L["y"][0]:L["y"][1]] = y
    return s

def call(blocks, man, W, c, y):
    """One forward call: returns (prediction p computed with the incoming W, W_next)."""
    L = man["layout"]; out = run(blocks, pack(man, W, c, y))
    return out[L["p"][0]:L["p"][1]].copy(), out[L["W"][0]:L["W"][1]].reshape(man["V"], man["H"]).copy()

def predict(blocks, man, W, c):          # same graph; W_next output simply not committed
    return call(blocks, man, W, c, np.zeros(man["V"]))[0]
