"""COMPILE TIME ONLY: builds the two fixed learning circuits (constants only; no data used).
readout : f = relu(s_f E c);  p = W f;  W <- W - lr (p-y) f^T
twolayer: z = W1 x; h = g z*z; p = W2 h;  e = p-y
          dh = W2^T e (PRE-update W2);  W2 <- W2 - lr e h^T;  dz = 2 g z * dh;  W1 <- W1 - lr dz x^T
          (squared loss 0.5||p-y||^2, exact gradient for the squared hidden activation)"""
import numpy as np
from graphlib import Layout, Block, save

def compile_readout(path, V, D, F, lr, enc_seed):
    E = np.random.default_rng(enc_seed).normal(0, 1, (F, D)); s_f = 1 / np.sqrt(F / 2)
    L = Layout([("W", (V, F)), ("x", (D,)), ("y", (V,)), ("f", (F,)), ("p", (V,))])
    b0 = Block("encoder_relu")
    for a in range(F):
        b0.relu({L.idx("x", j): s_f * E[a, j] for j in range(D)}, {L.idx("f", a): 1.0})
    b1 = Block("predict_p=Wf")
    for i in range(V):
        for a in range(F):
            b1.product({L.idx("W", i, a): 1.0}, {L.idx("f", a): 1.0}, {L.idx("p", i): 1.0})
    b2 = Block("update_W")
    for i in range(V):
        for a in range(F):
            b2.product({L.idx("p", i): lr, L.idx("y", i): -lr}, {L.idx("f", a): 1.0}, {L.idx("W", i, a): -1.0})
    save(path, [b0, b1, b2], L, {"kind": "readout", "V": V, "D": D, "F": F, "lr": lr, "enc_seed": enc_seed,
                                 "feat_scale": s_f, "learner_slots": ["W"]})
    return {"E": E, "s_f": s_f}

def compile_twolayer(path, V, D, K, lr, gamma):
    L = Layout([("W1", (K, D)), ("W2", (V, K)), ("x", (D,)), ("y", (V,)), ("z", (K,)), ("h", (K,)),
                ("p", (V,)), ("dh", (K,)), ("dz", (K,))])
    b1 = Block("z=W1x")
    for k in range(K):
        for j in range(D):
            b1.product({L.idx("W1", k, j): 1.0}, {L.idx("x", j): 1.0}, {L.idx("z", k): 1.0})
    b2 = Block("h=g*z^2")
    for k in range(K):
        b2.product({L.idx("z", k): gamma}, {L.idx("z", k): 1.0}, {L.idx("h", k): 1.0})
    b3 = Block("p=W2h")
    for i in range(V):
        for k in range(K):
            b3.product({L.idx("W2", i, k): 1.0}, {L.idx("h", k): 1.0}, {L.idx("p", i): 1.0})
    b4 = Block("dh=W2^T(p-y) and W2-=lr(p-y)h^T  [both read pre-update W2]")
    for i in range(V):
        for k in range(K):
            b4.product({L.idx("W2", i, k): 1.0}, {L.idx("p", i): 1.0, L.idx("y", i): -1.0}, {L.idx("dh", k): 1.0})
            b4.product({L.idx("p", i): lr, L.idx("y", i): -lr}, {L.idx("h", k): 1.0}, {L.idx("W2", i, k): -1.0})
    b5 = Block("dz=2g*z*dh")
    for k in range(K):
        b5.product({L.idx("z", k): 2 * gamma}, {L.idx("dh", k): 1.0}, {L.idx("dz", k): 1.0})
    b6 = Block("W1-=lr dz x^T")
    for k in range(K):
        for j in range(D):
            b6.product({L.idx("dz", k): lr}, {L.idx("x", j): 1.0}, {L.idx("W1", k, j): -1.0})
    save(path, [b1, b2, b3, b4, b5, b6], L, {"kind": "twolayer", "V": V, "D": D, "K": K, "lr": lr,
                                             "gamma": gamma, "learner_slots": ["W1", "W2"]})
    return {"gamma": gamma}
