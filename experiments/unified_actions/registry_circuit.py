"""Frozen numeric registry circuit. Tool definitions live ONLY in weight arrays
(K, B, V, IDV, valid, vocab token table). describe/list read from arrays; this module
never sees the manifest except inside compile()."""
import numpy as np
ID_BITS = 10
SLOTS = 64
VERBS = ["add", "sub", "mul", "max", "min", "rem", "fdiv", "gcd"]
MODS = ["id", "neg", "dbl", "inc", "dec", "sq"]
ORDERS = ["xy", "yx"]
SIGS = ["int,int->int"]
VOCAB = ["<none>"] + VERBS + MODS + ORDERS + SIGS
FIELDS = ["verb", "mod", "order", "sig"]
L = len(FIELDS); VS = len(VOCAB)

def bits(i):
    return np.array([1.0 if (i >> k) & 1 else -1.0 for k in range(ID_BITS)])

def compile_registry(manifest):
    assert len(manifest) <= SLOTS
    K = np.zeros((SLOTS, ID_BITS)); B = np.full(SLOTS, -(ID_BITS - 0.5))
    V = np.zeros((SLOTS, L * VS)); IDV = np.zeros((SLOTS, ID_BITS)); valid = np.zeros(SLOTS)
    for s, t in enumerate(manifest):
        K[s] = bits(t["id"]); IDV[s] = (bits(t["id"]) + 1) / 2; valid[s] = 1
        for f, name in enumerate(FIELDS):
            V[s, f * VS + VOCAB.index(t[name])] = 1.0
    return dict(K=K, B=B, V=V, IDV=IDV, valid=valid, vocab=np.array(VOCAB))

def load(path):
    z = np.load(path, allow_pickle=False); return {k: z[k] for k in z.files}

def describe_tool(W, tool_id):
    gate = (W["K"] @ bits(tool_id) + W["B"] > 0).astype(float)   # exact-match key gate
    if gate.sum() == 0:
        return None
    out = (gate @ W["V"]).reshape(L, -1)
    voc = list(W["vocab"])
    return {FIELDS[f]: voc[int(out[f].argmax())] for f in range(L)}

def list_tools(W):
    rows = W["valid"][:, None] * W["IDV"]                        # masked readout
    ids = (rows * (2 ** np.arange(ID_BITS))).sum(1)
    return sorted(int(round(i)) for i, v in zip(ids, W["valid"]) if v > 0.5)
