"""RUNTIME: generic evaluator for a serialized residual-ReGLU graph with static sparse matrices.
run() uses only: matrix multiply (@), add (+), relu (np.maximum(.,0)), elementwise multiply (*).
No learning rule, loss, gradient or optimizer code lives here."""
import json, hashlib, numpy as np, scipy.sparse as sp

def load_graph(path):
    with np.load(path) as z:
        man = json.loads(bytes(z["manifest_json"]).decode()); blocks = []
        for i in range(len(man["blocks"])):
            b = {}
            for k in ("G", "Vm", "U"):
                parts = [z[f"b{i}_{k}_{p}"] for p in ("data", "indices", "indptr")]
                for a in parts: a.setflags(write=False)
                b[k] = sp.csr_matrix(tuple(parts), shape=tuple(z[f"b{i}_{k}_shape"]), copy=False)
            for k in ("bg", "bv"):
                b[k] = z[f"b{i}_{k}"]; b[k].setflags(write=False)
            blocks.append(b)
    return blocks, man

def graph_hash(blocks):
    h = hashlib.sha256()
    for b in blocks:
        for k in ("G", "Vm", "U"):
            for a in (b[k].data, b[k].indices, b[k].indptr, np.array(b[k].shape)):
                h.update(np.ascontiguousarray(a).tobytes())
        for k in ("bg", "bv"):
            h.update(np.ascontiguousarray(b[k]).tobytes())
    return h.hexdigest()

def run(blocks, S):
    for b in blocks:
        S = S + b["U"] @ (np.maximum(b["G"] @ S + b["bg"], 0.0) * (b["Vm"] @ S + b["bv"]))
    return S
