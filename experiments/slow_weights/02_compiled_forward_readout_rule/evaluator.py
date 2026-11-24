"""RUNTIME. Generic evaluator for a serialized residual-ReGLU graph. Allowed ops only:
matrix multiply (@), elementwise add, relu (np.maximum(.,0)), elementwise multiply.
It contains no learning rule, gradient, derivative, or optimizer code."""
import json, hashlib, numpy as np

def load_graph(path):
    with np.load(path) as z:
        man = json.loads(bytes(z["manifest_json"]).decode())
        blocks = [{k: z[f"b{i}_{k}"] for k in ("G", "bg", "Vm", "bv", "U")} for i in range(man["n_blocks"])]
    for b in blocks:
        for a in b.values():
            a.setflags(write=False)
    return blocks, man

def graph_hash(blocks):
    h = hashlib.sha256()
    for b in blocks:
        for k in ("G", "bg", "Vm", "bv", "U"):
            h.update(k.encode()); h.update(np.ascontiguousarray(b[k]).tobytes())
    return h.hexdigest()

def run(blocks, s):
    for b in blocks:
        s = s + b["U"] @ (np.maximum(b["G"] @ s + b["bg"], 0.0) * (b["Vm"] @ s + b["bv"]))
    return s
