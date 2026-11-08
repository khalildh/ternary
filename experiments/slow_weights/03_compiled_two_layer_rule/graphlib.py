"""COMPILE TIME ONLY: tiny builder for residual ReGLU blocks.
Block semantics (evaluated by evaluator.run):  S <- S + U @ (relu(G S + bg) * (Vm S + bv)).
A signed product g*v of two affine read-outs of the stream is compiled as two hidden units,
relu(g)*v and relu(-g)*v, combined with output weights +o and -o (exact in real arithmetic)."""
import json, numpy as np, scipy.sparse as sp

class Layout:
    def __init__(self, spec):
        self.slots, off = {}, 0
        for name, shape in spec:
            n = int(np.prod(shape)); self.slots[name] = (off, shape); off += n
        self.dim = off
    def idx(self, name, *ij):
        off, shape = self.slots[name]
        return off + (int(np.ravel_multi_index(ij, shape)) if ij else 0)
    def to_json(self): return {"dim": self.dim, "slots": {k: [o, list(s)] for k, (o, s) in self.slots.items()}}

class Block:
    def __init__(self, name): self.name, self.rows = name, []   # (gate{}, gbias, value{}, vbias, out{})
    def product(self, gate, value, out):
        neg = lambda d: {k: -v for k, v in d.items()}
        self.rows.append((gate, 0.0, value, 0.0, out))
        self.rows.append((neg(gate), 0.0, value, 0.0, neg(out)))
    def relu(self, gate, out):
        self.rows.append((gate, 0.0, {}, 1.0, out))
    def matrices(self, dim):
        m = len(self.rows)
        G, V, U = sp.lil_matrix((m, dim)), sp.lil_matrix((m, dim)), sp.lil_matrix((dim, m))
        bg, bv = np.zeros((m, 1)), np.zeros((m, 1))
        for r, (g, gb, v, vb, o) in enumerate(self.rows):
            for k, c in g.items(): G[r, k] += c
            for k, c in v.items(): V[r, k] += c
            for k, c in o.items(): U[k, r] += c
            bg[r, 0], bv[r, 0] = gb, vb
        return {"G": G.tocsr(), "bg": bg, "Vm": V.tocsr(), "bv": bv, "U": U.tocsr()}

def save(path, blocks, layout, meta):
    arrs, man = {}, dict(meta, layout=layout.to_json(), blocks=[])
    for i, b in enumerate(blocks):
        M = b.matrices(layout.dim)
        for k in ("G", "Vm", "U"):
            A = M[k]; A.sort_indices()
            arrs[f"b{i}_{k}_data"], arrs[f"b{i}_{k}_indices"], arrs[f"b{i}_{k}_indptr"] = A.data, A.indices, A.indptr
            arrs[f"b{i}_{k}_shape"] = np.array(A.shape)
        arrs[f"b{i}_bg"], arrs[f"b{i}_bv"] = M["bg"], M["bv"]
        man["blocks"].append({"name": b.name, "hidden_width": len(b.rows),
                              "nnz": {k: int(M[k].nnz) for k in ("G", "Vm", "U")}})
    arrs["manifest_json"] = np.frombuffer(json.dumps(man, sort_keys=True).encode(), dtype=np.uint8)
    np.savez_compressed(path, **arrs)
