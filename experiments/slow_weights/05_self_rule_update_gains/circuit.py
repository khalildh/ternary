"""RUNTIME. Loads the composite circuit; the active learning-rule tensor A is a single numpy array
that IS the Vm.data of both tied blocks. run() is the generic neural evaluator (allowlisted ops).
commit() is the only writer: validate, then np.copyto (no arithmetic)."""
import json, hashlib, numpy as np, scipy.sparse as sp

def run(blocks, S):
    for b in blocks:
        S = S + b["U"] @ (np.maximum(b["G"] @ S + b["bg"], 0.0) * (b["Vm"] @ S + b["bv"]))
    return S

def _h(arrs):
    h = hashlib.sha256()
    for a in arrs: h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

class RuleCircuit:
    def __init__(self, path):
        with np.load(path) as z:
            self.man = json.loads(bytes(z["manifest_json"]).decode())
            self.A = np.array(z["active_A"], dtype=np.float64)              # ACTIVE learning-rule weights
            self.blocks, self._fixed = [], []
            for i, bm in enumerate(self.man["blocks"]):
                b = {}
                for k in ("G", "Vm", "U"):
                    if k == "Vm" and bm["tied_active_A"]:
                        idx, ptr = z[f"b{i}_Vm_indices"], z[f"b{i}_Vm_indptr"]
                        b[k] = sp.csr_matrix((self.A, idx, ptr), shape=tuple(z[f"b{i}_Vm_shape"]), copy=False)
                        self._fixed += [idx, ptr]
                    else:
                        parts = [z[f"b{i}_{k}_{p}"] for p in ("data", "indices", "indptr")]
                        b[k] = sp.csr_matrix(tuple(parts), shape=tuple(z[f"b{i}_{k}_shape"]), copy=False)
                        self._fixed += [b[k].data, b[k].indices, b[k].indptr]
                for k in ("bg", "bv"):
                    b[k] = z[f"b{i}_{k}"]; self._fixed.append(b[k])
                self.blocks.append(b)
        for a in self._fixed: a.setflags(write=False)                       # protected structure + meta rule
        self.L = self.man["layout"]; self.commits = {"accepted": 0, "rejected": 0}

    def tied_views_ok(self):
        return all(np.shares_memory(b["Vm"].data, self.A) and b["Vm"].data.ctypes.data == self.A.ctypes.data and b["Vm"].data.size == self.A.size for b, bm in zip(self.blocks, self.man["blocks"]) if bm["tied_active_A"])

    def fixed_hash(self): return _h(self._fixed)
    def active_hash(self): return _h([self.A])

    def _put(self, S, k, v): a, b = self.L[k]; S[a:b, 0] = v
    def _get(self, S, k): a, b = self.L[k]; return S[a:b, 0].copy()

    def forward(self, w, x, y, xv, yv):
        """One call. Returns proposals {'w': w', 'A': A'} and diagnostics; changes nothing."""
        S = np.zeros((self.L["dim"], 1))
        for k, v in (("w", w), ("x", x), ("y", y), ("xv", xv), ("yv", yv)): self._put(S, k, v)
        S = run(self.blocks, S)
        return {"w": self._get(S, "w"), "A": self._get(S, "a_new")}, {"p": self._get(S, "p")[0], "pv": self._get(S, "pv")[0], "a_read": self._get(S, "a_r")}

    def commit_A(self, A_new):
        if A_new.shape != self.A.shape or not np.isfinite(A_new).all():
            self.commits["rejected"] += 1; return False
        np.copyto(self.A, A_new); self.commits["accepted"] += 1; return True

    def save(self, src_path, path):
        with np.load(src_path) as z: arrs = {k: z[k] for k in z.files}
        arrs["active_A"] = self.A.copy(); np.savez_compressed(path, **arrs)
