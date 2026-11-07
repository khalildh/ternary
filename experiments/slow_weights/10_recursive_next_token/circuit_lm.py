"""RUNTIME. Generic residual-ReGLU evaluator (S may hold many columns: the same arrays act on every column).
ONE active array self.theta (= phi for the U-circuit; empty for the reduce circuit) is the CSR data of the tied block(s).
run(): matmul/add/mul/np.maximum only. commit(): validate + np.copyto. put/get: layout I/O (copies, no arithmetic)."""
import json, hashlib, numpy as np, scipy.sparse as sp
def run(blocks, S):
    for b in blocks:
        S = S + b["U"] @ (np.maximum(b["G"] @ S + b["bg"], 0.0) * (b["Vm"] @ S + b["bv"]))
    return S
def _h(arrs):
    h = hashlib.sha256()
    for a in arrs: h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
class Circuit:
    def __init__(self, path):
        with np.load(path) as z:
            self.man = json.loads(bytes(z["manifest_json"]).decode()); self.theta = np.array(z["active_P"], dtype=np.float64); self.blocks, self._fixed = [], []
            for i, bm in enumerate(self.man["blocks"]):
                b = {}
                for k in ("G", "Vm", "U"):
                    if k == "Vm" and bm["tied_active_P"]:
                        idx, ptr = z[f"b{i}_Vm_indices"], z[f"b{i}_Vm_indptr"]
                        b[k] = sp.csr_matrix((self.theta, idx, ptr), shape=tuple(z[f"b{i}_Vm_shape"]), copy=False); self._fixed += [idx, ptr]
                    else:
                        parts = [z[f"b{i}_{k}_{p}"] for p in ("data", "indices", "indptr")]
                        b[k] = sp.csr_matrix(tuple(parts), shape=tuple(z[f"b{i}_{k}_shape"]), copy=False); self._fixed += [b[k].data, b[k].indices, b[k].indptr]
                for k in ("bg", "bv"): b[k] = z[f"b{i}_{k}"]; self._fixed.append(b[k])
                self.blocks.append(b)
        for a in self._fixed: a.setflags(write=False)
        self.L = self.man["layout"]; self.commits = {"accepted": 0, "rejected": 0}
    def tied_views_ok(self):
        t = [b for b, bm in zip(self.blocks, self.man["blocks"]) if bm["tied_active_P"]]
        return len(t) > 0 and all(np.shares_memory(b["Vm"].data, self.theta) and b["Vm"].data.size == self.theta.size for b in t)
    def fixed_hash(self): return _h(self._fixed)
    def forward(self, inputs, n_cols):
        S = np.zeros((self.L["dim"], n_cols))
        for k, v in inputs.items(): a, b = self.L[k]; S[a:b, :] = v
        return run(self.blocks, S)
    def get(self, S, k): a, b = self.L[k]; return S[a:b].copy()
    def commit(self, theta_new):
        if theta_new.shape != self.theta.shape or not np.isfinite(theta_new).all():
            self.commits["rejected"] += 1; return False
        np.copyto(self.theta, theta_new); self.commits["accepted"] += 1; return True
    def save(self, src_path, path):
        with np.load(src_path) as z: arrs = {k: z[k] for k in z.files}
        arrs["active_P"] = self.theta.copy(); np.savez_compressed(path, **arrs)
