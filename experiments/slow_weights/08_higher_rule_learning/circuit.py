"""RUNTIME. Composite circuit with ONE active weight array (self.theta) that IS Vm.data of every tied
block. kinds: 'full'/'diag' (theta = entries of P), 'spd' (theta = B, P = B B^T + eps I).
run(): generic neural evaluator. commit(): validate + np.copyto (no arithmetic)."""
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
            self.man = json.loads(bytes(z["manifest_json"]).decode())
            self.theta = np.array(z["active_P"], dtype=np.float64)
            self.blocks, self._fixed = [], []
            for i, bm in enumerate(self.man["blocks"]):
                b = {}
                for k in ("G", "Vm", "U"):
                    if k == "Vm" and bm["tied_active_P"]:
                        idx, ptr = z[f"b{i}_Vm_indices"], z[f"b{i}_Vm_indptr"]
                        b[k] = sp.csr_matrix((self.theta, idx, ptr), shape=tuple(z[f"b{i}_Vm_shape"]), copy=False); self._fixed += [idx, ptr]
                    else:
                        parts = [z[f"b{i}_{k}_{p}"] for p in ("data", "indices", "indptr")]
                        b[k] = sp.csr_matrix(tuple(parts), shape=tuple(z[f"b{i}_{k}_shape"]), copy=False)
                        self._fixed += [b[k].data, b[k].indices, b[k].indptr]
                for k in ("bg", "bv"): b[k] = z[f"b{i}_{k}"]; self._fixed.append(b[k])
                self.blocks.append(b)
        for a in self._fixed: a.setflags(write=False)
        self.L = self.man["layout"]; self.E = [tuple(e) for e in self.man["entries"]]; self.d = self.man["d"]; self.kind = self.man["kind"]
        self.commits = {"accepted": 0, "rejected": 0}

    def tied_views_ok(self):
        t = [b for b, bm in zip(self.blocks, self.man["blocks"]) if bm["tied_active_P"]]
        return len(t) > 0 and all(np.shares_memory(b["Vm"].data, self.theta) and b["Vm"].data.ctypes.data == self.theta.ctypes.data and b["Vm"].data.size == self.theta.size for b in t)
    def n_tied_blocks(self): return sum(bm["tied_active_P"] for bm in self.man["blocks"])
    def fixed_hash(self): return _h(self._fixed)
    def active_hash(self): return _h([self.theta])
    def theta_matrix(self):
        M = np.zeros((self.d, self.d))
        for k, (i, j) in enumerate(self.E): M[i, j] = self.theta[k]
        return M
    def P_matrix(self):
        M = self.theta_matrix()
        return M @ M.T + self.man["eps"] * np.eye(self.d) if self.kind == "spd" else M
    def flat(self, M): return np.array([M[i, j] for (i, j) in self.E])

    def forward(self, w, x, y, xv, yv):
        S = np.zeros((self.L["dim"], 1))
        for k, v in (("w", w), ("x", x), ("y", y), ("xv", xv), ("yv", yv)):
            a, b = self.L[k]; S[a:b, 0] = v
        S = run(self.blocks, S); get = lambda k: S[self.L[k][0]:self.L[k][1], 0].copy()
        return {"w": get("w"), "theta": get(self.man["out_slot"])}, {"read": get("Br" if self.kind == "spd" else "Pr")}

    def commit(self, theta_new):
        if theta_new.shape != self.theta.shape or not np.isfinite(theta_new).all():
            self.commits["rejected"] += 1; return False
        np.copyto(self.theta, theta_new); self.commits["accepted"] += 1; return True

    def save(self, src_path, path):
        with np.load(src_path) as z: arrs = {k: z[k] for k in z.files}
        arrs["active_P"] = self.theta.copy(); np.savez_compressed(path, **arrs)
