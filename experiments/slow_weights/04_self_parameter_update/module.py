"""Stateful self-updating module.

ACTIVE PARAMETERS (mutable, used directly as the predictor's matrices):
    twolayer: W1 (K x D), W2 (V x K)        readout: W (V x F)
PROTECTED (never written): the compiled update graph (residual ReGLU, evaluator.run) and,
for readout, the fixed encoder E.

Query path   predict(X): standard layers over self.params only -- no learner state argument.
Sleep step   parameter_read() -> updater graph (neural) -> proposal -> commit() (copy only).
commit() is the ONE essential runtime action that changes parameters: validate, then np.copyto
into the SAME array objects. It performs no arithmetic on values.
"""
import json, hashlib, numpy as np
from evaluator import load_graph, graph_hash, run

def tensor_hash(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

class SelfUpdatingModule:
    def __init__(self, kind, updater_path, params, protected=None):
        self.kind = kind
        self.updater, self.man = load_graph(updater_path)               # read-only arrays
        self.updater_path, self.updater_sha256 = updater_path, graph_hash(self.updater)
        self.params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
        self.protected = {k: np.array(v, copy=True) for k, v in (protected or {}).items()}
        for a in self.protected.values(): a.setflags(write=False)
        self.commit_log = {"accepted": 0, "rejected": 0}

    # ---------------- query path: actual parameter tensors as layer matrices ----------------
    def predict(self, X):
        P, man = self.params, self.man
        if self.kind == "readout":
            f = np.maximum(man["feat_scale"] * (X @ self.protected["E"].T), 0.0)
            return f @ P["W"].T
        z = X @ P["W1"].T
        h = man["gamma"] * z * z
        return h @ P["W2"].T

    # ---------------- explicit parameter read port ----------------
    def _slot(self, name):
        o, shape = self.man["layout"]["slots"][name]; return o, o + int(np.prod(shape)), tuple(shape)

    def parameter_read(self, x, y):
        """Copy current active tensors + one example into an updater stream (activations)."""
        S = np.zeros((self.man["layout"]["dim"], 1))
        for name in self.man["learner_slots"]:
            a, b, _ = self._slot(name); S[a:b, 0] = self.params[name].ravel()
        a, b, _ = self._slot("x"); S[a:b, 0] = x
        a, b, _ = self._slot("y"); S[a:b, 0] = y
        return S

    def propose(self, x, y):
        """Run the protected neural update graph; return proposed new tensors (not applied)."""
        out = run(self.updater, self.parameter_read(x, y))[:, 0]
        prop = {}
        for name in self.man["learner_slots"]:
            a, b, shape = self._slot(name); prop[name] = out[a:b].reshape(shape)
        return prop

    # ---------------- explicit commit port (copy only, atomic) ----------------
    def commit(self, proposal):
        ok = set(proposal) == set(self.params) and all(
            proposal[k].shape == self.params[k].shape and bool(np.isfinite(proposal[k]).all()) for k in self.params)
        if not ok:
            self.commit_log["rejected"] += 1; return False
        for k in self.params:
            np.copyto(self.params[k], proposal[k])
        self.commit_log["accepted"] += 1; return True

    def sleep_step(self, x, y, do_commit=True):
        prop = self.propose(x, y)
        if do_commit: self.commit(prop)
        return prop

    # ---------------- persistence ----------------
    def fingerprint(self):
        return {"params": {k: tensor_hash(v) for k, v in self.params.items()},
                "param_object_ids": {k: id(v) for k, v in self.params.items()},
                "param_data_ptrs": {k: int(v.ctypes.data) for k, v in self.params.items()},
                "protected": {k: tensor_hash(v) for k, v in self.protected.items()},
                "updater_sha256": graph_hash(self.updater)}

    def save(self, path):
        meta = {"kind": self.kind, "updater_path": self.updater_path, "updater_sha256": self.updater_sha256}
        np.savez(path, meta_json=np.frombuffer(json.dumps(meta).encode(), np.uint8),
                 **{"param_" + k: v for k, v in self.params.items()},
                 **{"protected_" + k: v for k, v in self.protected.items()})

    @staticmethod
    def load(path):
        with np.load(path) as z:
            meta = json.loads(bytes(z["meta_json"]).decode())
            params = {k[6:]: z[k] for k in z.files if k.startswith("param_")}
            prot = {k[10:]: z[k] for k in z.files if k.startswith("protected_")}
        m = SelfUpdatingModule(meta["kind"], meta["updater_path"], params, prot)
        assert m.updater_sha256 == meta["updater_sha256"], "updater graph changed"
        return m
