"""VALIDATION + AUDIT. oracle.py is used only here and in tests."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import ast, json, sys, numpy as np
from module import SelfUpdatingModule, tensor_hash
from evaluator import run
import oracle

FORBIDDEN = ["grad", "backward", "autograd", "torch", "jax", "optim", "sgd", "oracle", "derivative", "outer", "jacobian"]

def _fn(tree, cls, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == cls:
            return [f for f in n.body if isinstance(f, ast.FunctionDef) and f.name == name][0]
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name][0]

def audit():
    rep = {}
    for f in ("evaluator.py", "module.py", "experiment.py"):
        tree = ast.parse(open(f).read())
        ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imps = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | \
               {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        rep[f] = {"forbidden_hits": sorted({w for w in FORBIDDEN for x in ids | imps if w in x.lower()})}
    def info(fn):
        return {"binops": sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)}),
                "calls": sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}),
                "attributes_read": sorted({ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"})}
    ev, mo = ast.parse(open("evaluator.py").read()), ast.parse(open("module.py").read())
    rep["neural_evaluator run()"] = info(_fn(ev, None, "run"))
    rep["query predict()"] = info(_fn(mo, "SelfUpdatingModule", "predict"))
    rep["parameter_read()"] = info(_fn(mo, "SelfUpdatingModule", "parameter_read"))
    rep["commit()"] = info(_fn(mo, "SelfUpdatingModule", "commit"))
    rep["checks"] = {
        "evaluator_ops_allowlisted": set(rep["neural_evaluator run()"]["binops"]) <= {"MatMult", "Add", "Mult"} and set(rep["neural_evaluator run()"]["calls"]) <= {"np.maximum"},
        "predict_reads_only_params_protected_man": set(rep["query predict()"]["attributes_read"]) <= {"self.params", "self.protected", "self.man", "self.kind"},
        "commit_no_arithmetic": rep["commit()"]["binops"] == [] and set(rep["commit()"]["calls"]) <= {"set", "all", "bool", "np.isfinite", "proposal[k].shape", "np.copyto", "np.isfinite(proposal[k]).all"},
    }
    return rep

def main(outdir):
    spec = np.load(os.path.join(outdir, "oracle_spec.npz")); E, s_f, g = spec["E"], float(spec["s_f"]), float(spec["gamma"])
    rng = np.random.default_rng(77); rep = {}
    for kind in ("readout", "twolayer"):
        path = os.path.join(outdir, f"updater_{kind}.npz"); r = {}
        def mk():
            if kind == "readout": return SelfUpdatingModule(kind, path, {"W": rng.normal(0, 1, (16, 96))}, {"E": E})
            return SelfUpdatingModule(kind, path, {"W1": rng.normal(0, 1, (32, 32)), "W2": rng.normal(0, 1, (16, 32))})
        err = qerr = 0.0; commit_exact = ids_same = True
        for _ in range(30):
            m = mk(); x = rng.normal(0, rng.uniform(0.1, 0.5), 32); y = rng.normal(0, 1, 16)
            before = {k: v.copy() for k, v in m.params.items()}; ids = {k: id(v) for k, v in m.params.items()}
            ref = oracle.readout_step(before["W"], x, y, E, s_f, m.man["lr"]) if kind == "readout" else \
                  oracle.twolayer_step(before["W1"], before["W2"], x, y, g, m.man["lr"])
            # query path vs updater's internal prediction slot (same function, different machinery)
            out = run(m.updater, m.parameter_read(x, y))[:, 0]; o, shp = m.man["layout"]["slots"]["p"]
            qerr = max(qerr, float(np.abs(m.predict(x[None])[0] - out[o:o + shp[0]]).max()))
            prop = m.propose(x, y)
            err = max(err, max(float(np.abs(prop[k] - ref[k]).max()) for k in ref))
            m.commit(prop)
            commit_exact &= all(np.array_equal(m.params[k], prop[k]) for k in prop)
            ids_same &= all(id(m.params[k]) == ids[k] for k in ids)
        r["one_step_30_cases"] = {"max_abs_err_proposal_vs_oracle": err, "commit_bitwise_equals_proposal": commit_exact,
                                  "same_param_objects_after_commit": ids_same, "query_vs_updater_prediction_max_abs": qerr}
        # 200-step trajectory of ACTIVE tensors vs oracle
        m = mk(); L = {k: v.copy() for k, v in m.params.items()}; md = 0.0
        for _ in range(200):
            x = rng.choice([-1.0, 1.0], 32) / np.sqrt(32); y = np.eye(16)[rng.integers(0, 16)]
            m.sleep_step(x, y, True)
            L = oracle.readout_step(L["W"], x, y, E, s_f, m.man["lr"]) if kind == "readout" else oracle.twolayer_step(L["W1"], L["W2"], x, y, g, m.man["lr"])
            md = max(md, max(float(np.abs(m.params[k] - L[k]).max()) for k in L))
        r["trajectory_200_steps_active_tensors_max_abs_divergence"] = md
        rep[kind] = r
    rep["audit"] = audit()
    json.dump(rep, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float); return rep

if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "out"), indent=1, default=float))
