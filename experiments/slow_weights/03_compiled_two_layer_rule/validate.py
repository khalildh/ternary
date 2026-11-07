"""VALIDATION + AUDIT (separate from learning quality). Oracle is used only here."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import ast, json, sys, time, numpy as np
from evaluator import load_graph, graph_hash
import runtime as rt, oracle

FORBIDDEN = ["grad", "backward", "autograd", "torch", "jax", "optim", "sgd", "oracle", "derivative", "outer", "jacobian"]

def audit_sources():
    rep = {}
    for f in ("evaluator.py", "runtime.py", "experiment.py"):
        tree = ast.parse(open(f).read())
        ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imps = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | \
               {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        rep[f] = {"imports": sorted(imps), "forbidden_hits": sorted({w for w in FORBIDDEN for x in ids | imps if w in x.lower()})}
    fn = [n for n in ast.parse(open("evaluator.py").read()).body if isinstance(n, ast.FunctionDef) and n.name == "run"][0]
    ops = sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)})
    calls = sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)})
    rep["evaluator.run"] = {"binops": ops, "calls": calls,
                            "allowlisted": set(ops) <= {"MatMult", "Add", "Mult"} and set(calls) <= {"np.maximum"}}
    return rep

def graph_stats(blocks, man):
    vals = np.concatenate([b[k].data for b in blocks for k in ("G", "Vm", "U")] + [np.ravel(b[k]) for b in blocks for k in ("bg", "bv")])
    nz = vals[vals != 0]; dim = man["layout"]["dim"]
    widths = [b["hidden_width"] for b in man["blocks"]]
    dense_entries = sum(3 * w * dim + 2 * w for w in widths)
    return {"stream_dim": dim, "n_blocks": len(widths), "hidden_widths": widths, "block_names": [b["name"] for b in man["blocks"]],
            "stored_nonzeros": int(nz.size), "dense_equivalent_entries": int(dense_entries),
            "dense_equivalent_MB_float64": dense_entries * 8 / 1e6,
            "nonzero_pm1": int(np.isin(nz, [-1, 1]).sum()), "nonzero_other": int((~np.isin(nz, [-1, 1])).sum()),
            "distinct_non_pm1_values_sample": sorted(set(np.round(nz[~np.isin(nz, [-1, 1])], 6).tolist()))[:6],
            "all_ternary": bool(np.isin(nz, [-1, 1]).all())}

def fd_grad(loss, P, eps=1e-6):
    G = {}
    for k in P:
        G[k] = np.zeros_like(P[k])
        for idx in np.ndindex(P[k].shape):
            a = {q: v.copy() for q, v in P.items()}; b = {q: v.copy() for q, v in P.items()}
            a[k][idx] += eps; b[k][idx] -= eps
            G[k][idx] = (loss(a) - loss(b)) / (2 * eps)
    return G

def main(outdir):
    t0 = time.perf_counter(); rep = {}
    spec = np.load(os.path.join(outdir, "oracle_spec.npz")); E, s_f, gamma = spec["E"], float(spec["s_f"]), float(spec["gamma"])
    rng = np.random.default_rng(2026)
    for kind in ("readout", "twolayer"):
        G = load_graph(os.path.join(outdir, f"graph_{kind}.npz")); G0 = load_graph(os.path.join(outdir, f"graph_{kind}_lr0.npz"))
        man = G[1]; lr, V, D = man["lr"], man["V"], man["D"]; h0 = graph_hash(G[0])
        def rand_learner(sc):
            if kind == "readout": return {"W": rng.normal(0, sc, (V, man["F"]))}
            return {"W1": rng.normal(0, sc, (man["K"], D)), "W2": rng.normal(0, sc, (V, man["K"]))}
        def ostep(L, x, y):
            return oracle.readout_step(L["W"], x, y, E, s_f, lr) if kind == "readout" else oracle.twolayer_step(L["W1"], L["W2"], x, y, gamma, lr)
        def oloss(L, x, y):
            return oracle.readout_loss(L["W"], x, y, E, s_f) if kind == "readout" else oracle.twolayer_loss(L["W1"], L["W2"], x, y, gamma)
        r = {"graph": graph_stats(*G)}
        # one-step: 30 dense non-degenerate random cases (Gaussian x, y; not one-hot)
        err, rel, changed = 0.0, 0.0, True
        for _ in range(30):
            L = rand_learner(rng.uniform(0.3, 1.5)); x = rng.normal(0, rng.uniform(0.1, 0.5), D); y = rng.normal(0, 1, V)
            p, Ln = rt.call(*G, L, x, y); Lo = ostep(L, x, y)
            for k in L:
                err = max(err, np.abs(Ln[k] - Lo[k]).max()); rel = max(rel, np.abs(Ln[k] - Lo[k]).max() / (np.abs(Lo[k] - L[k]).max() + 1e-300))
                changed &= bool((Ln[k] != L[k]).any())
        r["one_step_30_cases"] = {"max_abs_err": err, "max_err_relative_to_update": rel, "all_learner_matrices_changed": changed}
        # finite differences of the loss vs graph-implied gradient (L - L_next)/lr, small case
        L = rand_learner(0.8); x = rng.normal(0, 0.3, D); y = rng.normal(0, 1, V)
        _, Ln = rt.call(*G, L, x, y); fd = fd_grad(lambda P: oloss(P, x, y), L)
        r["finite_difference"] = {k: {"max_abs_err": float(np.abs((L[k] - Ln[k]) / lr - fd[k]).max()),
                                      "grad_max_abs": float(np.abs(fd[k]).max()), "n_params": int(L[k].size)} for k in L}
        # 300-step trajectory: random unit-norm +-1 codes, one-hot targets
        Lg = rand_learner(0.0 if kind == "readout" else 1.0)
        if kind == "twolayer": Lg["W2"] = np.zeros_like(Lg["W2"])
        Lo = {k: v.copy() for k, v in Lg.items()}; L_start = {k: v.copy() for k, v in Lg.items()}; md = 0.0
        for _ in range(300):
            x = rng.choice([-1.0, 1.0], D) / np.sqrt(D); y = np.eye(V)[rng.integers(0, V)]
            _, Lg = rt.call(*G, Lg, x, y); Lo = ostep(Lo, x, y)
            md = max(md, max(np.abs(Lg[k] - Lo[k]).max() for k in Lg))
        r["trajectory_300_steps"] = {"max_abs_divergence": md,
                                     "distance_moved": {k: float(np.linalg.norm(Lg[k] - L_start[k])) for k in Lg}}
        L = rand_learner(1.0); _, Ln = rt.call(*G0, L, rng.normal(0, 0.3, D), rng.normal(0, 1, V))
        r["lr0_graph_learner_unchanged"] = all(np.array_equal(L[k], Ln[k]) for k in L)
        r["graph_hash_constant"] = h0 == graph_hash(G[0]) == graph_hash(load_graph(os.path.join(outdir, f"graph_{kind}.npz"))[0])
        r["graph_sha256"] = h0
        rep[kind] = r
    rep["source_audit"] = audit_sources(); rep["wall_s"] = time.perf_counter() - t0
    json.dump(rep, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float)
    return rep

if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "out"), indent=1, default=float))
