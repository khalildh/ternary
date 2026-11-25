"""Validation + audit. Compares graph outputs with the analytic oracle (oracle never feeds
experimental updates), audits source for forbidden ops, and checks weight properties."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import ast, json, sys, time, numpy as np
from evaluator import load_graph, graph_hash, run
import runtime as rt, oracle

FORBIDDEN = ["grad", "backward", "autograd", "torch", "jax", "optim", "sgd", "oracle", "derivative", "outer", "lr"]

def audit_sources():
    rep = {}
    for f in ("evaluator.py", "runtime.py", "experiment.py"):
        src = open(f).read(); tree = ast.parse(src)
        names = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} |
                       {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)})
        imports = sorted({a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} |
                         {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)})
        code_ids = [x.lower() for x in names + imports]
        hits = sorted({w for w in FORBIDDEN for x in code_ids if w in x and not (f == "experiment.py" and x in ("lr",))})
        rep[f] = {"imports": imports, "forbidden_identifier_hits": hits}
    # evaluator.run must use only @, +, relu (np.maximum), *
    tree = ast.parse(open("evaluator.py").read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"][0]
    ops = sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)})
    calls = sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)})
    rep["evaluator.run"] = {"binops": ops, "calls": calls,
                            "allowlisted": set(ops) <= {"MatMult", "Add", "Mult"} and set(calls) <= {"np.maximum"}}
    return rep

def main(outdir):
    t0 = time.perf_counter()
    blocks, man = load_graph(os.path.join(outdir, "graph.npz"))
    h0 = graph_hash(blocks)
    spec = np.load(os.path.join(outdir, "compile_spec_for_oracle.npz"))
    E, scale, lr, V, H, D = spec["E"], float(spec["scale"]), man["lr"], man["V"], man["H"], man["D"]
    rng = np.random.default_rng(42); rep = {}
    # one-step equivalence on varied non-degenerate (dense Gaussian) W, c, y
    e_p, e_W, rel = 0.0, 0.0, 0.0
    for _ in range(50):
        W = rng.normal(0, rng.uniform(0.1, 3), (V, H)); c = rng.normal(0, rng.uniform(0.5, 2), D)
        y = rng.normal(0, rng.uniform(0.1, 3), V)
        p, Wn = rt.call(blocks, man, W, c, y)
        x = oracle.features(E, scale, c); Wref = oracle.sgd_step(W, x, y, lr)
        e_p = max(e_p, np.abs(p - W @ x).max()); e_W = max(e_W, np.abs(Wn - Wref).max())
        rel = max(rel, np.abs(Wn - Wref).max() / np.abs(Wref - W).max())
    rep["one_step_50_cases"] = {"max_abs_err_prediction": e_p, "max_abs_err_Wnext": e_W,
                                "max_err_relative_to_update_size": rel}
    # multi-step trajectory (300 steps, random dense inputs, scaled so SGD stays stable)
    W = rng.normal(0, 1, (V, H)); Wg = W.copy(); Wo = W.copy(); md = 0.0
    for t in range(300):
        c = rng.normal(0, 1, D); y = rng.normal(0, 1, V)
        _, Wg = rt.call(blocks, man, Wg, c, y)
        Wo = oracle.sgd_step(Wo, oracle.features(E, scale, c), y, lr)
        md = max(md, np.abs(Wg - Wo).max())
    rep["trajectory_300_steps"] = {"max_abs_divergence": md, "final_W_norm": float(np.linalg.norm(Wg)),
                                   "final_distance_from_start": float(np.linalg.norm(Wg - W))}
    # zero-lr graph: identity on W
    b0, _ = load_graph(os.path.join(outdir, "graph_lr0_control.npz"))
    W = rng.normal(0, 1, (V, H)); _, Wn = rt.call(b0, man, W, rng.normal(0, 1, D), rng.normal(0, 1, V))
    rep["zero_lr_graph_W_unchanged"] = bool(np.array_equal(W, Wn))
    # weight statistics / ternary check
    allw = np.concatenate([np.ravel(b[k]) for b in blocks for k in b])
    nz = allw[allw != 0]
    rep["fixed_weights"] = {"total_entries_dense": int(allw.size), "nonzero": int(nz.size),
                            "nonzero_in_{-1,+1}": int(np.isin(nz, [-1, 1]).sum()),
                            "nonzero_other_values": int((~np.isin(nz, [-1, 1])).sum()),
                            "all_ternary": bool(np.isin(allw, [-1, 0, 1]).all()),
                            "per_block_shapes": [{k: list(b[k].shape) for k in b} for b in blocks]}
    rep["graph_hash_constant"] = h0 == graph_hash(blocks) == graph_hash(load_graph(os.path.join(outdir, "graph.npz"))[0])
    rep["graph_sha256"] = h0
    rep["source_audit"] = audit_sources()
    rep["wall_s"] = time.perf_counter() - t0
    json.dump(rep, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float)
    return rep

if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "out"), indent=1, default=float))
