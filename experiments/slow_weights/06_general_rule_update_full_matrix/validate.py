"""VALIDATION + AUDIT (oracle only here and in tests)."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import ast, json, sys, numpy as np
from compile_general import compile_general
from circuit import Circuit
import oracle
FORBIDDEN = ["grad", "backward", "autograd", "torch", "jax", "optim", "sgd", "oracle", "derivative", "jacobian", "clip", "outer"]

def audit():
    rep = {}
    for f in ("circuit.py", "experiment.py"):
        tree = ast.parse(open(f).read())
        ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imps = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        rep[f] = sorted({w for w in FORBIDDEN for x in ids | imps if w in x.lower()})
    fns = {n.name: n for n in ast.walk(ast.parse(open("circuit.py").read())) if isinstance(n, ast.FunctionDef)}
    info = lambda fn: {"binops": sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)}), "calls": sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)})}
    rep["run"], rep["commit_P"] = info(fns["run"]), info(fns["commit_P"])
    rep["checks"] = {"run_allowlisted": set(rep["run"]["binops"]) <= {"MatMult", "Add", "Mult"} and set(rep["run"]["calls"]) <= {"np.maximum"},
                     "commit_P_copy_only": rep["commit_P"]["binops"] == [] and set(rep["commit_P"]["calls"]) <= {"np.copyto", "np.isfinite", "np.isfinite(P_new).all"}}
    return rep

def main(outdir):
    cfg = json.load(open(os.path.join(outdir, "results.json")))["config"]; d = cfg["d"]; rng = np.random.default_rng(31337); rep = {}
    for st in ("full", "diag"):
        c = Circuit(os.path.join(outdir, f"circuit_{st}.npz")); mask = np.ones((d, d), bool) if st == "full" else np.eye(d, dtype=bool); r = {}
        ew = eP = 0.0; clip_hits = 0
        for _ in range(50):
            Pm = rng.normal(0, 0.5, (d, d)) * mask; c.commit_P(c.flat_from_matrix(Pm))
            w, x, xv = rng.normal(size=d), rng.normal(0, rng.uniform(0.3, 2), d), rng.normal(0, rng.uniform(0.3, 2), d); y, yv = rng.normal(size=1), rng.normal(size=1)
            prop, dg = c.forward(w, x, y, xv, yv); wn, Pn = oracle.step(w, Pm, mask, x, y, xv, yv[0], cfg["beta"], cfg["dmax"], cfg["pmax"])
            ew = max(ew, float(np.abs(prop["w"] - wn).max())); eP = max(eP, float(np.abs(prop["P"] - c.flat_from_matrix(Pn)).max()))
            clip_hits += int((np.abs(Pn - Pm)[mask] >= cfg["dmax"] - 1e-15).sum())
        r["one_step_50"] = {"max_abs_err_w": ew, "max_abs_err_P": eP, "meta_step_clip_active_entries": clip_hits}
        tmp = os.path.join(outdir, f"_val_unbounded_{st}.npz"); compile_general(tmp, d, st, 0.3, 1e9, 1e9, np.zeros((d, d))); cu = Circuit(tmp); fe = gm = 0.0
        for _ in range(10):
            Pm = rng.normal(0, 0.3, (d, d)) * mask; cu.commit_P(cu.flat_from_matrix(Pm))
            w, x, xv = rng.normal(size=d), rng.normal(size=d), rng.normal(size=d); y, yv = rng.normal(size=1), rng.normal(size=1)
            implied = -(cu.forward(w, x, y, xv, yv)[0]["P"] - cu.P) / 0.3; fd = np.zeros(len(cu.E))
            for k, (i, j) in enumerate(cu.E):
                E = np.zeros((d, d)); E[i, j] = 1e-6
                fd[k] = (oracle.val_loss(w, Pm + E, x, y, xv, yv) - oracle.val_loss(w, Pm - E, x, y, xv, yv)) / 2e-6
            fe = max(fe, float(np.abs(implied - fd).max())); gm = max(gm, float(np.abs(fd).max()))
        os.remove(tmp); r["meta_gradient_vs_finite_difference"] = {"max_abs_err": fe, "max_abs_meta_gradient": gm, "entries_checked_per_case": len(cu.E)}
        c.commit_P(c.flat_from_matrix(cfg["a0"] * np.eye(d) * mask)); Po = cfg["a0"] * np.eye(d) * mask; wg = np.zeros(d); wo = np.zeros(d); md = 0.0
        q, _ = np.linalg.qr(rng.normal(size=(d, d))); s = np.geomspace(cfg["spec_lo"], cfg["spec_hi"], d); ws = rng.normal(size=d)
        for _ in range(300):
            x, xv = q @ (np.sqrt(s) * rng.normal(size=d)), q @ (np.sqrt(s) * rng.normal(size=d)); y, yv = np.array([ws @ x]), np.array([ws @ xv])
            prop, _ = c.forward(wg, x, y, xv, yv); wg = prop["w"]; c.commit_P(prop["P"])
            wo, Po = oracle.step(wo, Po, mask, x, y, xv, yv[0], cfg["beta"], cfg["dmax"], cfg["pmax"])
            md = max(md, float(np.abs(wg - wo).max()), float(np.abs(c.P_matrix() - Po).max()))
        r["trajectory_300"] = {"max_abs_divergence_w_and_P": md, "P_offdiag_moved": float(np.abs(c.P_matrix() - np.diag(np.diag(c.P_matrix()))).max())}
        allv = np.concatenate([b[k].data for b, bm in zip(c.blocks, c.man["blocks"]) for k in ("G", "Vm", "U") if not (k == "Vm" and bm["tied_active_P"])]); nz = allv[allv != 0]
        r["graph"] = {"n_blocks": len(c.blocks), "stream_dim": c.L["dim"], "widths": [b["width"] for b in c.man["blocks"]], "names": [b["name"] for b in c.man["blocks"]],
                      "fixed_nonzeros": int(nz.size), "fixed_nonzeros_not_pm1": int((~np.isin(nz, [-1, 1])).sum()), "active_P_entries": int(c.P.size),
                      "tied_ok": c.tied_views_ok(), "fixed_sha256": c.fixed_hash()}
        rep[st] = r
    rep["audit"] = audit()
    json.dump(rep, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float); return rep
if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "out"), indent=1, default=float))
