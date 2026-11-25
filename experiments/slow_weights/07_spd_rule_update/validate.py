"""VALIDATION + AUDIT (analytic oracle used only here and in tests, never in experimental updates)."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import ast, json, sys, numpy as np
from compile_spd import compile_spd
from circuit import Circuit
import oracle
FORBIDDEN = ["grad", "backward", "autograd", "torch", "jax", "optim", "oracle", "derivative", "jacobian", "clip", "outer", "eigvals", "inv"]

def audit():
    rep = {}
    tree = ast.parse(open("circuit.py").read())
    ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    imps = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    rep["circuit.py_forbidden_hits"] = sorted({w for w in FORBIDDEN for x in ids | imps if w in x.lower()}); rep["circuit.py_imports"] = sorted(imps)
    et = ast.parse(open("experiment.py").read())
    rep["experiment.py_imports"] = sorted({a.name for n in ast.walk(et) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {n.module for n in ast.walk(et) if isinstance(n, ast.ImportFrom)})
    rep["experiment.py_imports_oracle"] = "oracle" in rep["experiment.py_imports"]
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    info = lambda fn: {"binops": sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)}), "calls": sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)})}
    rep["run"], rep["commit"] = info(fns["run"]), info(fns["commit"])
    rep["checks"] = {"run_allowlisted": set(rep["run"]["binops"]) <= {"MatMult", "Add", "Mult"} and set(rep["run"]["calls"]) <= {"np.maximum"},
                     "commit_copy_only": rep["commit"]["binops"] == [] and set(rep["commit"]["calls"]) <= {"np.copyto", "np.isfinite", "np.isfinite(theta_new).all"},
                     "circuit_no_forbidden": rep["circuit.py_forbidden_hits"] == [], "experiment_no_oracle": not rep["experiment.py_imports_oracle"]}
    rep["note"] = "experiment.py also imports baselines.py (plain-NumPy NLMS/Adam comparison arms, declared non-neural)."
    return rep

def main(outdir):
    cfg = json.load(open(os.path.join(outdir, "results.json")))["config"]; s = cfg["spd"]; d = cfg["d"]; rng = np.random.default_rng(31337); r = {}
    c = Circuit(os.path.join(outdir, "circuit_spd.npz")); ew = eB = 0.0; dclip = bclip = 0; mineig = np.inf
    for _ in range(50):
        Bm = rng.normal(0, 0.4, (d, d)); c.commit(c.flat(Bm))
        w, x, xv = rng.normal(size=d), rng.normal(0, rng.uniform(0.3, 2), d), rng.normal(0, rng.uniform(0.3, 2), d); y, yv = rng.normal(size=1), rng.normal(size=1)
        prop, dg = c.forward(w, x, y, xv, yv); wn, Bn = oracle.spd_step(w, Bm, x, y[0], xv, yv[0], s["beta"], s["dmax"], s["bmax"], s["eps"])
        ew = max(ew, float(np.abs(prop["w"] - wn).max())); eB = max(eB, float(np.abs(prop["theta"] - c.flat(Bn)).max()))
        assert np.array_equal(dg["read"], c.theta)
        dclip += int((np.abs(Bn - np.clip(Bm, -s["bmax"], s["bmax"])) >= s["dmax"] - 1e-15).sum()); bclip += int((np.abs(Bn) >= s["bmax"] - 1e-15).sum())
        Mn = Bn @ Bn.T + s["eps"] * np.eye(d); mineig = min(mineig, float(np.linalg.eigvalsh(Mn).min()))
    r["one_step_50"] = {"max_abs_err_w": ew, "max_abs_err_B": eB, "dmax_clip_active_entries": dclip, "bmax_clip_active_entries": bclip, "min_eig_P_after": mineig}
    tmp = os.path.join(outdir, "_val_unbounded_spd.npz"); compile_spd(tmp, d, 0.3, 1e9, 1e9, s["eps"], np.zeros((d, d))); cu = Circuit(tmp); fe = gm = 0.0
    for _ in range(10):
        Bm = rng.normal(0, 0.3, (d, d)); cu.commit(cu.flat(Bm))
        w, x, xv = rng.normal(size=d), rng.normal(size=d), rng.normal(size=d); y, yv = rng.normal(size=1), rng.normal(size=1)
        implied = -(cu.forward(w, x, y, xv, yv)[0]["theta"] - cu.theta) / 0.3; fd = np.zeros(d * d)
        for k, (i, j) in enumerate(cu.E):
            E = np.zeros((d, d)); E[i, j] = 1e-6
            fd[k] = (oracle.spd_val_loss(w, Bm + E, x, y, xv, yv, s["eps"]) - oracle.spd_val_loss(w, Bm - E, x, y, xv, yv, s["eps"])) / 2e-6
        fe = max(fe, float(np.abs(implied - fd).max())); gm = max(gm, float(np.abs(fd).max()))
    os.remove(tmp); r["meta_gradient_dLv_dB_vs_finite_difference"] = {"max_abs_err": fe, "max_abs_meta_gradient": gm, "entries_checked_per_case": d * d, "cases": 10}
    c.commit(c.flat(s["b0"] * np.eye(d))); Bo = s["b0"] * np.eye(d); wg = np.zeros(d); wo = np.zeros(d); md = 0.0; me = np.inf
    q, _ = np.linalg.qr(rng.normal(size=(d, d))); sp_ = np.geomspace(cfg["spec_lo"], cfg["spec_hi"], d); ws = rng.normal(size=d)
    for _ in range(300):
        x, xv = q @ (np.sqrt(sp_) * rng.normal(size=d)), q @ (np.sqrt(sp_) * rng.normal(size=d)); y, yv = np.array([ws @ x]), np.array([ws @ xv])
        prop, _ = c.forward(wg, x, y, xv, yv); wg = prop["w"]; c.commit(prop["theta"])
        wo, Bo = oracle.spd_step(wo, Bo, x, y[0], xv, yv[0], s["beta"], s["dmax"], s["bmax"], s["eps"])
        md = max(md, float(np.abs(wg - wo).max()), float(np.abs(c.theta_matrix() - Bo).max())); me = min(me, float(np.linalg.eigvalsh(c.P_matrix()).min()))
    Pm = c.P_matrix()
    r["trajectory_300"] = {"max_abs_divergence_w_and_B": md, "min_eig_P_along_trajectory": me, "P_offdiag_moved": float(np.abs(Pm - np.diag(np.diag(Pm))).max()), "P_symmetric_err": float(np.abs(Pm - Pm.T).max())}
    fixed = np.concatenate([b[k].data for b, bm in zip(c.blocks, c.man["blocks"]) for k in ("G", "Vm", "U") if not (k == "Vm" and bm["tied_active_P"])]); nz = fixed[fixed != 0]
    r["graph"] = {"n_blocks": len(c.blocks), "stream_dim": c.L["dim"], "names": [b["name"] for b in c.man["blocks"]], "widths": [b["width"] for b in c.man["blocks"]],
                  "fixed_nonzeros": int(nz.size), "fixed_nonzeros_not_pm1": int((~np.isin(nz, [-1, 1])).sum()), "active_B_entries": int(c.theta.size),
                  "tied_blocks": c.n_tied_blocks(), "tied_ok": c.tied_views_ok(), "fixed_sha256": c.fixed_hash()}
    r["audit"] = audit()
    json.dump(r, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float); return r
if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "out"), indent=1, default=float))
