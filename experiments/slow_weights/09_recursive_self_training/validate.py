"""VALIDATION + AUDIT (Mac). Reference forwards (urule) used ONLY here and in tests, never in evaluate.py."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import ast, json, sys, numpy as np
import tasks as tk, urule as R
from circuit_rst import Circuit
FORBIDDEN = ["torch", "autograd", "backward", "grad", "optim", "urule", "train_outer", "jacobian", "clip", "tanh", "adam"]
def audit():
    rep = {}; tree = ast.parse(open("circuit_rst.py").read())
    ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    rep["circuit_forbidden_hits"] = sorted({w for w in FORBIDDEN for x in ids if w in x.lower()})
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    info = lambda fn: {"binops": sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)}), "calls": sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)})}
    rep["run"], rep["commit"] = info(fns["run"]), info(fns["commit"])
    et = ast.parse(open("evaluate.py").read()); imps = {a.name for n in ast.walk(et) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {n.module for n in ast.walk(et) if isinstance(n, ast.ImportFrom)}
    rep["evaluate_imports"] = sorted(i for i in imps if i)
    theta_writes = [ast.unparse(n) for n in ast.walk(et) if isinstance(n, (ast.Assign, ast.AugAssign)) and "theta" in ast.unparse(n.targets[0] if isinstance(n, ast.Assign) else n.target)]
    ext_calls = sorted({ast.unparse(n) for n in ast.walk(et) if isinstance(n, ast.Call) and "ExtAdam(" in ast.unparse(n)})
    rep["evaluate_direct_theta_assignments"] = theta_writes; rep["ExtAdam_constructions"] = ext_calls
    rep["checks"] = {"run_allowlisted": set(rep["run"]["binops"]) <= {"MatMult", "Add", "Mult"} and set(rep["run"]["calls"]) <= {"np.maximum"},
                     "commit_copy_only": rep["commit"]["binops"] == [] and set(rep["commit"]["calls"]) <= {"np.copyto", "np.isfinite", "np.isfinite(theta_new).all"},
                     "circuit_no_forbidden": rep["circuit_forbidden_hits"] == [], "evaluate_no_torch_or_reference": not ({"torch", "urule", "train_outer"} & imps),
                     "no_direct_theta_assignment_in_evaluate": theta_writes == []}
    return rep
def main(outdir="out", trained="trained"):
    rep = {"seeds": {}}; rng = np.random.default_rng(4242)
    for seed in range(5):
        art = json.load(open(os.path.join(trained, f"seed{seed}.json"))); dmax = art["selected"]["rec"]["dmax"]; pmax = art["cfg"]["pmax"]; P0 = np.array(art["rec"]["phi0"]); r = {}
        for mode in ("rec", "fixed_self", "none"):
            path = os.path.join(outdir, f"circuit_{mode}_pre_seed{seed}.npz" if mode != "fixed_self" else f"circuit_fixed_self_pre_seed{seed}.npz"); c = Circuit(path); e = {"w": 0.0, "phi": 0.0, "H": 0.0, "dphi": 0.0}
            for _ in range(30):
                phi = np.clip(P0 + rng.normal(0, 0.05, P0.size), -pmax, pmax); phis = np.clip(P0 + rng.normal(0, 0.05, P0.size), -pmax, pmax) if mode == "fixed_self" else None
                c.commit(np.concatenate([phi, phis]) if mode == "fixed_self" else phi)
                w, x, xv = rng.normal(size=tk.D), rng.normal(size=tk.D), rng.normal(size=tk.D); y, yv = rng.normal(size=1), rng.normal(size=1)
                pr, rd = c.forward(w, x, y, xv, yv); wn, phn, dd = R.step(w, phi, x, y[0], xv, yv[0], dmax, pmax, phis=phis, self_update=(mode != "none"))
                e["w"] = max(e["w"], float(np.abs(pr["w"] - wn).max())); e["phi"] = max(e["phi"], float(np.abs(pr["theta"][:P0.size] - phn).max()))
                e["H"] = max(e["H"], float(np.abs(rd["H"] - dd["H"]).max())); e["dphi"] = max(e["dphi"], float(np.abs(rd["dphi"] - dd["dphi"]).max()))
            r[mode] = {"one_step_30_max_err": e, "tied_ok": c.tied_views_ok(), "n_tied_blocks": c.n_tied_blocks(), "n_blocks": len(c.blocks), "stream_dim": c.L["dim"],
                       "fixed_sha256": c.fixed_hash(), "protected_writable": any(a.flags.writeable for a in c._fixed),
                       "nan_commit_rejected": not c.commit(np.full_like(c.theta, np.nan)), "theta_size": int(c.theta.size)}
        # torch fixtures (box outer-training code) vs deployed circuit
        fx = 0.0
        for key, cname, commit in (("rec_phi0rec", "rec_pre", True), ("frozen_phi0frz", "none_frz", False)):
            for f in art["torch_fixtures"][key]:
                t = tk.make_task(*[(np.array(g["R"]), np.array(g["spec"])) for g in art["train_geometries"]][f["geom"]], f["task_seed"]); c = Circuit(os.path.join(outdir, f"circuit_{cname}_seed{seed}.npz")); w = np.zeros(tk.D)
                for s in range(tk.T):
                    pr, _ = c.forward(w, t["X"][s], t["Y"][s:s+1], t["Xv"][s], t["Yv"][s:s+1]); w = pr["w"]
                    if commit: c.commit(pr["theta"])
                    if str(s + 1) in f["traj"]: fx = max(fx, float(np.abs(w - np.array(f["traj"][str(s + 1)]["w"])).max()), float(np.abs(c.theta - np.array(f["traj"][str(s + 1)]["phi"])).max()))
        r["torch_fixture_traj_max_err"] = fx
        t = tk.make_task(*[(np.array(g["R"]), np.array(g["spec"])) for g in art["train_geometries"]][1], 991_000_000 + seed); tr = {}
        for mode in ("rec", "fixed_self"):
            c = Circuit(os.path.join(outdir, f"circuit_rec_pre_seed{seed}.npz" if mode == "rec" else f"circuit_fixed_self_pre_seed{seed}.npz")); w = np.zeros(tk.D); phi = P0.copy(); phis = P0.copy() if mode == "fixed_self" else None; err = 0.0
            for s in range(tk.T):
                pr, _ = c.forward(w, t["X"][s], t["Y"][s:s+1], t["Xv"][s], t["Yv"][s:s+1]); c.commit(pr["theta"]); w2, phi, _ = R.step(w, phi, t["X"][s], t["Y"][s], t["Xv"][s], t["Yv"][s], dmax, pmax, phis=phis)
                err = max(err, float(np.abs(pr["w"] - w2).max()), float(np.abs(c.theta[:P0.size] - phi).max())); w = pr["w"]
            tr[mode] = err
        r["numpy_ref_traj100_max_err"] = tr; rep["seeds"][str(seed)] = r
    rep["audit"] = audit(); json.dump(rep, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float); return rep
if __name__ == "__main__": print(json.dumps(main(*sys.argv[1:]), indent=1, default=float)[:3000])
