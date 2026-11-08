"""VALIDATION + AUDIT (Mac). Reference forwards (rules_np) are used ONLY here and in tests, never in evaluate.py."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import ast, json, sys, numpy as np
import tasks as tk, rules_np as rn
from circuit import Circuit
FORBIDDEN = ["torch", "autograd", "backward", "grad", "optim", "rules_np", "train_outer", "jacobian", "clip", "outer", "tanh"]
def audit():
    rep = {}; tree = ast.parse(open("circuit.py").read())
    ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    rep["circuit_forbidden_hits"] = sorted({w for w in FORBIDDEN for x in ids if w in x.lower()})
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    info = lambda fn: {"binops": sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)}), "calls": sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)})}
    rep["run"], rep["commit"] = info(fns["run"]), info(fns["commit"])
    et = ast.parse(open("evaluate.py").read()); imps = {a.name for n in ast.walk(et) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {n.module for n in ast.walk(et) if isinstance(n, ast.ImportFrom)}
    rep["evaluate_imports"] = sorted(i for i in imps if i)
    rep["checks"] = {"run_allowlisted": set(rep["run"]["binops"]) <= {"MatMult", "Add", "Mult"} and set(rep["run"]["calls"]) <= {"np.maximum"},
                     "commit_copy_only": rep["commit"]["binops"] == [] and set(rep["commit"]["calls"]) <= {"np.copyto", "np.isfinite", "np.isfinite(theta_new).all"},
                     "circuit_no_forbidden": rep["circuit_forbidden_hits"] == [], "evaluate_no_torch_or_reference": not ({"torch", "rules_np", "train_outer"} & imps)}
    return rep
def main(outdir="out", trained="trained"):
    rep = {"seeds": {}}; rng = np.random.default_rng(4242)
    for seed in range(5):
        art = json.load(open(os.path.join(trained, f"seed{seed}.json"))); c = art["cfg"]; r = {}
        for nm, rule, dmax in (("learned", {"kind": "learned", "phi": art["learned"]["phi"]}, art["learned"]["dmax"]),
                               ("hand_outer_trained", {"kind": "hand", "beta": float(np.exp(art["hand"]["phi"]["log_beta"]))}, art["hand"]["dmax"])):
            circ = Circuit(os.path.join(outdir, f"circuit_{nm}_seed{seed}.npz")); ew = eB = 0.0; clip_hits = 0
            for _ in range(30):
                Bm = rng.normal(0, 0.4, (tk.D, tk.D)); circ.commit(circ.flat(Bm)); w, x, xv = rng.normal(size=tk.D), rng.normal(size=tk.D), rng.normal(size=tk.D); y, yv = rng.normal(size=1), rng.normal(size=1)
                pr, dg = circ.forward(w, x, y, xv, yv); wn, Bn = rn.step(w, Bm, x, y[0], xv, yv[0], rule, c["eps"], dmax, c["bmax"])
                ew = max(ew, float(np.abs(pr["w"] - wn).max())); eB = max(eB, float(np.abs(pr["theta"] - circ.flat(Bn)).max())); assert np.array_equal(dg["read"], circ.theta)
                _, f1, f2 = rn.features(w, Bm, x, y[0], xv, yv[0], c["eps"]); clip_hits += int((np.abs(rn.delta(rule, f1, f2, Bm)) > dmax).sum())
            # trajectory equality vs torch (box, float64) fixtures and vs NumPy reference over a full 100-step task
            ref = art["learned" if nm == "learned" else "hand"]["torch_reference"]; geoms = [(np.array(g["R"]), np.array(g["spec"])) for g in art["train_geometries"]]; et = 0.0
            for ti, ts in enumerate(ref["task_seeds"]):
                task = tk.make_task(*geoms[ref["geom_index"][ti]], ts, tk.N_HELD); circ.commit(circ.flat(c["b0"] * np.eye(tk.D))); w = np.zeros(tk.D)
                for k in range(tk.T):
                    pr, _ = circ.forward(w, task["X"][k], task["Y"][k:k+1], task["Xv"][k], task["Yv"][k:k+1]); w = pr["w"]; circ.commit(pr["theta"])
                    if k + 1 in ref["steps"]:
                        si = ref["steps"].index(k + 1); et = max(et, float(np.abs(w - np.array(ref["w"][si][ti])).max()), float(np.abs(circ.theta_matrix() - np.array(ref["B"][si][ti])).max()))
            task = tk.make_task(*geoms[2], 12345 + seed); circ.commit(circ.flat(c["b0"] * np.eye(tk.D))); w = np.zeros(tk.D); _, traj = rn.run_task(task, rule, c["b0"] * np.eye(tk.D), c["eps"], dmax, c["bmax"]); en = 0.0; me = np.inf
            for k in range(tk.T):
                pr, _ = circ.forward(w, task["X"][k], task["Y"][k:k+1], task["Xv"][k], task["Yv"][k:k+1]); w = pr["w"]; circ.commit(pr["theta"])
                en = max(en, float(np.abs(w - traj[k][0]).max()), float(np.abs(circ.theta_matrix() - traj[k][1]).max())); me = min(me, float(np.linalg.eigvalsh(circ.P_matrix()).min()))
            fixed = np.concatenate([b[k].data for b, bm in zip(circ.blocks, circ.man["blocks"]) for k in ("G", "Vm", "U") if not (k == "Vm" and bm["tied_active_P"])])
            r[nm] = {"one_step_30_max_err_w": ew, "one_step_30_max_err_B": eB, "dmax_clip_active_entries": clip_hits, "torch_fixture_traj_max_err": et, "numpy_ref_traj100_max_err": en,
                     "min_eig_P_traj": me, "tied_ok": circ.tied_views_ok(), "n_blocks": len(circ.blocks), "stream_dim": circ.L["dim"], "fixed_nonzeros": int((fixed != 0).sum()),
                     "fixed_not_pm1": int((~np.isin(fixed[fixed != 0], [-1, 1])).sum()), "fixed_sha256": circ.fixed_hash()}
            try: circ.blocks[-1]["G"].data[0] = 1.0; r[nm]["protected_writable"] = True
            except ValueError: r[nm]["protected_writable"] = False
            r[nm]["nan_commit_rejected"] = (lambda h: (not circ.commit(np.full(circ.theta.size, np.nan))) and circ.active_hash() == h)(circ.active_hash())
        rep["seeds"][seed] = r
    rep["audit"] = audit(); json.dump(rep, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float); return rep
if __name__ == "__main__": print(json.dumps(main(*sys.argv[1:]), indent=1, default=float)[:4000])
