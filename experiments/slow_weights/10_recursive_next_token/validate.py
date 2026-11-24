"""VALIDATION + AUDIT (Mac). Reference (urule_lm) used ONLY here and in tests, never in evaluate.py / deploy.py."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import ast, json, sys, numpy as np
import lm, urule_lm as R, deploy as Dp
from circuit_lm import Circuit
FORBIDDEN = ["torch", "autograd", "backward", "grad", "optim", "urule", "train_outer", "softmax", "exp", "log", "clip", "adam"]
def _imports(f):
    t = ast.parse(open(f).read()); return {a.name for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {n.module for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module}
def _theta_assign(f):
    t = ast.parse(open(f).read()); return [ast.unparse(n) for n in ast.walk(t) if isinstance(n, (ast.Assign, ast.AugAssign)) and "theta" in ast.unparse(n.targets[0] if isinstance(n, ast.Assign) else n.target)]
def audit():
    rep = {}; tree = ast.parse(open("circuit_lm.py").read())
    ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    rep["circuit_forbidden_hits"] = sorted({w for w in FORBIDDEN for x in ids if w in x.lower()})
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    info = lambda fn: {"binops": sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)}), "calls": sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)})}
    rep["run"], rep["commit"] = info(fns["run"]), info(fns["commit"])
    dep = ast.parse(open("deploy.py").read()); rep["deploy_binops"] = sorted({type(n.op).__name__ for n in ast.walk(dep) if isinstance(n, ast.BinOp)})
    rep["deploy_calls"] = sorted({ast.unparse(n.func) for n in ast.walk(dep) if isinstance(n, ast.Call)})
    rep["evaluate_imports"] = sorted(_imports("evaluate.py")); rep["deploy_imports"] = sorted(_imports("deploy.py"))
    rep["theta_assignments"] = {f: _theta_assign(f) for f in ("evaluate.py", "deploy.py")}
    rep["checks"] = {"run_allowlisted": set(rep["run"]["binops"]) <= {"MatMult", "Add", "Mult"} and set(rep["run"]["calls"]) <= {"np.maximum"},
                     "commit_copy_only": rep["commit"]["binops"] == [] and set(rep["commit"]["calls"]) <= {"np.copyto", "np.isfinite", "np.isfinite(theta_new).all"},
                     "circuit_no_forbidden": rep["circuit_forbidden_hits"] == [],
                     "deploy_no_arithmetic_on_phi_or_W": rep["deploy_binops"] == [],
                     "evaluate_deploy_no_torch_or_reference": not ({"torch", "urule_lm", "train_outer"} & (_imports("evaluate.py") | _imports("deploy.py"))),
                     "no_direct_theta_assignment": all(v == [] for v in rep["theta_assignments"].values())}
    return rep
def main(outdir="out", trained="trained"):
    D = lm.load(); rep = {"seeds": {}}; rng = np.random.default_rng(4242); cR = Circuit(os.path.join(outdir, "reduce.npz"))
    c = rng.normal(size=(20, lm.NW)); rep["reduce_sum_max_err"] = float(np.abs(cR.get(cR.forward({"c": c.reshape(-1, 1)}, 1), "H")[:, 0] - c.sum(1)).max())
    tr = D["austen_train"]
    for seed in range(5):
        art = json.load(open(os.path.join(trained, f"seed{seed}.json"))); dmax = art["selected"]["rec"]["dmax"]; P0 = np.array(art["rec"]["phi0"]); p = os.path.join(outdir, f"U_pre_seed{seed}.npz")
        r = {}; e = {"W": 0.0, "H": 0.0, "dphi": 0.0, "phi": 0.0, "W_feedback_cut": 0.0, "phi_feedback_cut": 0.0}
        ep = lm.episode(tr, 10_000 + 1000 * seed, 10_000 + 1000 * seed + lm.EPI_LEN)
        for k in range(30):
            phi = np.clip(P0 + rng.normal(0, 0.05, 20), -5, 5); phis = np.clip(P0 + rng.normal(0, 0.05, 20), -5, 5); W = rng.normal(0, 0.5, lm.NW); a, b = ep["steps"][k]
            cU = Circuit(p); cU.commit(phi); cS = Circuit(p); cS.commit(phis)
            Wn, info = Dp.step(cU, cR, W, a, b, mode="discard"); Wr, pr, ir = R.step(W, phi, a, b, dmax)
            e["W"] = max(e["W"], float(np.abs(Wn - Wr).max())); e["H"] = max(e["H"], float(np.abs(info["H"] - ir["H"]).max())); e["dphi"] = max(e["dphi"], float(np.abs(info["dphi"] - ir["dphi"]).max()))
            e["phi"] = max(e["phi"], float(np.abs(info["phi_next"] - pr).max()))
            Wn, info = Dp.step(cU, cR, W, a, b, mode="discard", cS=cS); Wr, pr, ir = R.step(W, phi, a, b, dmax, phis=phis)
            e["W_feedback_cut"] = max(e["W_feedback_cut"], float(np.abs(Wn - Wr).max())); e["phi_feedback_cut"] = max(e["phi_feedback_cut"], float(np.abs(info["phi_next"] - pr).max()))
        r["one_step_30_max_err"] = e
        cU = Circuit(p); W = np.zeros(lm.NW); Wr = W.copy(); pr = P0.copy(); tj = 0.0
        for a, b in ep["steps"]:
            W, _ = Dp.step(cU, cR, W, a, b, mode="rec"); Wr, pr, _ = R.step(Wr, pr, a, b, dmax); tj = max(tj, float(np.abs(W - Wr).max()), float(np.abs(cU.theta - pr).max()))
        r["numpy_ref_traj50_max_err"] = tj; fx = 0.0
        for f in art["torch_fixtures"]["rec"]:
            e2 = lm.episode(tr, f["start"], f["start"] + lm.EPI_LEN); cU = Circuit(p); W = np.zeros(lm.NW)
            for t, (a, b) in enumerate(e2["steps"]):
                W, _ = Dp.step(cU, cR, W, a, b, mode="rec"); q = f["traj"].get(str(t + 1))
                if q: fx = max(fx, float(np.abs(W[:16] - np.array(q["W_first16"])).max()), abs(float(np.abs(W).max()) - q["W_absmax"]), abs(float(W.sum()) - q["W_sum"]), float(np.abs(cU.theta - np.array(q["phi"])).max()))
        r["torch_fixture_traj_max_err"] = fx; c = Circuit(p)
        r.update({"tied_ok": c.tied_views_ok(), "n_blocks": len(c.blocks), "stream_dim": c.L["dim"], "fixed_sha256": c.fixed_hash(), "protected_writable": any(x.flags.writeable for x in c._fixed),
                  "nan_commit_rejected": not c.commit(np.full(20, np.nan)), "wrong_shape_rejected": not c.commit(np.zeros(3))})
        rep["seeds"][str(seed)] = r
    rep["audit"] = audit(); json.dump(rep, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float); return rep
if __name__ == "__main__": print(json.dumps(main(*sys.argv[1:]), indent=1, default=float)[:3000])
