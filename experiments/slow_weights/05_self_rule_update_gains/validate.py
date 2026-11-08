"""VALIDATION + AUDIT (oracle used only here)."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import ast, json, sys, numpy as np
from compile_rule import compile_rule
from circuit import RuleCircuit
import oracle

FORBIDDEN = ["grad", "backward", "autograd", "torch", "jax", "optim", "sgd", "oracle", "derivative", "jacobian", "clip"]

def audit():
    rep = {}
    for f in ("circuit.py", "experiment.py"):
        tree = ast.parse(open(f).read())
        ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imps = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        rep[f] = sorted({w for w in FORBIDDEN for x in ids | imps if w in x.lower()})
    tree = ast.parse(open("circuit.py").read())
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    info = lambda fn: {"binops": sorted({type(n.op).__name__ for n in ast.walk(fn) if isinstance(n, ast.BinOp)}),
                       "calls": sorted({ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)})}
    rep["run"], rep["commit_A"] = info(fns["run"]), info(fns["commit_A"])
    rep["checks"] = {"run_allowlisted": set(rep["run"]["binops"]) <= {"MatMult", "Add", "Mult"} and set(rep["run"]["calls"]) <= {"np.maximum"},
                     "commit_A_copy_only": rep["commit_A"]["binops"] == [] and set(rep["commit_A"]["calls"]) <= {"np.copyto", "np.isfinite", "np.isfinite(A_new).all"}}
    return rep

def main(outdir):
    cfg = json.load(open(os.path.join(outdir, "results.json")))["config"]; rng = np.random.default_rng(4242); rep = {}
    d = cfg["d"]; circ = RuleCircuit(os.path.join(outdir, "circuit_meta.npz"))
    # 1) one-step vs oracle (experiment circuit incl. both clips) on 50 random non-degenerate cases
    ew = eA = 0.0; clip_hits = 0
    for _ in range(50):
        A = rng.uniform(0.0, 1.0, d); circ.commit_A(A)
        w, x, xv = rng.normal(0, 1, d), rng.normal(0, rng.uniform(0.3, 2), d), rng.normal(0, rng.uniform(0.3, 2), d)
        y, yv = rng.normal(size=1), rng.normal(size=1)
        prop, dg = circ.forward(w, x, y, xv, yv)
        wn, An, m = oracle.step(w, A, x, y, xv, yv[0], cfg["beta"], cfg["dmax"], cfg["amin"], cfg["amax"])
        ew = max(ew, float(np.abs(prop["w"] - wn).max())); eA = max(eA, float(np.abs(prop["A"] - An).max()))
        clip_hits += int((np.abs(m) > cfg["dmax"]).sum())
    rep["one_step_50_cases"] = {"max_abs_err_w": ew, "max_abs_err_A": eA, "meta_step_clip_active_entries": clip_hits}
    # 2) hypergradient vs finite differences: unbounded variant (dmax, amax huge) so A' - A = -beta dLv/dA
    tmp = os.path.join(outdir, "_validation_unbounded.npz"); compile_rule(tmp, d, 0.3, -1e9, 1e9, 0.0, 1e9)
    cu = RuleCircuit(tmp); fe = 0.0; gmax = 0.0
    for _ in range(10):
        A = rng.uniform(0.05, 0.5, d); cu.commit_A(A)
        w, x, xv = rng.normal(0, 1, d), rng.normal(0, 1, d), rng.normal(0, 1, d); y, yv = rng.normal(size=1), rng.normal(size=1)
        prop, _ = cu.forward(w, x, y, xv, yv); implied = -(prop["A"] - A) / 0.3
        fd = np.zeros(d)
        for j in range(d):
            e = np.zeros(d); e[j] = 1e-6
            fd[j] = (oracle.val_loss(w, A + e, x, y, xv, yv) - oracle.val_loss(w, A - e, x, y, xv, yv)) / 2e-6
        fe = max(fe, float(np.abs(implied - fd).max())); gmax = max(gmax, float(np.abs(fd).max()))
    os.remove(tmp)
    rep["hypergradient_vs_finite_difference"] = {"max_abs_err": fe, "max_abs_hypergradient": gmax}
    # 3) 300-step coupled trajectory (w and A) vs oracle
    circ.commit_A(np.full(d, cfg["a0"])); A_o = np.full(d, cfg["a0"]); w_g = np.zeros(d); w_o = np.zeros(d)
    s = np.geomspace(cfg["scale_lo"], cfg["scale_hi"], d); ws = rng.normal(size=d); md = 0.0
    for _ in range(300):
        x, xv = rng.normal(size=d) * s, rng.normal(size=d) * s; y, yv = np.array([ws @ x]), np.array([ws @ xv])
        prop, _ = circ.forward(w_g, x, y, xv, yv); w_g = prop["w"]; circ.commit_A(prop["A"])
        w_o, A_o, _ = oracle.step(w_o, A_o, x, y, xv, yv[0], cfg["beta"], cfg["dmax"], cfg["amin"], cfg["amax"])
        md = max(md, float(np.abs(w_g - w_o).max()), float(np.abs(circ.A - A_o).max()))
    rep["trajectory_300_steps"] = {"max_abs_divergence_w_and_A": md, "A_moved": float(np.abs(circ.A - cfg["a0"]).max())}
    # 4) weight statistics
    allv = np.concatenate([b[k].data for b, bm in zip(circ.blocks, circ.man["blocks"]) for k in ("G", "Vm", "U") if not (k == "Vm" and bm["tied_active_A"])])
    nz = allv[allv != 0]
    rep["fixed_weights"] = {"stored_nonzeros": int(nz.size), "pm1": int(np.isin(nz, [-1, 1]).sum()), "other": int((~np.isin(nz, [-1, 1])).sum()),
                            "all_ternary": False if (~np.isin(nz, [-1, 1])).any() else True,
                            "n_blocks": len(circ.blocks), "block_names": [b["name"] for b in circ.man["blocks"]],
                            "widths": [b["width"] for b in circ.man["blocks"]], "stream_dim": circ.L["dim"],
                            "active_A_entries": int(circ.A.size), "active_A_tied_into_blocks": [b["name"] for b in circ.man["blocks"] if b["tied_active_A"]]}
    rep["audit"] = audit()
    json.dump(rep, open(os.path.join(outdir, "validation.json"), "w"), indent=1, default=float); return rep

if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "out"), indent=1, default=float))
