"""PILOT (box): seeds 900, 901 ONLY. Pre-stated grid and rule (before any evaluation-seed run):
learned rule (H=8): lr in {3e-3, 1e-2} x dmax in {0.002, 0.005}; hand rule (outer-trained beta): same lr x dmax grid;
fixed-P control: lr in {3e-3, 1e-2}. Score = mean over checkpoints {25,50,100} of log10 test MSE on 20 matched tasks per
pilot seed (NumPy reference forward, B0=0.2I, w0=0). Selection: lowest score with no non-finite value; ties -> first."""
import json, sys, time, numpy as np
import train_outer as to, tasks as tk, rules_np as rn
def score(res, seed):
    geoms = tk.train_geometries(seed); ev = tk.eval_geometries(seed, geoms, "matched", 20); vals = []
    for k, (R, s) in enumerate(ev):
        task = tk.make_task(R, s, 950_000_000 + seed * 100 + k)
        if res["kind"] == "fixedP": rule, B0, dm = {"kind": "none"}, np.array(res["phi"]["B"]), 0.0
        elif res["kind"] == "hand": rule, B0, dm = {"kind": "hand", "beta": float(np.exp(res["phi"]["log_beta"]))}, to.CFG["b0"] * np.eye(tk.D), res["dmax"]
        else: rule, B0, dm = {"kind": "learned", "phi": res["phi"]}, to.CFG["b0"] * np.eye(tk.D), res["dmax"]
        o, _ = rn.run_task(task, rule, B0, to.CFG["eps"], dm, to.CFG["bmax"]); vals.append(np.mean(list(o.values())))
    return float(np.mean(vals)) if np.all(np.isfinite(vals)) else float("inf")
def main(out="pilot_out/pilot.json"):
    import os; os.makedirs(os.path.dirname(out), exist_ok=True); grid = []
    for kind in ("learned", "hand", "fixedP"):
        for lr in (3e-3, 1e-2):
            for dmax in ((0.002, 0.005) if kind != "fixedP" else (0.0,)):
                sc, info = [], []
                for ps in (900, 901):
                    r = to.train(ps, kind, dmax, 8 if kind == "learned" else 0, dict(to.CFG, lr=lr)); sc.append(score(r, ps))
                    info.append({"seed": ps, "skipped_nonfinite": r["skipped_nonfinite"], "final_train_loss": r["curve"][-1][1], "train_wall_s": r["train_wall_s"]})
                grid.append({"kind": kind, "lr": lr, "dmax": dmax, "score": float(np.mean(sc)), "per_seed": sc, "info": info}); print(grid[-1], flush=True)
    sel = {}
    for kind in ("learned", "hand", "fixedP"):
        ok = [g for g in grid if g["kind"] == kind and np.isfinite(g["score"])]; b = min(ok, key=lambda g: g["score"]); sel[kind] = {"lr": b["lr"], "dmax": b["dmax"]}
    json.dump({"rule": __doc__, "grid": grid, "selected": sel, "cfg": to.CFG}, open(out, "w"), indent=1); print("selected", sel)
if __name__ == "__main__": main(*sys.argv[1:])
