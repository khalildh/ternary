"""PRE-STATED PILOT (box). Seeds 900, 901 only. Grid: rec: lr {3e-3,1e-2} x dmax {3e-4,1e-3}; frz: lr {3e-3,1e-2}.
dmax grid fixed after an untrained-init sanity check on training geometries (init U diverged under recursion at dmax 1e-2/3e-3).
Score = mean over labels {50,100,200} (steps 25,50,100) of log10 test MSE on 20 matched tasks per pilot seed (reference forward,
deployed in the SAME mode it was trained: rec->recursive, frz->frozen). Lowest finite score wins. No eval data touched."""
import json, os, numpy as np
import tasks as tk, urule as R, train_outer as O
GRID = {"rec": [(lr, dm) for lr in (3e-3, 1e-2) for dm in (3e-4, 1e-3)], "frz": [(lr, 3e-4) for lr in (3e-3, 1e-2)]}
def score(phi0, seed, dmax, kind):
    geoms = tk.train_geometries(seed); v = []
    for k in range(20):
        t = tk.make_task(*geoms[k % len(geoms)], 950_000_000 + seed * 100 + k); c = R.run_task(t, phi0, dmax, O.CFG["pmax"], "rec" if kind == "rec" else "frozen")[0]
        v.append(np.mean(c[[24, 49, 99]]))
    return float(np.mean(v))
if __name__ == "__main__":
    os.makedirs("pilot_out", exist_ok=True); rows = []
    for kind, g in GRID.items():
        for lr, dm in g:
            per = []; info = []
            for s in (900, 901):
                r = O.train(s, kind, lr, dm, tk.train_geometries(s)); per.append(score(np.array(r["phi0"]), s, dm, kind)); info.append({"seed": s, "skipped_nonfinite": r["skipped_nonfinite"], "final": r["curve"][-1]})
            sc = float(np.mean(per)) if np.all(np.isfinite(per)) else float("inf"); rows.append({"kind": kind, "lr": lr, "dmax": dm, "score": sc, "per_seed": per, "info": info}); print(rows[-1], flush=True)
    sel = {k: min((r for r in rows if r["kind"] == k), key=lambda r: r["score"]) for k in GRID}
    sel = {k: {"lr": v["lr"], "dmax": v["dmax"]} for k, v in sel.items()}; print("selected", sel)
    json.dump({"grid": GRID, "rows": rows, "selected": sel}, open("pilot_out/pilot.json", "w"), indent=1)
