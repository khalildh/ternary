"""PRE-STATED PILOT (box). Seeds 900, 901 only. Grid: rec: outer lr {3e-3,1e-2} x dmax {3e-4,1e-3}; frz: lr {3e-3,1e-2}.
Score = mean causal (predict-before-observe) CE over 8 episodes of the Austen PILOT split (reference forward, deployed in the
same mode as trained). Lowest finite score wins. Test splits untouched. Grid fixed after one untrained-init sanity run on the
TRAIN split (init U, recursion at dmax 1e-3 / 3e-3 / 1e-2: 2.821 / 2.912 / 2.948 causal CE vs frozen 2.856)."""
import json, os, numpy as np
import lm, urule_lm as R, train_outer as O
GRID = {"rec": [(lr, dm) for lr in (3e-3, 1e-2) for dm in (3e-4, 1e-3)], "frz": [(lr, 3e-4) for lr in (3e-3, 1e-2)]}
def pilot_episodes(D):
    p = D["austen_pilot"]; starts, held = lm.layout_split(len(p), 8); return [lm.episode(p, s, held) for s in starts[:8]]
def score(phi0, dmax, kind, eps): return float(np.mean([R.run_episode(e, phi0, dmax, "rec" if kind == "rec" else "frozen")[0] for e in eps]))
if __name__ == "__main__":
    D = lm.load(); eps = pilot_episodes(D); os.makedirs("pilot_out", exist_ok=True); rows = []
    for kind, g in GRID.items():
        for lr, dm in g:
            per, info = [], []
            for s in (900, 901):
                r = O.train(s, kind, lr, dm, D["austen_train"]); per.append(score(np.array(r["phi0"]), dm, kind, eps)); info.append({"seed": s, "skipped": r["skipped_nonfinite"], "final": r["curve"][-1]})
            sc = float(np.mean(per)) if np.all(np.isfinite(per)) else float("inf"); rows.append({"kind": kind, "lr": lr, "dmax": dm, "score": sc, "per_seed": per, "info": info}); print(rows[-1], flush=True)
    sel = {k: min((r for r in rows if r["kind"] == k), key=lambda r: r["score"]) for k in GRID}; sel = {k: {"lr": v["lr"], "dmax": v["dmax"]} for k, v in sel.items()}
    print("selected", sel); json.dump({"grid": GRID, "rows": rows, "selected": sel}, open("pilot_out/pilot.json", "w"), indent=1)
