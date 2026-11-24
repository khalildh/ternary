"""Pilot on seeds 900, 901 ONLY. Grid over (beta, dmax). Pre-stated selection rule: among configs with no
diverged episodes, lowest mean log10 test MSE at step 50 of the frozen meta-learned FULL map on pilot
held-out matched tasks. Every config tried is logged."""
import experiment as ex
import json, sys, os, numpy as np
from circuit import Circuit
GRID = [(0.03, 0.002), (0.03, 0.01), (0.1, 0.002), (0.1, 0.01), (0.3, 0.002), (0.3, 0.01)]
def main(outdir):
    os.makedirs(outdir, exist_ok=True); out = []
    for beta, dmax in GRID:
        c = dict(ex.CFG, beta=beta, dmax=dmax); paths = ex.build(outdir, c, {"beta": beta, "dmax": dmax}); vals, div = [], 0
        for ps in (900, 901):
            rng = np.random.default_rng(50_000 + ps); d = c["d"]; base = np.geomspace(c["spec_lo"], c["spec_hi"], d)
            fam = ex.family(ex.rot(rng, d), rng.permutation(base))
            circ, info = ex.meta_train(paths["full"], fam, ps * 10 + 1, c); div += info["diverged_episodes"]
            for k in range(20):
                o, dv = ex.episode(circ, fam, ps * 1000 + 800 + k, c, False); vals.append(o[50]); div += dv
        out.append({"beta": beta, "dmax": dmax, "mean_log10_mse_at_50": float(np.mean(vals)), "diverged": div})
        print(out[-1], flush=True)
    ok = [r for r in out if r["diverged"] == 0]; best = min(ok, key=lambda r: r["mean_log10_mse_at_50"]) if ok else None
    json.dump({"grid": out, "selected": best}, open(os.path.join(outdir, "pilot.json"), "w"), indent=1); print("selected", best)
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "pilot_out")
