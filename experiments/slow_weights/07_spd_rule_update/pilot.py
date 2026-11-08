"""SPD pilot on seeds 900, 901 ONLY. Grid over (beta, dmax); bmax=1, eps=0.01, b0=0.2 fixed a priori.
Pre-stated rule: among configs with 0 diverged meta-episodes and 0 diverged pilot tasks, lowest mean log10 test MSE
at 100 labels of the FROZEN SPD map (equal-budget evaluation) on 20 pilot held-out matched tasks per pilot seed."""
import experiment as ex
import json, sys, os, numpy as np
from circuit import Circuit
GRID = [(b, m) for b in (0.03, 0.1, 0.3) for m in (0.001, 0.002, 0.005)]
def main(outdir):
    os.makedirs(outdir, exist_ok=True); out = []
    for beta, dmax in GRID:
        c = json.loads(json.dumps(ex.CFG)); c["spd"].update(beta=beta, dmax=dmax); paths = ex.build(outdir, c, {"beta": beta, "dmax": dmax}); vals, div, mdiv = [], 0, 0
        for ps in (900, 901):
            rng = np.random.default_rng(50_000 + ps); d = c["d"]; fam = ex.family(ex.rot(rng, d), rng.permutation(np.geomspace(c["spec_lo"], c["spec_hi"], d)))
            circ, info = ex.meta_train(paths["spd"], fam, ps * 10 + 1, c); mdiv += info["diverged_episodes"]
            for k in range(20):
                o, dv = ex.run_task(("circuit_frozen", circ), fam, ps * 1000 + 800 + k, c); vals.append(o[100]); div += dv
        out.append({"beta": beta, "dmax": dmax, "mean_log10_mse_at_100_labels": float(np.mean(vals)), "diverged_tasks": div, "diverged_meta_episodes": mdiv}); print(out[-1], flush=True)
    ok = [r for r in out if r["diverged_tasks"] == 0 and r["diverged_meta_episodes"] == 0]
    best = min(ok, key=lambda r: r["mean_log10_mse_at_100_labels"]) if ok else None
    json.dump({"grid": out, "fixed_a_priori": {"bmax": 1.0, "eps": 0.01, "b0": 0.2}, "selected": best}, open(os.path.join(outdir, "pilot.json"), "w"), indent=1); print("selected", best)
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "pilot_out")
