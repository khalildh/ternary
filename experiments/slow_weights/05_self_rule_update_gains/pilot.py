"""Pilot on seed 99 ONLY (never an evaluation seed). Reproduces every configuration tried before the
evaluation run. Selection rule: among stable configs, highest corr(log A, log 1/curvature) after phase 1."""
import experiment as ex
import json, sys, os, numpy as np
from circuit import RuleCircuit
GRID = [  # (beta, dmax, amax)
    (0.05, 1e9, 2.0),   # first planned config, no meta-step bound -> diverged (A pushed to amax, then collapsed to 0)
    (0.02, 1e9, 1.0), (0.01, 1e9, 0.5), (0.01, 1e9, 1.0), (0.005, 1e9, 0.5),
    (0.05, 0.001, 1.0), (0.05, 0.002, 1.0), (0.1, 0.001, 1.0), (0.05, 0.001, 2.0)]
def main(outdir):
    os.makedirs(outdir, exist_ok=True); c = dict(ex.CFG); out = []
    rng = np.random.default_rng(30099); S1 = rng.permutation(np.geomspace(c["scale_lo"], c["scale_hi"], c["d"]))
    t = ex.task(rng, S1, c); test = ex.sample(np.random.default_rng(5), t, 500, c)
    for beta, dmax, amax in GRID:
        c2 = dict(c, beta=beta, dmax=dmax, amax=amax); p = ex.build(outdir, c2); row = {"beta": beta, "dmax": dmax, "amax": amax}
        for nm in ("meta", "beta0"):
            circ = RuleCircuit(p[nm]); _, cur, dv = ex.train(circ, np.zeros(c["d"]), t, 1500, 7, c2, True, test, [100, 500, 1500])
            row[nm] = {"test_mse": cur, "A": circ.A.tolist(), "corr": ex.corr_log(circ.A, S1), "stable": bool(cur[1500] < 1.0)}
        out.append(row); print(beta, dmax, amax, {k: f"{v:.1e}" for k, v in row["meta"]["test_mse"].items()}, "corr", row["meta"]["corr"])
    json.dump(out, open(os.path.join(outdir, "pilot.json"), "w"), indent=1)
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "pilot_out")
