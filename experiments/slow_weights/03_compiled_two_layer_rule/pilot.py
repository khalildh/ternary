"""Stability pilot on seed 99 (NOT an evaluation seed): wake-phase loss only, for both arms."""
import experiment as ex  # sets single-thread env before numpy
import json, sys, numpy as np
from evaluator import load_graph
def main(outdir):
    c = dict(ex.CFG); import os; os.makedirs(outdir, exist_ok=True)
    paths = ex.build_graphs(outdir, c); out = {}
    X, label0, old, *_ = ex.make_world(99, c)
    for kind in ("readout", "twolayer"):
        G = load_graph(paths[kind]); L = ex.init_learner(kind, G[1], 99)
        L, wl = ex.sleep(G, L, X, np.eye(c["V"])[label0], list(old), [], c["wake_steps"], 0.0, np.random.default_rng(1))
        out[kind] = {"loss_first100": float(np.mean(wl[:100])), "loss_last100": float(np.mean(wl[-100:])),
                     "finite": bool(np.all(np.isfinite(wl)))}
    json.dump(out, open(os.path.join(outdir, "pilot.json"), "w"), indent=1); print(out)
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "pilot_out")
