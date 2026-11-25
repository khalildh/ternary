"""MAIN OUTER TRAINING (box): eval seeds 0-4, configs from pilot_out/pilot.json. Exports level-2 parameters (phi0 and
trained phi, trained beta, trained fixed B), curves, exposure counts, training geometries and torch reference trajectories."""
import json, sys, os, numpy as np
import train_outer as to, tasks as tk
def main(pilot="pilot_out/pilot.json", outdir="trained"):
    sel = json.load(open(pilot))["selected"]; os.makedirs(outdir, exist_ok=True)
    for seed in range(5):
        geoms = tk.train_geometries(seed); art = {"seed": seed, "cfg": to.CFG, "selected": sel, "train_geometries": [{"R": R.tolist(), "spec": s.tolist()} for R, s in geoms]}
        for kind in ("learned", "hand", "fixedP"):
            c = dict(to.CFG, lr=sel[kind]["lr"]); r = to.train(seed, kind, sel[kind]["dmax"], 8 if kind == "learned" else 0, c, geoms)
            if kind != "fixedP": r["torch_reference"] = to.reference_traj(r, seed)
            art[kind] = r; print(seed, kind, r["curve"][0], r["curve"][-1], r["skipped_nonfinite"], round(r["train_wall_s"], 1), flush=True)
        json.dump(art, open(os.path.join(outdir, f"seed{seed}.json"), "w"))
if __name__ == "__main__": main(*sys.argv[1:])
