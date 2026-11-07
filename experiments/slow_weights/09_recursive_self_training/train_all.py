"""MAIN OUTER PRETRAINING (box): seeds 0-4, pilot-selected configs, fixed budget 300 iters x 16 tasks per arm."""
import json, os, numpy as np
import tasks as tk, urule as R, train_outer as O
if __name__ == "__main__":
    sel = json.load(open("pilot_out/pilot.json"))["selected"]; os.makedirs("trained", exist_ok=True)
    for s in range(5):
        geoms = tk.train_geometries(s); out = {"seed": s, "cfg": O.CFG, "selected": sel, "train_geometries": [{"R": g[0].tolist(), "spec": g[1].tolist()} for g in geoms],
                                               "random_phi": R.random_phi(np.random.default_rng(10_000 + s)).tolist()}
        for kind in ("rec", "frz"):
            r = O.train(s, kind, sel[kind]["lr"], sel[kind]["dmax"], geoms); out[kind] = r
            print(s, kind, r["curve"][0], r["curve"][-1], r["skipped_nonfinite"], round(r["train_wall_s"], 1), flush=True)
        dm = sel["rec"]["dmax"]
        out["torch_fixtures"] = {"rec_phi0rec": O.reference_traj(out["rec"]["phi0"], s, dm, "rec"), "frozen_phi0frz": O.reference_traj(out["frz"]["phi0"], s, dm, "frozen")}
        json.dump(out, open(f"trained/seed{s}.json", "w"))
