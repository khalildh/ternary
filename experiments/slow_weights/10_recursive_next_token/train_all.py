"""MAIN OUTER PRETRAINING (box): seeds 0-4, pilot-selected configs, fixed budget."""
import json, os, numpy as np
import lm, urule_lm as R, train_outer as O
if __name__ == "__main__":
    D = lm.load(); sel = json.load(open("pilot_out/pilot.json"))["selected"]; os.makedirs("trained", exist_ok=True)
    for s in range(5):
        out = {"seed": s, "cfg": O.CFG, "selected": sel}
        for kind in ("rec", "frz"):
            r = O.train(s, kind, sel[kind]["lr"], sel[kind]["dmax"], D["austen_train"]); out[kind] = r
            print(s, kind, r["curve"][0], r["curve"][-1], r["skipped_nonfinite"], round(r["train_wall_s"], 1), flush=True)
        out["torch_fixtures"] = {"rec": O.fixtures(out["rec"]["phi0"], sel["rec"]["dmax"], "rec", D["austen_train"], s)}
        json.dump(out, open(f"trained/seed{s}.json", "w"))
