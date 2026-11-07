"""Aggregate results.json across seeds -> summary.json (means and min/max per cycle/arm/mode)."""
import json, sys, os, numpy as np
def main(outdir):
    r = json.load(open(os.path.join(outdir, "results.json"))); S = {}
    for kind in ("readout", "twolayer"):
        S[kind] = {"n_mutable_params": r["runs"][0][kind]["n_mutable_params"], "wake": {}, "cycles": []}
        for f in ("old_acc", "heldout_acc", "loss_first100", "loss_last100", "time_s"):
            v = [s[kind]["wake"][f] for s in r["runs"]]; S[kind]["wake"][f] = [float(np.mean(v)), float(min(v)), float(max(v))]
        for t in range(len(r["runs"][0][kind]["cycles"])):
            C = {}
            for mode in ("replay", "no_replay", "lr0_replay"):
                C[mode] = {}
                for f, x in r["runs"][0][kind]["cycles"][t][mode].items():
                    if isinstance(x, float) or x is None:
                        v = [s[kind]["cycles"][t][mode][f] for s in r["runs"] if s[kind]["cycles"][t][mode][f] is not None]
                        C[mode][f] = [float(np.mean(v)), float(min(v)), float(max(v))] if v else None
            S[kind]["cycles"].append(C)
        S[kind]["checkpoints_reload_identical"] = all(c["reload_predictions_identical"] for s in r["runs"] for c in s[kind]["checkpoint"].values())
    S["format"] = "[mean, min, max] over seeds " + str(r["config"]["seeds"])
    json.dump(S, open(os.path.join(outdir, "summary.json"), "w"), indent=1); return S
if __name__ == "__main__":
    S = main(sys.argv[1] if len(sys.argv) > 1 else "out")
    keys = ["newest_overwrite_acc", "newest_overwrite_stale_rate", "all_overwrites_current_acc", "this_cycle_new_acc",
            "prior_new_acc", "unaffected_old_acc", "heldout_acc", "sleep_loss_last100"]
    for kind in ("readout", "twolayer"):
        print(kind, "params", S[kind]["n_mutable_params"], "wake", {k: round(v[0], 3) for k, v in S[kind]["wake"].items()},
              "ckpt_ok", S[kind]["checkpoints_reload_identical"])
        for t, C in enumerate(S[kind]["cycles"]):
            for m in ("replay", "no_replay", "lr0_replay"):
                print(f"  cycle{t+1} {m:11s}", " ".join(f"{k}={C[m][k][0]:.3f}" if C[m][k] else f"{k}=NA" for k in keys))
