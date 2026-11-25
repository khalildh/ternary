import json, sys, os, numpy as np
def main(outdir):
    r = json.load(open(os.path.join(outdir, "results.json"))); S = {}
    for kind in ("readout", "twolayer"):
        rows = {}
        for st, get in [("init", lambda R: R["init"]), ("after_wake", lambda R: R["after_wake"]),
                        ("after_sleep_commit_on", lambda R: R["after_sleep_commit_on"]),
                        ("fresh_reload_from_checkpoint", lambda R: R["fresh_reload"]["eval"]),
                        ("commit_off_same_schedule", lambda R: R["commit_off"]["eval"]),
                        ("reset_to_pre_sleep_tensors", lambda R: R["reset_to_snapshot"]["eval"])]:
            rows[st] = {f"{s}_{m}": [float(np.mean(v := [get(x[kind])[s][m] for x in r["runs"]])), float(min(v)), float(max(v))]
                        for s in ("old", "new", "heldout") for m in ("acc", "loss")}
        R = [x[kind] for x in r["runs"]]
        rows["checks_all_seeds"] = {
            "active_hash_changed_by_sleep": all(all(x["tensors"]["active_param_hash_changed_by_sleep"].values()) for x in R),
            "same_param_objects_and_buffers": all(x["tensors"]["same_param_objects_and_buffers"] for x in R),
            "protected_hashes_unchanged": all(x["tensors"]["protected_hashes_unchanged"] for x in R),
            "fresh_reload_identical": all(x["fresh_reload"]["predictions_identical"] and x["fresh_reload"]["param_hashes_match"] for x in R),
            "fresh_reload_differs_from_pre_sleep": all(x["fresh_reload"]["differs_from_pre_sleep"] for x in R),
            "invalid_rejected_unchanged": all(not x["invalid_proposal"]["accepted"] and x["invalid_proposal"]["params_unchanged"] and x["invalid_proposal"]["predictions_unchanged"] for x in R),
            "reset_restores_pre_sleep": all(x["reset_to_snapshot"]["predictions_equal_pre_sleep"] and x["reset_to_snapshot"]["hashes_equal_wake"] for x in R),
            "commit_off_unchanged_though_proposal_identical": all(x["commit_off"]["params_unchanged"] and x["commit_off"]["predictions_equal_pre_sleep"] and x["commit_off"]["first_proposal_identical_to_commit_on"] and x["commit_off"]["first_proposal_differs_from_params"] for x in R),
            "entries_changed_by_sleep": [x["tensors"]["entries_changed_by_sleep"] for x in R],
            "n_active_params": R[0]["tensors"]["n_active_params"], "updater_sha256": R[0]["tensors"]["updater_sha256"],
            "seed0_active_hash_wake_to_sleep": {k: [R[0]["tensors"]["active_hashes_after_wake"][k][:12], R[0]["tensors"]["active_hashes_after_sleep"][k][:12]] for k in R[0]["tensors"]["active_hashes_after_sleep"]},
            "sleep_time_s_mean": float(np.mean([x["sleep_commit_on_time_s"] for x in R]))}
        S[kind] = rows
    S["format"] = "[mean, min, max] over seeds"; json.dump(S, open(os.path.join(outdir, "summary.json"), "w"), indent=1); return S
if __name__ == "__main__":
    S = main(sys.argv[1] if len(sys.argv) > 1 else "out")
    for k in ("readout", "twolayer"):
        print(k)
        for st, v in S[k].items():
            if st == "checks_all_seeds": print("  checks", v)
            else: print(f"  {st:30s}", " ".join(f"{a}={b[0]:.3f}" for a, b in v.items()))
