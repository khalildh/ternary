import json, sys, os, numpy as np
def main(outdir):
    r = json.load(open(os.path.join(outdir, "results.json"))); runs = r["runs"]; S = {"format": "[mean, min, max] over seeds"}
    arms = [k for k in runs[0] if isinstance(runs[0][k], dict) and "phase1_test_mse" in runs[0][k]]
    stat = lambda v: [float(np.mean(v)), float(min(v)), float(max(v))]
    for a in arms:
        S[a] = {f"phase{p}_mse@{t}": stat([x[a][f"phase{p}_test_mse"][t] for x in runs]) for p in (1, 2) for t in ("100", "250", "500", "1500")}
        S[a]["diverged_any"] = any(x[a]["diverged"] for x in runs)
        if a == "meta":
            S[a]["corr_phase1"] = stat([x[a]["corr_logA_vs_log_inv_curvature_phase1"] for x in runs])
            S[a]["corr_phase2"] = stat([x[a]["corr_logA_vs_log_inv_curvature_phase2"] for x in runs])
            S[a]["A_range_end"] = [float(min(min(x[a]["A_end_phase2"]) for x in runs)), float(max(max(x[a]["A_end_phase2"]) for x in runs))]
            S[a]["probe_max_abs_dw_change"] = stat([x[a]["probe"]["max_abs_dw_change"] for x in runs])
            S[a]["A_commits_accepted"] = [x[a]["commits"]["accepted"] for x in runs]
    S["transfer_mse"] = {k: {t: stat([x["transfer"][k]["test_mse"][t] for x in runs]) for t in ("50", "100", "200")}
                         for k in runs[0]["transfer"] if "test_mse" in runs[0]["transfer"][k]}
    S["checks_all_seeds"] = {
        "meta_active_hash_changed": all(x["meta"]["active_hash_changed"] for x in runs),
        "controls_active_hash_unchanged": all(not x[a]["active_hash_changed"] for x in runs for a in arms if a != "meta"),
        "fixed_hash_unchanged_all_arms": all(x[a]["fixed_hash_unchanged"] for x in runs for a in arms),
        "tied_views_ok": all(x[a]["tied_views_ok"] for x in runs for a in arms),
        "probe_same_gradient_dw_changed_and_equals_-A_g": all(all(x["meta"]["probe"].values()) for x in runs),
        "no_writeback_equals_beta0_bitwise": all(x["no_writeback_equals_beta0_bitwise"] for x in runs),
        "checkpoint_fresh_identical": all(x["checkpoint"]["A_identical"] and x["checkpoint"]["fresh_probe_outputs_identical"] and x["checkpoint"]["fixed_hash_equals_original"] for x in runs),
        "reset_equals_a0_rule": all(x["transfer"]["reset_learned_rule_to_a0"]["identical_to_a0_rule"] for x in runs),
        "invalid_write_rejected": all(not x["transfer"]["invalid_write"]["accepted"] and x["transfer"]["invalid_write"]["active_hash_unchanged"] for x in runs),
        "meta_fixed_hash": runs[0]["meta"]["fixed_hash"][:16],
        "seed0_A_hash_start_end": [runs[0]["meta"]["active_hash_start"][:12], runs[0]["meta"]["active_hash_end"][:12]]}
    json.dump(S, open(os.path.join(outdir, "summary.json"), "w"), indent=1); return S
if __name__ == "__main__":
    S = main(sys.argv[1] if len(sys.argv) > 1 else "out")
    for k, v in S.items():
        if k == "format": continue
        print(k)
        for a, b in (v.items() if isinstance(v, dict) else []):
            print("  ", a, b if not isinstance(b, dict) else {t: [f"{q:.2e}" for q in z] for t, z in b.items()})
