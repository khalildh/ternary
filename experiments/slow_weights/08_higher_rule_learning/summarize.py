import json, sys, numpy as np
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "out/results.json")); R = r["runs"]; out = {"conditions": {}}
arms = [k for k in R[0]["eval"]["matched"] if isinstance(R[0]["eval"]["matched"][k], dict) and "auc_mean" in R[0]["eval"]["matched"][k]]
ms = lambda v: [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
for c in ("matched", "ood_rotation", "ood_spectrum"):
    C = {}
    for a in arms:
        C[a] = {"auc[mean,sd]": ms([x["eval"][c][a]["auc_mean"] for x in R])}
        for L in ("50", "100", "200"): C[a]["@" + L] = ms([x["eval"][c][a]["report"][L]["mean"] for x in R])
        C[a]["diverged"] = sum(x["eval"][c][a]["diverged"] for x in R)
    C["paired_auc_learned_beats"] = {b: round(float(np.mean([x["eval"][c]["paired_auc_learned_beats"][b] for x in R])), 3) for b in R[0]["eval"][c]["paired_auc_learned_beats"]}
    C["per_seed_auc_learned_minus_hand_trained"] = [round(x["eval"][c]["learned"]["auc_mean"] - x["eval"][c]["hand_outer_trained"]["auc_mean"], 3) for x in R]
    C["controls"] = {"no_write_equals_B0_all": all(x["eval"][c]["no_write_equals_B0_fixed_bitwise"] for x in R), "reset_all": all(x["eval"][c]["reset_control"]["rerun_identical"] and x["eval"][c]["reset_control"]["B_changed_before_reset"] for x in R)}
    out["conditions"][c] = C
out["curves_matched_mean_over_seeds"] = {a: {L: round(float(np.mean([x["eval"]["matched"][a]["curve_mean"][L] for x in R])), 3) for L in R[0]["eval"]["matched"][a]["curve_mean"]} for a in ("learned", "hand_outer_trained", "fixedP_learned_200train", "NLMS_tuned", "B0_fixed")}
out["compute"] = {"circuit_macs_per_call": R[0]["compute"]["circuit_macs_per_call"], "nlms_passes": [x["compute"]["nlms_multipass_passes"] for x in R],
                  "wall_ms_per_task_mean": {k: round(1e3 * float(np.mean([x["walls_s_per_task"][k] for x in R])), 2) for k in R[0]["walls_s_per_task"]}}
out["exposure_seed0"] = R[0]["exposure"]; out["hand_beta_trained"] = [round(x["rules"]["hand_beta_trained"], 4) for x in R]; out["dmax"] = R[0]["rules"]["dmax"]
out["rule_probe"] = [x["rule_output_probe"] for x in R]; out["checkpoint"] = [x["checkpoint"] for x in R]
out["B_diag_matched_task0"] = [{k: (v[-1] if isinstance(v, list) and k.startswith("B_") else v) for k, v in x["B_diagnostics_task0"]["matched"].items() if k != "P_end_eigs"} for x in R]
out["train_curves_first_last"] = [{k: (v[0][1], v[-1][1]) for k, v in x["train_curves"].items()} for x in R]
out["tuning_best"] = [x["tuning"]["best"] for x in R]; out["total_wall_s"] = r["total_wall_s"]; out["env"] = r["env"]
print(json.dumps(out, indent=1))
