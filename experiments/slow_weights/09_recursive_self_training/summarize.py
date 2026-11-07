import json, sys, numpy as np
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "out/results.json")); R = r["runs"]; out = {"conditions": {}}
ms = lambda v: [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
arms = [k for k, v in R[0]["eval"]["matched"].items() if isinstance(v, dict) and "auc_mean" in v]
for c in R[0]["eval"]:
    C = {a: {"auc[mean,sd]": ms([x["eval"][c][a]["auc_mean"] for x in R]), "@50/100/200": [round(float(np.mean([x["eval"][c][a]["report_mean"][L] for x in R])), 3) for L in ("50", "100", "200")],
             "diverged": sum(x["eval"][c][a]["diverged"] for x in R)} for a in arms}
    C["paired_rec_beats"] = {b: round(float(np.mean([x["eval"][c]["paired_rec_pretrained_beats"][b] for x in R])), 3) for b in R[0]["eval"][c]["paired_rec_pretrained_beats"]}
    C["per_seed_rec_minus"] = {b: [round(x["eval"][c]["paired_diff_rec_minus"][b], 4) for x in R] for b in R[0]["eval"][c]["paired_diff_rec_minus"]}
    C["discard_equals_frozen_all"] = all(x["eval"][c]["discard_equals_frozen_bitwise"] for x in R)
    C["self_update_stats"] = [x["self_update_stats"][c] for x in R]
    s = [x["eval"][c]["streams"] for x in R]
    C["streams"] = {"last5_mean[mean,sd]": {k: ms([q["last5_mean"][k] for q in s]) for k in s[0]["last5_mean"]}, "by_position_mean": {k: np.round(np.mean([q["by_position_mean"][k] for q in s], 0), 3).tolist() for k in s[0]["by_position_mean"]},
                    "diverged_tasks": {k: sum(q["diverged_tasks"][k] for q in s) for k in s[0]["diverged_tasks"]}, "phi_drift_rec_carry_max": max(max(q["phi_drift_rec_carry"]) for q in s),
                    "phi_drift_ext_carry_max": max(max(q["phi_drift_ext_carry"]) for q in s), "generations_per_stream": s[0]["generations_rec_carry_per_stream"]}
    out["conditions"][c] = C
out["causal"] = [x["causal"] for x in R]
out["compute"] = {"macs_per_call": R[0]["compute"]["macs_per_call"], "nlms_passes": R[0]["compute"]["nlms_multipass_passes"], "wall_ms_per_task": {k: round(1e3 * float(np.mean([x["walls_s_per_task"][k] for x in R])), 2) for k in R[0]["walls_s_per_task"]}}
out["exposure_seed0"] = R[0]["exposure"]; out["tuning_best"] = [x["tuning"]["best"] for x in R]; out["dmax"] = R[0]["dmax"]
out["train_curves_first_last"] = [{k: (v[0][1], v[-1][1]) for k, v in x["train_curves"].items()} for x in R]
out["phi0_pre_minus_init_max"] = [round(float(np.abs(np.array(x["phi0"]["pre"]) - np.array(x["phi0"]["init"])).max()), 4) for x in R]
out["total_wall_s"] = r["total_wall_s"]; out["env"] = r["env"]
print(json.dumps(out, indent=1))
