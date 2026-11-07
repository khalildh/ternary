import json, sys, numpy as np
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "out/results.json")); runs = r["runs"]
arms = list(runs[0]["eval"]["matched"].keys()); arms = [a for a in arms if a not in ("paired", "reset_equals_B0_bitwise")]
out = {"selected_spd": {k: r["config"]["spd"][k] for k in ("beta", "dmax", "bmax", "eps", "b0")}, "total_wall_s": r["total_wall_s"], "env": r["env"], "conditions": {}}
for cond in ("matched", "ood_rotation", "ood_spectrum"):
    C = {}
    for a in arms:
        C[a] = {}
        for L in ("50", "100", "200"):
            m = [x["eval"][cond][a][L]["mean"] for x in runs]; md = [x["eval"][cond][a][L]["median"] for x in runs]
            C[a][L] = {"mean_over_seeds": round(float(np.mean(m)), 3), "seed_sd": round(float(np.std(m)), 3), "seed_min": round(min(m), 3), "seed_max": round(max(m), 3), "median_of_task_medians": round(float(np.mean(md)), 3)}
        C[a]["diverged_total"] = sum(x["eval"][cond][a]["diverged"] for x in runs)
    pk = runs[0]["eval"][cond]["paired"].keys(); C["paired_mean_frac"] = {k: round(float(np.mean([x["eval"][cond]["paired"][k] for x in runs])), 3) for k in pk}
    C["paired_per_seed@200_vs_strongest"] = [round([v for k, v in x["eval"][cond]["paired"].items() if k.endswith("@200") and x["tuning"]["strongest_ordinary_baseline_by_train_tuning"] in k][0], 2) for x in runs]
    C["reset_equals_B0_all_seeds"] = all(x["eval"][cond]["reset_equals_B0_bitwise"] for x in runs); out["conditions"][cond] = C
D = [x["spd_diagnostics"] for x in runs]
out["spd_diag"] = {k: [round(d[k], 4) if isinstance(d[k], float) else d[k] for d in D] for k in ("eig_min", "eig_max", "eig_min_ge_eps", "cond", "offdiag_to_diag_fro", "cos_P_SigmaInv", "cos_offdiag_SigmaInv_offdiag", "B_entries_at_bmax", "general_P_min_eig_sym", "general_spdhyper_P_min_eig_sym", "general_P_asym_fro")}
out["tuning_best"] = [x["tuning"]["best"] | {"strongest": x["tuning"]["strongest_ordinary_baseline_by_train_tuning"]} for x in runs]
out["meta"] = {k: [{kk: x[k][kk] for kk in ("val_log10mse_end_first10", "last10", "diverged_episodes", "active_hash_changed", "fixed_hash_unchanged")} for x in runs] for k in ("meta_spd", "meta_general", "meta_general_spdhyper", "meta_diag", "no_write_spd_control")}
out["probe"] = [x["probe_g_e0"] for x in runs]; out["checkpoint"] = [x["checkpoint"] for x in runs]
out["time"] = {"meta_s": [round(x["meta_time_s"], 1) for x in runs], "tune_s": [round(x["tuning"]["time_s"], 1) for x in runs], "eval_s": [round(x["eval_time_s"], 1) for x in runs]}
print(json.dumps(out, indent=1))
