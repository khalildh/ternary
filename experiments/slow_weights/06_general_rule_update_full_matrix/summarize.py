import json, sys, os, numpy as np
ARMS = ["P0_initial", "scalar_best_tuned", "scalar_best_data2x", "diag_meta_frozen", "full_meta_frozen", "full_meta_offdiag_ablated",
        "full_meta_online", "full_P0_online_no_metatrain", "oracle_privileged"]
def main(outdir):
    r = json.load(open(os.path.join(outdir, "results.json"))); runs = r["runs"]; S = {"format": "mean over seeds of per-seed mean log10 test MSE (30 tasks/seed); [mean, min, max] across seeds"}
    st = lambda v: [float(np.mean(v)), float(min(v)), float(max(v))]
    for cond in ("matched", "ood_rotation", "ood_spectrum"):
        S[cond] = {a: {k: st([x["eval"][cond][a][k]["mean_log10"] for x in runs]) for k in ("25", "50", "100")} for a in ARMS}
        for a in ARMS: S[cond][a]["diverged_tasks_total"] = sum(x["eval"][cond][a]["diverged"] for x in runs)
        S[cond]["paired_at_50"] = {k: st([x["eval"][cond]["paired_at_50"][k] for x in runs]) for k in runs[0]["eval"][cond]["paired_at_50"] if k != "reset_identical_to_P0"}
        S[cond]["reset_identical_to_P0_all_seeds"] = all(x["eval"][cond]["paired_at_50"]["reset_identical_to_P0"] for x in runs)
        S[cond]["per_seed_full_frozen_minus_scalar_best_at50"] = [x["eval"][cond]["full_meta_frozen"]["50"]["mean_log10"] - x["eval"][cond]["scalar_best_tuned"]["50"]["mean_log10"] for x in runs]
    D = [x["P_diagnostics"] for x in runs]
    S["P_diagnostics"] = {k: st([q[k] for q in D]) for k in ("offdiag_to_diag_fro_ratio", "asymmetry", "min_eig_sym_part", "cos_Pfull_SigmaInv", "cos_Pdiag_SigmaInv", "cos_offdiag_vs_SigmaInv_offdiag", "cos_P0_SigmaInv")}
    S["P_diagnostics"]["entries_at_clip_bound"] = [q["entries_at_clip_bound"] for q in D]
    S["probe_cross_coordinate_norm"] = {"learned": st([x["probe_g_e0"]["cross_coordinate_norm_learned"] for x in runs]), "P0": st([x["probe_g_e0"]["cross_coordinate_norm_P0"] for x in runs]),
                                        "dw_equals_minus_P_col0_all": all(x["probe_g_e0"]["equals_minus_P_col0"] for x in runs)}
    S["meta_training"] = {k: [x[k] for x in runs] for k in ("meta_full", "meta_diag", "no_write_meta_control")}
    S["tuning"] = [{k: x["tuning"][k] for k in ("scalar_best", "scalar_data2x_best", "oracle_c_best")} for x in runs]
    S["checkpoint_all_ok"] = all(all(x["checkpoint"].values()) for x in runs)
    S["timing_s"] = {"meta": st([x["meta_time_s"] for x in runs]), "eval": st([x["eval_time_s"] for x in runs]), "total": r["total_wall_s"]}
    json.dump(S, open(os.path.join(outdir, "summary.json"), "w"), indent=1); return S
if __name__ == "__main__":
    S = main(sys.argv[1] if len(sys.argv) > 1 else "out")
    for cond in ("matched", "ood_rotation", "ood_spectrum"):
        print(cond)
        for a in ARMS: print(f"  {a:30s}", " ".join(f"@{k}={S[cond][a][k][0]:+.3f}[{S[cond][a][k][1]:+.2f},{S[cond][a][k][2]:+.2f}]" for k in ("25", "50", "100")), "div", S[cond][a]["diverged_tasks_total"])
        print("  paired", {k: [round(q, 3) for q in v] for k, v in S[cond]["paired_at_50"].items()}, "reset_ok", S[cond]["reset_identical_to_P0_all_seeds"])
        print("  per-seed full-scalar @50", [round(q, 3) for q in S[cond]["per_seed_full_frozen_minus_scalar_best_at50"]])
    for k in ("P_diagnostics", "probe_cross_coordinate_norm", "tuning", "checkpoint_all_ok", "timing_s"): print(k, S[k])
    for k, v in S["meta_training"].items(): print(k, [{a: (round(b, 3) if isinstance(b, float) else b) for a, b in q.items()} for q in v])
