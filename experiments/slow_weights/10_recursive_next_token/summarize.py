import json, sys, numpy as np
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "out/results.json")); R = r["runs"]; out = {"conditions": {}}
ms = lambda v: [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
for c in R[0]["eval"]:
    arms = [k for k, v in R[0]["eval"][c].items() if isinstance(v, dict) and "held_acc" in v]; C = {}
    for a in arms:
        cc = [x["eval"][c][a]["causal_ce"] for x in R]; hc = [x["eval"][c][a]["held_ce"] for x in R]
        C[a] = {"causal_ce[mean,sd]": ms(cc), "held_ce[mean,sd]": ms(hc), "held_ppl": round(float(np.exp(np.mean(hc))), 3), "held_acc": round(float(np.mean([x["eval"][c][a]["held_acc"] for x in R])), 4),
                "held_curve": {k: round(float(np.mean([x["eval"][c][a]["held_curve"][k] for x in R])), 4) for k in R[0]["eval"][c][a]["held_curve"]}}
    C["uniform_ce"] = R[0]["eval"][c]["uniform"]["causal_ce"]
    pe = lambda a, k: np.concatenate([x["eval"][c][a][k] for x in R])
    C["paired_rec_better_frac"] = {b: {"causal": round(float(np.mean(pe("rec_pretrained", "per_episode_causal") < pe(b, "per_episode_causal"))), 3),
                                       "held": round(float(np.mean(pe("rec_pretrained", "per_episode_held") < pe(b, "per_episode_held"))), 3)} for b in arms if b != "rec_pretrained" and "pass" not in b}
    C["per_seed_causal_rec_minus"] = {b: [round(x["eval"][c]["rec_pretrained"]["causal_ce"] - x["eval"][c][b]["causal_ce"], 4) for x in R]
                                      for b in ("frozen_pretrained", "frozen_pretrained_64train", "feedback_cut_pretrained", "external_adam_phi_pretrained", "frzpretrained_frozen", "frzpretrained_frozen_64train", "initU_rec")}
    C["discard_equals_frozen_all"] = all(x["eval"][c]["discard_equals_frozen_bitwise"] for x in R)
    C["self_update_stats"] = [x["self_update_stats"][c] for x in R]
    st = [x["eval"][c]["stream"] for x in R]
    C["stream"] = {"causal_by_position_mean": {k: np.round(np.mean([s["causal_by_position"][k] for s in st], 0), 4).tolist() for k in st[0]["causal_by_position"]},
                   "held_by_position_mean": {k: np.round(np.mean([s["held_by_position"][k] for s in st], 0), 4).tolist() for k in st[0]["held_by_position"]},
                   "last5_causal[mean,sd]": {k: ms([np.mean(s["causal_by_position"][k][5:]) for s in st]) for k in st[0]["causal_by_position"]},
                   "phi_drift_rec_carry_max": max(s["phi_drift_rec_carry"] for s in st), "phi_drift_ext_carry_max": max(s["phi_drift_ext_carry"] for s in st), "generations": st[0]["generations_rec_carry"]}
    out["conditions"][c] = C
out["causal"] = [x["causal"] for x in R]
out["compute"] = {k: R[0]["compute"][k] for k in ("U_macs_per_column", "reduce_macs", "rec_circuit_macs_per_step", "frozen_circuit_macs_per_step", "external_grad_flops_per_step", "sgd_multipass_passes")}
out["compute"]["wall_ms_per_episode"] = {k: round(1e3 * float(np.mean([x["walls_s_per_episode"][k] for x in R])), 1) for k in R[0]["walls_s_per_episode"]}
out["exposure_seed0"] = R[0]["exposure"]; out["tuning_best"] = [x["tuning"]["best"] for x in R]; out["dmax"] = R[0]["dmax"]
out["train_curves_first_last"] = [{k: (v[0][1], v[-1][1]) for k, v in x["train_curves"].items()} for x in R]
out["total_wall_s"] = r["total_wall_s"]; out["env"] = r["env"]; print(json.dumps(out, indent=1))
