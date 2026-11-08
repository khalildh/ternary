import json, glob
for f in sorted(glob.glob("ftinfo_*.json")):
    d = json.load(open(f)); print(f, d["stats"], "sel_ft_step", d["selected_ft_step"], "val", d["val"], "val_direct_by_S", d["val_direct_by_S"], "total_s", d["total_s"])
for tag in ["stageA_mixed", "selective", "noask"]:
    for s in (0, 1):
        try: r = json.load(open(f"res_{tag}_s{s}.json"))
        except FileNotFoundError: continue
        print(f"== {tag} s{s}")
        for k, v in r.items():
            n, d = v["natural"], v["direct_counterfactual"]
            print(f"  {k}: nat succ {n['success']} units {n['units']} ask {n['ask_rate']} reason {n['reason']} exh {n['exhausted']} @G {n['success_at_budget']} | direct succ {d['success']} units {d['units']} | payoff {v['payoff_when_asked']} | ask|direct_ok {v['ask_rate_when_direct_succeeds']} ask|direct_fail {v['ask_rate_when_direct_fails']}")
