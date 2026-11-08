import json, glob
R = {f: json.load(open(f)) for f in sorted(glob.glob("res_*.json"))}
for f, r in R.items():
    print(f, "sel", r["selected_step"], "val", r["val"], "train_s", r["train_s"], "eval_s", r.get("eval_s"))
    for k in [k for k in r if k.startswith("S")]:
        v = r[k]; print(f"  {k}: succ {v['success']} exh {v['exhausted']} err {v['exec_err']} units {v['units']} tools {v['tools']} reason {v['reason']} ask_rate {v['ask_rate']} asks {v['asks']} aligned {v['ask_span_clause_aligned']} succ|ask {v['success_given_ask']} @G {v['success_at_budget']}")
