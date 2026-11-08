"""Test-only re-evaluation of the saved fixed_s1 checkpoint (crashed at test eval when a rollout created a 3rd
value 'r3' with no vocab token). Patch: out-of-vocab history tokens -> '<none>'. No training."""
import sys, time; sys.argv = ["x"]
SRC = open("train.py").read().split("if __name__")[0].replace("[False] * (5 - len(vals[i])))", "[False] * (5 - len(vals[i])))[:5]")
exec(SRC)  # patch 2: values beyond r2 not referable (mask truncated to 5 refs)
def hist_tokens(decs):
    h, nr = [], 0
    for d in decs:
        nr += d["act"] in ("call", "ask")
        if d["act"] == "call": h += ["call", f"slot{d['slot']}", d["x"], d["y"], "->", f"r{nr}"]
        elif d["act"] == "ask": h += ["ask", f"q{d['clause']}", "->", f"r{nr}"]
    ids = [T.get(w, T["<none>"]) for w in h][:LH]; return ids + [0] * (LH - len(ids))
torch.set_num_threads(1); t0 = time.time()
m = Ctl(len(VOC)); m.load_state_dict(torch.load("ctl_fixed_s1.pt"))
res = dict(arm="fixed", seed=1, selected_step=4000, val_success=0.965, train_s=1094, note="test re-eval with OOV-history patch"); tr = {}
for k, v in TEST.items(): res[k], tr[k] = evaluate(m, v, "fixed", keep=8)
json.dump(res, open("res_fixed_s1.json", "w"), indent=1); json.dump(tr, open("traces_fixed_s1.json", "w"), indent=1); print("done", time.time() - t0)
