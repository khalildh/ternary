import json
R = {a: [json.load(open(f"results_{a}_s{s}.json")) for s in range(3)] for a in ("literal", "para")}
ks = sorted(k for k in R["para"][0] if k.startswith("test_"))
for k in ks:
    print(k, "| cov lit/para:", R["literal"][0][k]["req_token_coverage"], R["para"][0][k]["req_token_coverage"])
    for a in R:
        for c in ("supplied", "absent", "shuffled"):
            v = [r[k][c] for r in R[a]]
            print(f"  {a:7s} {c:8s} select {[x['select'] for x in v]} order {[x['order_noncomm_given_correct_select'] for x in v]} answer {[x['answer'] for x in v]}")
print("selected steps", {a: [r["selected_step"] for r in R[a]] for a in R}, "train s", {a: [r["train_time_s"] for r in R[a]] for a in R})
for s in R["para"][0]["samples_D"][:4]: print("PARA", s)
for s in R["literal"][0]["samples_D"][:4]: print("LIT", s)
