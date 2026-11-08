import json, glob
for a in ["noreason", "fixed", "unified"]:
    R = [json.load(open(f)) for f in sorted(glob.glob(f"res_{a}_s*.json"))]
    if not R: continue
    print(a, "sel_step", [r["selected_step"] for r in R], "val", [r["val_success"] for r in R], "train_s", [r["train_s"] for r in R])
    for k in ["easy_seen", "hard_seen", "hard_heldout_wording", "hard_newcombo"]:
        print(f"  {k}: " + " ".join(f"{m}={[r[k][m] for r in R]}" for m in R[0][k] if m not in ("transitions", "reason_count_dist")))
        for r in R: print(f"     s{r['seed']} transitions {r[k]['transitions']} reason_dist {r[k]['reason_count_dist']}")
