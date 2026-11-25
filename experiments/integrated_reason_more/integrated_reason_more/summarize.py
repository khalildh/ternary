import json, glob
for a in ["off", "fixed", "learned"]:
    R = [json.load(open(f)) for f in sorted(glob.glob(f"res_{a}_s*.json"))]
    if not R: continue
    print(a, "seeds", [r["seed"] for r in R], "sel_step", [r["selected_step"] for r in R], "val", [r["val_success"] for r in R], "train_s", [r["train_s"] for r in R])
    for k in ["easy_seen", "hard_seen", "hard_heldout_wording", "hard_newcombo"]:
        print(f"  {k}: " + " ".join(f"{m}={[r[k][m] for r in R]}" for m in R[0][k] if m != "n"))
