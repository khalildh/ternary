"""Freeze all train/val/test episodes BEFORE training. Definitions come from describe_tool on frozen registry_v2.npz."""
import json, random, itertools
from lang import *
from registry_circuit import load, describe_tool, list_tools
W = load(os.path.join(os.path.dirname(os.getcwd()), "registry_v2.npz"))
man = json.load(open("../manifests.json"))["v2"]; CAT = {t["id"]: t["cat"] for t in man}
VIEW = [(i, describe_tool(W, i)) for i in list_tools(W) if CAT[i] in ("train", "heldout_combo")]
K = 6
SEEN = {(d["verb"], d["mod"]) for i, d in VIEW if CAT[i] == "train"}
NEW = {(d["verb"], d["mod"]) for i, d in VIEW if CAT[i] == "heldout_combo"}
def episode(rng, combos, pool_cats, tmpl):
    tid, td = rng.choice([x for x in VIEW if (x[1]["verb"], x[1]["mod"]) in combos])
    pool = [x for x in VIEW if CAT[x[0]] in pool_cats and (x[1]["verb"], x[1]["mod"]) != (td["verb"], td["mod"])]
    hard = [x for x in pool if x[1]["verb"] == td["verb"] or x[1]["mod"] == td["mod"]]
    ch = rng.sample(hard, 2); slots = ch + rng.sample([x for x in pool if x not in ch], K - 3) + [(tid, td)]
    if len({(d["verb"], d["mod"]) for _, d in slots}) < K: return episode(rng, combos, pool_cats, tmpl)
    rng.shuffle(slots)
    if tmpl == "literal": fr, vi, mi, oov = TRAIN_FRAMES[0], 0, 0, False
    elif tmpl == "para_train": fr, vi, mi, oov = rng.choice(TRAIN_FRAMES), rng.randrange(3), rng.randrange(3), False
    elif tmpl == "heldout": fr, vi, mi, oov = rng.choice(HELD_FRAMES), rng.randrange(3), rng.randrange(3), False
    elif tmpl == "heldout_frame_canonical": fr, vi, mi, oov = rng.choice(HELD_FRAMES), 0, 0, False
    elif tmpl == "oov": fr, vi, mi, oov = TRAIN_FRAMES[0], 0, 0, True
    req, flipped = request(td["verb"], td["mod"], fr, vi, mi, oov)
    a, b = rng.randint(-5, 20), rng.randint(1, 9)
    n_text = (b, a) if flipped else (a, b)
    return dict(req=req, n_text=n_text, a=a, b=b, verb=td["verb"], mod=td["mod"],
                ids=[s[0] for s in slots], defs=[definition(d) for _, d in slots],
                tgt=[s[0] for s in slots].index(tid), swap=int(flipped) ^ int(td["order"] == "yx"))
rng = random.Random(20261106)
S = {"train_literal": [episode(rng, SEEN, {"train"}, "literal") for _ in range(60000)],
     "train_para": [episode(rng, SEEN, {"train"}, "para_train") for _ in range(60000)],
     "val_literal": [episode(rng, SEEN, {"train"}, "literal") for _ in range(1000)],
     "val_para": [episode(rng, SEEN, {"train"}, "para_train") for _ in range(1000)]}
both = {"train", "heldout_combo"}
TESTS = {"A_seencombo_literaltmpl": (SEEN, "literal"), "B_newcombo_literaltmpl": (NEW, "literal"),
         "C_seencombo_heldouttmpl": (SEEN, "heldout"), "D_newcombo_heldouttmpl": (NEW, "heldout"),
         "E_seencombo_paratraintmpl": (SEEN, "para_train"), "G_seencombo_heldoutframe_canonicalphrase": (SEEN, "heldout_frame_canonical"),
         "F_seencombo_OOVverbwords": (SEEN, "oov")}
for k, (c, t) in TESTS.items(): S["test_" + k] = [episode(rng, c, both, t) for _ in range(2000)]
# leakage checks: no test request string with held-out frame appears in any training set
trq = {e["req"] for e in S["train_para"]} | {e["req"] for e in S["train_literal"]}
for k in TESTS: print(k, "req strings also in training:", sum(e["req"] in trq for e in S["test_" + k]), "/2000")
for k, v in S.items(): json.dump(v, open(f"splits/{k}.json", "w"))
print("seen combos", len(SEEN), "new combos", sorted(NEW))
print("example:", S["test_D_newcombo_heldouttmpl"][0])
