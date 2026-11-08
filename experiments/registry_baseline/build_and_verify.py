import json, random, hashlib, numpy as np, itertools
from registry_circuit import *
rng = random.Random(7)
TRAIN_VERBS = VERBS[:6]; UNSEEN_VERBS = VERBS[6:]
combos = list(itertools.product(TRAIN_VERBS, MODS))
while True:
    held = rng.sample(combos, 8)
    tr = [c for c in combos if c not in held]
    if {v for v, _ in tr} == set(TRAIN_VERBS) and {m for _, m in tr} == set(MODS): break
ids = rng.sample(range(1, 2 ** ID_BITS), 60)
def tool(c, cat):
    return dict(id=ids.pop(), verb=c[0], mod=c[1], order=rng.choice(ORDERS), sig=SIGS[0], cat=cat)
v1 = [tool(c, "train") for c in tr]
alias = [dict(tool(rng.choice(tr), "alias")) for _ in range(6)]
for a in alias:  # alias = same spec as an existing train tool, new random id
    src = next(t for t in v1 if (t["verb"], t["mod"]) == (a["verb"], a["mod"])); a["order"] = src["order"]
heldc = [tool(c, "heldout_combo") for c in held]
unseen = [tool(c, "unseen_verb") for c in itertools.product(UNSEEN_VERBS, MODS)]
v2 = v1 + alias + heldc + unseen
json.dump(dict(v1=v1, v2=v2), open("manifests.json", "w"), indent=1)
for name, man in (("v1", v1), ("v2", v2)):
    W = compile_registry(man); np.savez(f"registry_{name}.npz", **W)
    W = load(f"registry_{name}.npz")  # verify from the saved weights only
    by = {t["id"]: t for t in man}
    mism = 0
    for i in range(2 ** ID_BITS):
        d = describe_tool(W, i)
        exp = None if i not in by else {f: by[i][f] for f in FIELDS}
        mism += d != exp
    lt = list_tools(W) == sorted(by)
    h = hashlib.sha256(open(f"registry_{name}.npz", "rb").read()).hexdigest()[:12]
    print(f"{name}: tools={len(man)} ids_checked={2**ID_BITS} describe_mismatches={mism} list_tools_exact={lt} sha={h}")
# tamper test: corrupt one value weight -> must produce a detected mismatch
W = load("registry_v2.npz"); t = v2[0]; s = 0
W["V"][s] = 0; W["V"][s, VOCAB.index("gcd")] = 1.0
print("tamper: describe after corrupting slot0 =", describe_tool(W, t["id"]), "expected verb", t["verb"])
from executor import execute, truth
W = load("registry_v2.npz"); ok = 0; n = 0
for t in v2:
    for a in range(-3, 9):
        for b in range(1, 6):
            x, y = (a, b) if t["order"] == "xy" else (b, a)
            st, r = execute(W, f"CALL {t['id']} ({x},{y})"); n += 1; ok += (st == "OK" and r == truth(t["verb"], t["mod"], a, b))
print(f"executor enumerated: {ok}/{n} correct")
print("bad call checks:", execute(W, "CALL 0 (1,2)"), execute(W, "CALL 5 (1,x)"), execute(W, f"CALL {[t for t in v2 if t['verb']=='rem'][0]['id']} (0,0)"))
print("categories:", {c: sum(t['cat']==c for t in v2) for c in ['train','alias','heldout_combo','unseen_verb']}, "held combos:", held)
