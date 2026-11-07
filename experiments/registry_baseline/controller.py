"""Tiny trained controller. Input: task (verb, mod) + K tool descriptions READ FROM the frozen
registry circuit (describe_tool). Tool IDs are NOT given to the model (no ID leakage); slot order is
shuffled per episode. Output: slot pointer + arg-swap bit -> runtime emits CALL <id> (x,y) -> executor."""
import json, random, sys, time, numpy as np, torch, torch.nn as nn
from registry_circuit import load, describe_tool, list_tools, VOCAB, FIELDS
from executor import execute, truth
torch.set_num_threads(2)
K = 6; SPECIAL = ["<task>", "<sep>"]; TOK = VOCAB + SPECIAL; T = {t: i for i, t in enumerate(TOK)}
man = json.load(open("manifests.json"))
REG = {"v1": load("registry_v1.npz"), "v2": load("registry_v2.npz")}
CAT = {t["id"]: t["cat"] for t in man["v2"]}

def registry_view(W):  # everything the controller knows comes from list_tools/describe_tool
    return [(i, describe_tool(W, i)) for i in list_tools(W)]
VIEW = {k: registry_view(W) for k, W in REG.items()}

def episode(rng, view, target_cats, distract_cats):
    tg = [x for x in view if CAT[x[0]] in target_cats]
    tid, td = rng.choice(tg)
    pool = [x for x in view if CAT[x[0]] in distract_cats and (x[1]["verb"], x[1]["mod"]) != (td["verb"], td["mod"])]
    hard = [x for x in pool if x[1]["verb"] == td["verb"] or x[1]["mod"] == td["mod"]]
    ch = rng.sample(hard, min(2, len(hard)))
    rest = [x for x in pool if x not in ch]
    slots = ch + rng.sample(rest, K - 1 - len(ch)) + [(tid, td)]
    seen = set(); ok = True
    for _, d in slots:
        key = (d["verb"], d["mod"]); ok &= key not in seen; seen.add(key)
    if not ok: return episode(rng, view, target_cats, distract_cats)
    rng.shuffle(slots)
    a, b = rng.randint(-5, 20), rng.randint(1, 9)
    return dict(task=(td["verb"], td["mod"]), a=a, b=b, slots=slots,
                tgt=[s[0] for s in slots].index(tid), swap=int(td["order"] == "yx"))

def encode(ep, cond, rng=None):
    descs = [d for _, d in ep["slots"]]
    if cond == "absent": descs = [{f: "<none>" for f in FIELDS} for _ in descs]
    if cond == "shuffled":  # derangement: each slot shows another slot's description
        while True:
            p = list(range(K)); rng.shuffle(p)
            if all(p[i] != i for i in range(K)): break
        descs = [descs[p[i]] for i in range(K)]
    toks = [T["<task>"], T[ep["task"][0]], T[ep["task"][1]]]
    for d in descs: toks += [T["<sep>"], T[d["verb"]], T[d["mod"]], T[d["order"]]]
    return toks, descs

class Ctl(nn.Module):
    def __init__(s, d=64):
        super().__init__()
        s.tok = nn.Embedding(len(TOK), d); n = 3 + 4 * K; s.pos = nn.Embedding(n, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.0, batch_first=True), 2)
        s.ptr = nn.Linear(d, 1); s.sw = nn.Linear(d, 1)
        s.register_buffer("seps", torch.tensor([3 + 4 * k for k in range(K)]))
        s.register_buffer("posi", torch.arange(n))
    def forward(s, x):
        h = s.enc(s.tok(x) + s.pos(s.posi))[:, s.seps]
        return s.ptr(h).squeeze(-1), s.sw(h).squeeze(-1)

def batch(eps, cond, rng):
    X = torch.tensor([encode(e, cond, rng)[0] for e in eps])
    return X, torch.tensor([e["tgt"] for e in eps]), torch.tensor([e["swap"] for e in eps]).float()

def evaluate(m, eps, cond, W, seed=0):
    rng = random.Random(seed); m.eval()
    X = []; shown = []
    for e in eps:
        t, d = encode(e, cond, rng); X.append(t); shown.append(d)
    with torch.no_grad():
        lp, ls = m(torch.tensor(X))
    pick = lp.argmax(1).tolist(); sw = (ls.gather(1, lp.argmax(1, keepdim=True)).squeeze(1) > 0).tolist()
    ans = slot = follow = 0
    for e, p, s_, d in zip(eps, pick, sw, shown):
        x, y = (e["b"], e["a"]) if s_ else (e["a"], e["b"])
        st, r = execute(W, f"CALL {e['slots'][p][0]} ({x},{y})")
        ans += st == "OK" and r == truth(*e["task"], e["a"], e["b"])
        slot += p == e["tgt"]; follow += (d[p]["verb"], d[p]["mod"]) == e["task"]
    n = len(eps); return dict(answer=round(ans / n, 3), right_slot=round(slot / n, 3), picked_slot_whose_shown_desc_matches=round(follow / n, 3))

def hardcoded_planner(eps, W):  # engineering demo, not learned
    ok = 0
    for e in eps:
        p = [ (d["verb"], d["mod"]) for _, d in e["slots"]].index(e["task"]); d = e["slots"][p][1]
        x, y = (e["b"], e["a"]) if d["order"] == "yx" else (e["a"], e["b"])
        st, r = execute(W, f"CALL {e['slots'][p][0]} ({x},{y})"); ok += r == truth(*e["task"], e["a"], e["b"])
    return round(ok / len(eps), 3)

if __name__ == "__main__":
    seed = int(sys.argv[1]); steps = int(sys.argv[2]); torch.manual_seed(seed); rng = random.Random(seed)
    tr = [episode(rng, VIEW["v1"], {"train"}, {"train"}) for _ in range(60000)]
    m = Ctl(); opt = torch.optim.AdamW(m.parameters(), 2e-3); t0 = time.time()
    for st in range(steps):
        m.train(); X, y, s = batch(rng.sample(tr, 256), "supplied", rng)
        lp, ls = m(X); loss = nn.functional.cross_entropy(lp, y) + nn.functional.binary_cross_entropy_with_logits(ls[torch.arange(len(y)), y], s)
        opt.zero_grad(); loss.backward(); opt.step()
        if st % 500 == 0: print(f"seed{seed} step{st} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save(m.state_dict(), f"ctl_s{seed}.pt")
    # controller now frozen; registry recompiled to v2 (new tools) with NO controller update
    er = random.Random(1000 + seed); all_c = {"train", "alias", "heldout_combo", "unseen_verb"}
    sets = {"in_dist(v1 tools)": ([episode(er, VIEW["v1"], {"train"}, {"train"}) for _ in range(2000)], "v1"),
            "alias(new id, seen spec)": ([episode(er, VIEW["v2"], {"alias"}, all_c - {"train"}) for _ in range(2000)], "v2"),
            "heldout_combo(seen verb+mod, unseen pair)": ([episode(er, VIEW["v2"], {"heldout_combo"}, all_c) for _ in range(2000)], "v2"),
            "unseen_verb(token never trained)": ([episode(er, VIEW["v2"], {"unseen_verb"}, all_c) for _ in range(2000)], "v2")}
    res = {}
    for name, (eps, v) in sets.items():
        res[name] = {c: evaluate(m, eps, c, REG[v], seed) for c in ("supplied", "absent", "shuffled")}
        res[name]["hardcoded_planner_answer"] = hardcoded_planner(eps, REG[v])
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(f"results_s{seed}.json", "w"), indent=1)
