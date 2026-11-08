import random
from common import *
def clause(verb, mod, vi, mi, a_tok, b_tok):
    vt, fl = VERB_P[verb][vi]
    return vt.replace("{a}", a_tok).replace("{b}", b_tok) + " " + MOD_P[mod][mi], fl
def pick_slots(rng, combos):
    tg = [next(x for x in VIEW if (x[1]["verb"], x[1]["mod"]) == c) for c in combos]
    pool = [x for x in VIEW if (x[1]["verb"], x[1]["mod"]) not in combos]
    hard = [x for x in pool if any(x[1]["verb"] == c[0] or x[1]["mod"] == c[1] for c in combos)]
    ch = rng.sample(hard, 2); rest = [x for x in pool if x not in ch]
    slots = tg + ch + rng.sample(rest, K - len(tg) - 2)
    if len({(d["verb"], d["mod"]) for _, d in slots}) < K: return pick_slots(rng, combos)
    rng.shuffle(slots); return slots
def make(rng, kind, combo_set, frames, force_new=False):
    vi1, mi1, vi2, mi2 = (rng.randrange(3) for _ in range(4)); fr = rng.choice(frames)
    a, b, c = rng.randint(-5, 20), rng.randint(1, 9), rng.randint(1, 9)
    if kind == "easy":
        c1 = rng.choice(combo_set); combos = [c1]
        txt, fl = clause(*c1, vi1, mi1, "{a}", "{b}")
        e = fr.replace("{E}", txt)
        first, second = ("{b}", "{a}") if fl else ("{a}", "{b}")
        req = e.replace(first, "<n1>").replace(second, "<n2>"); nums = [b, a] if fl else [a, b]
        stages = [dict(combo=c1, a_ref="n2" if fl else "n1", b_ref="n1" if fl else "n2", a=a, b=b)]
    else:
        while True:
            c1, c2 = rng.choice(combo_set), rng.choice(combo_set)
            if c1 != c2 and (not force_new or c1 in NEW or c2 in NEW): break
        combos = [c1, c2]
        t1, fl = clause(*c1, vi1, mi1, "{a}", "{b}"); t2, _ = clause(*c2, vi2, mi2, "the earlier result", "{c}")
        e = fr.replace("{E}", t1 + " " + DELIM + " " + t2)
        first, second = ("{b}", "{a}") if fl else ("{a}", "{b}")
        req = e.replace(first, "<n1>").replace(second, "<n2>").replace("{c}", "<n3>")
        nums = ([b, a] if fl else [a, b]) + [c]
        r1 = truth(*c1, a, b)
        stages = [dict(combo=c1, a_ref="n2" if fl else "n1", b_ref="n1" if fl else "n2", a=a, b=b),
                  dict(combo=c2, a_ref="r1", b_ref="n3", a=r1, b=c)]
    slots = pick_slots(rng, combos)
    ans = truth(*stages[0]["combo"], a, b) if kind == "easy" else truth(*stages[1]["combo"], stages[1]["a"], c)
    return dict(kind=kind, req=req, nums=nums, ids=[s[0] for s in slots], defs=[definition(d) for _, d in slots],
                orders=[d["order"] for _, d in slots], specs=[[d["verb"], d["mod"]] for _, d in slots],
                stages=[{**s, "combo": list(s["combo"])} for s in stages], answer=ans)
def call_dec(ep, st):
    k = ep["specs"].index(list(st["combo"])); x, y = (st["a_ref"], st["b_ref"]) if ep["orders"][k] == "xy" else (st["b_ref"], st["a_ref"])
    return dict(act="call", slot=k, x=x, y=y)
def traces(ep, rng):
    """Expert traces for behavior cloning (forced external-action supervision; reason_more is NOT supervised)."""
    if ep["kind"] == "easy": return [(ep, [call_dec(ep, ep["stages"][0]), dict(act="result", ref="r1")])]
    if rng.random() < 0.5:
        return [(ep, [call_dec(ep, ep["stages"][0]), call_dec(ep, ep["stages"][1]), dict(act="result", ref="r2")])]
    child = dict(ep, kind="child", req=ep["req"].split(" " + DELIM + " ")[0], stages=ep["stages"][:1])
    return [(ep, [dict(act="ask", clause=0), call_dec(ep, ep["stages"][1]), dict(act="result", ref="r2")]),
            (child, [call_dec(child, child["stages"][0]), dict(act="result", ref="r1")])]
if __name__ == "__main__":
    rng = random.Random(20261106)
    train = []
    for _ in range(30000):
        ep = make(rng, "easy" if rng.random() < 0.3 else "hard", SEEN, TRAIN_FRAMES); train += traces(ep, rng)
    val = [make(rng, "easy" if i % 3 == 0 else "hard", SEEN, TRAIN_FRAMES) for i in range(600)]
    allc = SEEN + NEW
    test = {"easy_seen": [make(rng, "easy", SEEN, TRAIN_FRAMES) for _ in range(1000)],
            "hard_seen": [make(rng, "hard", SEEN, TRAIN_FRAMES) for _ in range(1000)],
            "hard_heldout_wording": [make(rng, "hard", SEEN, HELD_FRAMES) for _ in range(1000)],
            "hard_newcombo": [make(rng, "hard", allc, TRAIN_FRAMES, force_new=True) for _ in range(1000)]}
    trq = {e["req"] for e, _ in train}
    for k, v in test.items(): print(k, "request strings in train:", sum(e["req"] in trq for e in v))
    json.dump(train, open("splits/train.json", "w")); json.dump(val, open("splits/val.json", "w")); json.dump(test, open("splits/test.json", "w"))
    print("train decision-episodes", len(train), "children", sum(e["kind"] == "child" for e, _ in train))
    for e, t in train[:3]: print(e["req"], "|", e["nums"], "|", t, "| ans", e["answer"])
