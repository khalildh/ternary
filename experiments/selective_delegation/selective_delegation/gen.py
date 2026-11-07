"""Multi-stage (2-4) chained tool tasks in paraphrased natural language, NO delegation markers.
Gold clause positions are stored ONLY for building training traces and for post-hoc eval scoring;
the inference rollout receives a public view without them."""
import random, itertools
from common import *
TRAIN_CONN = [", then", ", after that ,", "; next"]
HELD_CONN = [", next ,", "; after that", "; then"]        # recombinations of seen connector words
VERBS6 = ["add", "sub", "mul", "max", "min", "rem"]
HELD_BIGRAMS = [("sub", "rem"), ("max", "mul"), ("rem", "add"), ("min", "sub")]  # held-out adjacent verb pairs
COMBOS = SEEN  # 28 seen (verb,mod) combos only
REFS = ["none", "n1", "n2", "n3", "n4", "n5", "in", "r1", "r2", "r3", "r4", "r5", "r6"]

def has_held(seq): return any((a[0], b[0]) in HELD_BIGRAMS for a, b in zip(seq, seq[1:]))
def sample_seq(rng, S, want_held):
    while True:
        seq = rng.sample(COMBOS, S)
        if has_held(seq) == want_held: return seq
def make(rng, S, frames, conns, want_held=False):
    seq = sample_seq(rng, S, want_held); fr = rng.choice(frames)
    nums_sem = [rng.randint(-5, 20), rng.randint(1, 9)] + [rng.randint(1, 9) for _ in range(S - 1)]
    pre = fr.split("{E}")[0].split(); post = fr.split("{E}")[1].split()
    toks, spans, stages, nums = [], [], [], []
    for k, c in enumerate(seq):
        if k > 0: toks += rng.choice(conns).split()
        vt, fl = VERB_P[c[0]][rng.randrange(3)]; mt = MOD_P[c[1]][rng.randrange(3)]
        if k == 0:
            first, second = ("{b}", "{a}") if fl else ("{a}", "{b}")
            t = (vt + " " + mt).replace(first, "<n1>").replace(second, "<n2>")
            nums = [nums_sem[1], nums_sem[0]] if fl else [nums_sem[0], nums_sem[1]]
            a_ref, b_ref = ("n2", "n1") if fl else ("n1", "n2"); a_val, b_val = nums_sem[0], nums_sem[1]
        else:
            t = (vt + " " + mt).replace("{a}", "the earlier result").replace("{b}", f"<n{k + 2}>")
            nums.append(nums_sem[k + 1]); a_ref, b_ref = "prev", f"n{k + 2}"; a_val, b_val = stages[-1]["val"], nums_sem[k + 1]
        s0 = len(pre) + len(toks); toks += t.split(); spans.append((s0, len(pre) + len(toks) - 1))
        stages.append(dict(combo=list(c), a_ref=a_ref, b_ref=b_ref, val=truth(*c, a_val, b_val)))
    req = " ".join(pre + toks + post)
    slots = pick(rng, seq)
    return dict(S=S, req=req, nums=nums, ids=[s[0] for s in slots], defs=[definition(d) for _, d in slots],
                specs=[[d["verb"], d["mod"]] for _, d in slots], orders=[d["order"] for _, d in slots],
                stages=stages, spans=spans, answer=stages[-1]["val"], held_seq=has_held(seq))
def pick(rng, seq):
    tg = [next(x for x in VIEW if (x[1]["verb"], x[1]["mod"]) == tuple(c)) for c in seq]
    pool = [x for x in VIEW if CAT[x[0]] == "train" and [x[1]["verb"], x[1]["mod"]] not in [list(c) for c in seq]]
    slots = tg + rng.sample(pool, K - len(tg)); rng.shuffle(slots); return slots

def call_dec(ep, k, prev_ref):
    st = ep["stages"][k]; sl = ep["specs"].index(st["combo"])
    a = prev_ref if st["a_ref"] == "prev" else st["a_ref"]; b = st["b_ref"]
    x, y = (a, b) if ep["orders"][sl] == "xy" else (b, a)
    return dict(act="call", slot=sl, x=x, y=y)
def solve_range(ep, ks, prev_ref, start_r):
    """direct calls for stages ks; returns decisions and last result ref"""
    decs, r = [], start_r
    for k in ks:
        decs.append(call_dec(ep, k, prev_ref)); r += 1; prev_ref = f"r{r}"
    return decs, prev_ref, r
def child_ctx(ep, i, j, in_val):
    s, e = ep["spans"][i][0], ep["spans"][j][1]
    toks = ep["req"].split()
    stg = [dict(st) for st in ep["stages"][i:j + 1]]
    return dict(ep, S=j - i + 1, req=" ".join(toks[s:e + 1]), stages=stg, in_val=in_val, spans=None), s, e
def traces(ep, rng, allow_ask):
    """Varied valid example decompositions. Returns list of (context, decisions)."""
    S = ep["S"]; opts = [("direct",)]
    if allow_ask:
        for i in range(S):
            for j in range(i, S):
                if (i, j) != (0, S - 1): opts.append(("one", i, j))
        if S == 4: opts.append(("two",))
    o = rng.choice(opts); out = []
    if o[0] == "direct":
        d, last, _ = solve_range(ep, range(S), None, 0); return [(ep, d + [dict(act="result", ref=last)])]
    blocks = [(0, 1), (2, 3)] if o[0] == "two" else [(o[1], o[2])]
    decs, prev, r, k = [], None, 0, 0
    for (i, j) in blocks:
        d, prev, r = solve_range(ep, range(k, i), prev, r); decs += d
        in_ref = "none" if i == 0 else prev
        in_val = None if i == 0 else ep["stages"][i - 1]["val"]
        ch, s, e = child_ctx(ep, i, j, in_val)
        decs.append(dict(act="ask", s=s, e=e, inref=in_ref)); r += 1; prev = f"r{r}"
        cd, clast, _ = solve_range(ch, range(len(ch["stages"])), "in" if i > 0 else None, 0)
        out.append((ch, cd + [dict(act="result", ref=clast)])); k = j + 1
    d, prev, r = solve_range(ep, range(k, S), prev, r); decs += d
    return [(ep, decs + [dict(act="result", ref=prev)])] + out

if __name__ == "__main__":
    import json
    rng = random.Random(20261107)
    parents = [make(rng, rng.choice([1, 2, 3, 4]), TRAIN_FRAMES, TRAIN_CONN) for _ in range(20000)]
    val = [make(rng, rng.choice([1, 2, 3, 4]), TRAIN_FRAMES, TRAIN_CONN) for _ in range(300)]
    test = {f"S{S}_seen": [make(rng, S, TRAIN_FRAMES, TRAIN_CONN) for _ in range(400)] for S in (1, 2, 3, 4)}
    test["S4_heldout_wording"] = [make(rng, 4, HELD_FRAMES, HELD_CONN) for _ in range(400)]
    test["S4_heldout_seq"] = [make(rng, 4, TRAIN_FRAMES, TRAIN_CONN, want_held=True) for _ in range(400)]
    trq = {p["req"] for p in parents}
    for k, v in test.items(): print(k, "req strings in train:", sum(e["req"] in trq for e in v))
    print("train parents with held bigram:", sum(p["held_seq"] for p in parents))
    # Stage-A traces: explicit stable per-index RNG (no Python hash), saved to disk, SHARED by all arms/seeds
    pool = []
    for i, p in enumerate(parents):
        pool += traces(p, random.Random(1_000_003 * 7 + i), True)
    json.dump(parents, open("splits/train_parents.json", "w")); json.dump(val, open("splits/val.json", "w"))
    json.dump(test, open("splits/test.json", "w")); json.dump(pool, open("splits/stageA_traces.json", "w"))
    print("stageA contexts", len(pool), "parent ctx", sum(c.get("spans") is not None for c, _ in pool),
          "asks", sum(d["act"] == "ask" for _, t in pool for d in t))
