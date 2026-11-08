import sys, json, random, time, copy, torch, torch.nn as nn, torch.nn.functional as F
from common import *
from model import *
torch.set_num_threads(int(os.environ.get("NT", "1")))
ACTS = ["call", "ask", "result"]; COST = 0.01
TR = json.load(open("splits/train.json")); VAL = json.load(open("splits/val.json")); TEST = json.load(open("splits/test.json"))
VOC = build_vocab([e["req"] for e, _ in TR] + [e["req"] for e in VAL] + [e["req"] for v in TEST.values() for e in v] + [d for e, _ in TR[:2000] for d in e["defs"]] + [definition(d) for _, d in VIEW])
T = {w: i for i, w in enumerate(VOC)}
def ctx_ids(ep):
    r = [T[w] for w in ep["req"].split()][:LR_]; x = r + [0] * (LR_ - len(r))
    for d in ep["defs"]:
        t = ([T["<sep>"]] + [T[w] for w in d.split()])[:LD]; x += t + [0] * (LD - len(t))
    return x
def hist_tokens(decs):
    h, nr = [], 0
    for d in decs:
        nr += d["act"] in ("call", "ask")
        if d["act"] == "call": h += ["call", f"slot{d['slot']}", d["x"], d["y"], "->", f"r{nr}"]
        elif d["act"] == "ask": h += ["ask", f"q{d['clause']}", "->", f"r{nr}"]
    ids = [T[w] for w in h][:LH]; return ids + [0] * (LH - len(ids))
def nsteps(arm): return {"off": 1, "fixed": S, "learned": S}[arm]

def train_loss(m, batch, arm):
    c, cm = m.context(torch.tensor([ctx_ids(e) for e, _ in batch])); B = len(batch)
    h = m.h0.expand(B, -1); tot = 0; nd = 0
    for j in range(3):
        live = torch.tensor([j < len(t) for _, t in batch])
        if not live.any(): break
        hist = torch.tensor([hist_tokens(t[:j]) for _, t in batch])
        tg = [t[j] if j < len(t) else dict(act="result", ref="r1") for _, t in batch]
        act = torch.tensor([ACTS.index(d["act"]) for d in tg]); slot = torch.tensor([d.get("slot", 0) for d in tg])
        x = torch.tensor([REFS.index(d.get("x", "n1")) for d in tg]); y = torch.tensor([REFS.index(d.get("y", "n1")) for d in tg])
        cl = torch.tensor([d.get("clause", 0) for d in tg]); rs = torch.tensor([REFS.index(d.get("ref", "r1")) for d in tg])
        isc, isa, isr = act == 0, act == 1, act == 2
        hs, losses, lams = [], [], []
        for s_ in range(nsteps(arm)):
            h = m.step(h, hist, c, cm); hd = m.heads(h, c, slot)
            l = F.cross_entropy(hd["act"], act, reduction="none") + isc * (F.cross_entropy(hd["slot"], slot, reduction="none") + F.cross_entropy(hd["x"], x, reduction="none") + F.cross_entropy(hd["y"], y, reduction="none")) \
                + isa * F.cross_entropy(hd["clause"], cl, reduction="none") + isr * F.cross_entropy(hd["res"], rs, reduction="none")
            hs.append(h); losses.append(l); lams.append(hd["halt"])
        if arm == "learned":
            lam = torch.stack(lams, 1).clone(); lam[:, -1] = 1
            p = lam * torch.cumprod(torch.cat([torch.ones(B, 1), 1 - lam[:, :-1]], 1), 1)
            L = (p * torch.stack(losses, 1)).sum(1) + COST * (p * torch.arange(S)).sum(1)
            h = (p[:, :, None] * torch.stack(hs, 1)).sum(1)
        else: L = losses[-1]
        tot = tot + (L * live).sum(); nd += live.sum()
    return tot / nd

@torch.no_grad()
def rollout(m, eps, arm, allow_ask=True, max_act=4, trace=False):
    """Inference loop. Only legality masks (nonexistent refs, ask disabled in children). No oracle, no resampling."""
    m.eval(); B = len(eps); c, cm = m.context(torch.tensor([ctx_ids(e) for e in eps])); h = m.h0.expand(B, -1)
    vals = [[e["nums"][i] if i < len(e["nums"]) else None for i in range(3)] for e in eps]
    decs = [[] for _ in eps]; done = [False] * B; ans = [None] * B; err = [None] * B
    st = [dict(reason=0, calls=0, asks=0, decisions=0, calllog=[], log=[]) for _ in eps]
    for t in range(max_act):
        hist = torch.tensor([hist_tokens(d) for d in decs]); hs, hds = [], []
        for s_ in range(nsteps(arm)):
            h = m.step(h, hist, c, cm); hs.append(h); hds.append(m.heads(h, c))
        if arm == "learned":
            lam = torch.stack([x["halt"] for x in hds], 1) > 0.5; lam[:, -1] = True; k = lam.float().argmax(1)
        else: k = torch.full((B,), nsteps(arm) - 1)
        newh = torch.stack(hs, 1)[torch.arange(B), k]
        ask_children = []
        for i in range(B):
            if done[i]: continue
            hd = hds[k[i]]; st[i]["reason"] += int(k[i]); st[i]["decisions"] += 1
            nv = len([v for v in vals[i][3:]]); avail = [v is not None for v in vals[i]] + [False] * (5 - len(vals[i]))
            al = hd["act"][i].clone()
            if not allow_ask: al[1] = -1e9
            a = ACTS[int(al.argmax())]
            def pickref(lg):
                lg = lg.clone(); lg[torch.tensor([not x for x in avail])] = -1e9; return int(lg.argmax())
            if a == "call":
                sl = int(hd["slot_used"][i]); xr, yr = pickref(hd["x"][i]), pickref(hd["y"][i])
                stt, r = execute(W, f"CALL {eps[i]['ids'][sl]} ({vals[i][xr]},{vals[i][yr]})")
                decs[i].append(dict(act="call", slot=sl, x=REFS[xr], y=REFS[yr])); st[i]["calls"] += 1
                st[i]["calllog"].append((eps[i]["specs"][sl], vals[i][xr], vals[i][yr], r))
                st[i]["log"].append(f"[reason_more x{int(k[i])}] call slot{sl}({eps[i]['specs'][sl][0]},{eps[i]['specs'][sl][1]},{eps[i]['orders'][sl]}) {REFS[xr]}={vals[i][xr]} {REFS[yr]}={vals[i][yr]} -> {r}")
                if stt != "OK": done[i] = True; err[i] = stt
                vals[i].append(r)
            elif a == "ask":
                q = int(hd["clause"][i].argmax()); parts = eps[i]["req"].split(" " + DELIM + " ")
                sub = dict(eps[i], req=parts[min(q, len(parts) - 1)]); ask_children.append((i, q, sub))
                decs[i].append(dict(act="ask", clause=q)); st[i]["asks"] += 1
            else:
                rr = pickref(hd["res"][i]); ans[i] = vals[i][rr]; done[i] = True
                st[i]["log"].append(f"[reason_more x{int(k[i])}] result {REFS[rr]} = {ans[i]}")
        if ask_children:  # same learned controller, fresh bounded context, depth 1, cannot ask again
            ca, cs, ce, cst = rollout(m, [s for _, _, s in ask_children], arm, allow_ask=False, max_act=3)
            for (i, q, sub), a_, s_ in zip(ask_children, ca, cst):
                vals[i].append(a_); st[i]["calls"] += s_["calls"]; st[i]["reason"] += s_["reason"]; st[i]["decisions"] += s_["decisions"]
                st[i]["calllog"] += s_["calllog"]
                st[i]["log"].append(f"[reason_more x{int(k[i])}] ask q{q} '{sub['req']}' -> child[{' ; '.join(s_['log'])}] -> {a_}")
        h = torch.where(torch.tensor(done)[:, None], h, newh)
        if all(done): break
    return ans, done, err, st

def evaluate(m, eps, arm):
    out = dict(n=len(eps), success=0, budget_exhausted=0, exec_err=0, stage1_call_ok=0, stage2_call_ok=0, reason_per_decision=0, asks=0, calls=0)
    allst = []
    for i in range(0, len(eps), 250):
        a, d, e, st = rollout(m, eps[i:i + 250], arm)
        for ep, a_, d_, e_, s_ in zip(eps[i:i + 250], a, d, e, st):
            out["success"] += a_ is not None and a_ == ep["answer"] and e_ is None
            out["budget_exhausted"] += not d_; out["exec_err"] += e_ is not None
            g = ep["stages"]; r1 = truth(*g[0]["combo"], g[0]["a"], g[0]["b"])
            out["stage1_call_ok"] += any(cl[0] == g[0]["combo"] and cl[3] == r1 for cl in s_["calllog"])
            if len(g) > 1: out["stage2_call_ok"] += any(cl[0] == g[1]["combo"] and cl[3] == ep["answer"] and cl[1] is not None for cl in s_["calllog"])
            out["reason_per_decision"] += s_["reason"] / max(s_["decisions"], 1); out["asks"] += s_["asks"]; out["calls"] += s_["calls"]
            allst.append(s_)
    n = len(eps)
    res = {k: round(v / n, 3) if k != "n" else v for k, v in out.items()}
    if eps[0]["kind"] == "easy": res.pop("stage2_call_ok")
    return res, allst

if __name__ == "__main__":
    arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.manual_seed(seed); rng = random.Random(seed); m = Ctl(len(VOC)); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    print("params", sum(p.numel() for p in m.parameters()), flush=True)
    best = (-1, None, 0); t0 = time.time()
    for it in range(1, steps + 1):
        m.train(); loss = train_loss(m, rng.sample(TR, 64), arm); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 500 == 0:
            v, _ = evaluate(m, VAL, arm)
            if v["success"] > best[0]: best = (v["success"], copy.deepcopy(m.state_dict()), it)
            print(f"{arm} s{seed} {it} loss {loss.item():.3f} val {v} {time.time()-t0:.0f}s", flush=True)
    m.load_state_dict(best[1]); torch.save(best[1], f"ctl_{arm}_s{seed}.pt")
    res = dict(arm=arm, seed=seed, selected_step=best[2], val_success=best[0], train_s=round(time.time() - t0))
    tr = {}
    for k, v in TEST.items():
        res[k], st = evaluate(m, v, arm)
        tr[k] = [dict(req=e["req"], nums=e["nums"], answer=e["answer"], trace=s["log"]) for e, s in zip(v[:5], st[:5])]
    json.dump(res, open(f"res_{arm}_s{seed}.json", "w"), indent=1); json.dump(tr, open(f"traces_{arm}_s{seed}.json", "w"), indent=1)
    print("DONE", json.dumps(res), flush=True)
