"""Arms (same params/data/updates): unified = reason_more competes in the same softmax (cap R=2 consecutive);
noreason = reason_more logit masked; fixed = runtime forces exactly 2 workspace updates before every external
action (reason_more masked; compute control). Training: external actions from expert traces (behavior cloning);
the number of reason_more steps before each external action is LATENT and marginalized (no reason_more labels,
no step penalty; schedule fixed a priori: 4000 updates, lr 1e-3, val every 1000, best val success kept)."""
import sys, json, random, time, copy, torch, torch.nn as nn, torch.nn.functional as F
from common import *
from model import *
torch.set_num_threads(int(os.environ.get("NT", "1")))
R = 2; EXT = ["call", "ask", "result"]
TR = json.load(open("splits/train.json")); VAL = json.load(open("splits/val.json")); TEST = json.load(open("splits/test.json"))
VOC = build_vocab([e["req"] for e, _ in TR] + [e["req"] for e in VAL] + [e["req"] for v in TEST.values() for e in v] + [definition(d) for _, d in VIEW])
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
RM = ACTS.index("reason_more")
def masked_lp(logits, reason_ok, ask_ok=None):
    l = logits.clone()
    l[~reason_ok, RM] = -1e9
    if ask_ok is not None: l[~ask_ok, ACTS.index("ask")] = -1e9
    return l.log_softmax(-1)

def train_loss(m, batch, arm):
    c, cm = m.context(torch.tensor([ctx_ids(e) for e, _ in batch])); B = len(batch); h = m.h0.expand(B, -1); tot, nd = 0, 0
    for j in range(3):
        live = torch.tensor([j < len(t) for _, t in batch]).float()
        if live.sum() == 0: break
        hist = torch.tensor([hist_tokens(t[:j]) for _, t in batch])
        tg = [t[j] if j < len(t) else dict(act="result", ref="r1") for _, t in batch]
        act = torch.tensor([ACTS.index(d["act"]) for d in tg]); slot = torch.tensor([d.get("slot", 0) for d in tg])
        x = torch.tensor([REFS.index(d.get("x", "n1")) for d in tg]); y = torch.tensor([REFS.index(d.get("y", "n1")) for d in tg])
        cl = torch.tensor([d.get("clause", 0) for d in tg]); rs = torch.tensor([REFS.index(d.get("ref", "r1")) for d in tg])
        isc, isa, isr = (act == 1).float(), (act == 2).float(), (act == 3).float()
        def ext_lp(hd, reason_ok):
            lp = masked_lp(hd["act"], reason_ok)
            sub = isc * (-F.cross_entropy(hd["slot"], slot, reduction="none") - F.cross_entropy(hd["x"], x, reduction="none") - F.cross_entropy(hd["y"], y, reduction="none")) \
                - isa * F.cross_entropy(hd["clause"], cl, reduction="none") - isr * F.cross_entropy(hd["res"], rs, reduction="none")
            return lp, lp[torch.arange(B), act] + sub
        if arm == "unified":
            terms, hs, cum = [], [], torch.zeros(B)
            for r in range(R + 1):
                h = m.step(h if r == 0 else hs[-1], hist, c, cm) if r == 0 else m.step(hs[-1], hist, c, cm)
                lp, e = ext_lp(m.heads(h, c, slot), torch.full((B,), r < R))
                terms.append(cum + e); hs.append(h); cum = cum + lp[:, RM]
            T_ = torch.stack(terms, 1); L = -torch.logsumexp(T_, 1)
            w = T_.softmax(1); h = (w[:, :, None] * torch.stack(hs, 1)).sum(1)  # posterior-weighted workspace carried (approx.)
        else:
            for _ in range(R + 1 if arm == "fixed" else 1): h = m.step(h, hist, c, cm)
            _, e = ext_lp(m.heads(h, c, slot), torch.zeros(B, dtype=torch.bool)); L = -e
        tot = tot + (L * live).sum(); nd = nd + live.sum()
    return tot / nd

@torch.no_grad()
def rollout(m, eps, arm, allow_ask=True, max_dec=9):
    """Autonomous inference: greedy argmax of the shared softmax; only legality masks (cap R consecutive
    reason_more, no ask inside a child, nonexistent refs). No oracle, no target access, no resampling."""
    m.eval(); B = len(eps); c, cm = m.context(torch.tensor([ctx_ids(e) for e in eps])); h = m.h0.expand(B, -1).clone()
    vals = [list(e["nums"]) + [None] * (3 - len(e["nums"])) for e in eps]
    decs = [[] for _ in eps]; done = [False] * B; ans = [None] * B; err = [None] * B; run = [0] * B
    st = [dict(reason=0, calls=0, asks=0, ext=0, seq=[], calllog=[], log=[]) for _ in eps]
    for t in range(max_dec):
        hist = torch.tensor([hist_tokens(d) for d in decs])
        nstep = R + 1 if arm == "fixed" else 1
        hn = h
        for _ in range(nstep): hn = m.step(hn, hist, c, cm)
        hd = m.heads(hn, c)
        reason_ok = torch.tensor([arm == "unified" and run[i] < R for i in range(B)])
        lp = masked_lp(hd["act"], reason_ok, torch.tensor([allow_ask] * B))
        children = []
        for i in range(B):
            if done[i]: continue
            a = ACTS[int(lp[i].argmax())]; st[i]["seq"].append(a)
            avail = torch.tensor([v is not None for v in vals[i]] + [False] * (5 - len(vals[i])))
            def ref(lg): lg = lg.clone(); lg[~avail] = -1e9; return int(lg.argmax())
            if a == "reason_more":
                run[i] += 1; st[i]["reason"] += 1; st[i]["log"].append("reason_more"); continue
            run[i] = 0; st[i]["ext"] += 1
            if arm == "fixed": st[i]["reason"] += R
            if a == "call":
                sl = int(hd["slot_used"][i]); xr, yr = ref(hd["x"][i]), ref(hd["y"][i])
                s_, r = execute(W, f"CALL {eps[i]['ids'][sl]} ({vals[i][xr]},{vals[i][yr]})")
                decs[i].append(dict(act="call", slot=sl, x=REFS[xr], y=REFS[yr])); st[i]["calls"] += 1
                st[i]["calllog"].append((eps[i]["specs"][sl], r)); vals[i].append(r)
                st[i]["log"].append(f"call slot{sl}[{eps[i]['specs'][sl][0]},{eps[i]['specs'][sl][1]},{eps[i]['orders'][sl]}]({REFS[xr]}={vals[i][xr]},{REFS[yr]}={vals[i][yr]})->{r}")
                if s_ != "OK": done[i] = True; err[i] = s_
            elif a == "ask":
                q = int(hd["clause"][i].argmax()); parts = eps[i]["req"].split(" " + DELIM + " ")
                children.append((i, q, dict(eps[i], req=parts[min(q, len(parts) - 1)])))
                decs[i].append(dict(act="ask", clause=q)); st[i]["asks"] += 1
            else:
                rr = ref(hd["res"][i]); ans[i] = vals[i][rr]; done[i] = True; st[i]["log"].append(f"result {REFS[rr]}={ans[i]}")
        if children:
            ca, cd, ce, cs = rollout(m, [s for _, _, s in children], arm, allow_ask=False, max_dec=6)
            for (i, q, sub), a_, s_ in zip(children, ca, cs):
                vals[i].append(a_); st[i]["calllog"] += s_["calllog"]; st[i]["calls"] += s_["calls"]
                st[i]["log"].append(f"ask q{q} -> child[{' ; '.join(s_['log'])}] -> {a_}")
        h = hn
        if all(done): break
    return ans, done, err, st

def evaluate(m, eps, arm, keep=0):
    keys = ["success", "budget_exhausted", "exec_err", "stage1_ok", "stage2_ok", "reason_per_task", "reason_per_ext_action", "asks", "calls"]
    out = {k: 0.0 for k in keys}; trans = {}; samples = []; rdist = {}
    for i in range(0, len(eps), 250):
        A, D, E, S_ = rollout(m, eps[i:i + 250], arm)
        for ep, a, d, e, s in zip(eps[i:i + 250], A, D, E, S_):
            g = ep["stages"]; r1 = truth(*g[0]["combo"], g[0]["a"], g[0]["b"])
            out["success"] += a is not None and a == ep["answer"] and e is None; out["budget_exhausted"] += not d; out["exec_err"] += e is not None
            out["stage1_ok"] += any(cl[0] == g[0]["combo"] and cl[1] == r1 for cl in s["calllog"])
            if len(g) > 1: out["stage2_ok"] += any(cl[0] == g[1]["combo"] and cl[1] == ep["answer"] for cl in s["calllog"])
            out["reason_per_task"] += s["reason"]; out["reason_per_ext_action"] += s["reason"] / max(s["ext"], 1)
            out["asks"] += s["asks"]; out["calls"] += s["calls"]; rdist[s["reason"]] = rdist.get(s["reason"], 0) + 1
            for x, y in zip(s["seq"], s["seq"][1:]): trans[f"{x}->{y}"] = trans.get(f"{x}->{y}", 0) + 1
            if len(samples) < keep: samples.append(dict(req=ep["req"], nums=ep["nums"], answer=ep["answer"], got=a, trace=s["log"]))
    n = len(eps); res = {k: round(v / n, 3) for k, v in out.items()}
    if ep["kind"] == "easy": res.pop("stage2_ok")
    res["transitions"] = dict(sorted(trans.items())); res["reason_count_dist"] = dict(sorted(rdist.items()))
    return res, samples

if __name__ == "__main__":
    arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.manual_seed(seed); rng = random.Random(seed); m = Ctl(len(VOC)); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    print("params", sum(p.numel() for p in m.parameters()), flush=True); best = (-1, None, 0); t0 = time.time()
    for it in range(1, steps + 1):
        m.train(); loss = train_loss(m, rng.sample(TR, 64), arm); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 1000 == 0:
            v, _ = evaluate(m, VAL, arm)
            if v["success"] > best[0]: best = (v["success"], copy.deepcopy(m.state_dict()), it)
            print(f"{arm} s{seed} {it} loss {loss.item():.3f} val_success {v['success']} reason/task {v['reason_per_task']} asks {v['asks']} {time.time()-t0:.0f}s", flush=True)
    m.load_state_dict(best[1]); torch.save(best[1], f"ctl_{arm}_s{seed}.pt")
    res = dict(arm=arm, seed=seed, selected_step=best[2], val_success=best[0], train_s=round(time.time() - t0)); tr = {}
    for k, v in TEST.items(): res[k], tr[k] = evaluate(m, v, arm, keep=8)
    json.dump(res, open(f"res_{arm}_s{seed}.json", "w"), indent=1); json.dump(tr, open(f"traces_{arm}_s{seed}.json", "w"), indent=1)
    print("DONE", time.time() - t0, flush=True)
