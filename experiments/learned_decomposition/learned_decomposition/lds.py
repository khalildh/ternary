"""Learned decomposition with a unified action head [reason_more, call, ask, result].
ask = (learned start pointer, learned end pointer over request tokens, learned input ref). The runtime
generically slices the request tokens [s..e] for the child; it never sees gold clause boundaries.
Global budget (shared by parent + all children): 1 unit per context encoding (incl. each child = ask overhead)
+ 1 unit per decision (reason_more, call, ask, result). Tool calls counted separately."""
import os, sys, json, random, time, copy, torch, torch.nn as nn, torch.nn.functional as F
from gen import *
torch.set_num_threads(int(os.environ.get("NT", "1")))
ACTS = ["reason_more", "call", "ask", "result"]; RM = 0
LR_, LD, LH, MAXEXT, RCAP = 80, 27, 36, 6, 1
HIST_WORDS = ["<pad>", "<sep>", "call", "ask", "->"] + [f"slot{k}" for k in range(K)] + REFS + [f"s{i}" for i in range(LR_)] + [f"e{i}" for i in range(LR_)]
TR_P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits/train_parents.json")))
VAL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits/val.json")))
TEST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits/test.json")))
words = set()
for e in TR_P + VAL + [x for v in TEST.values() for x in v]: words |= set(e["req"].split())
for _, d in VIEW: words |= set(definition(d).split())
VOC = HIST_WORDS + sorted(words - set(HIST_WORDS)); T = {w: i for i, w in enumerate(VOC)}
PUBLIC = ("req", "nums", "ids", "defs", "in_val")
def public(ep): return {k: ep[k] for k in PUBLIC if k in ep}

def ctx_ids(ep):
    r = [T[w] for w in ep["req"].split()][:LR_]; x = r + [0] * (LR_ - len(r))
    for d in ep["defs"]:
        t = ([T["<sep>"]] + [T[w] for w in d.split()])[:LD]; x += t + [0] * (LD - len(t))
    return x
def hist_tokens(decs):
    h, nr = [], 0
    for d in decs:
        if d["act"] == "call": nr += 1; h += ["call", f"slot{d['slot']}", d["x"], d["y"], "->", f"r{nr}"]
        elif d["act"] == "ask": nr += 1; h += ["ask", f"s{d['s']}", f"e{d['e']}", d["inref"], "->", f"r{nr}"]
    ids = [T[w] for w in h]; assert len(ids) <= LH; return ids + [0] * (LH - len(ids))

class Ctl(nn.Module):
    def __init__(s, d=64):
        super().__init__(); nv = len(VOC); nr = len(REFS)
        s.tok = nn.Embedding(nv, d); s.pos = nn.Embedding(LR_, d); s.seg = nn.Embedding(K + 2, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.0, batch_first=True), 2, enable_nested_tensor=False)
        s.delib = nn.TransformerDecoderLayer(d, 4, 128, 0.0, batch_first=True); s.gru = nn.GRUCell(d, d)
        s.h0 = nn.Parameter(torch.zeros(d)); s.hpos = nn.Embedding(LH + 1, d)
        s.act = nn.Linear(d, len(ACTS))                       # ONE shared action softmax
        s.slotq = nn.Linear(d, d); s.argm = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 2 * nr))
        s.sq = nn.Linear(d, d); s.eq = nn.Linear(d, d); s.inref = nn.Linear(2 * d, nr); s.res = nn.Linear(d, nr)
        s.register_buffer("pi", torch.tensor(list(range(LR_)) + list(range(LD)) * K))
        s.register_buffer("si", torch.tensor([0] * LR_ + sum([[k + 1] * LD for k in range(K)], [])))
        s.register_buffer("seps", torch.tensor([LR_ + k * LD for k in range(K)]))
    def context(s, x):
        m = x == 0; return s.enc(s.tok(x) + s.pos(s.pi) + s.seg(s.si), src_key_padding_mask=m), m
    def step(s, h, hist, c, m):
        q = torch.cat([h[:, None], s.tok(hist) + s.seg.weight[K + 1]], 1) + s.hpos.weight[None, :hist.shape[1] + 1]
        qm = torch.cat([torch.zeros_like(hist[:, :1], dtype=torch.bool), hist == 0], 1)
        return s.gru(s.delib(q, c, tgt_key_padding_mask=qm, memory_key_padding_mask=m)[:, 0], h)
    def heads(s, h, c, m, slot=None, start=None):
        B = len(h); ar = torch.arange(B); cs = c[:, s.seps]; creq = c[:, :LR_]; rm = m[:, :LR_]
        sl = torch.einsum("bd,bkd->bk", s.slotq(h), cs)
        if slot is None: slot = sl.argmax(1)
        a = s.argm(torch.cat([h, cs[ar, slot]], 1)).view(B, 2, -1)
        st = torch.einsum("bd,btd->bt", s.sq(h), creq).masked_fill(rm, -1e9)
        if start is None: start = st.argmax(1)
        en = torch.einsum("bd,btd->bt", s.eq(h + creq[ar, start]), creq).masked_fill(rm, -1e9)
        return dict(act=s.act(h), slot=sl, x=a[:, 0], y=a[:, 1], start=st, end=en,
                    inref=s.inref(torch.cat([h, creq[ar, start]], 1)), res=s.res(h), slot_used=slot, start_used=start)

def act_lp(logits, reason_ok, ask_ok):
    l = logits.clone(); l[~reason_ok, RM] = -1e9; l[~ask_ok, 2] = -1e9; return l.log_softmax(-1)

def train_loss(m, batch, ask_arm):
    """Behavior cloning of external actions from example traces; number of reason_more steps (0..RCAP) before
    each external action is latent and marginalized (no reason_more labels, no step penalty)."""
    B = len(batch); c, cm = m.context(torch.tensor([ctx_ids(e) for e, _ in batch])); h = m.h0.expand(B, -1)
    tot, nd = 0, 0; ar = torch.arange(B); J = max(len(t) for _, t in batch)
    ask_ok = torch.full((B,), ask_arm)
    for j in range(J):
        live = torch.tensor([j < len(t) for _, t in batch]).float()
        hist = torch.tensor([hist_tokens(t[:j]) for _, t in batch])
        tg = [t[j] if j < len(t) else dict(act="result", ref="r1") for _, t in batch]
        act = torch.tensor([ACTS.index(d["act"]) for d in tg])
        g = lambda k, dflt: torch.tensor([REFS.index(d.get(k, dflt)) if k in ("x", "y", "inref", "ref") else d.get(k, dflt) for d in tg])
        slot, x, y, s0, e0, inr, rs = g("slot", 0), g("x", "n1"), g("y", "n1"), g("s", 0), g("e", 0), g("inref", "none"), g("ref", "r1")
        isc, isa, isr = (act == 1).float(), (act == 2).float(), (act == 3).float()
        terms, hs, cum = [], [], torch.zeros(B)
        for r in range(RCAP + 1):
            h = m.step(h if r == 0 else hs[-1], hist, c, cm)
            hd = m.heads(h, c, cm, slot, s0); lp = act_lp(hd["act"], torch.full((B,), r < RCAP), ask_ok)
            ce = lambda lg, t: -F.cross_entropy(lg, t, reduction="none")
            sub = isc * (ce(hd["slot"], slot) + ce(hd["x"], x) + ce(hd["y"], y)) + isa * (ce(hd["start"], s0) + ce(hd["end"], e0) + ce(hd["inref"], inr)) + isr * ce(hd["res"], rs)
            terms.append(cum + lp[ar, act] + sub); hs.append(h); cum = cum + lp[:, RM]
        Tm = torch.stack(terms, 1); L = -torch.logsumexp(Tm, 1); w = Tm.softmax(1).detach()
        h = (w[:, :, None] * torch.stack(hs, 1)).sum(1)
        tot = tot + (L * live).sum(); nd = nd + live.sum()
    return tot / nd

class Budget:
    def __init__(s, cap): s.cap, s.units, s.tools, s.encodes, s.decisions, s.reason, s.asks = cap, 0, 0, 0, 0, 0, 0
    def spend(s, kind):
        if s.units >= s.cap: return False
        s.units += 1
        if kind == "encode": s.encodes += 1
        else: s.decisions += 1
        return True

@torch.no_grad()
def run_ctx(m, ep, bud, allow_ask, depth=0, log=None):
    """One context's autonomous action loop (greedy). ep must be a PUBLIC view (no gold fields).
    Children share `bud` (global budget). Only legality masks: reason cap, ask disabled in children/ablation,
    unavailable refs, end>=start, max 6 external actions per context. Returns (value or None, status)."""
    assert "stages" not in ep and "spans" not in ep
    m.eval(); log = log if log is not None else []
    if not bud.spend("encode"): return None, "budget"
    c, cm = m.context(torch.tensor([ctx_ids(ep)])); h = m.h0[None]
    vals = {r: None for r in REFS}
    for i, v in enumerate(ep["nums"]): vals[f"n{i + 1}"] = v
    if ep.get("in_val") is not None: vals["in"] = ep["in_val"]
    decs, run, nres = [], 0, 0; ntok = len(ep["req"].split())
    while True:
        if not bud.spend("decide"): return None, "budget"
        hist = torch.tensor([hist_tokens(decs)]); h = m.step(h, hist, c, cm); hd = m.heads(h, c, cm)
        lp = act_lp(hd["act"], torch.tensor([run < RCAP]), torch.tensor([allow_ask and nres < MAXEXT]))[0]
        if nres >= MAXEXT: lp[1] = -1e9; lp[2] = -1e9
        a = ACTS[int(lp.argmax())]
        avail = torch.tensor([vals[r] is not None for r in REFS])
        def ref(lg): lg = lg[0].clone(); lg[~avail] = -1e9; return REFS[int(lg.argmax())]
        if a == "reason_more": run += 1; bud.reason += 1; log.append("  " * depth + "reason_more"); continue
        run = 0
        if a == "call":
            sl = int(hd["slot_used"][0]); xr, yr = ref(hd["x"]), ref(hd["y"]); bud.tools += 1
            st, r = execute(W, f"CALL {ep['ids'][sl]} ({vals[xr]},{vals[yr]})")
            nres += 1; vals[f"r{nres}"] = r; decs.append(dict(act="call", slot=sl, x=xr, y=yr))
            log.append("  " * depth + f"call slot{sl}({xr}={vals[xr]},{yr}={vals[yr]}) -> r{nres}={r}")
            if st != "OK": return None, "exec_err"
        elif a == "ask":
            s0 = min(int(hd["start_used"][0]), ntok - 1); en = hd["end"][0].clone(); en[:s0] = -1e9; e0 = int(en[:ntok].argmax())
            inl = m.inref(torch.cat([h, c[:, :LR_][:, s0]], 1)); inr = ref(inl) if True else None
            inr = REFS[int(inl[0].masked_fill(~avail & (torch.arange(len(REFS)) != 0), -1e9).argmax())]
            sub = dict(req=" ".join(ep["req"].split()[s0:e0 + 1]), nums=ep["nums"], ids=ep["ids"], defs=ep["defs"], in_val=vals[inr] if inr != "none" else None)
            log.append("  " * depth + f"ask span[{s0}:{e0}] in={inr}({sub['in_val']}) '{sub['req']}'"); bud.asks += 1
            v, stc = run_ctx(m, sub, bud, False, depth + 1, log)
            nres += 1; vals[f"r{nres}"] = v; decs.append(dict(act="ask", s=s0, e=e0, inref=inr))
            log.append("  " * depth + f"  -> r{nres}={v} ({stc})")
            if stc != "ok": return None, stc
        else:
            rr = ref(hd["res"]); log.append("  " * depth + f"result {rr}={vals[rr]}"); return vals[rr], "ok"

def evaluate(m, eps, allow_ask, cap=60, keep=0):
    rows, trees = [], []
    for ep in eps:
        bud = Budget(cap); log = []; v, st = run_ctx(m, public(ep), bud, allow_ask, 0, log)
        ok = st == "ok" and v == ep["answer"]
        asks = [l for l in log if l.lstrip().startswith("ask span")]
        aligned = 0
        for l in asks:  # post-hoc scoring vs gold clause spans (eval only)
            s0, e0 = map(int, l.split("span[")[1].split("]")[0].split(":"))
            aligned += any(ep["spans"][i][0] == s0 and ep["spans"][j][1] == e0 for i in range(ep["S"]) for j in range(i, ep["S"]))
        rows.append(dict(ok=ok, st=st, units=bud.units, tools=bud.tools, reason=bud.reason, asks=bud.asks, aligned=aligned, S=ep["S"]))
        if len(trees) < keep: trees.append(dict(req=ep["req"], nums=ep["nums"], answer=ep["answer"], gold_spans=ep["spans"], ok=ok, tree=log))
    n = len(rows); f = lambda k: round(sum(r[k] for r in rows) / n, 3)
    out = dict(success=round(sum(r["ok"] for r in rows) / n, 3), exhausted=round(sum(r["st"] == "budget" for r in rows) / n, 3),
               exec_err=round(sum(r["st"] == "exec_err" for r in rows) / n, 3), units=f("units"), tools=f("tools"), reason=f("reason"),
               ask_rate=round(sum(r["asks"] > 0 for r in rows) / n, 3), asks=f("asks"),
               ask_span_clause_aligned=round(sum(r["aligned"] for r in rows) / max(sum(r["asks"] for r in rows), 1), 3),
               success_given_ask=round(sum(r["ok"] for r in rows if r["asks"]) / max(sum(r["asks"] > 0 for r in rows), 1), 3),
               success_at_budget={G: round(sum(r["ok"] and r["units"] <= G for r in rows) / n, 3) for G in (6, 8, 10, 12, 16, 24)})
    return out, trees

if __name__ == "__main__":
    arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); ask_arm = arm == "ask"
    torch.manual_seed(seed); rng = random.Random(seed)
    pool = [x for p in TR_P for x in traces(p, random.Random(hash((seed, p["req"])) & 0xffffffff), ask_arm)]
    print(arm, "train contexts", len(pool), "asks in traces", sum(d["act"] == "ask" for _, t in pool for d in t), flush=True)
    m = Ctl(); opt = torch.optim.AdamW(m.parameters(), 1e-3); best = (-1, None, 0); t0 = time.time()
    print("params", sum(p.numel() for p in m.parameters()), flush=True)
    for it in range(1, steps + 1):
        m.train(); loss = train_loss(m, rng.sample(pool, 64), ask_arm); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 1000 == 0 or it == steps:
            v, _ = evaluate(m, VAL, ask_arm)
            if v["success"] > best[0]: best = (v["success"], copy.deepcopy(m.state_dict()), it)
            print(f"{arm} s{seed} {it} loss {loss.item():.3f} val {v['success']} ask_rate {v['ask_rate']} units {v['units']} {time.time()-t0:.0f}s", flush=True)
    m.load_state_dict(best[1]); torch.save(best[1], f"ctl_{arm}_s{seed}.pt"); tt = round(time.time() - t0)
    res = dict(arm=arm, seed=seed, selected_step=best[2], val=best[0], train_s=tt); trees = {}
    for k, v in TEST.items():
        res[k], trees[k] = evaluate(m, v, ask_arm, keep=6)
        if ask_arm: res[k + "__ask_ablated_at_inference"], _ = evaluate(m, v, False)
    res["eval_s"] = round(time.time() - t0 - tt)
    json.dump(res, open(f"res_{arm}_s{seed}.json", "w"), indent=1); json.dump(trees, open(f"trees_{arm}_s{seed}.json", "w"), indent=1)
    print("DONE", json.dumps(res), flush=True)
