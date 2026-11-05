"""Page compaction, KV eviction and delegated browsing on the fetch v3 toy (docs/tfs_fetch_compact.md).

    uv run python -m tfs.fetch_compact check STEP --n 3            # eviction vs none: the nets' outputs at every
                                                                    # position, forced = spec, the check mode's asserts
    uv run python -m tfs.fetch_compact pages STEP [--budget 16000]  # pages per session, KV memory, ms / step
    uv run python -m tfs.fetch_compact data --step STEP --out DATA --sessions 4000 [--fs FS_DATA]
    uv run python -m tfs.fetch_compact score STEP --n 40 --mode direct|delegate [--turns 3]

The site and its questions are tfs/fetch3_sft.py's (a weather index on loopback, a city one or two links away). With
compaction the base model sees, for each page, `<|fetch|> URL <|fetch_end|>` and the compact block only (the raw region
is evicted from its cache: tfs/model.py FSDecoder evict=True), so the training data is that view: the transcripts the
spec forces, with every evicted position dropped (`base_view`).

Delegation: a depth-0 conversation answers a weather question with `<|ask1|> QUESTION <|ask_end|>`; the self-call runtime
(tfs/ask_rt.py Asker, tail=True) runs it in a fresh depth-1 conversation that browses, and pages back only the words
after its last fetch, which the ask net copies exactly. Depth-1 conversations always browse (they are the "without
delegation" condition when they hold several turns).

Python: the Hugging Face tokenizer, the local server's sockets and the reference decoders (tfs/model.py); the nets and
their silence are tern's.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import fetch2 as F2
from . import fetch3 as F3
from . import fetch3_sft as S3
from . import fetch_sft as FS
from . import sft

ORIGIN, START, TARGET = S3.ORIGIN, S3.START, S3.TARGET


# ---- the region a compact block makes evictable ---------------------------------------------------------------

def regions(lay, toks, forced):
    """[(R, Rn)] for every forced <|pc_end|> in toks: R = the positions after the call's <|fetch_end|> up to the
    <|fetch_done|> before the block's <|pc_url|> that a tool forced (the model's own tokens in between stay); Rn = R
    without fetch v3's markers (the nets keep those: their latest-marker heads read them). The rule of tfs/model.py
    FSDecoder._compaction, over a whole transcript (forced[i]: position i's token was forced)."""
    out = []
    for i, t in enumerate(toks):
        if t != lay.PCE or not forced[i]:
            continue
        u = max(j for j in range(i) if toks[j] == lay.PCU)
        done = u - 1
        e = max((j for j in range(done) if toks[j] == lay.f.END), default=0)
        R = [q for q in range(e + 1, done + 1) if forced[q]]
        out.append((R, [q for q in R if toks[q] not in lay.mk]))
    return out


def base_view(lay, toks, forced, *aligned):
    """The base model's view of a transcript with eviction: toks without every R (and the aligned lists the same)."""
    drop = set()
    for R, _ in regions(lay, toks, forced):
        drop |= set(R)
    keep = [i for i in range(len(toks)) if i not in drop]
    return [[x[i] for i in keep] for x in (toks, *aligned)]


# ---- transcripts --------------------------------------------------------------------------------------------------

def browse(lay, enc, tm, site, kind, city, sp):
    """The assistant's browsing reply for one question, on the spec `sp` (fed up to the reply): (reply, forced flags,
    answer words). The model's tokens: the start point's call, the follows, the answer; the rest is forced."""
    E = tm["end"]
    reply, forced = [], []

    def model(ts):
        for t in ts:
            nxt = sp.feed(t)
            reply.append(t)
            forced.append(False)
            while nxt is not None:
                reply.append(nxt)
                forced.append(True)
                nxt = sp.feed(nxt)
    model(lay.f.call(START))
    hops = {"day1": [city], "day2": ["list", city], "night": [city, "night"]}[kind]
    for text in hops:
        model([lay.FOLLOW, lay.LN[S3.link_of(sp, text) - 1]])
    if reply[-1] != lay.PCE:
        ans = enc(f" i could not get the weather in {city} .")
    else:
        w = site.night[city] if kind == "night" else site.day[city]
        ans = enc(" the web says " + FS.page_text(city, w))
    model(ans + [E])
    return reply, forced, ans


def spec_for(lay, site, page=F3.PAGE):
    return F3.Spec(lay, [ORIGIN], lambda sch, target, req: (list(site.response(req.split(b" ")[1].decode())),
                                                           F2.EOF), page)


def conversation(rng, lay, enc, tm, akl=None, depth=0, turns=1, sites=None, page=F3.PAGE, small=0.15):
    """One conversation of `turns` turns: (tokens, forced flags, train mask, questions). depth 0 with akl (the ask
    layout): weather questions delegated; depth 1 (or no akl): browsed directly. A turn is small talk with
    probability `small`. sites: one Site per turn (drawn when None). questions: (kind, city, words) per turn."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    head = [0] + ([akl.CTX[depth]] if depth else [])
    sp = spec_for(lay, None, page)
    toks, forced, mask, qs = [], [], [], []

    def put(ts, f, m):
        for t in ts:
            sp.feed(t)
            toks.append(t)
            forced.append(f)
            mask.append(m)
    put(head, False, 0)
    for k in range(turns):
        if rng.random() < small:
            qq, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            put([U, *enc(" " + qq), E, A], False, 0)
            put(enc(" " + a) + [E], False, 1)
            qs.append(None)
            continue
        site = sites[k] if sites else S3.Site(rng)
        kind = S3.draw_kind(rng)
        city, q = S3.question(kind, rng)
        put([U, *enc(q), E, A], False, 0)
        if depth == 0 and akl is not None:
            w = site.night[city] if kind == "night" else site.day[city]
            ans = enc(" the web says " + FS.page_text(city, w))
            put(akl.call(enc(q)), False, 1)
            put([akl.ANS[1], *ans, akl.DONE[1]], True, 0)
            put([E], False, 1)
            qs.append((kind, city, ans))
            continue
        sp.respond = lambda sch, target, req, site=site: (list(site.response(req.split(b" ")[1].decode())), F2.EOF)
        n0 = len(sp.toks)
        reply, fz, ans = browse(lay, enc, tm, site, kind, city, sp)
        assert sp.toks[n0:] == reply
        toks += reply
        forced += fz
        mask += [0 if f else 1 for f in fz]
        qs.append((kind, city, ans))
    return toks, forced, mask, qs


# ---- SFT data --------------------------------------------------------------------------------------------------

def build(step, out, sessions, valid, fs=None, fs_share=0.15, T=1280, B=3, steps=500, seed=0, max_turns=3):
    """DATA/{train,valid}.bin + .mask.bin: conversations in the base model's view (evicted regions dropped):
    40% depth 0 delegating (1..max_turns turns), 40% depth 1 browsing directly (1..max_turns turns: the runtime's
    sub-conversations are their one-turn case), 20% depth 1 single turn; then the filesystem's data; starts.npy:
    every window at a conversation's start (fs_share of them in the filesystem's)."""
    from .tools import Toolset
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    ts = Toolset.load(step)
    lay, akl = ts.get("fetch3").lay, ts.get("ask").lay
    assert lay.compact, "a step merged with --fetch-compact"
    tm = sft.template(tok)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask, starts, lens, raw = [], [], [], [], 0
        for _ in range(n):
            r = rng.random()
            depth, turns = (0, int(rng.integers(1, max_turns + 1))) if r < 0.4 else \
                (1, int(rng.integers(1, max_turns + 1))) if r < 0.8 else (1, 1)
            for _ in range(8):
                tk, fz, mk, _ = conversation(rng, lay, enc, tm, akl, depth, turns)
                v, vm = base_view(lay, tk, fz, mk)
                if len(v) + 1 <= T:
                    break
                turns = max(1, turns - 1)
            raw += len(tk)
            starts.append(len(ids))
            lens.append(len(v))
            ids += v
            mask += vm
        n3 = len(ids)
        fs_starts = []
        if fs is not None:
            fb = np.fromfile(Path(fs) / f"{split}.bin", np.uint16)
            fm = np.fromfile(Path(fs) / f"{split}.mask.bin", np.uint8)
            fs_starts = [n3 + int(i) for i in np.nonzero(fb == 0)[0]]
            ids += fb.tolist()
            mask += fm.tolist()
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": n3, "raw_tokens": raw, "trained": int(np.sum(mask[:n3])),
                        "max_len": max(lens), "mean_len": round(float(np.mean(lens)), 1), "fs_tokens": len(ids) - n3}
        if split == "train":
            ok3 = [s for s in starts if s + T + 1 <= len(ids)]
            okf = [s for s in fs_starts if s + T + 1 <= len(ids)]
            picks = []
            for _ in range(steps * B):
                src = okf if (okf and rng.random() < fs_share) else ok3
                picks.append(src[int(rng.integers(len(src)))])
            np.save(out / "starts.npy", np.asarray(picks, np.int64))
            stats["starts"] = {"windows": len(picks), "T": T, "B": B, "steps": steps, "fs_share": fs_share}
    shutil.copyfile(tj, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "fetch-compact-sft", **stats}, indent=1))
    return stats


# ---- the runtime ---------------------------------------------------------------------------------------------------

def runtime(m, web, mask=True, delegate=False, evict=True, calls=16, tokens=8192):
    """(fetch pager, asker or None) for the merged model m against the local site `web`."""
    from . import ask_rt as AR
    from . import fetch2_rt as FR2
    from . import fetch3_rt as FR3
    pipe = FR2.Pipe([ORIGIN], allow_private=True, resolve={TARGET: ("127.0.0.1", web.port)}, timeout=10.0)
    pager = FR3.enable(m, [ORIGIN], pipe, starts=[START] if mask else [])
    asker = None
    if delegate:
        asker = AR.Asker(m, AR.Budget(calls, tokens), max_answer=64, fetch=pager, tail=True, max_reply=3000,
                         evict=evict)
    return pager, asker


def check(step, n=3, seed=7, turns=None, log=print):
    """Teacher-forced conversations (depth 1, browsing; 1..3 turns) through two decoders of the merged model, one
    with eviction (and its check mode) and one without: at every position every net's (code, fire) and every mask
    must be equal, the forced tokens the composite spec's (= the transcript's); the base logits equal up to the first
    eviction and (by design) not after."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay, akl = ts.get("fetch3").lay, ts.get("ask").lay
    tm = sft.template(tok)
    web = S3.Web()
    rng = np.random.default_rng(seed)
    tot = dict(positions=0, forced=0, forced_spec=0, nets_equal=0, masks_equal=0, base_equal_before=0,
               before=0, base_differs_after=0, after=0, evictions=0, evicted_net=0, evicted_base=0, checked=0,
               hits={})
    try:
        for s in range(n):
            sites = [S3.Site(rng) for _ in range(3)]
            toks, forced, _, qs = conversation(rng, lay, enc, tm, akl, depth=1, turns=turns or int(rng.integers(1, 4)),
                                               sites=sites, small=0.0)
            pager, _ = runtime(m, web)
            d1, d0 = m.decoder(tmax=len(toks) + 2, evict=True, check=True), m.decoder(tmax=len(toks) + 2)
            d1.fetch = d0.fetch = pager
            turn = [0]

            def site_of(p, toks=toks):
                k = sum(1 for t in toks[:p + 1] if t == tm["user"]) - 1
                return sites[max(k, 0)]
            ev0 = None
            for p, t in enumerate(toks):
                web.site = site_of(p)
                g1, g0 = d1.step(t), d0.step(t)
                tot["positions"] += 1
                if ev0 is None and d1.evictions:
                    ev0 = p
                eq = all(np.array_equal(d1.outs[k][0], d0.outs[k][0]) and d1.outs[k][1] == d0.outs[k][1]
                         for k in d0.outs)
                tot["nets_equal"] += int(eq)
                meq = all(np.array_equal(d1.masks[k][0], d0.masks[k][0]) and d1.masks[k][1] == d0.masks[k][1]
                          for k in d0.masks) and d1.masks.keys() == d0.masks.keys()
                tot["masks_equal"] += int(meq)
                if p + 1 < len(toks) and forced[p + 1]:
                    tot["forced"] += 1
                    tot["forced_spec"] += int(int(np.argmax(g1)) == toks[p + 1] == int(np.argmax(g0)))
                if ev0 is None:
                    tot["before"] += 1
                    tot["base_equal_before"] += int(np.array_equal(d1.last[0], d0.last[0]))
                else:
                    tot["after"] += 1
                    tot["base_differs_after"] += int(not np.array_equal(d1.last[0], d0.last[0]))
            tot["evictions"] += len(d1.evictions)
            tot["evicted_net"] += sum(e["net"] for e in d1.evictions)
            tot["evicted_base"] += sum(e["base"] for e in d1.evictions)
            for d in d1.decs:
                tot["checked"] += getattr(d, "ev_checked", 0)
                for h, c in getattr(d, "ev_hits", {}).items():
                    tot["hits"][h] = tot["hits"].get(h, 0) + c
            log(json.dumps({"session": s, "positions": len(toks), "evictions": d1.evictions,
                            "kv": {"evict": d1.kv(), "none": d0.kv()}}))
    finally:
        web.close()
    return tot


def pages(step, budget=16000, window=None, seed=3, evict=True, max_pages=200, log=print):
    """One long teacher-forced depth-1 conversation of weather questions (each a start-point fetch and its follows)
    through the merged model's decoder, with or without eviction, until the nets' positions reach `budget` or the
    base model's reach `window` (default: the model's trained window cfg.T): pages fetched, positions, the caches'
    live sizes, ms per step."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    m = ToolModel(step)
    lay, akl = m.tools.get("fetch3").lay, m.tools.get("ask").lay
    tm = sft.template(tok)
    window = window or m.cfg.T
    web = S3.Web()
    rng = np.random.default_rng(seed)
    sites = [S3.Site(rng) for _ in range(64)]
    toks, forced, _, qs = conversation(rng, lay, enc, tm, akl, depth=1, turns=64, sites=sites, small=0.0)
    pager, _ = runtime(m, web)
    d = m.decoder(tmax=min(len(toks), 16384) + 2, evict=evict)
    d.fetch = pager
    n_pages, t0, steps, by, last = 0, time.time(), 0, None, []
    res = None
    try:
        for p, t in enumerate(toks):
            web.site = sites[max(sum(1 for x in toks[:p + 1] if x == tm["user"]) - 1, 0)]
            if p >= budget:
                by = "positions"
                break
            if d.base.pos >= window:
                by = "window"
                break
            t1 = time.time()
            d.step(t)
            last.append(time.time() - t1)
            steps += 1
            n_pages += int(t in (lay.f.DONE,) and forced[p])
        dt = time.time() - t0
        rows, nb, bpos, bb = d.kv()
        res = dict(evict=evict, pages=n_pages, positions=len(d.toks), base_positions=d.base.pos, stopped_by=by,
                   net_rows=rows, net_kv_mb=round(nb / 2 ** 20, 2), base_kv_kb=round(bb / 1024, 1),
                   ms_per_step=round(1000 * dt / max(steps, 1), 1), evictions=len(d.evictions),
                   ms_last200=round(1000 * float(np.mean(last[-200:])), 1) if last else None,
                   questions=sum(1 for x in toks[:len(d.toks)] if x == tm["user"]))
    finally:
        web.close()
    return res


def score(step, n=30, mode="direct", turns=1, seed=12345, evict=True, mask=True, tmax=4096, partial=None):
    """Held-out conversations, greedy, through the runtime with eviction: mode direct = a depth-1 conversation that
    browses (turns questions in a row), delegate = a depth-0 conversation that asks; per question: the answer right
    (the reply's words after its last forced token = the page's sentence), the follows right (direct), the copies and
    the budget / depth (delegate); every forced token the composite spec's where checked."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay, akl = ts.get("fetch3").lay, ts.get("ask").lay
    tm = sft.template(tok)
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    web = S3.Web()
    rng = np.random.default_rng(seed)
    pager, asker = runtime(m, web, mask=mask, delegate=mode == "delegate", evict=evict)
    tot = dict(questions=0, answer=0, follows=0, calls=0, deepest=0, positions=0, base_positions=0, evictions=0,
               by_turn={}, misses=[])
    try:
        for s in range(n):
            depth = 0 if mode == "delegate" else 1
            d = m.decoder(tmax=tmax, evict=evict)
            d.fetch = pager
            if asker is not None:
                asker.budget = type(asker.budget)(16, 8192)
                d.ask = asker.pager(0)
            lg = d.feed([0] + ([akl.CTX[depth]] if depth else []))
            for k in range(turns):
                site = S3.Site(rng)
                web.site = site
                kind = S3.draw_kind(rng)
                city, q = S3.question(kind, rng)
                w = site.night[city] if kind == "night" else site.day[city]
                want = enc(" the web says " + FS.page_text(city, w))
                lg = d.feed([U, *enc(q), E, A])
                n0 = len(d.toks)
                fol = []
                while len(d.toks) < tmax - 4 and d.base.pos < m.cfg.T * 3:
                    t = int(np.argmax(lg))
                    lg = d.step(t)
                    if t == E and not d.forced[-1]:
                        break
                reply, fz = d.toks[n0:], d.forced[n0:]
                last = max((i for i, f in enumerate(fz) if f), default=-1)
                words = [x for x in reply[last + 1:] if x != E]
                if mode == "delegate":           # the copied answer (what the depth-1 conversation said)
                    a = max((i for i, x in enumerate(reply) if x == akl.ANS[1]), default=None)
                    e = next((i for i in range(a or 0, len(reply)) if reply[i] == akl.DONE[1]), None)
                    words = reply[a + 1:e] if a is not None and e is not None else words
                ok = words == want
                tot["questions"] += 1
                tot["answer"] += int(ok)
                bt = tot["by_turn"].setdefault(str(k + 1), [0, 0])
                bt[0] += 1
                bt[1] += int(ok)
                if mode == "direct":
                    sp_site = spec_for(lay, site)
                    ref, _, _ = browse(lay, enc, tm, site, kind, city, _fed(sp_site, [0, U, *enc(q), E, A]))
                    tot["follows"] += int(S3.follows_of(lay, reply) == S3.follows_of(lay, ref))
                if not ok and len(tot["misses"]) < 8:
                    tot["misses"].append({"kind": kind, "city": city, "turn": k + 1,
                                          "got": tok.decode([x for x in words if x < 256]),
                                          "follows": S3.follows_of(lay, reply)})
            tot["positions"] += len(d.toks)
            tot["base_positions"] += d.base.pos
            tot["evictions"] += len(d.evictions)
            if asker is not None:
                tot["calls"] += len(d.asked)
                tot["deepest"] = max([tot["deepest"]] + [r.get("depth", 0) for r in d.asked])
            if partial:
                Path(partial).write_text(json.dumps({"done": s + 1, **tot}, indent=1))
    finally:
        web.close()
    q = max(tot["questions"], 1)
    tot["summary"] = {"answer": round(tot["answer"] / q, 3), "follows": round(tot["follows"] / q, 3) if mode ==
                      "direct" else None, "mode": mode, "turns": turns, "n": n}
    return tot


def choices(step, n=100, turns=1, depth=1, seed=4321, log=print):
    """The model's choices teacher-forced on the base model's view (no nets needed: with eviction the base model sees
    exactly base_view, and at the model's own positions the tools only mask): held-out conversations (sites, cities and
    paths drawn fresh) of `turns` weather questions at `depth` (1: browsing directly; 0: delegating), and at every
    position the model writes, whether the base model's greedy token (over the allowed link numbers after <|follow|>,
    the mask's rule) is the transcript's. Per question: follows right (every link number), answer right (every
    restated word), call right; per turn index."""
    from tern import intref_hybrid_decode as HD
    from .tools import Toolset
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    cfg, par = HD.load_params(str(step))
    ts = Toolset.load(step)
    lay, akl = ts.get("fetch3").lay, ts.get("ask").lay
    tm = sft.template(tok)
    rng = np.random.default_rng(seed)
    res = {"n": n, "turns": turns, "depth": depth, "by_turn": {}, "view_len": 0, "raw_len": 0}
    for _ in range(n):
        tk, fz, mk, qs = conversation(rng, lay, enc, tm, akl, depth, turns, small=0.0)
        v, vf, vm = base_view(lay, tk, fz, fz, mk)
        res["view_len"] += len(v)
        res["raw_len"] += len(tk)
        dec = HD.Decoder(cfg, par, qlevels=HD.qlevels_of(str(step)), window=HD.window_of(str(step)), tmax=len(v) + 2)
        turn, cur = -1, None
        nl, mk3 = 0, None                              # the current table's link count, the latest fetch v3 marker
        last = None
        for i, t in enumerate(v):
            if i > 0 and vm[i] and cur is not None:
                lg = last
                kind, ok = None, True
                if v[i - 1] == lay.FOLLOW:             # the mask: only the table's link numbers
                    ok = int(np.argmax(lg[lay.LN[:max(nl, 1)]])) + 1 == lay.ln_of.get(t)
                    kind = "follows"
                elif mk3 == lay.f.FETCH and t != lay.f.FETCH:
                    kind = None                        # a start point's characters: the mask's trie leaves one
                elif t != tm["end"]:
                    ok = int(np.argmax(lg)) == t
                    kind = "answer" if cur["phase"] == "answer" else "call"
                if kind:
                    cur[kind] = cur[kind] and ok
            if t == tm["user"]:
                turn += 1
                cur = {"follows": True, "answer": True, "call": True, "phase": "call"}
                res["by_turn"].setdefault(str(turn + 1), []).append(cur)
            if t in lay.mk:
                mk3 = t
            if t == lay.PCL:
                nl = 0
            elif t in lay.ln_of and mk3 == lay.PCL:
                nl = lay.ln_of[t]
            if cur is not None and vf[i] and t in (lay.PCE, akl.DONE[1]):
                cur["phase"] = "answer"                # (a follow after a page: back to "call")
            if cur is not None and t == lay.FOLLOW:
                cur["phase"] = "call"
            last = dec.step([t])[0]
    tot = {}
    for k, lst in res["by_turn"].items():
        d = {x: round(sum(q[x] for q in lst) / len(lst), 3) for x in ("follows", "answer", "call")}
        d["all"] = round(sum(q["follows"] and q["answer"] and q["call"] for q in lst) / len(lst), 3)
        d["questions"] = len(lst)
        tot[k] = d
    res["by_turn"] = tot
    log(json.dumps(res))
    return res


def limits(step, log=print):
    """The self-call's limits with browsing delegated, through the runtime (teacher-forced calls): a budget of 0 calls
    (<|ask_fail|>, nothing run), a token budget too small for a browse (the reply cut: <|ask_cut|>), enough of both
    (the answer copied), and a depth-2 conversation's call (<|ask_deep|> from the net, nothing run)."""
    from . import ask_rt as AR
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    m = ToolModel(step)
    akl = m.tools.get("ask").lay
    tm = sft.template(tok)
    web = S3.Web()
    rng = np.random.default_rng(99)
    web.site = S3.Site(rng)
    q = enc(" what is the weather in paris ?")
    out = {}
    try:
        pager, asker = runtime(m, web, delegate=True)
        for name, calls, tokens, depth in (("no calls", 0, 0, 0), ("20 tokens", 1, 20, 0), ("enough", 4, 8192, 0),
                                           ("depth 2", 4, 8192, 2)):
            asker.budget = AR.Budget(calls, tokens)
            d = m.decoder(tmax=4096, evict=True)
            d.fetch, d.ask = pager, asker.pager(depth)
            lg = d.feed([0] + ([akl.CTX[depth]] if depth else []) + [tm["user"], *q, tm["end"], tm["assistant"]])
            lg = d.feed(akl.call(q, depth + 1))
            got = []
            while d._fired and len(got) < 200:
                t = int(np.argmax(lg))
                got.append(t)
                lg = d.step(t)
            out[name] = {"forced": [akl.name(x) if akl.block(x) else tok.id_to_token(x) for x in got][:16],
                         "runs": len(d.asked) - sum(1 for r in d.asked if r.get("error")),
                         "errors": [r.get("error") for r in d.asked if r.get("error")],
                         "budget": asker.budget.state()}
    finally:
        web.close()
    log(json.dumps(out, indent=1))
    return out


def _fed(sp, toks):
    for t in toks:
        sp.feed(t)
    return sp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("check")
    a.add_argument("step")
    a.add_argument("--n", type=int, default=3)
    a.add_argument("--turns", type=int, default=None)
    a = sub.add_parser("pages")
    a.add_argument("step")
    a.add_argument("--budget", type=int, default=16000)
    a.add_argument("--window", type=int, default=None)
    a.add_argument("--no-evict", action="store_true")
    a = sub.add_parser("data")
    a.add_argument("--step", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--sessions", type=int, default=4000)
    a.add_argument("--valid", type=int, default=150)
    a.add_argument("--fs", default=None)
    a.add_argument("--T", type=int, default=1280)
    a.add_argument("--B", type=int, default=3)
    a.add_argument("--steps", type=int, default=500)
    a = sub.add_parser("limits")
    a.add_argument("step")
    a = sub.add_parser("choices")
    a.add_argument("step")
    a.add_argument("--n", type=int, default=100)
    a.add_argument("--turns", type=int, default=1)
    a.add_argument("--depth", type=int, default=1)
    a.add_argument("--seed", type=int, default=4321)
    a = sub.add_parser("score")
    a.add_argument("step")
    a.add_argument("--n", type=int, default=30)
    a.add_argument("--mode", default="direct", choices=["direct", "delegate"])
    a.add_argument("--turns", type=int, default=1)
    a.add_argument("--no-evict", action="store_true")
    a.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "check":
        print(json.dumps(check(a.step, a.n, turns=a.turns)))
    elif a.cmd == "pages":
        print(json.dumps(pages(a.step, a.budget, a.window, evict=not a.no_evict)))
    elif a.cmd == "limits":
        limits(a.step)
    elif a.cmd == "choices":
        print(json.dumps(choices(a.step, a.n, a.turns, a.depth, a.seed, log=lambda s: None)))
    elif a.cmd == "data":
        print(json.dumps(build(a.step, a.out, a.sessions, a.valid, a.fs, T=a.T, B=a.B, steps=a.steps)))
    else:
        r = score(a.step, a.n, a.mode, a.turns, evict=not a.no_evict, partial=a.out + ".partial" if a.out else None)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
