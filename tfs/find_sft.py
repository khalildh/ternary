"""Teaching the fetch-compact toy to find links (docs/tfs_find.md "The toy"): the weather site of tfs/fetch3_sft.py on
loopback, browsed with compaction (docs/tfs_fetch_compact.md), but the model no longer picks link k of n by itself: it
writes the question's city as a keyword, the find net forces the matching link, and it follows the found link.

    <|user|> what is the weather in berlin ? <|end|>
    <|assistant|> <|fetch|> https://wx.test/ <|fetch_end|> [the index's compact block]
      <|find|> berlin <|find_end|> [<|find_none|>]                       (berlin is on the second page)
      <|find|> list <|find_end|> [<|fl_1|> [7] l i s [list] <|find_done|>]
      <|follow|> <|ln_7|> [the second page's block]
      <|find|> berlin <|find_end|> [<|fl_1|> [2] b e r l i [berlin] <|find_done|>]
      <|follow|> <|ln_2|> [berlin's block] the web says berlin is foggy and mild . <|end|>

The night questions find the city, then "night". With the mask parts on, after a find with link entries only the
found links may be followed, so the follow is determined by the keyword: link choice becomes copying the question's
city into the call.

    uv run python -m tfs.find_sft data --step MERGED --out DATA --sessions 3000 --fs FS_DATA
    uv run python -m tfs.find_sft choices STEP --n 100 [--plain]     # teacher-forced on the base model's view
    uv run python -m tfs.find_sft score STEP --n 20 [--mode delegate] [--plain]   # greedy through the runtime

--plain: the no-find transcripts (tfs/fetch_compact.py's), for the baseline on the same sessions and seeds.
Python: the Hugging Face tokenizer, the local server's sockets and the reference decoders (tfs/model.py).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from . import fetch2 as F2
from . import fetch3 as F3
from . import fetch3_sft as S3
from . import fetch_compact as FC
from . import fetch_sft as FS
from . import find as FD
from . import sft

ORIGIN, START = S3.ORIGIN, S3.START


class Composite:
    """The specs that force in a browsing transcript, in priority order: find, then fetch v3 (with the site's
    responses). feed(t) -> the forced token after t, or None."""

    def __init__(self, flay, groups, f3lay, site=None, page=F3.PAGE):
        self.site = site
        self.sf = FD.Spec(flay, groups)
        self.s3 = F3.Spec(f3lay, [ORIGIN], lambda sch, target, req: (
            list(self.site.response(req.split(b" ")[1].decode())), F2.EOF), page)

    def feed(self, t):
        a, b = self.sf.feed(t), self.s3.feed(t)
        return a if a is not None else b


def plan(kind, city):
    """The model's steps: ("find", word) / ("follow",) (the link the latest find found)."""
    return {"day1": [("find", city), ("follow",)],
            "day2": [("find", city), ("find", "list"), ("follow",), ("find", city), ("follow",)],
            "night": [("find", city), ("follow",), ("find", "night"), ("follow",)]}[kind]


def found(fl, toks):
    """The link token the latest find gave first (None: no link entry)."""
    e = max((i for i, t in enumerate(toks) if t == fl.FEND), default=None)
    if e is None:
        return None
    for i in range(e + 1, len(toks) - 1):
        if toks[i] in fl.FL:
            return toks[i + 1]
        if toks[i] in (fl.DONE, fl.NONE, fl.ERR):
            break
    return None


def browse(f3, fl, enc, tm, site, kind, city, cp):
    """The assistant's browsing reply with find, on the composite spec cp (fed up to the reply): (reply, forced flags,
    answer words)."""
    E = tm["end"]
    reply, forced = [], []

    def model(ts):
        for t in ts:
            nxt = cp.feed(t)
            reply.append(t)
            forced.append(False)
            while nxt is not None:
                reply.append(nxt)
                forced.append(True)
                nxt = cp.feed(nxt)
    model(f3.f.call(START))
    for st in plan(kind, city):
        if st[0] == "find":
            model(fl.call([f3.words[st[1]]]))
        else:
            ln = found(fl, reply)
            assert ln is not None, "the site's link is always found"
            model([f3.FOLLOW, ln])
    if reply[-1] != f3.PCE:
        ans = enc(f" i could not get the weather in {city} .")
    else:
        w = site.night[city] if kind == "night" else site.day[city]
        ans = enc(" the web says " + FS.page_text(city, w))
    model(ans + [E])
    return reply, forced, ans


def keywords_of(fl, reply):
    return [tuple(reply[i + 1:j]) for i, t in enumerate(reply) if t == fl.FIND
            for j in [next((k for k in range(i + 1, len(reply)) if reply[k] == fl.FEND), len(reply))]]


def conversation(rng, ts, enc, tm, depth=0, turns=1, sites=None, small=0.15, plain=False):
    """One conversation (tfs/fetch_compact.py conversation's, the same draws from rng): (tokens, forced flags, train
    mask, questions). plain: browse without find (fetch_compact's transcripts)."""
    f3, akl, fl = ts.get("fetch3").lay, ts.get("ask").lay, ts.get("find").lay
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    head = [0] + ([akl.CTX[depth]] if depth else [])
    cp = Composite(fl, ts.get("find").decl["groups"], f3)
    toks, forced, mask, qs = [], [], [], []

    def put(xs, f, m):
        for t in xs:
            cp.feed(t)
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
        if depth == 0:
            w = site.night[city] if kind == "night" else site.day[city]
            ans = enc(" the web says " + FS.page_text(city, w))
            put(akl.call(enc(q)), False, 1)
            put([akl.ANS[1], *ans, akl.DONE[1]], True, 0)
            put([E], False, 1)
            qs.append((kind, city, ans))
            continue
        cp.site = site
        if plain:
            reply, fz, ans = FC.browse(f3, enc, tm, site, kind, city, _Only3(cp))
        else:
            reply, fz, ans = browse(f3, fl, enc, tm, site, kind, city, cp)
        toks += reply
        forced += fz
        mask += [0 if f else 1 for f in fz]
        qs.append((kind, city, ans))
    return toks, forced, mask, qs


class _Only3:
    """fetch_compact.browse's view of the composite (it reads sp.feed and S3.link_of(sp, ..): the fetch v3 spec)."""

    def __init__(self, cp):
        self.cp = cp
        self.lay, self.toks = cp.s3.lay, cp.s3.toks

    def feed(self, t):
        return self.cp.feed(t)

    def last(self, k):
        return self.cp.s3.last(k)


# ---- SFT data --------------------------------------------------------------------------------------------------

def build(step, out, sessions, valid, fs=None, fs_share=0.15, T=1280, B=3, steps=300, seed=0, max_turns=3):
    """DATA/{train,valid}.bin + .mask.bin in the base model's view (evicted regions dropped): fetch_compact's mix
    (40% depth 0 delegating, 40% depth 1 browsing 1..max_turns turns, 20% one turn), browsing with find; then the
    filesystem's data; starts.npy (every window at a conversation's start, fs_share in the filesystem's)."""
    from .tools import Toolset
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    ts = Toolset.load(step)
    f3 = ts.get("fetch3").lay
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
                tk, fz, mk, _ = conversation(rng, ts, enc, tm, depth, turns)
                v, vm = FC.base_view(f3, tk, fz, mk)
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
    (out / "meta.json").write_text(json.dumps({"kind": "find-sft", **stats}, indent=1))
    return stats


# ---- teacher-forced choices ----------------------------------------------------------------------------------

def choices(step, n=100, turns=1, depth=1, seed=4321, plain=False, find_step=None, find_mask=True):
    """The model's choices teacher-forced on the base model's view (with eviction the base model sees exactly
    base_view; at the model's own positions the tools only mask): held-out conversations (fetch_compact.choices'
    draws: the same sessions for the same seed), and at every position the model writes, whether the base model's
    greedy token is the transcript's; after <|follow|> over the links both masks allow (fetch v3's: the table's
    1..n; find's: the found ones after a find). Per question: keywords right (every find keyword token), follows
    right (every link number), answer right (every restated word), all right. plain: the transcripts without find
    (the baseline: fetch_compact's). find_step: the step whose toolset makes the transcripts (default: step).
    find_mask=False: the follow over the table's links only (the model must copy the found link itself)."""
    from tern import intref_hybrid_decode as HD
    from .tools import Toolset
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    cfg, par = HD.load_params(str(step))
    ts = Toolset.load(find_step or step)
    f3, fl = ts.get("fetch3").lay, ts.get("find").lay
    tm = sft.template(tok)
    rng = np.random.default_rng(seed)
    res = {"n": n, "turns": turns, "depth": depth, "plain": plain, "find_mask": find_mask, "by_turn": {}, "view_len": 0, "raw_len": 0}
    for _ in range(n):
        tk, fz, mk, qs = conversation(rng, ts, enc, tm, depth, turns, small=0.0, plain=plain)
        v, vf, vm = FC.base_view(f3, tk, fz, fz, mk)
        res["view_len"] += len(v)
        res["raw_len"] += len(tk)
        dec = HD.Decoder(cfg, par, qlevels=HD.qlevels_of(str(step)), window=HD.window_of(str(step)), tmax=len(v) + 2)
        ms = FD.MaskSpec(fl)
        turn, cur, nl, mk3, last = -1, None, 0, None, None
        deny = set()
        for i, t in enumerate(v):
            if i > 0 and vm[i] and cur is not None:
                lg = last
                kind, ok = None, True
                if v[i - 1] == f3.FOLLOW:
                    allowed = [k for k in range(1, max(nl, 1) + 1) if k not in deny]
                    ok = allowed[int(np.argmax(lg[[f3.LN[k - 1] for k in allowed]]))] == f3.ln_of.get(t)
                    kind = "follows"
                elif mk3 == f3.f.FETCH and t != f3.f.FETCH:
                    kind = None                        # a start point's characters: the mask's trie leaves one
                elif v[i - 1] == fl.FIND or (i > 1 and v[i - 2] == fl.FIND and t == fl.FEND):
                    ok = int(np.argmax(lg)) == t
                    kind = "keywords"
                elif t != tm["end"]:
                    ok = int(np.argmax(lg)) == t
                    kind = "answer" if cur["phase"] == "answer" else "call"
                if kind:
                    cur[kind] = cur[kind] and ok
            if t == tm["user"]:
                turn += 1
                cur = {"follows": True, "answer": True, "call": True, "keywords": True, "phase": "call"}
                res["by_turn"].setdefault(str(turn + 1), []).append(cur)
            if t in f3.mk:
                mk3 = t
            if t == f3.PCL:
                nl = 0
            elif t in f3.ln_of and mk3 == f3.PCL:
                nl = f3.ln_of[t]
            deny = ms.feed(t)[0] if find_mask else set()
            if cur is not None and vf[i] and t == f3.PCE:
                cur["phase"] = "answer"
            if cur is not None and t in (f3.FOLLOW, fl.FIND):
                cur["phase"] = "call"
            last = dec.step([t])[0]
    tot = {}
    for k, lst in res["by_turn"].items():
        d = {x: round(sum(q[x] for q in lst) / len(lst), 3) for x in ("keywords", "follows", "answer", "call")}
        d["all"] = round(sum(q["follows"] and q["answer"] and q["call"] and q["keywords"] for q in lst) / len(lst), 3)
        d["questions"] = len(lst)
        tot[k] = d
    res["by_turn"] = tot
    return res


# ---- the runtime ----------------------------------------------------------------------------------------------

def score(step, n=20, mode="direct", turns=1, seed=12345, evict=True, tmax=4096, partial=None, plain=False):
    """Held-out conversations, greedy, through the runtime with eviction (fetch_compact.score's draws: the same
    sessions for the same seed): per question the answer right (the words after the reply's last forced token), the
    follows right (every link number the reference's: direct mode), the find keywords right; every forced token the
    composite spec's (find, fetch v3) in direct mode. plain: a step without find (the baseline) and fetch_compact's
    reference."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    m = ToolModel(step)
    ts = m.tools
    f3, akl = ts.get("fetch3").lay, ts.get("ask").lay
    fl = None if plain else ts.get("find").lay
    tm = sft.template(tok)
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    web = S3.Web()
    rng = np.random.default_rng(seed)
    pager, asker = FC.runtime(m, web, mask=True, delegate=mode == "delegate", evict=evict)
    tot = dict(questions=0, answer=0, follows=0, keywords=0, calls=0, positions=0, base_positions=0, evictions=0,
               forced=0, forced_spec=0, finds=0, misses=[])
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
                while len(d.toks) < tmax - 4 and d.base.pos < m.cfg.T * 3:
                    t = int(np.argmax(lg))
                    lg = d.step(t)
                    if t == E and not d.forced[-1]:
                        break
                reply, fz = d.toks[n0:], d.forced[n0:]
                last = max((i for i, f in enumerate(fz) if f), default=-1)
                words = [x for x in reply[last + 1:] if x != E]
                if mode == "delegate":
                    a = max((i for i, x in enumerate(reply) if x == akl.ANS[1]), default=None)
                    e = next((i for i in range(a or 0, len(reply)) if reply[i] == akl.DONE[1]), None)
                    words = reply[a + 1:e] if a is not None and e is not None else words
                ok = words == want
                tot["questions"] += 1
                tot["answer"] += int(ok)
                if mode == "direct":
                    cp = Composite(fl, ts.get("find").decl["groups"], f3, site) if fl else None
                    if fl:
                        for x in [0, U, *enc(q), E, A]:
                            cp.feed(x)
                        ref, _, _ = browse(f3, fl, enc, tm, site, kind, city, cp)
                        tot["keywords"] += int(keywords_of(fl, reply) == keywords_of(fl, ref))
                    else:
                        sp = FC.spec_for(f3, site)
                        ref, _, _ = FC.browse(f3, enc, tm, site, kind, city, FC._fed(sp, [0, U, *enc(q), E, A]))
                    tot["follows"] += int(S3.follows_of(f3, reply) == S3.follows_of(f3, ref))
                    if fl:
                        tot["finds"] += sum(1 for x in reply if x == fl.FEND)
                        cq = Composite(fl, ts.get("find").decl["groups"], f3, site)
                        pre = d.toks[:n0]
                        nx = None
                        for x in pre:
                            nx = cq.feed(x)
                        for i, x in enumerate(reply):
                            if fz[i]:
                                tot["forced"] += 1
                                tot["forced_spec"] += int(nx == x)
                            nx = cq.feed(x)
                if not ok and len(tot["misses"]) < 8:
                    tot["misses"].append({"kind": kind, "city": city, "got": tok.decode([x for x in words if x < 256]),
                                          "follows": S3.follows_of(f3, reply),
                                          "keywords": [tok.decode([x for x in kw if x < 256])
                                                       for kw in (keywords_of(fl, reply) if fl else [])]})
            tot["positions"] += len(d.toks)
            tot["base_positions"] += d.base.pos
            tot["evictions"] += len(d.evictions)
            if asker is not None:
                tot["calls"] += len(d.asked)
            if partial:
                Path(partial).write_text(json.dumps({"done": s + 1, **tot}, indent=1))
    finally:
        web.close()
    qn = max(tot["questions"], 1)
    tot["summary"] = {"answer": round(tot["answer"] / qn, 3), "follows": round(tot["follows"] / qn, 3)
                      if mode == "direct" else None, "keywords": round(tot["keywords"] / qn, 3) if fl and
                      mode == "direct" else None, "mode": mode, "n": n, "plain": plain}
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("data")
    a.add_argument("--step", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--sessions", type=int, default=3000)
    a.add_argument("--valid", type=int, default=120)
    a.add_argument("--fs", default=None)
    a.add_argument("--T", type=int, default=1280)
    a.add_argument("--B", type=int, default=3)
    a.add_argument("--steps", type=int, default=300)
    a = sub.add_parser("choices")
    a.add_argument("step")
    a.add_argument("--n", type=int, default=100)
    a.add_argument("--turns", type=int, default=1)
    a.add_argument("--depth", type=int, default=1)
    a.add_argument("--seed", type=int, default=4321)
    a.add_argument("--plain", action="store_true")
    a.add_argument("--find-step", default=None)
    a.add_argument("--no-find-mask", action="store_true")
    a = sub.add_parser("score")
    a.add_argument("step")
    a.add_argument("--n", type=int, default=20)
    a.add_argument("--mode", default="direct", choices=["direct", "delegate"])
    a.add_argument("--turns", type=int, default=1)
    a.add_argument("--plain", action="store_true")
    a.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        print(json.dumps(build(a.step, a.out, a.sessions, a.valid, a.fs, T=a.T, B=a.B, steps=a.steps)))
    elif a.cmd == "choices":
        print(json.dumps(choices(a.step, a.n, a.turns, a.depth, a.seed, a.plain, a.find_step,
                                   not a.no_find_mask)))
    else:
        r = score(a.step, a.n, a.mode, a.turns, partial=a.out + ".partial" if a.out else None, plain=a.plain)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
