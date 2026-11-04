"""The planted filesystem as ground truth for the interpretability tools of lens/ (docs/tfs_lens.md).

Two benchmarks:

1. **Learned behaviour with known causes** (`hybrid_bench`). In the tool-tuned toy model (tfs/toy.py) the replies
   have causes we know by construction: the path tokens of a call are copied from the user's question
   (`path_read`, `path_write`), a write's text from the question (`text_write`), the answer's text from the
   `<|fs_data|>` response (`answer`), a listing's words from the `<|fs_item_k|>` response (`list_copy`), and the call
   kind (`<|fs_read|>` / `<|fs_write|>` / `<|fs_list|>`) from the question's wording (`kind`: "is", "remember", "do
   you know"). Each probe is one position, its target the next token, its true sources a set of earlier positions.
   The ground truth of a probe is a token-replacement ablation at every earlier position (Delta log p of the target
   when that token is replaced by a random word: `ablation_effects`), and the tools are scored against both the
   constructed sources and that ablation:
   - attribution graphs (lens/attribution.py, no transcoders: the embedding nodes' direct effects through frozen
     attention),
   - attention (the probe's row: summed over heads, and the head that direct logit attribution ranks first),
   - direct logit attribution per head (lens/dla.py) against per-head zero ablation (lens/patching.py ablate),
   - activation patching (lens/patching.py patch_sweep, resid and head maps: the sources replaced in the corrupted
     run), against the same head ablations.
2. **A fully known circuit** (`net_bench`). The net itself (tfs/net.py, examples/wire/fs_net.tern): 19 named hard
   heads with known rules, 15 named case wires. The head survey (lens/head_survey.py) runs on the net's attention as
   on a model's (`NetModel`: each net head a layer of one head), and its labels are compared with the heads' rules; a
   frozen linearization of the net (attention patterns and ReGLU gates fixed: the attribution graphs' assumptions,
   `net_attribution`) is compared with knockouts (`net_knockouts`: a head's output zeroed, a token replaced) at the
   positions where the net forces a token. `decompose` is the net-aware logit split: logit = base (the hybrid,
   lens/dla.py's parts) + the net's bump (its active case wire and the heads behind it).

Python: it drives lens/'s numpy tools (Python) on the numpy decoders of tfs/ (tfs/net.py, tern/intref_hybrid*.py).

    uv run python -m tfs.lensbench RUN/step_N [--sessions 40] [--out build/tfs_lens/report.json]
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import disk as DK
from . import ref, sft

os.environ.setdefault("LENS_ENGINE", "numpy")       # the numpy oracle (no tern build needed; d128 is small)

I64 = np.int64
KINDS = ("kind", "path_read", "path_write", "text_write", "answer", "list_copy")


# ------------------------------------------------------------------ sessions and probes

class Toy:
    """A merged, tool-tuned checkpoint (STEP/tfs, tokenizer.json beside it) and its chat template."""

    def __init__(self, step):
        from tokenizers import Tokenizer
        self.step = Path(step)
        tj = next(p for p in (self.step / "tokenizer.json", self.step.parent / "tokenizer.json") if p.exists())
        self.tok = Tokenizer.from_file(str(tj))
        self.tm = sft.template(self.tok)
        self.lay = ref.Layout(self.tok.token_to_id("<|fs_write|>"))
        self.words = sorted({self.enc(" " + w)[0] for w in sft.ATTRS + sft.VALUES + sft.PEOPLE})

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def piece(self, t):
        return self.tok.id_to_token(int(t))

    def sessions(self, n, seed=1, max_len=None):
        """n sessions as tfs/sft.py writes them (another seed than its data's), [(ids, mounted)], each cut to
        max_len tokens."""
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            info = {}
            ids, _ = sft.session(rng, self.enc, self.lay, self.tm, info=info)
            out.append((ids[:max_len] if max_len else ids, info["mounted"]))
        return out


def _find(seq, sub, start=0):
    for i in range(start, len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return None


def probes(toy, ids):
    """The probes of one transcript: dicts {kind, pos, target, src (true source positions)}; pos + 1 < len(ids)."""
    lay, tm = toy.lay, toy.tm
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    out = []
    T = len(ids)
    i = 0
    while i < T:
        if ids[i] != U:
            i += 1
            continue
        u0 = i
        try:
            e = ids.index(E, u0)
        except ValueError:
            break
        if e + 1 >= T or ids[e + 1] != A:
            break
        a = e + 1
        user = ids[u0 + 1:e]                     # the question's tokens, positions u0 + 1 ..
        end = ids.index(E, a + 1) if E in ids[a + 1:] else T
        reply = ids[a + 1:end]
        i = end + 1
        if not reply or lay.kind(reply[0]) not in ref.CALLS:
            continue
        kind = lay.kind(reply[0])
        words = [toy.piece(t) for t in user]
        cue = {"write": ["remember"], "read": ["is"], "list": ["do", "you", "know"]}[kind]
        src = [u0 + 1 + j for j, w in enumerate(words) if w in cue][:len(cue)]
        out.append(dict(kind="kind", pos=a, target=reply[0], src=src, call=kind))
        r0 = a + 1                                # the call token's position
        if kind in ("read", "write"):
            stop = lay.END if kind == "read" else lay.TEXT
            if stop not in reply:
                continue
            path = reply[1:reply.index(stop)]
            for j, t in enumerate(path):
                s = [u0 + 1 + k for k, w in enumerate(user) if w == t]
                out.append(dict(kind=f"path_{kind}", pos=r0 + j, target=t, src=s[:1], call=kind))
        if kind == "write" and lay.TEXT in reply and lay.END in reply:
            ti = reply.index(lay.TEXT)
            text = reply[ti + 1:reply.index(lay.END)]
            k0 = _find(user, text)
            if k0 is not None:
                for j, t in enumerate(text):
                    out.append(dict(kind="text_write", pos=r0 + ti + j, target=t, src=[u0 + 1 + k0 + j], call=kind))
        if kind == "read" and lay.DATA in reply and lay.DONE in reply:
            d0, d1 = reply.index(lay.DATA), reply.index(lay.DONE)
            text = reply[d0 + 1:d1]
            k0 = _find(reply, text, d1 + 1)
            if k0 is not None and text:
                for j, t in enumerate(text):
                    out.append(dict(kind="answer", pos=r0 + k0 - 1 + j, target=t, src=[r0 + d0 + 1 + j], call=kind))
        if kind == "list" and lay.DONE in reply:
            d1 = reply.index(lay.DONE)
            items = []                           # (position, token) of the listed paths' tokens
            for j in range(1, d1):
                if lay.kind(reply[j]) is None:
                    items.append((r0 + j, reply[j]))
            know = toy.enc(" know")[0]
            if know in reply[d1:]:
                k = d1 + reply[d1:].index(know) + 1
                comma = toy.enc(" ,")[0]
                n = 0
                while k < len(reply) and n < len(items):
                    if reply[k] == comma:
                        k += 1
                        continue
                    if reply[k] != items[n][1]:
                        break
                    out.append(dict(kind="list_copy", pos=r0 + k - 1, target=reply[k], src=[items[n][0]],
                                    call=kind))
                    k += 1
                    n += 1
    return [p for p in out if p["src"] and p["pos"] + 1 < T and all(s < p["pos"] + 1 for s in p["src"])]


# ------------------------------------------------------------------ the hybrid: ground truth and the tools

def logp(lg):
    x = np.asarray(lg, np.float64) / 65536.0
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def ablation_effects(href, ids, pos, target, repl, rows=16):
    """Ground truth: per position j in 1..pos, log p(target) at pos in the clean context minus with token j replaced
    by repl[j] (an ordinary word). -> (pos + 1,) float, 0 at j = 0 (BOS is never replaced)."""
    ctx = np.asarray(ids[:pos + 1], I64)
    lg0, _ = href.forward(ctx[None], want=[pos])
    lp0 = logp(lg0[0, 0])[target]
    eff = np.zeros(pos + 1)
    js = np.arange(1, pos + 1)
    for s in range(0, len(js), rows):
        b = js[s:s + rows]
        X = np.broadcast_to(ctx, (len(b), len(ctx))).copy()
        X[np.arange(len(b)), b] = repl[b]
        lg, _ = href.forward(X, want=[pos])
        eff[b] = lp0 - logp(lg[:, 0])[:, target]
    return eff


def replacements(toy, ids, rng):
    """A random ordinary word per position, not in the context (so a copy of it cannot be a copy of the context)."""
    pool = np.array([w for w in toy.words if w not in set(ids)], I64)
    return pool[rng.integers(len(pool), size=len(ids))]


def rank_corr(a, b):
    """Spearman's rho of two score vectors."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def score_positions(score, src, truth):
    """One tool's per-position scores (positions 0..pos) against the true sources and the ablation ground truth (its
    drops, max(effect, 0)), over the context positions 1..pos - 1: BOS and the probe's own token are left out (the
    current token is a cause of every prediction, and every tool sees it). -> top-1 in the sources, top-1 = the
    ablation's top-1, the |score| mass on the sources, rho with the ablation's drops."""
    n = len(truth) - 1
    s = np.abs(np.asarray(score, np.float64))[1:n]
    t = np.clip(np.asarray(truth, np.float64), 0, None)[1:n]
    src = [j - 1 for j in src if 0 < j < n]
    top = int(np.argmax(s))
    return {"top_src": top in src, "top_truth": top == int(np.argmax(t)),
            "mass_src": float(s[src].sum() / s.sum()) if s.sum() > 0 else 0.0, "rho": rank_corr(s, t)}


class Hybrid:
    """The lens tools on the toy's hybrid (the base model, without the net: the net never sees the replies' copies)."""

    def __init__(self, step):
        from chat.engine import HybridRefBackend
        from lens import patching as P
        self.b = HybridRefBackend(step)
        self.ref = P.reference(self.b, "numpy")
        self.cfg = self.b.cfg
        self.L, self.H = self.cfg.NL, self.cfg.H

    def trace(self, ids):
        from lens import inspector as I
        return I.trace(self.b, ids, engine="numpy")

    def attribution(self, ids, target):
        """The embedding nodes' direct effects on the target's logit (- the mean logit) at the last position."""
        from lens import attribution as A
        lin = A.linearize(self.b, ids)
        at = A.Attribution(lin, None, target)
        return at.rows[0, at.emb0:at.emb0 + at.T], at

    def dla_heads(self, tr, pos, target):
        """(L, H) the heads' direct logit attribution (diff: target - mean logit) at pos."""
        from lens import dla as D
        d = D.dla(self.b, tr, pos, target)
        out = np.zeros((self.L, self.H))
        for p in d["parts"]:
            if p["kind"] == "head":
                out[p["layer"], p["head"]] = p["diff"]
        return out, d

    def head_ablation(self, ids, target, positions=None):
        """(L, H) ground truth: -Delta log p(target) at the last position with a head's output zeroed (at every
        position, or at `positions`)."""
        ctx = np.asarray(ids, I64)
        T, dh = len(ctx), self.cfg.DH
        P = np.arange(T) if positions is None else np.asarray(positions)
        lg0, _ = self.ref.forward(ctx[None], want=[T - 1])
        lp0 = logp(lg0[0, 0])[target]
        out = np.zeros((self.L, self.H))
        for l in range(self.L):
            edits = {f"{l}.heads": [(h, P, slice(h * dh, (h + 1) * dh), 0) for h in range(self.H)]}
            lg, _ = self.ref.forward(np.broadcast_to(ctx, (self.H, T)), edits, want=[T - 1])
            out[l] = lp0 - logp(lg[:, 0])[:, target]
        return out

    def patch(self, ids, corrupt, kinds=("resid", "head")):
        from lens import patching as P
        old = P.SWEEP_MAX_T
        P.SWEEP_MAX_T = max(old, len(ids))
        try:
            return P.patch_sweep(self.b, ids, corrupt, kinds=kinds)
        finally:
            P.SWEEP_MAX_T = old


def head_scores(est, truth):
    """A per-head estimate (L, H) against the ablation ground truth: the top heads agree, rho, and whether the
    estimate's top head is among the ground truth's top 2."""
    e, t = np.ravel(est), np.ravel(truth)
    te = int(np.argmax(e))
    return {"top_agree": te == int(np.argmax(t)), "top_in_truth2": te in set(np.argsort(-t)[:2].tolist()),
            "rho": rank_corr(e, t)}


def hybrid_bench(step, n_sessions=40, seed=1, patch_every=4, log=lambda s: print(s, flush=True), max_probes=None):
    """Benchmark 1. Returns {per kind: aggregated scores, "probes": per-probe rows}."""
    toy = Toy(step)
    hy = Hybrid(step)
    rng = np.random.default_rng(seed + 7)
    rows = []
    t0 = time.time()
    sess = toy.sessions(n_sessions, seed, max_len=hy.cfg.T)
    for si, (ids, _) in enumerate(sess):
        ps = probes(toy, ids)
        for pi, p in enumerate(ps):
            if max_probes and len(rows) >= max_probes:
                break
            pos, target = p["pos"], p["target"]
            ctx = ids[:pos + 1]
            tr = hy.trace(ctx)
            lp = logp(tr.logits[pos] * 65536.0)
            pred = int(np.argmax(tr.logits[pos]))
            repl = replacements(toy, ids, rng)
            truth = ablation_effects(hy.ref, ids, pos, target, repl)
            emb, _ = hy.attribution(ctx, target)
            attn = np.stack([tr.attn[l][:, pos, :pos + 1] for l in range(hy.L)])      # (L, H, pos + 1)
            dla_h, _ = hy.dla_heads(tr, pos, target)
            hl, hh = np.unravel_index(int(np.argmax(dla_h)), dla_h.shape)
            abl_h = hy.head_ablation(ctx, target)
            al, ah = np.unravel_index(int(np.argmax(abl_h)), abl_h.shape)
            row = dict(session=si, kind=p["kind"], call=p["call"], pos=pos, target=int(target), src=p["src"],
                       correct=pred == target, p_target=float(np.exp(lp[target])),
                       truth_top_src=int(np.argmax(truth[1:pos])) + 1 in p["src"],
                       truth_mass_src=float(np.clip(truth, 0, None)[p["src"]].sum() /
                                            max(np.clip(truth, 0, None)[1:pos].sum(), 1e-12)),
                       truth_self_top=bool(truth[pos] >= truth[1:pos].max()),
                       vec={"truth": np.round(truth, 4).tolist(), "attribution": np.round(emb, 4).tolist(),
                            "attn_sum": np.round(attn.sum((0, 1)), 4).tolist(),
                            "attn_dla_head": np.round(attn[hl, hh], 4).tolist(),
                            "dla_heads": np.round(dla_h, 4).tolist(), "abl_heads": np.round(abl_h, 4).tolist()},
                       truth_src_flip=None,
                       attribution=score_positions(emb, p["src"], truth),
                       attn_sum=score_positions(attn.sum((0, 1)), p["src"], truth),
                       attn_dla_head=score_positions(attn[hl, hh], p["src"], truth),
                       attn_abl_head=score_positions(attn[al, ah], p["src"], truth),
                       dla_head=[int(hl), int(hh)], abl_head=[int(al), int(ah)],
                       dla_vs_ablation=head_scores(dla_h, abl_h))
            # all true sources replaced at once: the prediction flips?
            X = np.asarray(ctx, I64).copy()
            X[p["src"]] = repl[p["src"]]
            lgx, _ = hy.ref.forward(X[None], want=[pos])
            row["truth_src_flip"] = int(np.argmax(lgx[0, 0])) != target
            if patch_every and len(rows) % patch_every == 0:
                ps_ = hy.patch(ctx, [int(t) for t in X])
                if not ps_["degenerate"]:
                    hm = np.array(ps_["maps"]["head"]["data"], np.float64)
                    rm = np.array(ps_["maps"]["resid"]["data"], np.float64)        # (L + 1, T)
                    row["patch_head"] = head_scores(hm, abl_h)
                    # the residual map: where the information is, layer by layer (the source position or the probe)
                    row["patch_resid"] = {"src": [float(np.nanmax(r[p["src"]])) for r in rm],
                                          "probe": [float(r[pos]) for r in rm],
                                          "other": [float(np.nanmax(np.delete(r, p["src"] + [pos]))) for r in rm]}
                    row["patch_resid_top_src"] = [int(np.nanargmax(r)) in p["src"] for r in rm]
                    row["patch_head_top"] = list(map(int, np.unravel_index(int(np.nanargmax(hm)), hm.shape)))
            rows.append(row)
        if log and (si % 5 == 4 or si == len(sess) - 1):
            log(f"session {si + 1}/{len(sess)}: {len(rows)} probes, {time.time() - t0:.0f} s")
    return {"summary": summarize(rows), "probes": rows, "survey": hybrid_survey(step, toy)}


def hybrid_survey(step, toy, n_windows=40, T=128, ncal=8, seed=6):
    """lens/head_survey.py on the hybrid's heads over the first T tokens of tool-use sessions: [{head "LlHh",
    label, best rule, its fidelity, sharpness, sink share}]."""
    from lens import head_survey as HS
    m = HS.HybridModel(step, engine="numpy")
    rng = np.random.default_rng(seed)
    W = []
    while len(W) < n_windows + ncal:
        ids, _ = sft.session(rng, toy.enc, toy.lay, toy.tm)
        if len(ids) >= T:
            W.append(ids[:T])
    S = HS.Survey(m.L, m.H, m.V, T)
    S.calibrate((w, m.attention(w)) for w in W[:ncal])
    for w in W[ncal:]:
        S.add(w, m.attention(w))
    return [{"head": f"L{e['layer']}h{e['head']}", "label": e["label"], "best_rule": e["best_rule"],
             "best_fid": e["best_fid"], "best_mass": e["best_mass"], "sharp90": e["sharp90"],
             "sink_share": e["sink_share"],
             "induction_fid": (e["rules"].get("induction") or {}).get("fid_def"),
             "set_tokens": [toy.piece(x["id"]) for x in e["rule_set"]["members"]]}
            for e in S.report()["heads"]]


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def summarize(rows):
    out = {}
    for k in KINDS + ("all",):
        rs = [r for r in rows if (k == "all" or r["kind"] == k)]
        if not rs:
            continue
        s = {"n": len(rs), "correct": _mean(r["correct"] for r in rs),
             "truth_top_src": _mean(r["truth_top_src"] for r in rs),
             "truth_mass_src": _mean(r["truth_mass_src"] for r in rs),
             "truth_src_flip": _mean(r["truth_src_flip"] for r in rs),
             "truth_self_top": _mean(r["truth_self_top"] for r in rs)}
        for tool in ("attribution", "attn_sum", "attn_dla_head", "attn_abl_head"):
            for m in ("top_src", "top_truth", "mass_src", "rho"):
                s[f"{tool}.{m}"] = _mean(r[tool][m] for r in rs)
        for m in ("top_agree", "top_in_truth2", "rho"):
            s[f"dla_vs_ablation.{m}"] = _mean(r["dla_vs_ablation"][m] for r in rs)
        pr = [r for r in rs if "patch_head" in r]
        if pr:
            s["patch.n"] = len(pr)
            for m in ("top_agree", "top_in_truth2", "rho"):
                s[f"patch_head.{m}"] = _mean(r["patch_head"][m] for r in pr)
            L1 = len(pr[0]["patch_resid_top_src"])
            s["patch_resid.top_src_by_layer"] = [_mean(r["patch_resid_top_src"][l] for r in pr) for l in range(L1)]
            s["patch_resid.probe_by_layer"] = [_mean(r["patch_resid"]["probe"][l] for r in pr) for l in range(L1)]
        heads = {}
        for r in rs:
            key = f"L{r['abl_head'][0]}h{r['abl_head'][1]}"
            heads[key] = heads.get(key, 0) + 1
        s["ablation_top_heads"] = dict(sorted(heads.items(), key=lambda kv: -kv[1]))
        out[k] = s
    return out


# ------------------------------------------------------------------ the net: a fully known circuit

def net_run(net, toks, virtual=None, zero=None):
    """tfs/net.py Net.forward with the attention probabilities recorded and knockouts: zero = {head name: positions
    (array, or None: all)} whose outputs are set to 0. -> dict as Net.forward's, plus probs {head: (T, T + virtual)
    Q15}."""
    from tern import intref as R
    vals = net.inputs(toks)
    T = vals.shape[1]
    causal = np.tril(np.ones((T, T), dtype=bool))
    exact, probs = {}, {}
    for dd in range(1, net.depth + 1):
        for h in net.by_depth[dd][3]:
            Q, K = h.form(h.q, vals), h.form(h.k, vals)
            Vv = vals[h.v].T
            mask = causal
            if h.name == "copy" and virtual:
                K2, V2 = net.virtual_kv(h, virtual)
                K, Vv = np.concatenate([K, K2]), np.concatenate([Vv, V2])
                mask = np.concatenate([causal, np.ones((T, len(K2)), dtype=bool)], 1)
            s = R.iscores(Q * h.scale, K, h.hd, exact=True)
            p = R.isoftmax(s, mask)
            o = R.sat(R.rshr(R._mm(p, Vv, exact=True), R.F_P + R.F_H - R.F_X), 32)
            exact[h.name] = (p.max(axis=1) == 1 << R.F_P) & np.all(o % 32 == 0, axis=1)
            o = R.rshr(o, 5)
            if zero and h.name in zero:
                P_ = zero[h.name]
                o[slice(None) if P_ is None else P_] = 0
            vals[h.o] = o.T
            probs[h.name] = p
        net.ops(dd, vals)
    return dict(code=vals[net.out_w].T, fire=vals[net.fire_w], notfire=vals[net.notfire_w], vals=vals, exact=exact,
                probs=probs)


def forced(net, out):
    """Per position the token the net forces (or -1 where it is silent)."""
    return np.array([net.decode_code(c) if f else -1 for c, f in zip(out["code"], out["fire"])], I64)


CASES = ("w_new", "w_ok", "w_err", "r_data", "r_none", "r_err", "l_first", "l_empty", "l_err", "stray", "d_copy",
         "d_done", "i_tok", "i_next", "i_done")


def case_at(net, vals, t):
    """The case wire that is 1 at position t (at most one is), or None."""
    on = [c for c in CASES if vals[net.names[c], t] != 0]
    return on[0] if on else None


def net_attribution(net, out, t, target):
    """The net linearized at its trace (the attribution graphs' assumptions: every attention pattern frozen, every
    ReGLU's gate frozen at its value: d(l relu(g)) = relu(g) dl + l [g > 0] dg), the gradient of the target's bump
    B R[target] . [code, notfire] at position t propagated back to every wire. -> (per position: |grad x input|
    summed over the token-feature wires (T,), per head: |grad x output| summed over its outputs and positions
    {name: float})."""
    vals = out["vals"].astype(np.float64)
    n, T = vals.shape
    G = np.zeros((n, T))
    rw = net.readout[target].astype(np.float64)
    G[net.out_w, t] += rw[:net.nb]
    G[net.notfire_w, t] += rw[net.nb]
    head_attr = {}
    for dd in range(net.depth, 0, -1):
        w, (lr, lw, lc), (gr, gw, gc), heads = net.by_depth[dd]
        if len(w):
            left = np.zeros((len(w), T))
            gate = np.zeros((len(w), T))
            np.add.at(left, lr, lc[:, None] * vals[lw])
            np.add.at(gate, gr, gc[:, None] * vals[gw])
            gw_ = G[w].copy()                              # (rows, T)
            G[w] = 0
            dl = gw_ * np.maximum(gate, 0)
            dg = gw_ * left * (gate > 0)
            np.add.at(G, lw, lc[:, None] * dl[lr])
            np.add.at(G, gw, gc[:, None] * dg[gr])
        for h in reversed(heads):
            P = out["probs"][h.name][:, :T].astype(np.float64) / 2.0 ** 15          # (T, T) (virtual keys: inputs)
            go = G[h.o].copy()                             # (nv, T)
            head_attr[h.name] = float(np.abs(go * vals[h.o]).sum())
            G[h.o] = 0
            np.add.at(G, h.v, go @ P)                      # o_t = sum_j P[t, j] v_j
    pos = np.abs(G[net.fw] * vals[net.fw]).sum(0)
    return pos, head_attr


def net_knockouts(net, toks, t, virtual, words, rng):
    """Ground truth at a forced position t: which earlier positions' tokens (replaced by a random ordinary word) and
    which heads (output zeroed everywhere) change what the net forces there. -> (positions bool (T,), {head: bool})."""
    toks = list(toks[:t + 1])
    want = forced(net, net_run(net, toks, virtual))[t]
    pos = np.zeros(len(toks), bool)
    for j in range(1, t + 1):
        x = list(toks)
        while x[j] == toks[j]:
            x[j] = int(words[rng.integers(len(words))])
        pos[j] = forced(net, net_run(net, x, virtual))[t] != want
    heads = {}
    for h in net.heads:
        o = net_run(net, toks, virtual, zero={h.name: None})
        heads[h.name] = bool(forced(net, o)[t] != want)
    return pos, heads


class NetModel:
    """The net as a model for lens/head_survey.py: each of its 19 heads a layer of one head, their probabilities over
    the context's positions (sessions without mounted files: no virtual keys)."""

    def __init__(self, net):
        self.net = net
        self.L, self.H, self.V, self.max_len = len(net.heads), 1, net.lay.V, net.TREAL
        self.names = [h.name for h in net.heads]
        self.info = {"model": "tfs net"}

    def attention(self, ids):
        out = net_run(self.net, ids)
        return [out["probs"][n][None].astype(np.float32) / 2.0 ** 15 for n in self.names]


# the heads' rules, by construction (fs_net.tern), in the survey's vocabulary where it has a word for them
NET_RULES = {"last_mark": "set", "last_call": "set", "last_new": "set", "last_text": "set", "last_end": "set",
             "prev": "prev", **{f"slot{i}": f"call+{i + 1}" for i in range(8)}, "lookup_read": "path match",
             "lookup_write": "path match", "item_path": "index k (listing)", "last_write": "index k (latest ack)",
             "copy": "src position", **{f"live{i}": "set" for i in range(32)}}   # live(i): latest ack / delete of i


def net_survey(net, toy, n_windows=48, T=64, ncal=8, seed=4):
    """lens/head_survey.py on the net's heads over session windows: the first T tokens of sessions without mounted
    files (no virtual keys) that are at least that long. -> (the survey's report, the number of windows measured)."""
    from lens import head_survey as HS
    rng = np.random.default_rng(seed)
    W = []
    while len(W) < n_windows + ncal:
        info = {}
        ids, _ = sft.session(rng, toy.enc, toy.lay, toy.tm, info=info)
        if not info["mounted"] and len(ids) >= T:
            W.append(ids[:T])
    m = NetModel(net)
    S = HS.Survey(m.L, m.H, m.V, T)
    S.calibrate((w, m.attention(w)) for w in W[:ncal])
    for w in W[ncal:]:
        S.add(w, m.attention(w))
    rep = S.report()
    for e in rep["heads"]:
        e["name"] = m.names[e["layer"]]
        e["rule"] = NET_RULES[e["name"]]
    return rep, len(W) - ncal


def net_bench(step, n_sessions=30, seed=3, max_forced=None, per_case=1, log=lambda s: print(s, flush=True)):
    """Benchmark 2 on the net of a merged checkpoint (STEP/tfs). Returns {survey, summary, rows}."""
    from . import net as N
    toy = Toy(step)
    net = N.Net(Path(step) / "tfs")
    t0 = time.time()
    rep, nwin = net_survey(net, toy)
    survey = [{"head": e["name"], "rule": e["rule"], "label": e["label"], "best_rule": e["best_rule"],
               "best_fid": e["best_fid"], "best_mass": e["best_mass"], "sharp99": e["sharp99"],
               "sink_share": e["sink_share"], "set_size": e["token_set"]["size"],
               "set_tokens": [toy.piece(m["id"]) for m in e["rule_set"]["members"]],
               "set_cov": e["token_set"]["coverage"], "set_fid": (e["rules"].get("set") or {}).get("fid")}
              for e in rep["heads"]]
    if log:
        log(f"survey: {nwin} windows, {time.time() - t0:.0f} s")
    rng = np.random.default_rng(seed + 11)
    rows = []
    for si, (ids, mounted) in enumerate(toy.sessions(n_sessions, seed)):
        virtual = DK.virtual_entries(net, mounted) if mounted else None
        out = net_run(net, ids, virtual)
        f = forced(net, out)
        hs = [h.name for h in net.heads]
        by_case = {}
        for t in np.flatnonzero(f >= 0):
            if t + 1 < len(ids):
                by_case.setdefault(case_at(net, out["vals"], int(t)), []).append(int(t))
        pick = sorted(t for c in sorted(by_case, key=str) for t in
                      rng.choice(by_case[c], min(per_case, len(by_case[c])), replace=False).tolist())
        for t in pick:
            if max_forced and len(rows) >= max_forced:
                break
            case = case_at(net, out["vals"], t)
            pos_s, head_s = net_attribution(net, out, t, int(f[t]))
            ko_pos, ko_head = net_knockouts(net, ids, t, virtual, toy.words, rng)
            lin_pos = pos_s[:t + 1] > 1e-9
            lin_head = {k: v > 1e-9 for k, v in head_s.items()}
            # the hard read traced back: the copy head's read position at t (the source its attention names)
            src = int(np.argmax(out["probs"]["copy"][t])) if case == "d_copy" else None
            rows.append(dict(session=si, t=t, token=int(f[t]), follows=bool(f[t] == ids[t + 1]), case=case,
                             ko_pos=int(ko_pos.sum()), lin_pos=int(lin_pos.sum()),
                             pos_tp=int((lin_pos & ko_pos).sum()),
                             ko_heads=sorted(h for h in hs if ko_head[h]),
                             lin_heads=sorted(h for h in hs if lin_head[h]),
                             head_tp=sum(lin_head[h] and ko_head[h] for h in hs),
                             copy_src=src, copy_src_virtual=None if src is None else src > t,
                             copy_src_ko=None if src is None or src > t else bool(ko_pos[src])))
        if log and (si % 10 == 9 or si == n_sessions - 1):
            log(f"net session {si + 1}/{n_sessions}: {len(rows)} forced positions, {time.time() - t0:.0f} s")
    return {"survey": survey, "survey_windows": nwin, "summary": summarize_net(rows), "rows": rows}


def summarize_net(rows):
    out = {}
    for c in sorted({r["case"] for r in rows}) + ["all"]:
        rs = [r for r in rows if c == "all" or r["case"] == c]
        ko, lin, tp = (sum(r[k] for r in rs) for k in ("ko_pos", "lin_pos", "pos_tp"))
        kh = sum(len(r["ko_heads"]) for r in rs)
        lh = sum(len(r["lin_heads"]) for r in rs)
        htp = sum(r["head_tp"] for r in rs)
        miss, extra = {}, {}
        for r in rs:
            for h in set(r["ko_heads"]) - set(r["lin_heads"]):
                miss[h] = miss.get(h, 0) + 1
            for h in set(r["lin_heads"]) - set(r["ko_heads"]):
                extra[h] = extra.get(h, 0) + 1
        out[c] = {"n": len(rs), "positions_ko": ko / len(rs), "positions_lin": lin / len(rs),
                  "pos_recall": tp / ko if ko else None, "pos_precision": tp / lin if lin else None,
                  "heads_ko": kh / len(rs), "heads_lin": lh / len(rs),
                  "head_recall": htp / kh if kh else None, "head_precision": htp / lh if lh else None,
                  "missed_heads": dict(sorted(miss.items(), key=lambda kv: -kv[1])),
                  "extra_heads": dict(sorted(extra.items(), key=lambda kv: -kv[1]))}
    return out


# ------------------------------------------------------------------ the merged model's logits: base + bump

def decompose(hy, net, ids, pos, target=None, virtual=None, base_top=3):
    """The net-aware logit split at position pos of a merged model: logit(target) = sat(base + bump), the base the
    hybrid's (with lens/dla.py's largest parts), the bump B R[target] . [code, notfire] the net's, its active case
    wire and the heads whose knockout (output zeroed) changes what the net forces there. target: the merged model's
    argmax by default. hy: a Hybrid, net: a tfs.net.Net."""
    from tern import intref as R
    ids = [int(t) for t in ids][:pos + 1]
    out = net_run(net, ids, virtual)
    tr = hy.trace(ids)
    base = np.rint(np.asarray(tr.logits[pos], np.float64) * 65536.0).astype(I64)
    bump = net.bump(out["code"][pos], out["notfire"][pos])
    total = R.sat(base + bump, 32)
    target = int(np.argmax(total)) if target is None else int(target)
    fire = int(out["fire"][pos])
    heads = []
    if fire:
        want = forced(net, out)[pos]
        heads = [h.name for h in net.heads
                 if forced(net, net_run(net, ids, virtual, zero={h.name: None}))[pos] != want]
    _, d = hy.dla_heads(tr, pos, target)
    parts = sorted(({"name": p["name"], "diff": p["diff"]} for p in d["parts"] if p["kind"] != "attn"),
                   key=lambda p: -abs(p["diff"]))[:base_top]
    lead = lambda v: float((v[target] - np.delete(v, target).max()) / 65536.0)
    return {"pos": pos, "target": target, "total": int(total[target]), "base": int(base[target]),
            "bump": int(bump[target]), "fire": fire, "case": case_at(net, out["vals"], pos), "net_heads": heads,
            "base_top": int(np.argmax(base)), "base_dla": parts, "lead_base": lead(base), "lead_bump": lead(bump),
            "lead": lead(total)}


def decompose_stats(step, n_sessions=20, seed=5):
    """The split at every position of sessions: at the forced positions, the share of the forced token's lead that
    is the bump's, how often the base model alone ranks the forced token first, and whether the active case is the
    one the forced token's kind names; at the silent ones, that the bump is 0 on every token the model writes."""
    from . import net as N
    toy, hy = Toy(step), Hybrid(step)
    net = N.Net(Path(step) / "tfs")
    st = {"forced": 0, "base_top_is_forced": 0, "silent": 0, "silent_bump_zero": 0, "case_ok": 0}
    share = []
    want_case = {"new": ("w_new",), "ok": ("w_ok",), "data": ("r_data",), "none": ("r_none",),
                 "err": ("w_err", "r_err", "l_err", "stray"), "item": ("l_first", "i_next"),
                 "done": ("d_done", "i_done", "l_empty"), None: ("d_copy", "i_tok")}
    for ids, mounted in toy.sessions(n_sessions, seed, max_len=hy.cfg.T):
        virtual = DK.virtual_entries(net, mounted) if mounted else None
        out = net_run(net, ids, virtual)
        tr = hy.trace(ids)
        base = np.rint(np.asarray(tr.logits, np.float64) * 65536.0).astype(I64)
        for t in range(len(ids)):
            bump = net.bump(out["code"][t], out["notfire"][t])
            if out["fire"][t]:
                tot = base[t] + bump
                f = int(np.argmax(tot))
                st["forced"] += 1
                st["base_top_is_forced"] += int(np.argmax(base[t]) == f)
                lead = tot[f] - np.delete(tot, f).max()
                share.append(float((bump[f] - np.delete(bump, f).max()) / lead))
                st["case_ok"] += int(case_at(net, out["vals"], t) in want_case[toy.lay.kind(f)])
            else:
                st["silent"] += 1
                st["silent_bump_zero"] += int(not bump[:toy.lay.v0 + ref.EMIT].any())
    st["bump_share_of_lead"] = {"min": float(min(share)), "median": float(np.median(share))}
    return st


def merge_reports(paths):
    """The hybrid benchmarks of several reports (other seeds: runs in parallel) as one: their probes, summarized."""
    probes, survey = [], None
    for p in paths:
        h = json.loads(Path(p).read_text())["hybrid"]
        probes += h["probes"]
        survey = survey or h["survey"]
    return {"hybrid": {"summary": summarize(probes), "probes": probes, "survey": survey}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", help="a merged, tool-tuned checkpoint (STEP/tfs beside its parameters)")
    ap.add_argument("--merge", nargs="+", default=None, help="reports to merge into --out (no step)")
    ap.add_argument("--sessions", type=int, default=40, help="sessions of the hybrid benchmark")
    ap.add_argument("--net-sessions", type=int, default=30, help="sessions of the net benchmark")
    ap.add_argument("--patch-every", type=int, default=3, help="activation patching on every n-th probe")
    ap.add_argument("--seed", type=int, default=1, help="the hybrid benchmark's sessions")
    ap.add_argument("--only", choices=("hybrid", "net"), default=None)
    ap.add_argument("--out", default=None, help="the report (JSON)")
    a = ap.parse_args()
    if a.merge:
        rep = merge_reports(a.merge)
    elif not a.step:
        ap.error("a step, or --merge")
    else:
        rep = {}
        if a.only != "net":
            rep["hybrid"] = hybrid_bench(a.step, a.sessions, a.seed, patch_every=a.patch_every)
        if a.only != "hybrid":
            rep["net"] = net_bench(a.step, a.net_sessions)
            rep["decompose"] = decompose_stats(a.step)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v.get("summary", v) for k, v in rep.items()}, indent=1))


if __name__ == "__main__":
    main()
