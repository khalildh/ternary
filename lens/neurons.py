"""Neuron-pole dashboards and sign regimes for the chat inspector (docs/neurons.md): the models' own units, studied
before any dictionary decomposes them (Cammarata 2026, "Neural Networks Are Already Clean", Goodfire).

Sites (a model's native units; real values: the traces' integers over their scale):
    mlp.{l}    the integer transformer's MLP hidden units h = SiLU(gate) * up (Trace.ffn[l], Q16 / 2^16); gate and up
               (the BitLinear outputs, int16 Q11) are recomputed from the residual after attention (Trace.mid[l]) by
               the forward's own integer ops, and imul(isilu(gate), up) is Trace.ffn[l] exactly
    codes.{l}  the integer hybrid's 2F triadic code units x0..x{F-1}, y0..y{F-1}, signed: the code value the cube
               multiplies, c8 * ac / 2^32 (tern/intref_hybrid.py codes(): ac = max|p| 2^32 / (CQ |p|), so this is the
               l2-normalized code projection p / |p| as quantized, |value| <= 1, its per-row magnitude kept). Not
               Trace.ffn[l] = c8 / CQ, which is absmax-scaled per row (some unit is at +-1 on every token, so every
               pole's max would be 1); recomputed from Trace.mid[l] with the forward's ops

Every unit u has two poles, u+ (its largest positive activations) and u- (its most negative), each with a dashboard:
    shape      max (the pole's largest |activation|), a histogram of the pole's activations / max (20 bins over (0, 1]),
               the share of all tokens above 50% / 10% / 1% of the max, a firing rate (tokens above 10% of the max per
               1,000 tokens), a cliff (the sorted strength curve sampled at log-spaced ranks: where it drops most
               between neighbouring samples; `shape` is "detector" when that drop is at least 0.3 within the top 5% of
               tokens, else "dial")
    logits     the direct path's top promoted / suppressed tokens. mlp.{l}: the down projection's column u (times
               mlp_subln's gain u and the weight scale), signed by the pole, through the final norm's gain and the tied
               head. codes.{l}: the output a unit writes per unit of activation through the cube (holding the other
               code fixed: x_a writes sum_b c8y_b C[a, b] times the token's scale), averaged over the pole's tokens
               weighted by |activation| (TCDictionary.unit_directions' recipe), then the final gain and the head
    examples   the top 8 non-overlapping contexts (up to 48 tokens before the max, 4 after) with the unit's activation at
               every token (and for mlp sites the sign regime of every token)

Sign regimes (mlp sites): every activation is in one of gate+ up+ ("++", h > 0), gate+ up- ("+-", h < 0), gate- up+
("-+", h < 0, small: SiLU's negative lobe), gate- up- ("--", h > 0: the double negative). Each pole reports its regimes'
shares of its top-k list; a unit whose top positive list is mostly "--" is an `echo` neuron (its + pole echoes the
- side of its gate), and its + pole also has the examples with the echo left out (`pos_noecho`).

Files: <model dir>/neurons/<site>.json (the site and per unit its summaries: both poles' shape, logits and regimes) and
<site>.npz (the examples as arrays: ids, acts, regimes, the max's position, per unit and pole), loaded lazily by the
server. Build them over token windows like lens.dictionaries:

    uv run python -m lens.neurons build --model m.npz --text story.txt --windows 64 --len 128 [--layers 0,1]
    uv run python -m lens.neurons build --model runs/hyb/step_02000 --corpus tinystories --windows 256

The live view (trace_neurons, /api/inspect/neurons) needs no build: it reads a trace.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tern import intref as R

from . import dictionaries as D

Q16 = 65536.0
REGIMES = ("++", "+-", "-+", "--")           # gate sign, up sign; code = 2 * (gate < 0) + (up < 0)
ECHO = 3                                     # "--"
ECHO_SHARE = 0.5                             # an echo neuron: more than this share of its top + list is "--"
N_EXAMPLES = 8
CTX_BEFORE, CTX_AFTER = 48, 4
CTX = CTX_BEFORE + 1 + CTX_AFTER
MIN_GAP = 8                                  # examples in one window at least this far apart
TOP_K = 50                                   # the top-k lists the regime shares are of
N_CAND = 96                                  # candidates for the examples (non-overlapping) per pole
BINS = 20
N_LOGITS = 10
LIVE_TOP = 20
POLES = ("pos", "neg", "pos_noecho")         # the npz's pole axis


# ------------------------------------------------------------------ sites

def kind_of(backend):
    k = D._kind(backend)                    # raises for a model without a numpy reference
    return k


def site_prefix(kind):
    return "mlp" if kind == "int" else "codes"


def parse_site(site):
    a, _, l = str(site).partition(".")
    if a not in ("mlp", "codes") or not l.isdigit():
        raise ValueError(f"bad neuron site {site!r}: mlp.L (integer transformer) or codes.L (integer hybrid)")
    return a, int(l)


def sites(backend):
    k = kind_of(backend)
    return [f"{site_prefix(k)}.{l}" for l in range(D.n_layers(backend))]


def check_site(backend, site):
    a, l = parse_site(site)
    k = kind_of(backend)
    if a != site_prefix(k):
        raise ValueError(f"site {site}: this model's neuron sites are {site_prefix(k)}.L")
    if l >= D.n_layers(backend):
        raise ValueError(f"site {site}: the model has {D.n_layers(backend)} layers")
    return a, l


def width(backend):
    """Units per site: the MLP's hidden width, or the hybrid's 2F."""
    if kind_of(backend) == "int":
        M = D._int_model(backend)
        return int(M["layers.0.gate.codes"].shape[0])
    cfg, _ = D._hybrid(backend)
    return 2 * int(cfg.F)


def unit_name(kind, u, n):
    """#12 (mlp) or x3 / y5 (codes: n = 2F units, the first F the x code)."""
    if kind == "int":
        return f"#{u}"
    F = n // 2
    return f"x{u}" if u < F else f"y{u - F}"


def neuron_dir(model_path):
    return D.model_dir(model_path) / "neurons"


# ------------------------------------------------------------------ the units of a trace

def mlp_gate_up(M, l, mid):
    """(gate, up, h) int64 (T, n) of layer l of the integer transformer from the residual after attention (Trace.mid[l],
    real): the forward's own ops (tern/intref.py forward_seq), so h / 2^16 is Trace.ffn[l] exactly."""
    xm = np.rint(np.asarray(mid, np.float64) * Q16).astype(np.int64)
    q8, a = R.inorm(xm, M[f"layers.{l}.mlp_norm"])
    gate = M.linear(l, "gate", q8, a)
    up = M.linear(l, "up", q8, a)
    h = R.imul(R.isilu(gate, M["silu"]), up, R.MUL_SHIFT)
    return gate, up, h


def regime(gate, up):
    """The sign regime code (0 "++", 1 "+-", 2 "-+", 3 "--") of every entry; a 0 counts as +."""
    return (2 * (np.asarray(gate) < 0) + (np.asarray(up) < 0)).astype(np.int8)


def hybrid_codes(cfg, par, l, mid):
    """(c8 (T, 2F), ac (T, 2), the cube's per-token multiplier (T, D) as a float) of layer l of the hybrid from
    Trace.mid[l] (real): tern/intref_hybrid.py's forward ops; c8 / CQ is Trace.ffn[l] exactly."""
    from tern import intref_hybrid as IH
    from tern import intref_train as RT
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 1, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
    xm = np.rint(np.asarray(mid, np.float64) * Q16).astype(np.int64)
    mq, ma, _ = RT.inorm(xm, par[f"{l}.gm"].reshape(-1), c.D0)
    p = IH.lin(mq, ma, IH.w8(par[f"{l}.xy"]), par[f"{l}.xy.e"], 16, IH.P_MAX)
    c8, ac, _ = IH.codes(p, c)
    _, axy = IH.pair(c8, ac, c)
    a2 = IH.rshr(axy * IH.sqd(c.D0), 14)
    mult = a2.astype(np.float64)[:, None] * par[f"{l}.C.e"].astype(np.float64)[None, :] / 2.0 ** 34
    return c8, ac, mult


def site_acts(backend, tr, site):
    """{act (T, n) real, reg (T, n) int8 or None, gate, up (int, mlp sites)} of a site in a Trace."""
    a, l = check_site(backend, site)
    act = np.asarray(tr.ffn[l], np.float64)
    if a == "mlp":
        gate, up, h = mlp_gate_up(D._int_model(backend), l, tr.mid[l])
        return {"act": act, "reg": regime(gate, up), "gate": gate, "up": up, "h": h}
    cfg, par = D._hybrid(backend)
    c8, ac, _ = hybrid_codes(cfg, par, l, tr.mid[l])
    return {"act": code_values(c8, ac), "reg": None, "c8": c8, "ac": ac}


def code_values(c8, ac):
    """(T, 2F) the code values the cube multiplies, in real units: c8 * ac / 2^32 per half (x: ac[:, 0], y: ac[:, 1]).
    The cube reads c8x_a c8y_b with the pair unit axy = ac0 ac1 / 2^24, i.e. the product of these values (up to that
    rounding): the l2-normalized code projections, |value| <= 1."""
    F = c8.shape[1] // 2
    a = np.repeat(np.asarray(ac, np.float64), F, axis=1)
    return np.asarray(c8, np.float64) * a / 2.0 ** 32


# ------------------------------------------------------------------ directions and logits

def head_gain(backend):
    """(D,) the final norm's gain (real)."""
    if kind_of(backend) == "int":
        return D._int_model(backend)["norm"].astype(np.float64) / 2.0 ** R.F_G
    _, par = D._hybrid(backend)
    return par["gf"].reshape(-1).astype(np.float64) / 2.0 ** 16


def mlp_directions(M, l):
    """(n, D): what unit u of layer l writes to the residual per unit of (normalized) activation on the direct path:
    down.codes[:, u] times its scale and mlp_subln's gain u."""
    codes = M[f"layers.{l}.down.codes"].astype(np.float64)            # (D, n)
    sc = float(M[f"layers.{l}.down.scale"]) / 2.0 ** R.F_W
    g = M[f"layers.{l}.mlp_subln"].astype(np.float64) / 2.0 ** R.F_G
    return (codes * (sc * g)[None, :]).T


def cube_unit_dirs(cfg, par, l, c8, mult, ac=None):
    """(T, 2F, D): the output per unit of activation of every code unit at every token, holding the other code fixed,
    in real units (residual Q16 / 2^16). The activation: c8 / CQ, or with ac the code value code_values(c8, ac) (the
    directions divided by CQ ac / 2^32, so value * direction is the same product)."""
    from tern import intref_hybrid as IH
    F, Dm = int(cfg.F), int(cfg.D)
    C3 = IH.w8(par[f"{l}.C"]).astype(np.float64).T.reshape(F, F, Dm)    # [a, b, r]
    cx, cy = c8[:, :F].astype(np.float64), c8[:, F:].astype(np.float64)
    k = float(cfg.CQ) / 2.0 ** 22 / Q16
    gx = np.einsum("tb,abr->tar", cy, C3) * mult[:, None, :] * k
    gy = np.einsum("ta,abr->tbr", cx, C3) * mult[:, None, :] * k
    g = np.concatenate([gx, gy], axis=1)
    if ac is not None:
        s = np.repeat(float(cfg.CQ) * np.asarray(ac, np.float64) / 2.0 ** 32, F, axis=1)       # (T, 2F)
        g = np.where(s[:, :, None] > 0, g / np.where(s > 0, s, 1.0)[:, :, None], 0.0)
    return g


def logits_of(U, W, n=N_LOGITS):
    """Per row of W (residual directions, already through the final gain): ([[id, v]] top n, [[id, v]] bottom n)."""
    out = []
    n = min(n, U.shape[0])
    for i in range(0, len(W), 512):
        eff = W[i:i + 512] @ U.T
        for row, w in zip(eff, W[i:i + 512]):
            if not np.any(w):
                out.append(([], []))
                continue
            top = np.argpartition(-row, n - 1)[:n]
            top = top[np.argsort(-row[top], kind="stable")]
            bot = np.argpartition(row, n - 1)[:n]
            bot = bot[np.argsort(row[bot], kind="stable")]
            out.append(([[int(t), round(float(row[t]), 5)] for t in top], [[int(t), round(float(row[t]), 5)] for t in bot]))
    return out


# ------------------------------------------------------------------ shape statistics

def shape_stats(v, n_tokens):
    """The raw shape of one pole from its strengths v (>= 0, one per token; zeros: tokens it is not on): {max, count,
    frac: {50, 10, 1} of all n_tokens above that share of the max, rate (per 1,000 tokens above 10%), hist (BINS
    counts of v / max over (0, 1]), cliff {rank, level, drop, at}, shape: detector | dial}."""
    v = np.asarray(v, np.float64)
    N = max(int(n_tokens), 1)
    m = float(v.max()) if v.size else 0.0
    out = {"max": m, "count": int((v > 0).sum())}
    if m <= 0:
        return {**out, "frac": {"50": 0.0, "10": 0.0, "1": 0.0}, "rate": 0.0, "hist": [0] * BINS,
                "cliff": None, "shape": "silent"}
    r = v / m
    out["frac"] = {k: float((r > t).sum() / N) for k, t in (("50", 0.5), ("10", 0.1), ("1", 0.01))}
    out["rate"] = 1000.0 * out["frac"]["10"]
    pos = r[r > 0]
    out["hist"] = np.bincount(np.minimum((np.ceil(pos * BINS) - 1).astype(int), BINS - 1), minlength=BINS).tolist()
    out["cliff"] = cliff(r)
    c = out["cliff"]
    out["shape"] = "detector" if c and c["drop"] >= 0.3 and c["rank"] <= max(1, 0.05 * N) else "dial"
    return out


def cliff(r):
    """Where the sorted strength curve (r = strength / max, descending, over the tokens) drops fastest: sampled at
    log-spaced ranks 1, ~1.25, ~1.5, ... N, the largest fall between neighbouring samples. {rank: the tokens before
    the fall, level: the strength there, after: the strength after it, drop: level - after, at: rank / N}."""
    s = np.sort(np.asarray(r, np.float64))[::-1]
    N = len(s)
    if N < 2:
        return None
    ranks = np.unique(np.rint(np.geomspace(1, N, num=min(N, 48))).astype(int)) - 1
    vals = s[ranks]
    d = vals[:-1] - vals[1:]
    if not len(d):
        return None
    i = int(np.argmax(d))
    return {"rank": int(ranks[i] + 1), "level": round(float(vals[i]), 5), "after": round(float(vals[i + 1]), 5),
            "drop": round(float(d[i]), 5), "at": round(float((ranks[i] + 1) / N), 6)}


def regime_shares(codes):
    codes = np.asarray(codes)
    n = max(len(codes), 1)
    return {name: round(float((codes == k).sum() / n), 5) for k, name in enumerate(REGIMES)}


# ------------------------------------------------------------------ building

def _pick(cand_rows, win_of, pos_of, ctx_of=None, n=N_EXAMPLES):
    """The first n of cand_rows (best first) at least MIN_GAP apart within a window and, with ctx_of (row -> its
    context's token ids), not repeating a context already taken (overlapping windows, repeated text)."""
    taken, out, seen = [], [], set()
    for r in cand_rows:
        w, p = int(win_of[r]), int(pos_of[r])
        if any(w == w2 and abs(p - p2) < MIN_GAP for w2, p2 in taken):
            continue
        if ctx_of is not None:
            key = ctx_of(r)
            if key in seen:
                continue
            seen.add(key)
        taken.append((w, p))
        out.append(int(r))
        if len(out) == n:
            break
    return out


def trace(backend, ids):
    """The window's Trace on the lens's engine (lens/inspector.py trace: tern by default), numpy's with the parameters
    loaded once (lens/dictionaries.py trace) under LENS_ENGINE=numpy: the same Trace."""
    from . import inspector as I
    return I.trace(backend, ids) if I.trace_engine(backend) == "tern" else D.trace(backend, ids)


def build_site(backend, windows, site, top_k=TOP_K, traces=None):
    """(meta, arrays) of one site over the windows: meta the .json (per unit its two poles' shape, logits, regimes),
    arrays the .npz's examples (ids, acts, reg, max_pos, count per unit and pole; pole axis POLES)."""
    a, l = check_site(backend, site)
    kind = kind_of(backend)
    windows = [[int(t) for t in w][-int(backend.info["max_len"]):] for w in windows]
    acts, regs, dirs_w = [], [], None
    n = width(backend)
    for i, w in enumerate(windows):
        tr = traces[i] if traces is not None else trace(backend, w)
        s = site_acts(backend, tr, site)
        acts.append(s["act"].astype(np.float32))
        if s["reg"] is not None:
            regs.append(s["reg"])
        if a == "codes":                     # per pole, |act|-weighted sums of the unit's output directions
            cfg, par = D._hybrid(backend)
            c8, ac, mult = hybrid_codes(cfg, par, l, tr.mid[l])
            g = cube_unit_dirs(cfg, par, l, c8, mult, ac)             # (T, n, D) per unit of the code value
            act = s["act"]
            wp, wn = np.maximum(act, 0), np.maximum(-act, 0)
            if dirs_w is None:
                dirs_w = [np.zeros((n, g.shape[2])), np.zeros((n, g.shape[2])), np.zeros(n), np.zeros(n)]
            dirs_w[0] += np.einsum("tu,tur->ur", wp, g)
            dirs_w[1] -= np.einsum("tu,tur->ur", wn, g)
            dirs_w[2] += wp.sum(0)
            dirs_w[3] += wn.sum(0)
    A = np.concatenate(acts).astype(np.float64)                       # (N, n)
    Rg = np.concatenate(regs) if regs else None
    N = len(A)
    starts = np.cumsum([0] + [len(w) for w in windows])
    win_of = np.searchsorted(starts, np.arange(N), side="right") - 1
    pos_of = np.arange(N) - starts[win_of]
    toks = np.concatenate([np.asarray(w, np.int64) for w in windows])

    # logit directions per pole
    gain = head_gain(backend)
    U = D.unembed(backend)
    if a == "mlp":
        d0 = mlp_directions(D._int_model(backend), l)
        dpos, dneg = d0, -d0
    else:
        dpos = dirs_w[0] / np.maximum(dirs_w[2], 1e-30)[:, None]
        dneg = dirs_w[1] / np.maximum(dirs_w[3], 1e-30)[:, None]
    lg_pos, lg_neg = logits_of(U, dpos * gain), logits_of(U, dneg * gain)

    K = min(top_k, N)
    C = min(N_CAND, N)
    ex = {"ids": np.full((n, 3, N_EXAMPLES, CTX), -1, np.int32), "acts": np.zeros((n, 3, N_EXAMPLES, CTX), np.float32),
          "max_pos": np.full((n, 3, N_EXAMPLES), -1, np.int16), "count": np.zeros((n, 3), np.int16)}
    if Rg is not None:
        ex["reg"] = np.full((n, 3, N_EXAMPLES, CTX), -1, np.int8)
    topp = np.argpartition(-A, C - 1, axis=0)[:C]                     # (C, n) candidate rows
    topn = np.argpartition(A, C - 1, axis=0)[:C]
    if Rg is not None:
        Ane = np.where(Rg == ECHO, -np.inf, A)
        topne = np.argpartition(-Ane, C - 1, axis=0)[:C]
    def ctx_of(r):
        w, q = int(win_of[r]), int(pos_of[r])
        return (q - max(0, q - CTX_BEFORE), tuple(windows[w][max(0, q - CTX_BEFORE):q + CTX_AFTER + 1]))

    units = []
    for u in range(n):
        col = A[:, u]
        cand = {0: topp[:, u][np.argsort(-col[topp[:, u]], kind="stable")],
                1: topn[:, u][np.argsort(col[topn[:, u]], kind="stable")]}
        if Rg is not None:
            ce = topne[:, u]
            ce = ce[np.argsort(-Ane[ce, u], kind="stable")]
            cand[2] = ce[np.isfinite(Ane[ce, u])]
        e = {"id": u, "name": unit_name(kind, u, n)}
        for p, sign, lg in ((0, 1, lg_pos), (1, -1, lg_neg)):
            v = np.maximum(sign * col, 0)
            pole = shape_stats(v, N)
            pole["top_logits"], pole["bottom_logits"] = lg[u]
            top = cand[p][:K]
            top = top[sign * col[top] > 0]
            pole["mean_top"] = round(float(np.abs(col[top]).mean()), 6) if len(top) else 0.0
            if Rg is not None:
                pole["regimes"] = regime_shares(Rg[top, u]) if len(top) else regime_shares([])
            e["pos" if p == 0 else "neg"] = pole
        if Rg is not None:
            e["regimes"] = regime_shares(Rg[:, u])
            e["echo"] = e["pos"]["regimes"]["--"]
            e["echo_flag"] = bool(e["echo"] > ECHO_SHARE)
        for p, cp in cand.items():
            sign = -1 if p == 1 else 1
            rows = [r for r in cp if sign * col[r] > 0]
            picked = _pick(rows, win_of, pos_of, ctx_of)
            ex["count"][u, p] = len(picked)
            for j, r in enumerate(picked):
                w, q = int(win_of[r]), int(pos_of[r])
                s0, e0 = max(0, q - CTX_BEFORE), min(len(windows[w]), q + CTX_AFTER + 1)
                g0 = starts[w]
                ex["ids"][u, p, j, :e0 - s0] = toks[g0 + s0:g0 + e0]
                ex["acts"][u, p, j, :e0 - s0] = A[g0 + s0:g0 + e0, u]
                if Rg is not None:
                    ex["reg"][u, p, j, :e0 - s0] = Rg[g0 + s0:g0 + e0, u]
                ex["max_pos"][u, p, j] = q - s0
        units.append(e)
    meta = {"site": site, "layer": l, "kind": "swiglu" if a == "mlp" else "codes", "model_kind": kind, "units": n,
            "tokens": int(N), "windows": len(windows), "window_len": max(len(w) for w in windows) if windows else 0,
            "top_k": int(K), "ctx": [CTX_BEFORE, CTX_AFTER], "echo_share": ECHO_SHARE, "regime_names": list(REGIMES),
            "summary": site_summary(units), "unit_list": units}
    if a == "codes":
        meta["F"] = n // 2
    return meta, ex


def site_summary(units):
    """A site's numbers for /api/neurons: units, echo neurons (count, share), detectors per pole, the median rate."""
    n = max(len(units), 1)
    rates = [max(u["pos"]["rate"], u["neg"]["rate"]) for u in units]
    out = {"n_units": len(units), "median_rate": float(np.median(rates)) if rates else 0.0,
           "detectors_pos": sum(u["pos"]["shape"] == "detector" for u in units) / n,
           "detectors_neg": sum(u["neg"]["shape"] == "detector" for u in units) / n}
    if units and "echo" in units[0]:
        k = sum(u["echo_flag"] for u in units)
        out.update(n_echo=int(k), echo_frac=k / n)
    return out


def save_site(out_dir, meta, ex):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{meta['site']}.json").write_text(json.dumps(meta, separators=(",", ":")))
    np.savez_compressed(out_dir / f"{meta['site']}.npz", **ex)
    return out_dir / f"{meta['site']}.json"


def build(backend, windows, site_list=None, out_dir=None, top_k=TOP_K, log=print):
    """Build the dashboards of the sites (default all) over the windows (traced once) and save them."""
    site_list = list(site_list or sites(backend))
    for s in site_list:
        check_site(backend, s)
    out_dir = Path(out_dir) if out_dir else neuron_dir(backend.info["path"])
    traces = [trace(backend, w) for w in windows]
    paths = []
    for s in site_list:
        meta, ex = build_site(backend, windows, s, top_k=top_k, traces=traces)
        p = save_site(out_dir, meta, ex)
        sm = meta["summary"]
        log(f"{s}: {meta['units']} units over {meta['tokens']} tokens; median rate {sm['median_rate']:.1f} / 1k" +
            (f"; echo neurons {sm['n_echo']} ({sm['echo_frac']:.1%})" if "n_echo" in sm else "") +
            f"; detectors + {sm['detectors_pos']:.1%} - {sm['detectors_neg']:.1%}  -> {p}")
        paths.append(p)
    return paths


# ------------------------------------------------------------------ loading

class Site:
    """A built site: its meta (.json) and its examples (.npz, read on first use)."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads(self.path.read_text())
        self.units = self.meta.pop("unit_list")
        self._ex = None

    @property
    def ex(self):
        if self._ex is None:
            with np.load(self.path.with_suffix(".npz")) as z:
                self._ex = {k: z[k] for k in z.files}
        return self._ex

    def examples(self, u, p):
        """The examples of unit u, pole p (index into POLES): [{ids, acts, reg?, max_pos}]."""
        ex, out = self.ex, []
        for j in range(int(ex["count"][u, p])):
            m = ex["ids"][u, p, j] >= 0
            e = {"ids": ex["ids"][u, p, j][m].tolist(), "acts": [round(float(v), 5) for v in ex["acts"][u, p, j][m]],
                 "max_pos": int(ex["max_pos"][u, p, j])}
            if "reg" in ex:
                e["reg"] = ex["reg"][u, p, j][m].tolist()
            out.append(e)
        return out


def find(model_path):
    """{site: path of its .json} of a model's built neuron sites."""
    d = neuron_dir(model_path)
    if not d.is_dir():
        return {}
    out = {}
    for f in sorted(d.glob("*.json")):
        try:
            parse_site(f.stem)
        except ValueError:
            continue
        if f.with_suffix(".npz").exists():
            out[f.stem] = f
    return dict(sorted(out.items(), key=lambda kv: parse_site(kv[0])[1]))


# ------------------------------------------------------------------ the server's API (chat/server.py)

BUILD_HINT = ("Build neuron dashboards with `uv run python -m lens.neurons build --model PATH --text FILE --windows 64 "
              "--len 128` (docs/neurons.md); they are saved in the model's directory under neurons/. The live view of "
              "a trace (Active neurons) needs no build.")


def _store(chat):
    st = getattr(chat, "_neurons", None)
    if st is None:
        import threading
        st = chat._neurons = {"sites": {}, "lock": threading.Lock()}
    return st


def loaded(chat, name):
    """{site: Site} of a model's built sites, loaded once (their .npz on first use)."""
    st = _store(chat)
    with st["lock"]:
        if name not in st["sites"]:
            path = chat.get(name).info.get("path")
            st["sites"][name] = {s: Site(p) for s, p in (find(path) if path else {}).items()}
        return st["sites"][name]


def _built(chat, name, site):
    from chat.server import ApiError
    check_site(chat.get(name), site)
    ss = loaded(chat, name)
    if site not in ss:
        raise ApiError(404, f"no neuron dashboards for site {site!r} of this model" +
                       (f" (built: {', '.join(ss)})" if ss else ""), BUILD_HINT)
    return ss[site]


SORTS = {"id": lambda u: u["id"],
         "max": lambda u: -max(u["pos"]["max"], u["neg"]["max"]),
         "rate": lambda u: -(u["pos"]["rate"] + u["neg"]["rate"]),
         "echo": lambda u: -u.get("echo", 0.0),
         "cliff": lambda u: -max((u["pos"]["cliff"] or {}).get("drop", 0), (u["neg"]["cliff"] or {}).get("drop", 0))}


def pole_brief(p):
    return {"max": p["max"], "rate": p["rate"], "shape": p["shape"], "cliff": p["cliff"],
            "frac": p["frac"], "top_logits": p["top_logits"][:5], **({"regimes": p["regimes"]} if "regimes" in p else {})}


def unit_brief(u):
    out = {"id": u["id"], "name": u["name"], "pos": pole_brief(u["pos"]), "neg": pole_brief(u["neg"])}
    if "echo" in u:
        out.update(echo=u["echo"], echo_flag=u["echo_flag"])
    return out


def api_sites(chat, name):
    name = name or chat.default
    backend = chat.get(name)
    k = kind_of(backend)
    built = loaded(chat, name)
    out = []
    for s in sites(backend):
        a, l = parse_site(s)
        e = {"site": s, "layer": l, "kind": "swiglu" if a == "mlp" else "codes", "units": width(backend),
             "built": s in built}
        if s in built:
            m = built[s].meta
            e.update({k2: m[k2] for k2 in ("tokens", "windows", "window_len", "top_k", "summary")})
        out.append(e)
    return {"model": name, "model_kind": k, "sites": out, "regimes": list(REGIMES),
            **({} if built else {"hint": BUILD_HINT})}


def api_units(chat, name, site, offset=0, limit=50, sort="max"):
    name = name or chat.default
    S = _built(chat, name, site)
    if sort not in SORTS:
        raise ValueError(f"sort: one of {', '.join(SORTS)}")
    offset, limit = max(0, int(offset)), max(1, min(int(limit), 500))
    us = sorted(S.units, key=SORTS[sort]) if sort != "id" else S.units
    page = [unit_brief(u) for u in us[offset:offset + limit]]
    ids = {t for u in page for p in ("pos", "neg") for t, _ in u[p]["top_logits"]}
    return {"model": name, "site": site, "kind": S.meta["kind"], "total": len(us), "offset": offset, "sort": sort,
            "units": page, "pieces": chat.pieces(ids), "summary": S.meta["summary"]}


def _unit_index(S, unit):
    s = str(unit).strip()
    if s[:1] in "xy" and s[1:].isdigit() and S.meta["kind"] == "codes":
        u = int(s[1:]) + (S.meta["F"] if s[0] == "y" else 0)
    else:
        u = int(s.lstrip("#"))
    if not 0 <= u < len(S.units):
        raise IndexError(f"unit {unit} of {len(S.units)}")
    return u


def api_unit(chat, name, site, unit):
    name = name or chat.default
    S = _built(chat, name, site)
    u = _unit_index(S, unit)
    e = json.loads(json.dumps(S.units[u]))
    e["pos"]["examples"] = S.examples(u, 0)
    e["neg"]["examples"] = S.examples(u, 1)
    if "reg" in S.ex:
        e["pos"]["examples_noecho"] = S.examples(u, 2)
    ids = {t for p in ("pos", "neg") for ex in e[p]["examples"] + e[p].get("examples_noecho", []) for t in ex["ids"]}
    ids |= {t for p in ("pos", "neg") for k in ("top_logits", "bottom_logits") for t, _ in e[p][k]}
    return {"model": name, "site": site, "kind": S.meta["kind"], "layer": S.meta["layer"],
            "tokens": S.meta["tokens"], "top_k": S.meta["top_k"], "regime_names": list(REGIMES), **e,
            "pieces": chat.pieces(ids)}


def api_trace(chat, tid, site, pos, unit=None, top=LIVE_TOP):
    """The strongest unit poles at a position of a trace (live: no build needed), signed, with the regime per unit;
    with `unit` its activation at every position."""
    rec = chat.traced(tid)
    backend = chat.get(rec["model"])
    tr = rec["trace"]
    cache = rec.setdefault("neurons", {})
    if site not in cache:
        cache[site] = site_acts(backend, tr, site)
    s = cache[site]
    act, reg = s["act"], s["reg"]
    T, n = act.shape
    pos = int(pos)
    if not 0 <= pos < T:
        raise IndexError(f"position {pos} of {T}")
    kind = kind_of(backend)
    built = loaded(chat, rec["model"]).get(site)
    row = act[pos]
    top = max(1, min(int(top), n))
    order = np.argsort(-np.abs(row), kind="stable")[:top]
    mx = np.abs(act).max(-1)
    units = []
    for u in order:
        v = float(row[u])
        if v == 0:
            break
        e = {"unit": int(u), "name": unit_name(kind, int(u), n), "pole": "+" if v > 0 else "-", "act": round(v, 6)}
        if reg is not None:
            e["regime"] = REGIMES[int(reg[pos, u])]
            e["gate"] = round(float(s["gate"][pos, u]) / 2.0 ** R.F_H, 5)
            e["up"] = round(float(s["up"][pos, u]) / 2.0 ** R.F_H, 5)
        if built is not None:
            pm = built.units[u]["pos" if v > 0 else "neg"]["max"]
            if pm > 0:
                e["of_max"] = round(abs(v) / pm, 4)
            if "echo_flag" in built.units[u]:
                e["echo_neuron"] = built.units[u]["echo_flag"]
        units.append(e)
    out = {"trace": tid, "site": site, "pos": pos, "kind": "swiglu" if reg is not None else "codes", "units": units,
           "width": int(n), "built": built is not None,
           "active": (np.abs(act) > 0.1 * np.maximum(mx, 1e-300)[:, None]).sum(-1).tolist()}
    if reg is not None:
        out["regimes_here"] = regime_shares(reg[pos])
    if unit not in (None, ""):
        if built is not None:
            u = _unit_index(built, unit)
        else:
            s0 = str(unit).strip()
            u = int(s0[1:]) + (n // 2 if s0[0] == "y" else 0) if s0[:1] in "xy" else int(s0.lstrip("#"))
        if not 0 <= u < n:
            raise IndexError(f"unit {unit} of {n}")
        out["unit"] = {"unit": u, "name": unit_name(kind, u, n), "acts": [round(float(v), 6) for v in act[:, u]]}
        if reg is not None:
            out["unit"]["reg"] = reg[:, u].tolist()
        if built is not None:
            out["unit"]["max"] = {"pos": built.units[u]["pos"]["max"], "neg": built.units[u]["neg"]["max"]}
    return out


def api(chat, path, q):
    """chat/server.py's GET handler for /api/neurons, /api/neurons/units, /api/neurons/unit, /api/inspect/neurons."""
    model = q.get("model") or None
    if path == "/api/neurons":
        return api_sites(chat, model)
    if not q.get("site"):
        raise ValueError("give a site (from /api/neurons: mlp.L or codes.L)")
    if path == "/api/neurons/units":
        return api_units(chat, model, q.get("site", ""), q.get("offset", 0), q.get("limit", 50), q.get("sort") or "max")
    if path == "/api/neurons/unit":
        return api_unit(chat, model, q.get("site", ""), q["unit"])
    if path == "/api/inspect/neurons":
        return api_trace(chat, q.get("trace", ""), q.get("site", ""), q.get("pos", 0), q.get("unit"),
                         q.get("top", LIVE_TOP))
    raise KeyError(path)


# ------------------------------------------------------------------ the CLI

def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m lens.neurons", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="trace token windows and save every site's neuron-pole dashboards")
    b.add_argument("--model", required=True, help="an integer model .npz or an integer hybrid checkpoint RUN/step_N")
    b.add_argument("--tokenizer", default=None, help="for --text (default: the run's / data/tokenizer.json)")
    src = b.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="a text file: its tokens, cut into windows")
    src.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>): random windows of valid.bin")
    b.add_argument("--windows", type=int, default=64)
    b.add_argument("--len", type=int, default=None, help="window length (default: min(128, the context))")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--layers", default=None, help="e.g. 0,2 (default: all)")
    b.add_argument("--top-k", type=int, default=TOP_K, help="the top-k lists the regime shares are of")
    b.add_argument("--out", default=None, help="default: <model dir>/neurons")
    a = p.parse_args(argv)
    from chat.engine import open_backend
    backend = open_backend("ref", a.model)
    k = kind_of(backend)
    windows, T = D._windows_of(a, backend)
    L = D.n_layers(backend)
    layers = range(L) if not a.layers else [int(v) for v in a.layers.split(",") if v.strip()]
    for l in layers:
        if not 0 <= l < L:
            raise SystemExit(f"layer {l}: the model has {L} layers")
    print(f"tracing {len(windows)} windows of {T} tokens", flush=True)
    build(backend, windows, [f"{site_prefix(k)}.{l}" for l in layers], a.out, top_k=a.top_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
