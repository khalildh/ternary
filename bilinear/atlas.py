"""The token atlas: M_v for every vocabulary token v and layer, stored compactly, its summaries, and the word query
(docs/bilinear.md, "Token atlas").

Per token v (u_v = its centered logit direction (E_v - mean E) * gf, |u_v| stored) and layer l, from the weights only:
    fro       |M_v|_F
    s         the top 4 singular values (push = s_1 sqrt(D0): the largest |u_v . y| for unit codes)
    A, B      the top 2 singular pairs' code directions (F each, float16), the sign chosen so that a . mean code >= 0
    chan      g = ma^T M_v mb: the coefficient of the generic channel (ma, mb: the layer's unit mean codes over a text
              sample: what every input excites)
    mean_w    sqrt(D0) <M_v, G>, G = E[a^ b^T] over the sample: the layer's average write on v's logit (bias-like)
    fro_p, s1_p   |M_v'|_F and its top singular value with the channel projected out, M_v' = (I - ma ma^T) M_v
              (I - mb mb^T)

Files (ATLAS_DIR): meta.npz (ids, counts, u_norm, the mean codes and G per layer, D0, the checkpoint) and one .npy per
field of shape (NL, n, ...) written layer by layer (open_memmap: one layer of one token chunk in memory at a time), read
with mmap by `word` (no model load but E, gf and the code projections for labels).

Pair similarity between tokens: sim(v, w) = (a_v . a_w)(b_v . b_w), the cosine of the rank-1 matrices a b^T (sign-free).
It inherits the embeddings' similarity (M_v is linear in u_v): `neighbors` reports cos(u_v, u_w) alongside.
"""

import json
import math
import time
from pathlib import Path

import numpy as np

from . import core as BC

FIELDS = {"fro": (), "s": (4,), "A": (2, None), "B": (2, None), "chan": (), "mean_w": (), "fro_p": (), "s1_p": ()}
F16 = ("A", "B")
CHUNK = 1024


# ------------------------------------------------------------------ data: counts and code statistics

def token_counts(V, data_dir="data/mix", n_chunks=8, chunk=4_000_000):
    """(total, python) token counts: valid.bin plus n_chunks evenly spaced chunks of train.bin (uint16), and
    valid_python.bin. Zeros if the data are missing."""
    d = Path(data_dir)
    tot = np.zeros(V, np.int64)
    py = np.zeros(V, np.int64)
    if (d / "valid.bin").exists():
        tot += np.bincount(np.memmap(d / "valid.bin", np.uint16, "r"), minlength=V)[:V]
    if (d / "train.bin").exists():
        tr = np.memmap(d / "train.bin", np.uint16, "r")
        for i in range(n_chunks):
            o = (len(tr) - chunk) * i // max(n_chunks - 1, 1)
            tot += np.bincount(tr[o:o + chunk], minlength=V)[:V]
    if (d / "valid_python.bin").exists():
        py += np.bincount(np.memmap(d / "valid_python.bin", np.uint16, "r"), minlength=V)[:V]
    return tot, py


def code_stats(m, windows):
    """Per layer the mean codes (ma, mb: unit vectors of E[a^], E[b^]) and G = E[a^ b^T] over the windows' positions
    (BOS excluded)."""
    F, NL = m.F, m.NL
    sa, sb = np.zeros((NL, F)), np.zeros((NL, F))
    G = np.zeros((NL, F, F))
    n = 0
    for ids in windows:
        _, tapes, _ = m.forward(ids, keep=True, rows=[len(ids) - 1])
        for l in range(NL):
            a, b = m.code_values(tapes[l])
            a, b = a[1:], b[1:]
            sa[l] += a.sum(0)
            sb[l] += b.sum(0)
            G[l] += a.T @ b
        n += len(ids) - 1
    sa, sb, G = sa / n, sb / n, G / n
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)  # noqa: E731
    return unit(sa), unit(sb), G, np.linalg.norm(sa, axis=-1), np.linalg.norm(sb, axis=-1)


def sample_windows(V, data="data/mix/valid.bin", n=8, T=128, seed=0):
    """n windows of T tokens (with BOS 0 first) from a token file; random tokens if it is missing (tests)."""
    rng = np.random.default_rng(seed)
    p = Path(data)
    if p.exists():
        a = np.memmap(p, np.uint16, "r")
        offs = rng.integers(0, len(a) - T, n)
        return [[0] + [int(x) % V for x in a[o:o + T - 1]] for o in offs]
    return [[0] + list(rng.integers(1, V, T - 1)) for _ in range(n)]


# ------------------------------------------------------------------ build

def directions(m, ids):
    """(V', D) float32 centered logit directions of the tokens ids."""
    gf = m.gain("gf").astype(np.float32)
    return ((m.E[ids] - m.E_mean.astype(np.float32)) * gf).astype(np.float32)


def layer_fields(m, l, U, ma, mb, G, C=None):
    """The atlas fields of one layer for directions U (n, D), in chunks."""
    F = m.F
    C = (m.C(l) if C is None else C).astype(np.float32)
    n = len(U)
    out = {k: np.zeros((n,) + tuple(F if x is None else x for x in sh), np.float16 if k in F16 else np.float32)
           for k, sh in FIELDS.items()}
    Pa = np.eye(F) - np.outer(ma, ma)
    Pb = np.eye(F) - np.outer(mb, mb)
    for o in range(0, n, CHUNK):
        M = (U[o:o + CHUNK] @ C).reshape(-1, F, F).astype(np.float64)
        Uu, S, Vt = np.linalg.svd(M)
        sl = slice(o, o + len(M))
        out["fro"][sl] = np.sqrt((M ** 2).sum(axis=(1, 2)))
        out["s"][sl] = S[:, :4]
        a, b = Uu[:, :, :2].transpose(0, 2, 1), Vt[:, :2, :]          # (n, 2, F)
        sg = np.where(np.einsum("nkf,f->nk", a, ma) < 0, -1.0, 1.0)[:, :, None]
        out["A"][sl] = a * sg
        out["B"][sl] = b * sg
        out["chan"][sl] = np.einsum("i,nij,j->n", ma, M, mb)
        out["mean_w"][sl] = m.sqd * np.einsum("nij,ij->n", M, G)
        Mp = Pa @ M @ Pb
        out["fro_p"][sl] = np.sqrt((Mp ** 2).sum(axis=(1, 2)))
        out["s1_p"][sl] = np.linalg.svd(Mp, compute_uv=False)[:, 0]
    return out


def build(m, out_dir, ids=None, layers=None, windows=None, counts=None, ckpt="", log=print):
    """Write the atlas of tokens ids (default all) at layers (default all) to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    V = m.cfg.V
    ids = np.arange(V) if ids is None else np.asarray(ids, np.int64)
    layers = list(range(m.NL)) if layers is None else list(layers)
    t0 = time.time()
    windows = sample_windows(V) if windows is None else windows
    ma, mb, G, na, nb = code_stats(m, windows)
    log(f"code statistics over {sum(len(w) - 1 for w in windows)} positions: {time.time() - t0:.1f}s")
    tot, py = token_counts(V) if counts is None else counts
    U = directions(m, ids)
    np.savez(out_dir / "meta.npz", ids=ids, layers=np.array(layers), counts=tot[ids], counts_py=py[ids],
             u_norm=np.linalg.norm(U.astype(np.float64), axis=1), ma=ma, mb=mb, G=G, mean_norm=np.stack([na, nb], 1),
             D0=m.D0, F=m.F, NL=m.NL, ckpt=str(ckpt))
    mm = {k: np.lib.format.open_memmap(out_dir / f"{k}.npy", "w+", np.float16 if k in F16 else np.float32,
                                       (len(layers), len(ids)) + tuple(m.F if x is None else x for x in sh))
          for k, sh in FIELDS.items()}
    t_pre = time.time() - t0
    t_layers = 0.0
    for j, l in enumerate(layers):
        t = time.time()
        f = layer_fields(m, l, U, ma[l], mb[l], G[l])
        for k in FIELDS:
            mm[k][j] = f[k]
        t_layers += time.time() - t
        log(f"layer {l}: {len(ids)} tokens in {time.time() - t:.1f}s")
    for k in mm:
        mm[k].flush()
    secs = time.time() - t0
    per = t_layers / max(len(ids) * len(layers), 1)
    full = t_pre + per * V * m.NL
    (out_dir / "build.json").write_text(json.dumps({"tokens": len(ids), "layers": layers, "seconds": secs,
                                                    "seconds_prep": t_pre, "seconds_per_token_layer": per,
                                                    "full_estimate_seconds": full, "ckpt": str(ckpt)}))
    return secs


# ------------------------------------------------------------------ reading

class Atlas:
    def __init__(self, d):
        d = Path(d)
        self.dir = d
        z = np.load(d / "meta.npz")
        self.meta = {k: z[k] for k in z.files}
        self.ids = self.meta["ids"]
        self.layers = [int(x) for x in self.meta["layers"]]
        self.row = {int(v): i for i, v in enumerate(self.ids)}
        self.sqd = math.sqrt(float(self.meta["D0"]))
        for k in FIELDS:
            setattr(self, k, np.load(d / f"{k}.npy", mmap_mode="r"))

    @property
    def push(self):
        """(NL', n) s_1 sqrt(D0)."""
        return np.asarray(self.s[:, :, 0], np.float64) * self.sqd

    def profile(self, projected=False):
        """(n, NL') the strength-weighted layer profile: each layer's push over the sum (projected: the channel
        removed)."""
        p = (np.asarray(self.s1_p, np.float64) * self.sqd if projected else self.push).T
        return p / np.maximum(p.sum(1, keepdims=True), 1e-300)

    def channel_share(self):
        """(NL', n) g^2 / |M|_F^2: the share of M_v's energy along the generic channel."""
        return np.asarray(self.chan, np.float64) ** 2 / np.maximum(np.asarray(self.fro, np.float64) ** 2, 1e-300)

    def sim(self, j, r, k=0):
        """Pair similarity at stored layer j of token row r's k-th pair with every token's (sign-free)."""
        A = np.asarray(self.A[j, :, k], np.float32)
        B = np.asarray(self.B[j, :, k], np.float32)
        return (A @ A[r]) * (B @ B[r])

    def neighbors(self, j, r, n=8, U=None):
        s = self.sim(j, r)
        s[r] = -np.inf
        top = np.argsort(-s)[:n]
        out = [{"id": int(self.ids[i]), "sim": float(s[i])} for i in top]
        if U is not None:
            un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
            for o, i in zip(out, top):
                o["u_cos"] = float(un[i] @ un[r])
        return out


# ------------------------------------------------------------------ token kinds

def token_kind(piece, tid, n_special=17):
    if tid < n_special:
        return "special"
    s = piece.strip()
    if not s:
        return "whitespace"
    if s.isdigit():
        return "digits"
    if not any(ch.isalnum() for ch in s):
        return "punct"
    if piece[0] == " " and s.isalpha():
        return "word_cap" if s[0].isupper() else "word"
    if s.isalpha():
        return "subword"
    return "mixed"


def kinds(pieces, ids, counts, counts_py, code_ratio=5.0):
    """Token kinds from their strings, and 'code' for tokens over-represented in the python sample (share of python
    occurrences > code_ratio x python's share of all counted tokens)."""
    out = [token_kind(p, int(i)) for p, i in zip(pieces, ids)]
    tot, py = counts.sum(), counts_py.sum()
    if tot and py:
        base = py / (tot + py)
        for j, (c, cp) in enumerate(zip(counts, counts_py)):
            if cp >= 20 and cp / (c + cp) > min(code_ratio * base, 0.9) and out[j] not in ("special",):
                out[j] = "code"
    return out


def freq_bucket(c):
    return "0" if c == 0 else f"1e{int(math.log10(c))}"


GROUPS = {
    "capitals": [" Paris", " London", " Berlin", " Rome", " Madrid", " Tokyo", " Moscow", " Beijing", " Washington",
                 " Vienna", " Athens", " Cairo"],
    "countries": [" France", " England", " Germany", " Italy", " Spain", " Japan", " Russia", " China", " India",
                  " Egypt", " Canada", " Mexico"],
    "numbers": [" one", " two", " three", " four", " five", " six", " seven", " eight", " nine", " ten"],
    "digits": [" 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8", " 9", " 0"],
    "months": [" January", " February", " March", " April", " May", " June", " July", " August", " September",
               " October", " November", " December"],
    "weekdays": [" Monday", " Tuesday", " Wednesday", " Thursday", " Friday", " Saturday", " Sunday"],
    "colors": [" red", " blue", " green", " yellow", " black", " white", " orange", " purple"],
    "python": [" def", " return", " import", " class", " self", " if", " else", " for", " in", " None", " True"],
    "pronouns": [" he", " she", " they", " we", " you", " it", " him", " her", " them"],
}


def group_ids(tok, groups=GROUPS):
    out = {}
    for g, words in groups.items():
        ids = []
        for w in words:
            e = tok.encode(w)
            if len(e) == 1:
                ids.append(e[0])
        out[g] = ids
    return out


def summarize(at, pieces, U=None, groups=None, n_list=15, rng_seed=0):
    """The atlas summaries (JSON-ready): per kind / frequency bucket the mean layer profile, the strength, the
    channel share; the least written tokens; group coherence of the top pairs per layer (vs random pairs and vs the
    directions' own cosine); the generic channel per layer."""
    ids, layers = at.ids, at.layers
    counts = at.meta["counts"]
    kd = kinds(pieces, ids, counts, at.meta["counts_py"])
    push = at.push                                   # (L, n)
    prof, prof_p = at.profile(), at.profile(projected=True)
    share = at.channel_share()
    unorm = at.meta["u_norm"]
    out = {"layers": layers, "tokens": len(ids)}

    def bucket_stats(keys):
        res = {}
        for key in sorted(set(keys)):
            sel = np.array([k == key for k in keys])
            if not sel.any():
                continue
            res[key] = {"n": int(sel.sum()), "profile": [round(float(x), 4) for x in prof[sel].mean(0)],
                        "profile_projected": [round(float(x), 4) for x in prof_p[sel].mean(0)],
                        "com_layer": float((prof[sel] @ np.array(layers)).mean()),
                        "push_total": float(push[:, sel].sum(0).mean()),
                        "push_per_unit": float((push[:, sel].sum(0) / np.maximum(unorm[sel], 1e-12)).mean()),
                        "channel_share": [round(float(x), 4) for x in share[:, sel].mean(1)],
                        "mean_write": [round(float(x), 4) for x in np.asarray(at.mean_w, np.float64)[:, sel].mean(1)]}
        return res
    out["by_kind"] = bucket_stats(kd)
    out["by_freq"] = bucket_stats([freq_bucket(int(c)) for c in counts])
    tot = push.sum(0)
    used = np.nonzero(counts > 0)[0] if (counts > 0).any() else np.arange(len(ids))
    low = used[np.argsort(tot[used])[:n_list]]
    lowu = used[np.argsort((tot / np.maximum(unorm, 1e-12))[used])[:n_list]]
    out["least_written"] = [{"id": int(ids[i]), "piece": pieces[i], "push": float(tot[i]), "count": int(counts[i])}
                            for i in low]
    out["least_written_per_unit"] = [{"id": int(ids[i]), "piece": pieces[i],
                                      "push_per_unit": float(tot[i] / max(unorm[i], 1e-12)), "count": int(counts[i])}
                                     for i in lowu]
    hi = np.argsort(-tot)[:n_list]
    out["most_written"] = [{"id": int(ids[i]), "piece": pieces[i], "push": float(tot[i]), "count": int(counts[i])}
                           for i in hi]
    mw = np.asarray(at.mean_w, np.float64)
    out["mean_write_top"] = {str(l): [{"id": int(ids[i]), "piece": pieces[i], "mean_write": float(mw[j, i])}
                                      for i in np.argsort(-mw[j])[:n_list]] for j, l in enumerate(layers)}
    if (counts > 0).sum() > 10:
        lc = np.log1p(counts.astype(np.float64))
        rk = lambda x: np.argsort(np.argsort(x)).astype(np.float64)  # noqa: E731
        out["mean_write_vs_logcount_spearman"] = [float(np.corrcoef(rk(mw[j]), rk(lc))[0, 1]) for j in range(len(layers))]
        out["push_vs_logcount_spearman"] = [float(np.corrcoef(rk(push[j]), rk(lc))[0, 1]) for j in range(len(layers))]
    out["channel"] = [{"layer": l, "mean_share": float(share[j].mean()), "median_share": float(np.median(share[j])),
                       "s1_ratio_projected": float(np.median(np.asarray(at.s1_p[j], np.float64) /
                                                             np.maximum(np.asarray(at.s[j, :, 0], np.float64), 1e-300))),
                       "mean_code_norm": [float(x) for x in at.meta["mean_norm"][l]]}
                      for j, l in enumerate(layers)]
    if groups:
        rng = np.random.default_rng(rng_seed)
        rows_all = np.arange(len(ids))
        gres = {}
        for g, gids in groups.items():
            rows = [at.row[i] for i in gids if i in at.row]
            if len(rows) < 3:
                continue
            per = []
            for j, l in enumerate(layers):
                A = np.asarray(at.A[j, :, 0], np.float32)
                B = np.asarray(at.B[j, :, 0], np.float32)
                S = (A[rows] @ A[rows].T) * (B[rows] @ B[rows].T)
                within = float((S.sum() - np.trace(S)) / (len(rows) * (len(rows) - 1)))
                rr = rng.choice(rows_all, (2000, 2))
                rand = float(np.mean(np.sum(A[rr[:, 0]] * A[rr[:, 1]], 1) * np.sum(B[rr[:, 0]] * B[rr[:, 1]], 1)))
                # rank of the group's members among each member's neighbours (how many of the 10 nearest are group)
                hits = []
                for r in rows:
                    s = (A @ A[r]) * (B @ B[r])
                    s[r] = -np.inf
                    nn = set(np.argsort(-s)[:10].tolist())
                    hits.append(len(nn & set(rows)) / min(10, len(rows) - 1))
                per.append({"layer": l, "within": within, "random": rand, "nn10_in_group": float(np.mean(hits))})
            res = {"n": len(rows), "per_layer": per}
            if U is not None:
                un = U[rows] / np.linalg.norm(U[rows], axis=1, keepdims=True)
                Su = un @ un.T
                res["u_cos_within"] = float((Su.sum() - np.trace(Su)) / (len(rows) * (len(rows) - 1)))
                ua = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
                rr = rng.choice(rows_all, (2000, 2))
                res["u_cos_random"] = float(np.mean(np.sum(ua[rr[:, 0]] * ua[rr[:, 1]], 1)))
            gres[g] = res
        out["groups"] = gres
    return out


# ------------------------------------------------------------------ the word query

def light_model(ckpt):
    """What `word` needs for labels without the full Model: E (real, float32), gf, per layer gm and Wxy (real)."""
    from tern import intref_hybrid as IH
    d = Path(ckpt)
    cfg = BC.load_cfg(d)

    def real(n):
        return IH.w8(np.load(d / f"{n}.npy").astype(np.int64)).astype(np.float32) * \
            (np.load(d / f"{n}.e.npy").astype(np.float64)[:, None] / 2.0 ** 32).astype(np.float32)
    E = real("E")
    return {"cfg": cfg, "E": E, "gf": np.load(d / "gf.npy").astype(np.float64) / 65536.0, "real": real,
            "gm": lambda l: np.load(d / f"{l}.gm.npy").astype(np.float64) / 65536.0}


def word(atlas_dir, token, ckpt=None, tok=None, n=6, labels=True):
    """The token's layer profile, top pairs (with token labels of their input directions if the checkpoint is
    given), and nearest neighbours per layer (pair similarity, with the directions' own cosine)."""
    at = Atlas(atlas_dir)
    ck = ckpt or str(at.meta["ckpt"])
    if tok is None:
        from ternary.tokens import Tokenizer
        tok = Tokenizer(BC.tokenizer_path(ck))
    tid = token if isinstance(token, (int, np.integer)) or (isinstance(token, str) and token.isdigit()) else None
    if tid is None:
        e = tok.encode(token)
        if len(e) != 1:
            raise ValueError(f"{token!r} is {len(e)} tokens {e}")
        tid = e[0]
    tid = int(tid)
    if tid not in at.row:
        raise KeyError(f"token {tid} is not in this atlas ({len(at.ids)} tokens)")
    r = at.row[tid]
    piece = lambda i: tok.decode([int(i)])  # noqa: E731
    lm = light_model(ck) if labels and ck and Path(ck).exists() else None
    U = None
    if lm is not None:
        E = lm["E"]
        U = ((E[at.ids] - E.astype(np.float64).mean(0).astype(np.float32)) * lm["gf"].astype(np.float32))
        En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    push = at.push[:, r]
    res = {"id": tid, "piece": piece(tid), "count": int(at.meta["counts"][r]), "u_norm": float(at.meta["u_norm"][r]),
           "layers": []}
    F = int(at.meta["F"])
    share = at.channel_share()[:, r]
    for j, l in enumerate(at.layers):
        L = {"layer": l, "push": float(push[j]), "fro": float(at.fro[j, r]), "s": [float(x) for x in at.s[j, r]],
             "channel_share": float(share[j]), "push_projected": float(at.s1_p[j, r] * at.sqd),
             "mean_write": float(at.mean_w[j, r]), "pairs": []}
        if lm is not None:
            W = lm["real"](f"{l}.xy")
            gm = lm["gm"](l)
            for k in range(2):
                pr = {"sigma": float(at.s[j, r, k])}
                for half, nm, arr in ((0, "a", at.A), (1, "b", at.B)):
                    v = np.asarray(arr[j, r, k], np.float64)
                    rd = gm * (W[half * F:(half + 1) * F].T @ v)
                    c = En @ (rd / max(np.linalg.norm(rd), 1e-300)).astype(np.float32)
                    pr[nm + "+"] = [piece(i) for i in np.argsort(-c)[:n]]
                    pr[nm + "-"] = [piece(i) for i in np.argsort(c)[:n]]
                L["pairs"].append(pr)
        nb = at.neighbors(j, r, n, U)
        for o in nb:
            o["piece"] = piece(o["id"])
        L["neighbors"] = nb
        res["layers"].append(L)
    tot = push.sum()
    res["profile"] = [float(x / tot) if tot else 0.0 for x in push]
    return res
