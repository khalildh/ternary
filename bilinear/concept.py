"""The SAE / transcoder concept map (docs/bilinear.md, "Concept map"): which layers' FFNs write a dictionary feature,
and which features read the FFN's top input directions.

Writing side: a feature's decoder row w_f (residual space, unit-normalized) is a direction u; per layer, M_u's top
singular value times sqrt(D0) is the most that layer's FFN can write along it (`push`, per unit direction).
Reading side: for a transcoder of layer L (sae/transcoder.py tc-mlp, chat/dictionaries.py TCDictionary), feature g
reads h = x gm / rms, i.e. the residual direction gm * W_enc[:, g]; the input directions of M_u's top pair,
gm * (Wxy_half^T a_s), are compared with those (cosine) to name the features that drive the pair's codes.
Usage and top activating tokens come from encoding the FFN inputs of a text sample in the exact integer forward.

Only dictionaries with one output direction per feature (tc-mlp, SAEs of the residual) give a u; tc-sparse /
tc-dense units do not (chat/dictionaries.py) and are listed as skipped.
"""

import json
from pathlib import Path

import numpy as np

from ternary.paths import RUNS

from . import core as BC

SCAN_DIRS = ("tc", "dictionaries", "sae", "transcoder")


def find_dictionaries(root=RUNS, max_depth=3):
    """Every dictionary .npz with a config under root's tc/ dictionaries/ sae*/ transcoder*/ directories: path, kind,
    layer, the checkpoint it names (None if not recorded)."""
    out = []
    root = Path(root)
    for p in _glob(root, max_depth):
        try:
            z = np.load(p)
            if "config" not in z.files:
                continue
            cfg = json.loads(bytes(z["config"]).decode())
        except (OSError, ValueError, KeyError):
            continue
        out.append({"path": str(p), "kind": cfg.get("kind"), "layer": cfg.get("layer"), "n": cfg.get("n", cfg.get("m")),
                    "k": cfg.get("k"), "checkpoint": cfg.get("checkpoint")})
    return out


def _glob(root, depth):
    seen = []
    for d in [root] + [p for k in range(1, depth + 1) for p in root.glob("/".join(["*"] * k)) if p.is_dir()]:
        if d != root and not any(d.name.startswith(s) for s in SCAN_DIRS):
            continue
        seen += sorted(d.glob("*.npz"))
    return seen


def same_weights(ckpt_a, ckpt_b, names=("0.C", "E")):
    """Whether two checkpoints hold the same matrices (the named ones)."""
    try:
        return all(np.array_equal(np.load(Path(ckpt_a) / f"{n}.npy", mmap_mode="r"),
                                  np.load(Path(ckpt_b) / f"{n}.npy", mmap_mode="r")) for n in names)
    except (OSError, ValueError):
        return False


def load(path, ckpt):
    from chat.dictionaries import Dictionary
    return Dictionary.load(path, model=str(ckpt))


def directions_of(d):
    """Unit decoder rows (n, D) or None (no single output direction)."""
    W = getattr(d, "W_dec", None)
    if W is None or np.asarray(W).ndim != 2 or np.asarray(W).shape[0] == 0:
        return None
    W = np.asarray(W, np.float64)
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def write_strength(m, U, layers=None, chunk=1024):
    """(n, NL') push = s_1 sqrt(D0) and Frobenius of M_u per layer for unit directions U (n, D)."""
    layers = list(range(m.NL)) if layers is None else layers
    push = np.zeros((len(U), len(layers)))
    fro = np.zeros_like(push)
    for j, l in enumerate(layers):
        C = m.C(l).astype(np.float32)
        for o in range(0, len(U), chunk):
            M = (U[o:o + chunk].astype(np.float32) @ C).reshape(-1, m.F, m.F).astype(np.float64)
            push[o:o + chunk, j] = np.linalg.svd(M, compute_uv=False)[:, 0] * m.sqd
            fro[o:o + chunk, j] = np.sqrt((M ** 2).sum(axis=(1, 2)))
    return push, fro


def usage(m, d, windows):
    """(count (n,), top (n,) (window, position) of each feature's largest activation, max act (n,)) of a transcoder of
    layer d.layer on the windows' FFN inputs (BOS excluded)."""
    L = d.layer
    n = d.W_enc.shape[1]
    cnt = np.zeros(n, np.int64)
    best = np.full(n, -np.inf)
    where = np.zeros((n, 2), np.int64)
    for w, ids in enumerate(windows):
        _, tapes, _ = m.forward(ids, keep=True, rows=[len(ids) - 1])
        x = tapes[L]["xm"].astype(np.float64) / 65536.0
        a = np.asarray(d.encode(x), np.float64)[1:]
        cnt += (a != 0).sum(0)
        t = a.argmax(0)
        v = a[t, np.arange(n)]
        up = v > best
        best[up] = v[up]
        where[up] = np.stack([np.full(up.sum(), w), t[up] + 1], 1)
    return cnt, where, best


def logit_labels(m, u, n=6):
    """The tokens whose (centered) logits a residual direction raises / lowers most through the tied head and gf."""
    lg = (m.E.astype(np.float64) - m.E_mean) @ (np.asarray(u, np.float64) * m.gain("gf"))
    return [m.piece(i) for i in np.argsort(-lg)[:n]], [m.piece(i) for i in np.argsort(lg)[:n]]


def reading_features(m, d, r, n=3):
    """The features of transcoder d whose reading directions gm * W_enc[:, g] align best (|cos|) with residual
    direction r: [(feature, cos)]."""
    gm = m.gain(f"{d.layer}.gm")
    R = gm[:, None] * np.asarray(d.W_enc, np.float64)
    R = R / np.maximum(np.linalg.norm(R, axis=0, keepdims=True), 1e-12)
    c = (r / max(np.linalg.norm(r), 1e-300)) @ R
    top = np.argsort(-np.abs(c))[:n]
    return [[int(g), round(float(c[g]), 3)] for g in top]


def concept_map(m, path, windows, out_dir=None, n_show=6, min_use=3, max_read=1000, log=print):
    """The map of one dictionary: per feature the write strength per layer, usage; for the n_show most used live
    features: labels, top pairs at the dictionary's layer with input labels and the reading features."""
    d = load(path, m.ckpt if hasattr(m, "ckpt") else None) if isinstance(path, (str, Path)) else path
    U = directions_of(d)
    name = Path(path).stem if isinstance(path, (str, Path)) else "dict"
    if U is None:
        return {"name": name, "skipped": "no single output direction per feature (tc-sparse / tc-dense)"}
    L = d.layer
    push, fro = write_strength(m, U)
    cnt, where, best = usage(m, d, windows) if hasattr(d, "encode") and d.kind == "transcoder" else (None, None, None)
    live = np.nonzero(cnt >= min_use)[0] if cnt is not None else np.arange(len(U))
    arg = push.argmax(1)
    res = {"name": name, "layer": L, "n": len(U), "live": int(len(live)),
           "sample_positions": int(sum(len(w) - 1 for w in windows)),
           "argmax_layer_hist_live": np.bincount(arg[live], minlength=m.NL).tolist(),
           "own_layer_is_max_live": float((arg[live] == L).mean()) if len(live) else None,
           "push_mean_live": push[live].mean(0).tolist() if len(live) else None,
           "push_own_over_mean_other": float((push[live, L] / np.delete(push[live], L, 1).mean(1)).mean())
           if len(live) else None,
           "features": []}
    # baseline: random unit directions (what each layer's C writes along an arbitrary direction)
    rnd = np.random.default_rng(0).standard_normal((256, m.D))
    pr, _ = write_strength(m, rnd / np.linalg.norm(rnd, axis=1, keepdims=True))
    res["push_mean_random"] = pr.mean(0).tolist()
    res["own_layer_is_max_random"] = float((pr.argmax(1) == L).mean())
    # reading side over the live features (at most max_read): is the feature itself the best reader of its own top
    # pair's a / b input direction?
    self_a, self_b, cos_a, cos_b = [], [], [], []
    for g in live[:max_read]:
        sv = BC.svd_pairs(m, L, U[g], top=0)
        for half, vec, hits, coss in ((0, sv["U"][:, 0], self_a, cos_a), (1, sv["Vt"][0], self_b, cos_b)):
            rf = reading_features(m, d, m.code_input(L, half, vec), n=1)[0]
            hits.append(rf[0] == g)
            coss.append(abs(rf[1]))
    if self_a:
        res["reading_self_top1"] = {"a": float(np.mean(self_a)), "b": float(np.mean(self_b)),
                                    "a_abs_cos": float(np.mean(cos_a)), "b_abs_cos": float(np.mean(cos_b)),
                                    "n": len(self_a), "chance": 1.0 / len(U)}
    order = live[np.argsort(-cnt[live])] if cnt is not None else live
    for g in order[:n_show]:
        u = U[g]
        sv = BC.svd_pairs(m, L, u, top=1, n_labels=5)
        p0 = sv["pairs"][0]
        ra = m.code_input(L, 0, sv["U"][:, 0])
        rb = m.code_input(L, 1, sv["Vt"][0])
        f = {"feature": int(g), "uses": int(cnt[g]) if cnt is not None else None,
             "push": [round(float(x), 3) for x in push[g]], "argmax_layer": int(arg[g]),
             "logits_up": logit_labels(m, u)[0], "logits_down": logit_labels(m, u)[1],
             "pair0": {"sigma": p0["sigma"], "share": float(sv["S"][0] ** 2 / (sv["S"] ** 2).sum()),
                       "a+": [t["piece"] for t in p0["a_tokens"]["+"]], "a-": [t["piece"] for t in p0["a_tokens"]["-"]],
                       "b+": [t["piece"] for t in p0["b_tokens"]["+"]], "b-": [t["piece"] for t in p0["b_tokens"]["-"]],
                       "a_reading_features": reading_features(m, d, ra), "b_reading_features": reading_features(m, d, rb)}}
        if cnt is not None:
            w, t = where[g]
            ids = windows[w]
            f["top_context"] = m.tok.decode(ids[max(1, t - 6):t + 1]) if m.tok is not None else ids[max(1, t - 6):t + 1]
            f["top_act"] = float(best[g])
        res["features"].append(f)
        log(f"  f{g} uses {f['uses']} argmax L{f['argmax_layer']} logits+ {f['logits_up'][:4]} | pair0 a+ "
            f"{f['pair0']['a+'][:3]} b+ {f['pair0']['b+'][:3]} | reads {f['pair0']['a_reading_features']}")
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / f"{name}.npz", push=push.astype(np.float32), fro=fro.astype(np.float32),
                 uses=cnt if cnt is not None else np.zeros(0), layer=L)
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    return res
