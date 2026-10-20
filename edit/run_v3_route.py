"""Q4 probe: do v3's capital facts route through the cubes or upstream? (docs/research_q4_fact_editing_v3.md)

numpy only (bilinear.core: tern/intref_hybrid.py's training forward bit for bit); reads the checkpoint, writes nothing
but OUT/route.json and OUT/route.md. Three measurements at the prompt's last position ("The capital of X is"):

1. Who writes the answer (direct logit attribution per layer, centered logit direction u of the first target token,
   over the final state's RMS): attention's write (xm_l - x_{l-1}) vs the cube's write (y_l), and the logit-lens rank
   of the answer in the residual before the cube (xm_l) and after it (x_l). If the answer is already top-ranked in
   xm_l before the late cubes, upstream (attention / earlier layers) has picked it.

2. What the cube's key holds (same-answer test): pair codes a^ (x) b^ at layer l (centered over all prompts) for
   "The capital of X is" against a prompt with the SAME answer and a different subject and template ("The Eiffel
   Tower is in" -> Paris) and against the other countries' landmark prompts. answer_sel = cos(same answer) - mean
   cos(other answers). A key that already encodes the answer (answer_sel >> 0, at the level of the template control)
   means the selection is upstream and the cube only writes the token; a key that tells subjects apart but not by
   their answers means the cube itself maps subject -> answer. The same on the residual xm_l.

3. Is the cube a token writer (weights + embedding only): feed the residual h = E_v (the answer's own embedding) to
   layer l's FFN (mlp_norm gain, code projection, l2 norms; real arithmetic) and score its write along every
   candidate answer's u: top1 = fraction of answers v whose own embedding makes the cube write v most (chance 1/n).

    uv run python -m edit.run_v3_route runs/mix-d768-l12-v3-decay100m/step_268556 --out runs/q4/route
    uv run python -m edit.run_v3_route CKPT --layers 4,8,10,11     # a subset of layers for (2)-(3)
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from bilinear import core as BC
from edit import facts as FS
from ternary.paths import RUNS

# capital -> landmark prompts with the same answer and another subject / template (single-token answers kept)
LANDMARKS = {
    "Paris": "The Eiffel Tower is in", "Rome": "The Colosseum is in", "Berlin": "The Brandenburg Gate is in",
    "London": "Big Ben is in", "Moscow": "The Kremlin is in", "Athens": "The Acropolis is in",
    "Madrid": "The Prado museum is in", "Beijing": "The Forbidden City is in", "Tokyo": "The Shibuya crossing is in",
    "Cairo": "The Egyptian Museum is in", "Vienna": "The Vienna State Opera is in the city of",
    "Dublin": "The Guinness Storehouse is in", "Lisbon": "The Belem Tower is in",
    "Washington": "The White House is in", "Ottawa": "Parliament Hill is in",
}


def rms(v):
    return math.sqrt(float(np.mean(np.asarray(v, np.float64) ** 2)) + 1e-30)


def run_prompt(m, text):
    ids = m.encode(text)
    lg, tapes, x = m.forward(ids, keep=True, rows=[len(ids) - 1])
    return ids, lg[0], tapes, x


def lens_rank(m, r, v):
    """Rank of token v in the logit lens of residual r (real): (r * gf) . E over the vocabulary."""
    z = m.E.astype(np.float64) @ (np.asarray(r, np.float64) * m.gain("gf"))
    return int((z > z[v]).sum())


def pair_code(m, L, t):
    a, b = m.code_values(L, t)
    return np.outer(a, b).reshape(-1)


def cos(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def ffn_write_of_residual(m, l, h):
    """Layer l's cube output (real, D) for a residual h (real), in real arithmetic (no int8 roundings)."""
    g = m.gain(f"{l}.gm")
    hn = h / rms(h) * g
    p = m.real(f"{l}.xy") @ hn
    F = m.F
    a, b = p[:F], p[F:]
    a, b = a / max(np.linalg.norm(a), 1e-30), b / max(np.linalg.norm(b), 1e-30)
    return m.sqd * (m.C(l) @ np.outer(a, b).reshape(-1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=str(RUNS / "q4/route"))
    ap.add_argument("--layers", help="layers for (2) and (3), default all")
    ap.add_argument("--first-token", action="store_true", help="keep multi-token capitals (their first token)")
    a = ap.parse_args()
    t0 = time.time()
    m = BC.Model.load(a.ckpt)
    NL = m.NL
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(NL))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    facts = []
    for s, t in FS.REAL + FS.NEIGHBORS + [("the United States", "Washington")]:
        ids = m.tok.encode(" " + t)
        if len(ids) == 1 or a.first_token:
            facts.append(dict(subject=s, target=t, tid=ids[0], prompt=f"The capital of {s} is"))
    # ---- (1) per-fact direct attribution and logit lens
    rows = []
    for f in facts:
        ids, lg, tapes, x = run_prompt(m, f["prompt"])
        v = f["tid"]
        u = m.logit_direction(v)
        t = len(ids) - 1
        fr = rms(x[t] / 65536.0)
        lp = BC_log_softmax(lg)
        r = dict(subject=f["subject"], target=f["target"], known=bool(int(np.argmax(lg)) == v),
                 lp=float(lp[v]), rank=int((lp > lp[v]).sum()), attn=[], ffn=[], rank_pre_ffn=[], rank_post=[])
        prev = None
        x0 = BC.IH.embed(m.W8["E"], m.e["E"], np.asarray(ids, np.int64))[t] / 65536.0
        for l, L in enumerate(tapes):
            xm = L["xm"][t] / 65536.0
            y = L["y"][t] / 65536.0
            xin = prev if prev is not None else x0      # the residual entering layer l
            r["attn"].append(float(u @ (xm - xin) / fr))
            r["ffn"].append(float(u @ y / fr))
            r["rank_pre_ffn"].append(lens_rank(m, xm, v))
            r["rank_post"].append(lens_rank(m, xm + y, v))
            prev = xm + y
        f["tapes"], f["t"] = tapes, t
        rows.append(r)
    known = [r for r in rows if r["known"]]

    # ---- (2) same-answer test on the keys
    land = [(f, LANDMARKS[f["target"]]) for f in facts if f["target"] in LANDMARKS]
    land_t = {}
    for f, text in land:
        ids, _, tapes, _ = run_prompt(m, text)
        land_t[f["target"]] = (tapes, len(ids) - 1)
    keysel = []
    for l in layers:
        K_cap = {f["target"]: pair_code(m, f["tapes"][l], f["t"]) for f, _ in land}
        K_land = {c: pair_code(m, tp[l], tt) for c, (tp, tt) in land_t.items()}
        R_cap = {f["target"]: f["tapes"][l]["xm"][f["t"]] / 65536.0 for f, _ in land}
        R_land = {c: tp[l]["xm"][tt] / 65536.0 for c, (tp, tt) in land_t.items()}

        def sel(Kc, Kl):
            mu = np.mean(list(Kc.values()) + list(Kl.values()), axis=0)
            cs = sorted(Kc)
            same = [cos(Kc[c] - mu, Kl[c] - mu) for c in cs]
            other = [cos(Kc[c] - mu, Kl[d] - mu) for c in cs for d in cs if d != c]
            templ = [cos(Kc[c] - mu, Kc[d] - mu) for c in cs for d in cs if d != c]
            return dict(same_answer=float(np.mean(same)), other_answer=float(np.mean(other)),
                        same_template=float(np.mean(templ)), answer_sel=float(np.mean(same) - np.mean(other)))
        keysel.append(dict(layer=l, key=sel(K_cap, K_land), residual=sel(R_cap, R_land)))

    # ---- (3) token writer
    cand = sorted({f["tid"] for f in facts})
    U = np.stack([m.logit_direction(v) for v in cand])
    tw = []
    for l in layers:
        hits, ranks = 0, []
        for i, v in enumerate(cand):
            y = ffn_write_of_residual(m, l, m.E[v].astype(np.float64))
            s = U @ y
            hits += int(np.argmax(s) == i)
            ranks.append(int((s > s[i]).sum()))
        tw.append(dict(layer=l, top1=hits / len(cand), median_rank=float(np.median(ranks)), n=len(cand)))

    res = dict(ckpt=a.ckpt, n_facts=len(rows), n_known=len(known), facts=rows, keysel=keysel, token_writer=tw,
               seconds=round(time.time() - t0, 1))
    (out / "route.json").write_text(json.dumps(res, indent=1))
    md = [f"# route probe: {a.ckpt}", "", f"{len(known)} of {len(rows)} single-token capitals known (greedy top-1 at "
          "the exact prompt).", "",
          "| layer | attn -> answer logit (known, mean) | cube -> answer logit | rank before cube (median) | "
          "rank after | key answer_sel (same / other / template) | residual answer_sel | token writer top1 (chance) |",
          "|---|---|---|---|---|---|---|---|"]
    ks = {k["layer"]: k for k in keysel}
    tws = {t["layer"]: t for t in tw}
    for l in range(NL):
        sub = known or rows
        k = ks.get(l)
        kk = (f"{k['key']['answer_sel']:+.3f} ({k['key']['same_answer']:.3f} / {k['key']['other_answer']:.3f} / "
              f"{k['key']['same_template']:.3f})") if k else ""
        rr = f"{k['residual']['answer_sel']:+.3f}" if k else ""
        t = tws.get(l)
        tt = f"{t['top1']:.2f} ({1 / t['n']:.2f})" if t else ""
        md.append(f"| {l} | {np.mean([r['attn'][l] for r in sub]):+.2f} | {np.mean([r['ffn'][l] for r in sub]):+.2f} "
                  f"| {np.median([r['rank_pre_ffn'][l] for r in sub]):.0f} | "
                  f"{np.median([r['rank_post'][l] for r in sub]):.0f} | {kk} | {rr} | {tt} |")
    (out / "route.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"({res['seconds']} s) -> {out}/route.json")


def BC_log_softmax(lg):
    z = np.asarray(lg, np.float64) / 65536.0
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


if __name__ == "__main__":
    main()
