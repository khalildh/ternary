"""Do M_u's top singular pairs causally carry a fact? (docs/bilinear.md, "Validation")

For a fact prompt -> target token v, u = the target's centered logit direction (E_v - mean E) * gf. At each layer the
weight-based reading M_u = sum_s sigma_s a_s b_s^T. An ablation removes rank-1 components (c_s, a_s, b_s) from the
FFN's write along u, as the weight edit C' = C - u / |u|^2 sum_s c_s vec(a_s b_s^T)^T would (M_u' = M_u - sum c_s a_s
b_s^T, C unchanged off u): at every position the hook adds

    dy = -(u / |u|^2) sqrt(D0) sum_s c_s (a^ . a_s)(b^ . b_s)          (rounded to Q16)

to the layer's output inside the exact integer forward (core.Model.forward): every other integer of the model is the
reference's, so no float model is involved (the only approximation: the edit is applied in real arithmetic, not
requantized into C's int8). Conditions, all layers at once, k components per layer:
    top      M_u's k largest singular pairs (c_s = sigma_s)
    random   k pairs of random orthonormal bases of the two code spaces (c_s = a_s^T M_u b_s: their share of M_u),
             several seeds
    matched  the same random pairs with the top pairs' coefficients c_s = sigma_s (a perturbation of the same size
             as `top` in directions M_u does not single out)
    k = F    removes all of M_u (every FFN's direct write along u): the ceiling
and one layer at a time (top k). Measured: the target's log-probability and rank at the prompt's last position, on
another prompt with the same target (fact or token?), on the other facts (the cross matrix) and on control prompts
(their own top token's log-probability, the KL of their next-token distributions).
"""

import json
import time
from pathlib import Path

import numpy as np

from . import core as BC

# (prompt, target, another prompt with the same target: does an ablation hit the fact or the token?)
FACTS = [("The capital of France is", " Paris", "The Eiffel Tower is in"),
         ("The largest planet in the solar system is", " Jupiter", "The fifth planet from the Sun is"),
         ("Water boils at 100 degrees", " Celsius", "The temperature today is 25 degrees"),
         ("A spider has eight", " legs", "A dog has four"),
         ("Romeo and Juliet was written by William", " Shakespeare", "Hamlet is a play by William"),
         ("The capital of Germany is", " Berlin", "The Brandenburg Gate is in"),
         ("Monday, Tuesday,", " Wednesday", "The day after Tuesday is")]
CONTROLS = ["Once upon a time, there was a little girl named",
            "def fibonacci(n):\n    if n < 2:\n        return",
            "The cat sat on the",
            "My favorite food is",
            "To make a cup of tea, first"]
KS = (1, 4, 16)
SEEDS = 3
K_CROSS = 4             # the cross-fact matrix and the per-layer runs: top 4 per layer


def top_components(m, us, k):
    """{l: [(sigma_s, a_s, b_s)] for the k largest singular pairs of M_u at layer l} for us = {l: u}."""
    out = {}
    for l, u in us.items():
        U, S, Vt = np.linalg.svd(BC.M_u(m, l, u))
        out[l] = [(float(S[s]), U[:, s], Vt[s]) for s in range(min(k, len(S)))]
    return out


def random_components(m, us, k, rng, coef=None):
    """k rank-1 components per layer from random orthonormal bases (a_s, b_s) with their share c_s = a_s^T M_u b_s;
    coef = {l: [c_s]}: those coefficients instead (a random perturbation with a given spectrum: "matched")."""
    out = {}
    F = m.F
    for l, u in us.items():
        M = BC.M_u(m, l, u)
        Qa, _ = np.linalg.qr(rng.standard_normal((F, F)))
        Qb, _ = np.linalg.qr(rng.standard_normal((F, F)))
        out[l] = [(float(Qa[:, s] @ M @ Qb[:, s]) if coef is None else float(coef[l][s]), Qa[:, s], Qb[:, s])
                  for s in range(min(k, F))]
    return out


def hooks(m, u, comps):
    """forward hooks removing the components {l: [(c, a, b)]} of the FFN writes along u (Q16 integers)."""
    u = np.asarray(u, np.float64)
    w = u / (u @ u)
    hk = {}
    for l, cs in comps.items():
        if not cs:
            continue
        c = np.array([x[0] for x in cs])
        A = np.stack([x[1] for x in cs], axis=1)            # (F, k)
        Bm = np.stack([x[2] for x in cs], axis=1)

        def fn(ll, L, c=c, A=A, Bm=Bm):
            a, b = m.code_values(L)
            s = m.sqd * ((a @ A) * (b @ Bm)) @ c             # (T,): the removed part of u . y
            return np.rint(-s[:, None] * w[None, :] * 65536.0).astype(np.int64)
        hk[l] = fn
    return hk


def sharing(m, us_list, code_means):
    """Per layer: how much the targets' top singular pairs share (mean |cos| between different targets' a_0, and
    b_0) and how they align with the mean code (cos(a_0, mean a^), the pair's sign fixed so that it is >= 0): a top
    pair along the mean code reads what every token has (a bias-like channel)."""
    out = []
    n = len(us_list)
    for l in range(m.NL):
        ma, mb = code_means[l]
        A, B = [], []
        for u in us_list:
            U, _, Vt = np.linalg.svd(BC.M_u(m, l, u))
            sg = 1.0 if U[:, 0] @ ma >= 0 else -1.0
            A.append(U[:, 0] * sg)
            B.append(Vt[0] * sg)
        A, B = np.array(A), np.array(B)

        def off(c):
            c = np.abs(c)
            return float((c.sum() - np.trace(c)) / max(n * n - n, 1))
        out.append({"layer": l, "a_cos_across": off(A @ A.T), "b_cos_across": off(B @ B.T),
                    "a_cos_mean_code": [round(float(x), 3) for x in A @ ma / max(np.linalg.norm(ma), 1e-12)],
                    "b_cos_mean_code": [round(float(x), 3) for x in B @ mb / max(np.linalg.norm(mb), 1e-12)],
                    "mean_code_norm": [float(np.linalg.norm(ma)), float(np.linalg.norm(mb))]})
    return out


def log_softmax(lg):
    z = np.asarray(lg, np.float64) / 65536.0
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def last_lp(m, ids, hk=None):
    lg, _, _ = m.forward(ids, hooks=hk, rows=[len(ids) - 1])
    return log_softmax(lg[0])


def score(lp, v):
    return float(lp[v]), int((lp > lp[v]).sum())


def kl(p_lp, q_lp):
    p = np.exp(p_lp)
    return float((p * (p_lp - q_lp)).sum())


def run(m, out_dir, facts=FACTS, controls=CONTROLS, ks=KS, seeds=SEEDS, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctrl = []
    for p in controls:
        ids = m.encode(p)
        lp = last_lp(m, ids)
        ctrl.append({"prompt": p, "ids": ids, "lp": lp, "top": int(np.argmax(lp))})
    results = []
    code_sum = [[0.0, 0.0] for _ in range(m.NL)]
    n_codes = 0
    for prompt, target, alt in facts:
        v = m.token_id(target)
        ids = m.encode(prompt)
        alt_ids = m.encode(alt)
        alt_base = score(last_lp(m, alt_ids), v)
        u = m.logit_direction(v)
        us = {l: u for l in range(m.NL)}
        base = last_lp(m, ids)
        b_lp, b_rank = score(base, v)
        r = {"prompt": prompt, "target": target, "id": v, "alt": alt,
             "base": {"lp": b_lp, "rank": b_rank, "top": m.piece(int(np.argmax(base))), "alt_lp": alt_base[0],
                      "alt_rank": alt_base[1]},
             "all_layers": {}, "per_layer": [], "weights": [], "exact": []}
        log(f"{prompt!r} -> {target!r}: base lp {b_lp:.3f} rank {b_rank} (top {r['base']['top']!r}); "
            f"alt {alt!r}: lp {alt_base[0]:.3f} rank {alt_base[1]}")

        def measure(comps):
            lp = last_lp(m, ids, hooks(m, u, comps))
            a, rk = score(lp, v)
            return {"lp": a, "d_lp": a - b_lp, "rank": rk, "top": m.piece(int(np.argmax(lp)))}

        def measure_alt(comps):
            a, rk = score(last_lp(m, alt_ids, hooks(m, u, comps)), v)
            return {"lp": a, "d_lp": a - alt_base[0], "rank": rk}

        def controls_under(comps):
            hk = hooks(m, u, comps)
            out = []
            for c in ctrl:
                lp = last_lp(m, c["ids"], hk)
                out.append({"d_lp_top": float(lp[c["top"]] - c["lp"][c["top"]]), "kl": kl(c["lp"], lp),
                            "d_lp_target": float(lp[v] - c["lp"][v]), "top_kept": bool(np.argmax(lp) == c["top"])})
            return out

        for k in list(ks) + [m.F]:
            top = top_components(m, us, k)
            e = {"top": measure(top), "alt": measure_alt(top)}
            if k < m.F:
                rs = [measure(random_components(m, us, k, np.random.default_rng(1000 * k + s))) for s in range(seeds)]
                e["random"] = rs
                e["random_mean_d_lp"] = float(np.mean([x["d_lp"] for x in rs]))
                coef = {l: [c for c, _, _ in top[l]] for l in us}
                ms = [measure(random_components(m, us, k, np.random.default_rng(7000 + 1000 * k + s), coef))
                      for s in range(seeds)]
                e["matched"] = ms
                e["matched_mean_d_lp"] = float(np.mean([x["d_lp"] for x in ms]))
                # the share of M_u's energy the top pairs hold (mean over layers)
                e["energy_top"] = float(np.mean([sum(c ** 2 for c, _, _ in top[l]) /
                                                 np.linalg.norm(BC.M_u(m, l, u)) ** 2 for l in us]))
            cu = controls_under(top)
            e["controls"] = cu
            e["controls_mean_d_lp_top"] = float(np.mean([x["d_lp_top"] for x in cu]))
            e["controls_mean_kl"] = float(np.mean([x["kl"] for x in cu]))
            r["all_layers"][str(k)] = e
            rm = e.get("random_mean_d_lp")
            log(f"  k={k:3d} all layers: top d_lp {e['top']['d_lp']:+.3f} (rank {e['top']['rank']})"
                + (f", random {rm:+.3f}, matched {e['matched_mean_d_lp']:+.3f}" if rm is not None else "")
                + f"; alt prompt {e['alt']['d_lp']:+.3f}"
                + f"; controls d_lp {e['controls_mean_d_lp_top']:+.3f} kl {e['controls_mean_kl']:.4f}")
        for l in range(m.NL):
            pl = measure(top_components(m, {l: u}, K_CROSS))
            pr = measure(random_components(m, {l: u}, K_CROSS, np.random.default_rng(l)))
            r["per_layer"].append({"layer": l, "k": K_CROSS, "top": pl, "random": pr})
        log(f"  per layer (top {K_CROSS}): " + " ".join(f"L{p['layer']}:{p['top']['d_lp']:+.2f}"
                                                       for p in r["per_layer"]))
        # the weight-based reading (no input) and the exact per-token attribution at the last position
        _, tapes, xf = m.forward(ids, keep=True, rows=[len(ids) - 1])
        for l in range(m.NL):
            a, b = m.code_values(tapes[l])
            code_sum[l][0] = code_sum[l][0] + a[1:].sum(axis=0)      # (without BOS)
            code_sum[l][1] = code_sum[l][1] + b[1:].sum(axis=0)
        n_codes += len(ids) - 1
        rms = float(np.sqrt(((xf[-1].astype(np.float64) / 65536.0) ** 2).sum() / m.D0))   # the final norm's rms
        for l in range(m.NL):
            w = BC.svd_pairs(m, l, u, top=2, n_labels=4)
            for kk in ("U", "S", "Vt"):
                w.pop(kk)
            w["sigma"] = w["sigma"][:8]
            r["weights"].append(w)
            a = BC.attribute(m, ids, l, u, tapes=tapes, top=5)
            a.pop("row_marginal")
            a.pop("col_marginal")
            a["logit"] = a["actual"] / rms            # ~ the layer's direct effect on the target's centered logit
            r["exact"].append(a)
        r["final_rms"] = rms
        r["u"] = u
        results.append(r)
    # the cross-fact matrix: fact i's top K_CROSS pairs (all layers) ablated, fact j's target on fact j's prompt
    n = len(results)
    cross = np.zeros((n, n))
    for i, ri in enumerate(results):
        hk = hooks(m, ri["u"], top_components(m, {l: ri["u"] for l in range(m.NL)}, K_CROSS))
        for j, rj in enumerate(results):
            if i == j:
                cross[i, j] = ri["all_layers"][str(K_CROSS)]["top"]["d_lp"]
            else:
                cross[i, j] = last_lp(m, m.encode(rj["prompt"]), hk)[rj["id"]] - rj["base"]["lp"]
    log("cross (row: ablated fact, column: measured fact), d lp:\n"
        + "\n".join(" ".join(f"{x:+6.2f}" for x in row) for row in cross))
    means = [(code_sum[l][0] / n_codes, code_sum[l][1] / n_codes) for l in range(m.NL)]
    share = sharing(m, [r["u"] for r in results], means)
    for r in results:
        r.pop("u")
    summary = summarize(results, ks, m.F)
    (out_dir / "validation.json").write_text(json.dumps({"results": results, "summary": summary,
                                                         "cross": cross.tolist(), "sharing": share,
                                                         "seconds": time.time() - t0}, indent=1))
    (out_dir / "summary.md").write_text(summary_md(summary, ks, m.F) + "\n" + cross_md(results, cross) + "\n"
                                        + sharing_md(share))
    return results, summary


def summarize(results, ks, F):
    rows = []
    for r in results:
        row = {"prompt": r["prompt"], "target": r["target"], "base_lp": r["base"]["lp"], "base_rank": r["base"]["rank"],
               "alt": r["alt"], "alt_base_lp": r["base"]["alt_lp"]}
        for k in list(ks) + [F]:
            e = r["all_layers"][str(k)]
            row[f"top{k}"] = e["top"]["d_lp"]
            row[f"rank{k}"] = e["top"]["rank"]
            row[f"alt{k}"] = e["alt"]["d_lp"]
            if "random_mean_d_lp" in e:
                row[f"rand{k}"] = e["random_mean_d_lp"]
                row[f"match{k}"] = e["matched_mean_d_lp"]
                row[f"energy{k}"] = e["energy_top"]
            row[f"ctrl{k}"] = e["controls_mean_d_lp_top"]
            row[f"ctrlkl{k}"] = e["controls_mean_kl"]
        pl = sorted(r["per_layer"], key=lambda p: p["top"]["d_lp"])
        row["best_layer"] = pl[0]["layer"]
        row["best_layer_d_lp"] = pl[0]["top"]["d_lp"]
        ex = r["exact"]
        row["ffn_logit"] = [round(a["logit"], 3) for a in ex]
        big = max(ex, key=lambda a: a["logit"])
        row["top_ffn_layer"] = big["layer"]
        row["top_ffn_top1_frac"] = big["svd_view"]["top1_frac"]
        row["top_ffn_abs_n50"] = big["concentration"]["abs_n50"]
        row["top_ffn_abs_n90"] = big["concentration"]["abs_n90"]
        row["top_ffn_net_n50"] = big["concentration"]["net_n50"]
        row["top_ffn_net_n90"] = big["concentration"]["net_n90"]
        rows.append(row)
    return rows


def summary_md(rows, ks, F):
    head = (["fact", "base lp (rank)"] + [f"k={k}: top / random / matched" for k in ks]
            + [f"k={F} (all of M_u)", f"alt prompt (k={K_CROSS})", f"controls (k={K_CROSS} / 16)",
               f"best layer (k={K_CROSS})"])
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [f"{r['prompt']} -> {r['target']!r}", f"{r['base_lp']:.2f} ({r['base_rank']})"]
        cells += [f"{r[f'top{k}']:+.2f} (r{r[f'rank{k}']}) / {r[f'rand{k}']:+.2f} / {r[f'match{k}']:+.2f}" for k in ks]
        cells.append(f"{r[f'top{F}']:+.2f} (r{r[f'rank{F}']})")
        cells.append(f"{r[f'alt{K_CROSS}']:+.2f}")
        cells.append(f"{r[f'ctrl{K_CROSS}']:+.3f} / {r['ctrl16']:+.3f}")
        cells.append(f"L{r['best_layer']} {r['best_layer_d_lp']:+.2f}")
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def cross_md(results, cross):
    names = [r["target"].strip() for r in results]
    out = [(f"Cross-fact (k={K_CROSS} per layer, all layers): row = the fact whose top pairs are ablated, column = "
            "the fact measured (d log p of its target on its prompt)"), "",
           "| ablated \\ measured | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for nm, row in zip(names, cross):
        out.append(f"| {nm} | " + " | ".join(f"{x:+.2f}" for x in row) + " |")
    return "\n".join(out) + "\n"


def sharing_md(share):
    out = [("Sharing of the top singular pair across the targets (mean |cos| between different targets' a_0 / b_0) "
            "and its alignment with the mean code (mean over targets of cos(a_0, mean a^), cos(b_0, mean b^))"), "",
           "| layer | a_0 across | b_0 across | a_0 . mean code | b_0 . mean code |", "|---|---|---|---|---|"]
    for s in share:
        out.append(f"| {s['layer']} | {s['a_cos_across']:.2f} | {s['b_cos_across']:.2f} | "
                   f"{np.mean(s['a_cos_mean_code']):.2f} | {np.mean(s['b_cos_mean_code']):.2f} |")
    return "\n".join(out) + "\n"
