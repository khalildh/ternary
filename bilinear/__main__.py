"""The bilinear FFN tool (docs/bilinear.md). numpy on the CPU, the checkpoint read-only.

    uv run python -m bilinear weights CKPT --token " Paris" [--layers 6,8] [--top 4] [--sae D.npz --feature 12]
    uv run python -m bilinear attrib CKPT --prompt "The capital of France is" --token " Paris" --layer 8 [--pos -1]
    uv run python -m bilinear global CKPT [--layers 0,6]
    uv run python -m bilinear validate CKPT --out runs/bilinear
    uv run python -m bilinear atlas CKPT [--tokens 300 | --ids 1,2] [--layers 0,11] [--out runs/bilinear/atlas]
    uv run python -m bilinear word " Paris" [--atlas runs/bilinear/atlas]
    uv run python -m bilinear concepts CKPT [--tc a.npz,b.npz] [--out runs/bilinear/concepts]
    uv run python -m bilinear sparsity CKPT [--eval 32] [--runs weak:0.5,extreme:0.99] [--export 0.5]

Every command takes --json PATH (the full result). The direction u: a token's centered logit direction (--token;
--raw: uncentered), or an SAE / transcoder decoder row of chat/dictionaries.py (--sae PATH --feature I).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ternary.paths import RUNS

from . import core as BC


def layers_arg(s, n):
    return list(range(n)) if not s else [int(x) for x in s.split(",")]


def direction(m, a):
    if a.sae:
        from chat.dictionaries import Dictionary
        d = Dictionary.load(a.sae)
        W = getattr(d, "W_dec", None)
        if W is None or np.asarray(W).shape[-1] != m.D:
            raise SystemExit(f"{a.sae}: no residual-space decoder rows (d_out != {m.D})")
        return np.asarray(W[a.feature], np.float64), f"{a.sae}#{a.feature}"
    if a.token is None:
        raise SystemExit("give --token or --sae/--feature")
    v = m.token_id(a.token)
    return m.logit_direction(v, center=not a.raw), f"logit {m.piece(v)!r} ({v})" + (" raw" if a.raw else "")


def fmt_tokens(ts):
    return " ".join(f"{t['piece']!r}" for t in ts)


def cmd_weights(m, a):
    u, name = direction(m, a)
    res = BC.weight_analysis(m, u, layers_arg(a.layers, m.NL), a.top, a.labels)
    print(f"direction: {name}; |u| {np.linalg.norm(u):.4f}; max_push = sigma sqrt(D0) (|u . y| for unit codes)")
    print(f"{'layer':>5} {'fro':>9} {'sigma1':>9} {'max_push':>9} {'effrank':>7} {'top1E':>6} {'top4E':>6}")
    for r in res:
        st = r["stats"]
        print(f"{r['layer']:>5} {r['fro']:9.4f} {r['sigma1']:9.4f} {r['max_push']:9.3f} {st['eff_rank']:7.1f} "
              f"{st['energy_top'].get('1', 1):6.3f} {st['energy_top'].get('4', 1):6.3f}")
    for r in res:
        for p in r["pairs"]:
            print(f"L{r['layer']} s{p['s']} sigma {p['sigma']:.4f}\n"
                  f"   a+: {fmt_tokens(p['a_tokens']['+'])}   a-: {fmt_tokens(p['a_tokens']['-'])}\n"
                  f"   b+: {fmt_tokens(p['b_tokens']['+'])}   b-: {fmt_tokens(p['b_tokens']['-'])}")
    return {"direction": name, "layers": res}


def cmd_attrib(m, a):
    u, name = direction(m, a)
    ids = [int(x) for x in a.ids.split(",")] if a.ids else m.encode(a.prompt)
    r = BC.attribute(m, ids, a.layer, u, a.pos, a.top)
    c = r["concentration"]
    print(f"direction: {name}; layer {a.layer} position {r['pos']} of {len(ids)}")
    print(f"u . y = {r['actual']:.6f} (actual, Q16 output) = {r['value']:.6f} (sum of the {m.F ** 2} pair "
          f"contributions, exact integers) + {r['rounding']:.2e} (output rounding): exact")
    print(f"pairs to 50% / 90% of sum |c|: {c['abs_n50']} / {c['abs_n90']}; of the net: {c['net_n50']} / "
          f"{c['net_n90']}; cancellation sum|c| / |net| = {c['cancel']:.2f}")
    print(f"{'i':>3} {'j':>3} {'value':>10} {'frac':>7} {'a_i':>7} {'b_j':>7}")
    for p in r["pairs"]:
        print(f"{p['i']:>3} {p['j']:>3} {p['value']:10.5f} {p['frac']:7.3f} {p['a_i']:7.3f} {p['b_j']:7.3f}")
    sv = r["svd_view"]
    print(f"weight-based view: sum over M_u's singular components {sv['total']:.6f}; top-1 {sv['top1_frac']:.3f}, "
          f"top-4 {sv['top4_frac']:.3f} of it; largest here: "
          + ", ".join(f"s{x['s']} {x['value']:+.4f}" for x in sv["components"][:6]))
    return {"direction": name, "ids": ids, **r}


def cmd_global(m, a):
    rb = BC.random_baseline(m.D, m.F)
    out = []
    print(f"{'layer':>5} {'mode':>6} {'eff_rank':>8} {'partic':>8} {'r50':>5} {'r90':>5} {'r99':>5} "
          f"{'top1':>6} {'top16':>6} {'top64':>6}")
    for l in layers_arg(a.layers, m.NL):
        g = BC.global_structure(m, l)
        out.append(g)
        for mode in ("mode_d", "mode_a", "mode_b"):
            s = g[mode]
            e = s["energy_top"]
            print(f"{l:>5} {mode[5:]:>6} {s['eff_rank']:8.1f} {s['participation']:8.1f} {s['rank50']:5d} "
                  f"{s['rank90']:5d} {s['rank99']:5d} {e.get('1', 1):6.3f} {e.get('16', 1):6.3f} {e.get('64', 1):6.3f}")
    for mode in ("mode_d", "mode_a"):
        s = rb[mode]
        print(f"random {mode[5:]:>5} {s['eff_rank']:8.1f} {s['participation']:8.1f} {s['rank50']:5d} {s['rank90']:5d}"
              f" {s['rank99']:5d}")
    return {"layers": out, "random": rb}


def cmd_validate(m, a):
    from . import validate as V
    _, summary = V.run(m, a.out)
    print(V.summary_md(summary, V.KS, m.F))
    return {"summary": summary}


def atlas_ids(m, a):
    """--ids, else --tokens N: the GROUPS' tokens plus N random ones (seeded), else every token."""
    from . import atlas as AT
    if a.ids:
        return np.array(sorted({int(x) for x in a.ids.split(",")}))
    if not a.tokens:
        return None
    rng = np.random.default_rng(0)
    g = {i for ids in (AT.group_ids(m.tok).values() if m.tok is not None else []) for i in ids}
    return np.array(sorted(g | set(rng.choice(m.cfg.V, a.tokens, replace=False).tolist())))


def cmd_atlas(m, a):
    from . import atlas as AT
    ids = atlas_ids(m, a)
    secs = AT.build(m, a.out, ids, layers_arg(a.layers, m.NL) if a.layers else None,
                    AT.sample_windows(m.cfg.V, n=a.windows, T=a.window_len), ckpt=a.ckpt)
    at = AT.Atlas(a.out)
    n, L = len(at.ids), len(at.layers)
    est = json.loads((Path(a.out) / "build.json").read_text())["full_estimate_seconds"]
    print(f"atlas: {n} tokens x {L} layers in {secs:.1f}s; a full atlas ({m.cfg.V} x {m.NL}) would take "
          f"~{est / 60:.1f} min at this rate")
    pieces = [m.piece(i) for i in at.ids]
    U = AT.directions(m, at.ids)
    summ = AT.summarize(at, pieces, U, AT.group_ids(m.tok) if m.tok is not None else None)
    summ["seconds"] = secs
    summ["full_estimate_seconds"] = est
    (Path(a.out) / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    for k, v in summ["by_kind"].items():
        print(f"{k:>10} n {v['n']:6d} push {v['push_total']:8.2f} com L{v['com_layer']:.1f} channel(last) "
              f"{v['channel_share'][-1]:.3f}")
    for g, v in summ.get("groups", {}).items():
        best = max(v["per_layer"], key=lambda x: x["within"] - x["random"])
        print(f"group {g:>10} n {v['n']:3d} u_cos {v.get('u_cos_within', 0):.3f} best L{best['layer']} within "
              f"{best['within']:.3f} random {best['random']:.3f} nn10 {best['nn10_in_group']:.2f}")
    return {"seconds": secs, "full_estimate_seconds": est}


def cmd_word(a):
    from . import atlas as AT
    r = AT.word(a.atlas, a.token, a.ckpt, n=a.n, labels=not a.no_labels)
    print(f"{r['piece']!r} ({r['id']}): count {r['count']}, |u| {r['u_norm']:.3f}; layer profile "
          + " ".join(f"L{L['layer']}:{p:.2f}" for L, p in zip(r["layers"], r["profile"])))
    for L in r["layers"]:
        print(f"L{L['layer']}: push {L['push']:.2f} (channel out: {L['push_projected']:.2f}, channel share "
              f"{L['channel_share']:.3f}, mean write {L['mean_write']:+.3f})")
        for k, p in enumerate(L["pairs"]):
            print(f"   s{k} {p['sigma']:.3f} a+ {p['a+'][:4]} a- {p['a-'][:4]} | b+ {p['b+'][:4]} b- {p['b-'][:4]}")
        print("   nn: " + ", ".join(f"{o['piece']!r} {o['sim']:.2f}" + (f"/{o['u_cos']:.2f}" if "u_cos" in o else "")
                                    for o in L["neighbors"]))
    return r


def cmd_concepts(m, a):
    from . import atlas as AT
    from . import concept as CO
    found = CO.find_dictionaries(a.root)
    for f in found:
        f["same_weights"] = bool(f["checkpoint"]) and CO.same_weights(f["checkpoint"], a.ckpt)
    print(f"{len(found)} dictionaries under {a.root}; trained on this checkpoint's weights: "
          f"{sum(f['same_weights'] for f in found)}")
    for ck in sorted({str(f["checkpoint"]) for f in found}):
        print(f"  checkpoint {ck}: {sum(str(f['checkpoint']) == ck for f in found)}")
    res = {"found": found, "maps": []}
    paths = a.tc.split(",") if a.tc else [f["path"] for f in found if f["same_weights"] and f["kind"] == "mlp"]
    wins = AT.sample_windows(m.cfg.V, n=a.windows, T=a.window_len)
    for p in paths:
        print(p)
        res["maps"].append(CO.concept_map(m, p, wins, a.out, n_show=a.show))
    return res


def cmd_sparsity(m, a):
    from . import sparsity as BS
    runs = BS.DEFAULT_RUNS if not a.runs else tuple((r.split(":")[0], float(r.split(":")[1])) for r in a.runs.split(","))
    res, cal = BS.run(m, a.data, a.cal, a.eval, a.T, runs, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sparsity.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "sparsity.md").write_text(BS.summary_md(res))
    for q in a.export:
        p = out / f"thr_weak_q{q}.npy"
        BS.export_thresholds(cal, q, p)
        print(f"thresholds (weak, q {q}): {p}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bilinear", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("word")
    w.add_argument("token")
    w.add_argument("--atlas", default=str(RUNS / "bilinear/atlas"))
    w.add_argument("--ckpt", help="for labels (default: the atlas's checkpoint)")
    w.add_argument("--n", type=int, default=6)
    w.add_argument("--no-labels", action="store_true")
    w.add_argument("--json")
    for name in ("weights", "attrib", "global", "validate", "atlas", "concepts", "sparsity"):
        p = sub.add_parser(name)
        p.add_argument("ckpt")
        p.add_argument("--json")
        if name in ("weights", "attrib"):
            p.add_argument("--token")
            p.add_argument("--raw", action="store_true", help="the uncentered logit direction")
            p.add_argument("--sae")
            p.add_argument("--feature", type=int, default=0)
        if name in ("atlas", "concepts"):
            p.add_argument("--windows", type=int, default=8, help="text windows for the code statistics / usage")
            p.add_argument("--window-len", type=int, default=128)
        if name == "atlas":
            p.add_argument("--out", default=str(RUNS / "bilinear/atlas"))
            p.add_argument("--tokens", type=int, default=0, help="a subset: the groups' tokens + N random")
            p.add_argument("--ids")
        if name == "concepts":
            p.add_argument("--out", default=str(RUNS / "bilinear/concepts"))
            p.add_argument("--root", default=str(RUNS))
            p.add_argument("--tc", help="dictionary .npz files (default: the found ones of this checkpoint)")
            p.add_argument("--show", type=int, default=6)
        if name in ("weights", "global", "atlas"):
            p.add_argument("--layers")
        if name == "weights":
            p.add_argument("--top", type=int, default=3)
            p.add_argument("--labels", type=int, default=5)
        if name == "attrib":
            p.add_argument("--prompt")
            p.add_argument("--ids")
            p.add_argument("--layer", type=int, required=True)
            p.add_argument("--pos", type=int, default=-1)
            p.add_argument("--top", type=int, default=12)
        if name == "validate":
            p.add_argument("--out", default=str(RUNS / "bilinear"))
        if name == "sparsity":
            p.add_argument("--out", default=str(RUNS / "bilinear/sparsity"))
            p.add_argument("--data", default="data/mix/valid.bin", help="a uint16 token file")
            p.add_argument("--cal", type=int, default=4, help="calibration windows")
            p.add_argument("--eval", type=int, default=32, help="held-out windows")
            p.add_argument("--T", type=int, default=256, help="window length")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--runs", help="MODE:Q,... (modes weak / extreme / topk / code; Q of 0.5 0.75 0.9 0.95 "
                                          "0.99; default: the standard sweep)")
            p.add_argument("--export", type=float, action="append", default=[],
                           help="write the weak-mode thresholds of this quantile (int64 (NL, F^2) .npy)")
    a = ap.parse_args(argv)
    if a.cmd == "word":
        res = cmd_word(a)
    else:
        m = BC.Model.load(a.ckpt)
        res = {"weights": cmd_weights, "attrib": cmd_attrib, "global": cmd_global, "validate": cmd_validate,
               "atlas": cmd_atlas, "concepts": cmd_concepts, "sparsity": cmd_sparsity}[a.cmd](m, a)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
