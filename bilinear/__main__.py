"""The bilinear FFN tool (docs/bilinear.md). numpy on the CPU, the checkpoint read-only.

    uv run python -m bilinear weights CKPT --token " Paris" [--layers 6,8] [--top 4] [--sae D.npz --feature 12]
    uv run python -m bilinear attrib CKPT --prompt "The capital of France is" --token " Paris" --layer 8 [--pos -1]
    uv run python -m bilinear global CKPT [--layers 0,6]
    uv run python -m bilinear validate CKPT --out runs/bilinear

Every command takes --json PATH (the full result). The direction u: a token's centered logit direction (--token;
--raw: uncentered), or an SAE / transcoder decoder row of chat/dictionaries.py (--sae PATH --feature I).
"""

import argparse
import json
import sys

import numpy as np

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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bilinear", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("weights", "attrib", "global", "validate"):
        p = sub.add_parser(name)
        p.add_argument("ckpt")
        p.add_argument("--json")
        if name in ("weights", "attrib"):
            p.add_argument("--token")
            p.add_argument("--raw", action="store_true", help="the uncentered logit direction")
            p.add_argument("--sae")
            p.add_argument("--feature", type=int, default=0)
        if name in ("weights", "global"):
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
            p.add_argument("--out", default="runs/bilinear")
    a = ap.parse_args(argv)
    m = BC.Model.load(a.ckpt)
    res = {"weights": cmd_weights, "attrib": cmd_attrib, "global": cmd_global, "validate": cmd_validate}[a.cmd](m, a)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
