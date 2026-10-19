"""Tables from mergelab/results/*.json (mean over seeds; accuracies in %, gains kept in %).

    uv run python -m mergelab.report [mergelab/results]
"""

import json
import sys
from pathlib import Path

import numpy as np

DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "mergelab/results")
KORDER = ["trit-f0", "trit-f0-slow", "trit-f5", "latent", "float"]


def load():
    by = {}
    for f in sorted(DIR.glob("*_s*.json")):
        if f.name.startswith(("extra_", "lmc_")):
            continue
        d = json.loads(f.read_text())
        by.setdefault(d["pair"], []).append(d)
    return by


def mean(xs):
    return float(np.mean(xs))


def gain(acc, probe, fork):
    return 100 * (acc - probe) / max(fork - probe, 1e-9)


def get(R, path):
    for p in path:
        R = R[p]
    return R


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f1(x):
    return f"{x:.1f}"


def main():
    by = load()
    for pair, runs in by.items():
        kinds = [k for k in KORDER if all(k in r["kinds"] for r in runs)]
        print(f"\n## pair {pair} ({len(runs)} seeds)\n")
        # references
        rows = []
        for k in kinds:
            Rs = [r["kinds"][k] for r in runs]
            m = lambda f: mean([f(R) for R in Rs]) * 100
            rows.append([k, f1(m(lambda R: R["probe_base"][0][0])), f1(m(lambda R: R["fork_A"][0])),
                         f1(m(lambda R: R["fork_A2"][0])), f1(m(lambda R: R["probe_base"][1][0])),
                         f1(m(lambda R: R["fork_B"][0])), f1(m(lambda R: R["joint"][0][0])),
                         f1(m(lambda R: R["joint"][1][0]))])
        print(table(rows, ["kind", "A: base probe", "fork A", "fork A'", "B: base probe", "fork B",
                           "joint A", "joint B"]))
        # merges: gain kept
        print()
        rows = []
        for k in kinds:
            Rs = [r["kinds"][k] for r in runs]
            for key in Rs[0]["merges"]:
                if "reencode" in key:
                    continue
                gA = mean([gain(R["merges"][key]["A"][0], R["probe_base"][0][0], R["fork_A"][0]) for R in Rs])
                gB = mean([gain(R["merges"][key]["B"][0], R["probe_base"][1][0], R["fork_B"][0]) for R in Rs])
                gAA = mean([gain(R["merges"][key]["AA2"][0], R["probe_base"][0][0], R["fork_A"][0]) for R in Rs])
                pr = ""
                if "probeA" in Rs[0]["merges"][key]:
                    pA = mean([gain(R["merges"][key]["probeA"][0], R["probe_base"][0][0], R["fork_A"][0]) for R in Rs])
                    pB = mean([gain(R["merges"][key]["probeB"][0], R["probe_base"][1][0], R["fork_B"][0]) for R in Rs])
                    pr = f"{pA:.0f} / {pB:.0f}"
                rows.append([k, key, f"{gA:.0f} / {gB:.0f}", f"{gAA:.0f}", pr])
            key = [x for x in Rs[0]["merges"] if "reencode" in x]
            for kk in key:
                g = mean([gain(R["merges"][kk]["A"][0], R["probe_base"][0][0], R["fork_A"][0]) for R in Rs])
                rows.append([k, kk, f"{g:.0f} / -", "", ""])
        print(table(rows, ["kind", "space/method", "gain kept A / B (%)", "A+A' merge, kept on A (%)",
                           "re-probed merge A / B (%)"]))
        # stats
        print()
        rows = []
        for k in kinds:
            Rs = [r["kinds"][k] for r in runs]
            for sp in Rs[0]["stats"]:
                S = [R["stats"][sp] for R in Rs]
                keys = S[0].keys()
                rows.append([k, sp, ", ".join(f"{q}={mean([s[q] for s in S]):.3g}" for q in keys)])
        print(table(rows, ["kind", "space", "task-vector statistics"]))
        # paths
        print()
        rows = []
        for k in kinds:
            Rs = [r["kinds"][k] for r in runs]
            for pk in Rs[0]["paths"]:
                P = [R["paths"][pk] for R in Rs]
                q = [mean([p[i]["q_x"][0] for p in P]) * 100 for i in range(len(P[0]))]
                qy = [mean([p[i]["q_y"][0] for p in P]) * 100 for i in range(len(P[0]))]
                line = " ".join(f"{a:.0f}" for a in q) + " ; " + " ".join(f"{a:.0f}" for a in qy)
                if "c_x" in P[0][0]:
                    c = [mean([p[i]["c_x"][0] for p in P]) * 100 for i in range(len(P[0]))]
                    cy = [mean([p[i]["c_y"][0] for p in P]) * 100 for i in range(len(P[0]))]
                    line += " || continuous: " + " ".join(f"{a:.0f}" for a in c) + " ; " + " ".join(f"{a:.0f}" for a in cy)
                rows.append([k, pk, line])
        print(table(rows, ["kind", "path", "acc x-task t=0..1 ; y-task t=0..1"]))
        # partial
        print()
        rows = []
        for k in kinds:
            Rs = [r["kinds"][k] for r in runs]
            pb = lambda R: R["probe_base"][0][0]
            for name in ("partial_A", "partial_A_trits"):
                if name not in Rs[0]:
                    continue
                for i, e in enumerate(Rs[0][name]):
                    gm = mean([gain(R[name][i]["mask"][0], pb(R), R["fork_A"][0]) for R in Rs])
                    gs = (mean([gain(R[name][i]["scale"][0], pb(R), R["fork_A"][0]) for R in Rs])
                          if "scale" in e else float("nan"))
                    rows.append([k, name, e["p"], f"{gm:.0f}", f"{gs:.0f}"])
            if "consensus_A" in Rs[0]:
                g = mean([gain(R["consensus_A"][0], pb(R), R["fork_A"][0]) for R in Rs])
                rows.append([k, "consensus A∩A'", "", f"{g:.0f}", ""])
        print(table(rows, ["kind", "what", "p", "random-mask gain kept (%)", "scaled-delta gain kept (%)"]))
        # permutations
        print()
        rows = []
        for k in kinds:
            Rs = [r["kinds"][k] for r in runs]
            P = [R["perm"] for R in Rs]
            idsh = mean([p["shared_base_identity_frac"][0] for p in P]), mean([p["shared_base_identity_frac"][1] for p in P])
            idse = mean([p["sep_base_identity_frac"][0] for p in P]), mean([p["sep_base_identity_frac"][1] for p in P])
            cells = [k, f"{idsh[0]:.2f}/{idsh[1]:.2f}", f"{idse[0]:.2f}/{idse[1]:.2f}"]
            for al in ("unaligned", "aligned"):
                for m in ("avg", "task"):
                    gA = mean([gain(R["perm"][al][m]["A"][0], R["probe_base"][0][0], R["fork_A"][0]) for R in Rs])
                    gB = mean([gain(R["perm"][al][m]["B"][0], R["probe_base"][1][0], R["fork_B2"][0]) for R in Rs])
                    cells.append(f"{gA:.0f} / {gB:.0f}")
            rows.append(cells)
        print(table(rows, ["kind", "A vs B identity (L1/L2)", "base vs base2 identity", "sep. bases avg",
                           "sep. task", "aligned avg", "aligned task"]))
        # paths with fresh probes
        print()
        rows = []
        for k in kinds:
            Rs = [r["kinds"][k] for r in runs]
            for pk in Rs[0]["paths"]:
                P = [R["paths"][pk] for R in Rs]
                idx = [i for i, e in enumerate(P[0]) if "p_x" in e]
                cells = []
                for q in ("p_x", "p_y", "cp_x"):
                    if q in P[0][idx[0]]:
                        cells.append(q + ": " + " ".join(f"{mean([p[i][q][0] for p in P]) * 100:.0f}" for i in idx))
                rows.append([k, pk, "; ".join(cells)])
        print(table(rows, ["kind", "path", "re-probed acc at t = 0, .2, .5, .8, 1"]))


def extra():
    files = sorted(DIR.glob("extra_*.json"))
    groups = {}
    for f in files:
        d = json.loads(f.read_text())
        groups.setdefault(f.name.rsplit("_s", 1)[0], []).append(d)
    for g, runs in groups.items():
        print(f"\n## {g} ({len(runs)} seeds)\n")
        rows = []
        for k in KORDER:
            if not all(k in r["kinds"] for r in runs):
                continue
            Ks = [r["kinds"][k] for r in runs]
            for st in Ks[0]["steps"]:
                Rs = [K["steps"][st] for K in Ks]
                pr = [K["probe"] for K in Ks]
                fa = mean([R["fork"][0] for R in Rs]) * 100
                fb = mean([R["fork"][1] for R in Rs]) * 100
                row0 = [k, st, f"{fa:.1f} / {fb:.1f}",
                        f"{mean([R['code_moved'][0] for R in Rs]) * 100:.0f}% / {mean([R['code_moved'][2] for R in Rs]) * 100:.0f}%",
                        f"{mean([R['eff_rel_norm'][0] for R in Rs]):.2f}"]
                for mk in Rs[0]["merges"]:
                    gA = mean([gain(R["merges"][mk]["A"], p[0], R["fork"][0]) for R, p in zip(Rs, pr)])
                    gB = mean([gain(R["merges"][mk]["B"], p[1], R["fork"][1]) for R, p in zip(Rs, pr)])
                    qA = mean([gain(R["merges"][mk]["probeA"], p[0], R["fork"][0]) for R, p in zip(Rs, pr)])
                    qB = mean([gain(R["merges"][mk]["probeB"], p[1], R["fork"][1]) for R, p in zip(Rs, pr)])
                    nA = mean([gain(R["merges"][mk]["A_with_null"], p[0], R["fork"][0]) for R, p in zip(Rs, pr)])
                    rows.append(row0 + [mk, f"{gA:.0f} / {gB:.0f}", f"{qA:.0f} / {qB:.0f}", f"{nA:.0f}"])
        print(table(rows, ["kind", "fork steps", "fork acc A / B", "codes moved A / null", "|dW|/|W| A",
                           "merge", "gain kept A / B", "re-probed A / B", "A merged with null fork"]))


def lmc():
    runs = [json.loads(f.read_text()) for f in sorted(DIR.glob("lmc_*.json"))]
    if not runs:
        return
    print(f"\n## lmc ({len(runs)} seeds), frozen heads, accuracy at t = 0, 0.1, ..., 1\n")
    rows = []
    for k in runs[0]["kinds"]:
        for key in runs[0]["kinds"][k]:
            if key == "probe":
                continue
            arr = np.array([r["kinds"][k][key] for r in runs]).mean(0) * 100
            cell = "A: " + " ".join(f"{a:.0f}" for a in arr[:, 1])
            if key.endswith("AB"):
                cell += "; B: " + " ".join(f"{a:.0f}" for a in arr[:, 2])
            rows.append([k, key, cell])
        pr = np.mean([r["kinds"][k]["probe"] for r in runs], 0) * 100
        rows.append([k, "base body + frozen heads", f"A {pr[0]:.1f}, B {pr[1]:.1f}"])
    print(table(rows, ["kind", "path", "accuracy"]))


if __name__ == "__main__":
    main()
    extra()
    lmc()
