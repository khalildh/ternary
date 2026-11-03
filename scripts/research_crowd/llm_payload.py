"""The LLM crowd's payload sizes (docs/crowd_training.md "Training the LLM": payloads): a round's state and a job's
result, raw and compressed, and the result as a delta from the round's state (what a worker uploads; the next round's
delta is what a returning worker downloads).

    uv run python scripts/research_crowd/llm_payload.py ROUND_STATE RESULT_STATE [--json OUT.json]

Per file group (masters, row scales, momentum, rule states, trit E's accumulators, gains, other): bytes raw, the files
that change, the entries that change, and compressed sizes (gzip -6; zstd -3 and -19 through the zstd CLI) of the raw
files and of the deltas (result - round, wrapping in the file's integer type; int16 deltas also with their two byte
planes split, which zstd likes). Python: numpy and the compressors (tern has neither).
"""

import argparse
import json
import subprocess
import zlib
from pathlib import Path

import numpy as np


def group(name):
    if name.endswith(".m.npy"):
        return "momentum"
    if name.endswith((".r2hi.npy", ".r2lo.npy", ".ct.npy", ".tst.npy", ".tr2hi.npy", ".tr2lo.npy", ".tset.txt")):
        return "rule states"
    if name.endswith(".e.npy"):
        return "row scales"
    if name == "E.tacc.npy":
        return "E accumulators"
    if name == "E.npy":
        return "E (trits)"
    if name.endswith((".ga.npy", ".gm.npy")) or name == "gf.npy":
        return "gains"
    if name.endswith(".npy") and name not in ("groups.npy", "lora.npy"):
        return "masters"
    return "other"


def zstd(b, level):
    return len(subprocess.run(["zstd", f"-{level}", "-T2", "-c", "-q"], input=b, capture_output=True,
                              check=True).stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("round")
    ap.add_argument("result")
    ap.add_argument("--json")
    a = ap.parse_args()
    R, X = Path(a.round), Path(a.result)
    names = sorted(p.name for p in X.iterdir() if p.is_file())
    G = {}
    deltas = []
    for n in names:
        g = G.setdefault(group(n), dict(files=0, changed_files=0, bytes=0, entries=0, changed=0, raw_gz=0,
                                        delta_gz=0, delta_zstd3=0, delta_split_zstd3=0))
        xb = (X / n).read_bytes()
        rb = (R / n).read_bytes() if (R / n).exists() else b""
        g["files"] += 1
        g["bytes"] += len(xb)
        g["raw_gz"] += len(zlib.compress(xb, 6))
        if xb == rb:
            continue
        g["changed_files"] += 1
        if not n.endswith(".npy"):
            g["delta_gz"] += len(zlib.compress(xb, 6))
            continue
        x, r = np.load(X / n), np.load(R / n)
        d = (x.astype(np.int64) - r.astype(np.int64)).astype(x.dtype)      # wraps in the file's type
        g["entries"] += d.size
        g["changed"] += int(np.count_nonzero(d))
        db = d.tobytes()
        deltas.append(db if d.dtype != np.int16 else d.view(np.uint8).reshape(-1, 2).T.tobytes())
        g["delta_gz"] += len(zlib.compress(db, 6))
        g["delta_zstd3"] += zstd(db, 3)
        if d.dtype == np.int16:
            g["delta_split_zstd3"] += zstd(d.view(np.uint8).reshape(-1, 2).T.tobytes(), 3)
        else:
            g["delta_split_zstd3"] += zstd(db, 3)
    tot = {k: sum(g[k] for g in G.values()) for k in next(iter(G.values()))}
    allb = b"".join(deltas)
    tot["delta_split_zstd19_all"] = zstd(allb, 19)
    out = dict(groups=G, total=tot)
    w = max(len(k) for k in G)
    print(f"{'group':{w}} {'MB':>8} {'files':>6} {'chg':>5} {'entries chg %':>13} {'raw gz':>8} {'delta gz':>9} "
          f"{'zstd3':>8} {'split zstd3':>11}")
    for k, g in sorted(G.items(), key=lambda kv: -kv[1]["bytes"]):
        pct = 100 * g["changed"] / g["entries"] if g["entries"] else 0
        print(f"{k:{w}} {g['bytes'] / 1e6:8.1f} {g['files']:6} {g['changed_files']:5} {pct:13.2f} {g['raw_gz'] / 1e6:8.1f} "
              f"{g['delta_gz'] / 1e6:9.1f} {g['delta_zstd3'] / 1e6:8.1f} {g['delta_split_zstd3'] / 1e6:11.1f}")
    print(f"total MB {tot['bytes'] / 1e6:.1f}; raw gz {tot['raw_gz'] / 1e6:.1f}; delta gz {tot['delta_gz'] / 1e6:.1f}; "
          f"delta zstd-3 {tot['delta_zstd3'] / 1e6:.1f}; split zstd-3 {tot['delta_split_zstd3'] / 1e6:.1f}; "
          f"split zstd-19 {tot['delta_split_zstd19_all'] / 1e6:.1f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
