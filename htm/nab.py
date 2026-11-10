"""HTM detectors on NAB, the Numenta Anomaly Benchmark (58 real and artificial streams, 116 labeled
anomaly windows), scored the NAB way.

Data: github.com/numenta/NAB `data/` and `labels/combined_windows.json` (9.6 MB) in data/nab/.
Every stream gets a fresh HTM (htm/core.py) learning online from its first row, the scalar encoder
over the stream's [min, max] padded by 20% (NAB's numenta detector does the same; it also encodes
the time of day, which this one doesn't). Scored by the anomaly likelihood or the raw anomaly.

The scorer is a reimplementation of NAB's (nab/sweeper.py), not the official code: the first 15%
of each stream (at most 750 rows) is probationary and not scored; a detection inside a window
counts once, the first one, weighted by the scaled sigmoid of its position (earlier is worth
more); a detection outside windows costs A_FP times the sigmoid of its distance past the last
window; an undetected window costs A_FN. One threshold for the whole corpus, the one with the
best total; the score is normalized to 0 (no detections) .. 100 (every window at its start).
Profiles: standard (A_FP 0.11, A_FN 1), reward_low_FP (0.22, 1), reward_low_FN (0.11, 2).

    uv run python -m htm.nab --detectors htm-int-int htm-int-int/learn=emeans --seeds 0
"""

import argparse
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np

from ternary import paths

from .core import HTM, ScalarEncoder
from .run import parse_sp_options, split_detector

NAB = paths.DATA / "nab"
RUNS = paths.RUNS / "htm"
PROFILES = dict(standard=(1.0, 0.11, 1.0), reward_low_FP=(1.0, 0.22, 1.0), reward_low_FN=(1.0, 0.11, 2.0))


def load_stream(name):
    with open(NAB / "data" / name) as f:
        rows = list(csv.DictReader(f))
    ts = [datetime.fromisoformat(r["timestamp"]) for r in rows]
    return ts, np.array([float(r["value"]) for r in rows])


def window_rows(ts, windows):
    """[(first row, last row)] of each labeled window."""
    out = []
    for a, b in windows:
        a, b = datetime.fromisoformat(a), datetime.fromisoformat(b)
        idx = [i for i, t in enumerate(ts) if a <= t <= b]
        if idx:
            out.append((idx[0], idx[-1]))
    return out


def scaled_sigmoid(x):
    return -1.0 if x > 3.0 else 2.0 / (1.0 + math.exp(5.0 * x)) - 1.0


def point_weights(n, wins, a_tp, a_fp):
    """Per row: (window index or -1, its score if it is the window's first detection or a false
    positive, scored or not)."""
    probation = int(min(math.floor(0.15 * n), 0.15 * 5000))
    win_of = np.full(n, -1)
    val = np.zeros(n)
    max_tp = scaled_sigmoid(-1.0)
    prev = None
    wi = 0
    for i in range(n):
        while wi < len(wins) and wins[wi][1] < i:
            prev = wins[wi]
            wi += 1
        if wi < len(wins) and wins[wi][0] <= i <= wins[wi][1]:
            a, b = wins[wi]
            win_of[i] = wi
            val[i] = a_tp * scaled_sigmoid(-(b - i + 1) / (b - a + 1)) / max_tp
        else:
            u = -1.0 if prev is None else scaled_sigmoid(abs(prev[1] - i) / max(prev[1] - prev[0], 1))
            val[i] = a_fp * u
    return win_of, val, np.arange(n) >= probation


def nab_score(streams, profile="standard"):
    """streams: [(scores, windows)] -> (normalized score, threshold, tp, fp, fn) at the best
    corpus-wide threshold."""
    a_tp, a_fp, a_fn = PROFILES[profile]
    pts, n_win = [], 0
    for k, (score, wins) in enumerate(streams):
        win_of, val, scored = point_weights(len(score), wins, a_tp, a_fp)
        for i in np.flatnonzero(scored):
            w = -1 if win_of[i] < 0 else n_win + win_of[i]
            pts.append((score[i], w, val[i]))
        n_win += len(wins)
    pts.sort(key=lambda p: -p[0])
    seen = set()
    tp = fp = 0.0
    best = (-a_fn * n_win, math.inf, 0, 0)
    n_tp = n_fp = 0
    for j, (s, w, v) in enumerate(pts):
        if w < 0:
            fp += v
            n_fp += 1
        elif w not in seen:
            seen.add(w)
            tp += v
            n_tp += 1
        if j + 1 < len(pts) and pts[j + 1][0] == s:
            continue  # a threshold takes every point with the same score
        total = tp + fp - a_fn * (n_win - len(seen))
        if total > best[0]:
            best = (total, s, n_tp, n_fp)
    null, perfect = -a_fn * n_win, a_tp * n_win
    raw, thr, n_tp, n_fp = best
    return dict(score=100 * (raw - null) / (perfect - null), threshold=float(thr), tp=n_tp, fp=n_fp, fn=n_win - n_tp)


def run_stream(job):
    det, seed, name = job
    ts, x = load_stream(name)
    base, opts = split_detector(det)
    _, sp_mode, tm_mode = base.split("-")
    sp_kw = parse_sp_options(opts)
    if sp_kw.get("learn") == "emeans":
        sp_kw.setdefault("n_hint", len(x))
    lo, hi = float(x.min()), float(x.max())
    pad = 0.2 * (hi - lo) or 1.0
    h = HTM(sp_mode, tm_mode, seed=seed, sp_kw=sp_kw)
    h.enc = ScalarEncoder(lo=lo - pad, hi=hi + pad)
    raw, lik = np.zeros(len(x)), np.zeros(len(x))
    t0 = time.perf_counter()
    for t, v in enumerate(x):
        raw[t], lik[t] = h.step(float(v))
    return det, seed, name, raw, lik, time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detectors", nargs="+", default=["htm-int-int"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tag", default="nab")
    args = p.parse_args()
    labels = json.loads((NAB / "labels" / "combined_windows.json").read_text())
    names = sorted(labels)
    wins = {n: window_rows(load_stream(n)[0], labels[n]) for n in names}
    jobs = [(d, s, n) for d in args.detectors for s in args.seeds for n in names]
    jobs.sort(key=lambda j: -(NAB / "data" / j[2]).stat().st_size)  # longest first
    res = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for det, seed, name, raw, lik, secs in pool.map(run_stream, jobs):
            res[(det, seed, name)] = (raw, lik, secs)
    rows = []
    for det in args.detectors:
        for seed in args.seeds:
            secs = sum(res[(det, seed, n)][2] for n in names)
            for which, col in (("likelihood", 1), ("raw", 0)):
                streams = [(res[(det, seed, n)][col], wins[n]) for n in names]
                r = dict(detector=det, seed=seed, score_by=which, secs=secs)
                for prof in PROFILES:
                    r[prof] = nab_score(streams, prof)
                rows.append(r)
                print(f"{det:45s} seed {seed} {which:10s} " + "  ".join(f"{k} {v['score']:.1f}" for k, v in r.items()
                                                                     if k in PROFILES) + f"  ({secs:.0f} s)", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{args.tag}.json"
    out.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1, default=float))
    print(f"{len(jobs)} stream runs in {time.perf_counter() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
