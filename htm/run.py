"""HTM with float / integer / ternary synapses vs baselines on a time series with anomalies.

Every detector runs online from the first step (learning as it goes) on the series of
htm/series.py; scores before `burn_in` are not evaluated. Detectors:

  zscore        |x - rolling mean| / rolling std over the last 500 steps: values only, no context
  ae-float      the online self-training autoencoder of anomaly/online.py on windows of the last
  ae-latentfree 48 values (fp32, or ternary with an fp32 bottleneck): `self` policy
  htm-<sp>-<tm> HTM (htm/core.py), spatial pooler / temporal memory synapses float, int or
                ternary; scored by the raw anomaly and by the anomaly likelihood
  tern-<sp>-<tm> the same HTM run by examples/htm.tern (int / ternary only): the tern interpreter,
                or the native build with --compiled. Bit-identical scores to htm-<sp>-<tm>
                (htm/check_tern.py), so only worth running to time it or to use tern alone.

Metrics, after burn-in, per window of two motifs (an anomalous motif and the next one; a
normal window: two motifs of normal steps), a window scored by its maximum:
  auroc        anomaly windows vs normal windows
  recall@1%    anomaly windows above the threshold that flags 1% of normal *steps* (the steps
               right after the change excluded), per kind; `window_fp`: normal windows above it
  post-change  fraction of the 1000 normal steps after the change of regime above that
               threshold: the cost of adapting to a new normal

    uv run python -m htm.run                                  # all detectors, 3 seeds (~15 min on 4 cores)
    uv run python -m htm.run --detectors zscore htm-int-ternary --seeds 0 --steps 8000
    uv run python -m htm.run --detectors tern-ternary-ternary --compiled   # the detector in tern
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import HTM
from .series import KINDS, MOTIF, make_series

RUNS = Path(__file__).resolve().parent.parent / "runs" / "htm"
HTM_VARIANTS = ["htm-float-float", "htm-int-int", "htm-int-ternary", "htm-ternary-ternary"]
TERN_VARIANTS = ["tern-int-int", "tern-int-ternary", "tern-ternary-ternary"]
DETECTORS = ["zscore", "ae-float", "ae-latentfree"] + HTM_VARIANTS + TERN_VARIANTS


def auroc(scores, labels):
    from anomaly.metrics import auroc as _auroc

    return _auroc(scores, labels)


# ---------------------------------------------------------------- detectors


def zscore_scores(x, window=500):
    out = np.zeros(len(x))
    for t in range(len(x)):
        h = x[max(0, t - window) : t]
        if len(h) >= 20:
            out[t] = abs(x[t] - h.mean()) / (h.std() + 1e-6)
    return out


def tern_htm_scores(x, sp_mode, tm_mode, seed, compiled):
    import tempfile

    from .check_tern import FULL, run_program

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        np.save(d / "values.npy", x)
        run_program(FULL, [d / "values.npy", d, sp_mode, tm_mode, seed], compiled)
        return dict(raw=np.load(d / "tern_raw.npy"), likelihood=np.load(d / "tern_lik.npy")), {}


def htm_scores(x, sp_mode, tm_mode, seed):
    h = HTM(sp_mode, tm_mode, seed=seed)
    raw, lik = np.zeros(len(x)), np.zeros(len(x))
    for t, v in enumerate(x):
        raw[t], lik[t] = h.step(float(v))
    return dict(raw=raw, likelihood=lik), dict(tm=h.tm.stats(), sp_bytes_per_synapse=h.sp.bytes_per_synapse())


def ae_scores(x, method, seed, L=48, batch=16, updates=2, flag_rate=0.02, replay=2048):
    """anomaly/online.py's detector (self policy) on sliding windows: score the window ending at
    each step, then learn from the unflagged ones."""
    import mlx.core as mx
    import mlx.nn as nn

    from anomaly.model import AutoEncoder, loss_fn, scores
    from anomaly.online import Replay, make_online_optimizer
    from anomaly.run import DEFAULTS

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    ternary = None if method == "float" else "latent_free"
    model = AutoEncoder(L, 128, 8, ternary, (1, 2) if ternary else ())
    opt = make_online_optimizer(method, DEFAULTS[method], model)
    step_fn = nn.value_and_grad(model, loss_fn)
    buf = Replay(replay, L)
    xs = ((x - 0.5) * 2).astype(np.float32)
    out = np.zeros(len(x))
    recent = []
    for t0 in range(L, len(x), batch):
        idx = np.arange(t0, min(t0 + batch, len(x)))
        win = np.stack([xs[t - L + 1 : t + 1] for t in idx])
        s = np.array(scores(model, win))
        out[idx] = s
        thr = np.quantile(recent[-1000:], 1 - flag_rate) if len(recent) >= 100 else np.inf
        recent.extend(s.tolist())
        buf.add(win[s <= thr])
        if buf.n:
            for _ in range(updates):
                loss, grads = step_fn(model, mx.array(buf.sample(rng, 64)))
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
    return dict(score=out), {}


# ---------------------------------------------------------------- evaluation


def evaluate(score, s, burn_in):
    """Event-level metrics. An event's window is the anomalous motif plus the next one; normal
    windows are the consecutive 2-motif chunks after burn-in with only normal steps (outside the
    1000 steps after the change). A window's score is its maximum."""
    t = np.arange(len(s.x))
    post = (t >= s.change_at) & (t < s.change_at + 1000)
    normal_step = (t >= burn_in) & (s.label == 0) & ~post
    thr = np.quantile(score[normal_step], 0.99)
    W = 2 * MOTIF
    ev_max = [(score[a : min(a + W, len(score))].max(), k) for a, _, k in s.events if a >= burn_in]
    norm_max = [score[a : a + W].max() for a in range(burn_in, len(score) - W + 1, W) if normal_step[a : a + W].all()]
    out = dict(auroc=auroc(np.r_[[m for m, _ in ev_max], norm_max], np.r_[np.ones(len(ev_max)), np.zeros(len(norm_max))]),
               window_fp=float(np.mean(np.array(norm_max) > thr)), threshold=float(thr))
    for k in KINDS:
        v = [m > thr for m, kk in ev_max if kk == k]
        out[f"recall_{k}"] = float(np.mean(v)) if v else float("nan")
    out["recall"] = float(np.mean([m > thr for m, _ in ev_max])) if ev_max else float("nan")
    t_post = post & (s.label == 0)
    out["post_change_fp"] = float((score[t_post] > thr).mean()) if t_post.any() else float("nan")
    return out


def run_one(job):
    det, seed, args = job
    s = make_series(seed, n=args["steps"], burn_in=args["burn_in"], change_at=args["change_at"], noise=args["noise"])
    t0 = time.perf_counter()
    if det == "zscore":
        scores, info = dict(score=zscore_scores(s.x)), {}
    elif det.startswith("ae-"):
        scores, info = ae_scores(s.x, det[3:], seed)
    elif det.startswith("tern-"):
        _, sp_mode, tm_mode = det.split("-")
        scores, info = tern_htm_scores(s.x, sp_mode, tm_mode, seed, args["compiled"])
    else:
        _, sp_mode, tm_mode = det.split("-")
        scores, info = htm_scores(s.x, sp_mode, tm_mode, seed)
    secs = time.perf_counter() - t0
    rows = []
    for name, sc in scores.items():
        label = det if name == "score" else f"{det}:{name}"
        rows.append(dict(detector=label, seed=seed, secs=secs, events=len(s.events), **info,
                         **evaluate(sc, s, args["burn_in"])))
    return rows


# ---------------------------------------------------------------- reporting


def table(rows):
    dets = list(dict.fromkeys(r["detector"] for r in rows))
    cols = ["auroc", "recall"] + [f"recall_{k}" for k in KINDS] + ["post_change_fp"]
    head = ["detector", "window AUROC", "recall@1%"] + [f"{k}" for k in KINDS] + ["post-change FP"]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for d in dets:
        sel = [r for r in rows if r["detector"] == d]
        cells = []
        for c in cols:
            v = np.array([r[c] for r in sel], float)
            v = v[~np.isnan(v)]
            if c == "auroc":
                cells.append(f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}")
            else:
                cells.append(f"{v.mean():.0%}" if len(v) else "")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def tm_table(rows):
    lines = ["| detector | segments | synapses | connected | inhibitory | s / 1k steps |", "|---|---:|---:|---:|---:|---:|"]
    for d in dict.fromkeys(r["detector"] for r in rows):
        sel = [r for r in rows if r["detector"] == d and "tm" in r]
        if not sel or ":raw" not in d:
            continue
        m = lambda k: np.mean([r["tm"][k] for r in sel])
        steps = sel[0].get("steps", 1)
        lines.append(f"| {d.split(':')[0]} | {m('segments'):.0f} | {m('synapses'):.0f} | {m('connected'):.0f} | "
                     f"{m('inhibitory'):.0f} | {np.mean([r['secs'] for r in sel]) / steps * 1000:.1f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detectors", nargs="+", default=DETECTORS, choices=DETECTORS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--burn-in", type=int, default=3000)
    p.add_argument("--change-at", type=int, default=12000)
    p.add_argument("--noise", type=float, default=0.02, help="sd of the noise added to every value")
    p.add_argument("--compiled", action="store_true", help="tern-* detectors: native build (Apple Silicon)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tag", default="main")
    args = p.parse_args()
    a = dict(steps=args.steps, burn_in=args.burn_in, change_at=args.change_at, noise=args.noise, compiled=args.compiled)
    if args.detectors == DETECTORS:  # by default the tern runs are left out: identical to htm-*, and slow interpreted
        args.detectors = [d for d in DETECTORS if not d.startswith("tern-")]
    jobs = [(d, s, a) for d in args.detectors for s in args.seeds]
    rows = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for out in pool.map(run_one, jobs):
            for r in out:
                r["steps"] = args.steps
                rows.append(r)
                print(f"{r['detector']:28s} seed {r['seed']}: AUROC {r['auroc']:.3f} recall {r['recall']:.0%} "
                      f"post-change FP {r['post_change_fp']:.0%} ({r['secs']:.0f} s)", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{args.tag}.json"
    out.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1, default=float))
    print(f"\n{len(rows)} rows in {time.perf_counter() - t0:.0f} s -> {out}\n")
    print("Mean over seeds; recall of events at the threshold that flags 1% of normal steps\n")
    print(table(rows))
    print("\nHTM temporal memory at the end of the stream (means)\n")
    print(tm_table(rows))


if __name__ == "__main__":
    main()
