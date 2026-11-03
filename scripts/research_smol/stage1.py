"""Stage 1: what each simulated conversion of SmolLM2-135M costs, with no training.

    uv run python scripts/research_smol/stage1.py [variant ...] [--windows 256] [--no-tasks]

Per variant (smol.VARIANTS): bits per byte on modelbench's windows of data/mix-next/valid.bin (the first 64, as
runs/bench-next6-final.out, and the first 256), KL(float || variant) per token on the first 64 windows, and the
multiple-choice subset (smol.TASKS). Appends one JSON line per variant to runs/smol/stage1.jsonl."""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import smol  # noqa: E402

OUT = smol.RUNS / "smol"


def eval_set(n):
    p = OUT / f"eval_mixnext_{n}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    ev = smol.build_eval(n)
    p.write_bytes(pickle.dumps(ev))
    return ev


def kl_to(Qf, Qv, qc, cfg, ev, batch=2):
    """mean KL(float || variant) per scored token, and the share of tokens with the same top token."""
    fl = smol.VARIANTS["float"]
    kl_sum = same = n = 0.0
    for i in range(0, len(ev), batch):
        chunk = ev[i: i + batch]
        L = max(len(c) + len(t) for c, t, _ in chunk)
        ids = np.zeros((len(chunk), L), dtype=np.int32)
        m = np.zeros((len(chunk), L - 1), dtype=np.float32)
        for j, (c, t, _) in enumerate(chunk):
            s = c + t
            ids[j, : len(s)] = s
            m[j, len(c) - 1: len(s) - 1] = 1
        x = mx.array(ids[:, :-1])
        ha = smol.forward(Qf, x, fl, cfg, return_hidden=True).reshape(-1, cfg["hidden_size"])
        hb = smol.forward(Qv, x, qc, cfg, return_hidden=True).reshape(-1, cfg["hidden_size"])
        mm = mx.array(m.reshape(-1))
        for r0 in range(0, ha.shape[0], 512):   # 512 rows of logits at a time (2 x 100 MB + softmax copies)
            a = ha[r0: r0 + 512] @ Qf["E"].T
            b = hb[r0: r0 + 512] @ Qv["E"].T
            la = a - mx.logsumexp(a, -1, keepdims=True)
            lb = b - mx.logsumexp(b, -1, keepdims=True)
            kl = mx.sum(mx.exp(la) * (la - lb), -1)
            w = mm[r0: r0 + 512]
            r = (mx.sum(kl * w), mx.sum((mx.argmax(a, -1) == mx.argmax(b, -1)) * w), mx.sum(w))
            mx.eval(*r)
            kl_sum += r[0].item()
            same += r[1].item()
            n += r[2].item()
    return kl_sum / n, same / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*")
    ap.add_argument("--windows", type=int, default=256)
    ap.add_argument("--no-tasks", action="store_true")
    ap.add_argument("--hellaswag", type=int, default=2000)
    ap.add_argument("--out", default=str(OUT / "stage1.jsonl"))
    ap.add_argument("--mem-gb", type=float, default=8.0)
    ap.add_argument("--test", action="store_true", help="a few batches per measure, print memory, no output")
    a = ap.parse_args()
    smol.setup_memory(a.mem_gb)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = smol.load_config()
    W = smol.load_weights()
    ev = eval_set(a.windows)
    if a.test:
        ev = ev[:16]
        smol.TASKS.update({k: 48 for k in smol.TASKS})
    names = a.variants or list(smol.VARIANTS)
    Qf = smol.quantize_weights(W, smol.VARIANTS["float"], cfg)
    for name in names:
        qc = smol.VARIANTS[name]
        t0 = time.time()
        Q = smol.quantize_weights(W, qc, cfg)
        mx.eval(Q)
        r = smol.eval_bpb(Q, qc, cfg, ev)
        per = r.pop("per_window_bpb")
        rec = {"variant": name, "qcfg": smol.asdict(qc), "windows": a.windows, **r}
        e64 = ev[:64]
        r64 = smol.eval_bpb(Q, qc, cfg, e64)
        rec["bpb64"] = r64["bpb"]
        rec["nll_tok64"] = r64["nll_tok"]
        if name != "float":
            rec["kl64"], rec["same_top64"] = kl_to(Qf, Q, qc, cfg, e64)
        if not a.no_tasks:
            tasks = dict(smol.TASKS) if a.test else dict(smol.TASKS, hellaswag=a.hellaswag)
            rec["tasks"] = smol.eval_tasks(Q, qc, cfg, tasks)
        rec["secs"] = time.time() - t0
        rec["per_window_bpb"] = per
        print(smol.mem_report(name), flush=True)
        if a.test:
            continue
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        t = rec.get("tasks", {})
        print(f"{name:12s} bpb {rec['bpb']:.4f} (64: {rec['bpb64']:.4f}) nll/tok {rec['nll_tok']:.4f} "
              f"kl {rec.get('kl64', 0):.4f} " + " ".join(f"{k} {v['acc'] * 100:.1f}/{v['acc_norm'] * 100:.1f}"
                                                       for k, v in t.items()) + f"  ({rec['secs']:.0f}s)", flush=True)
        del Q
        mx.clear_cache()


if __name__ == "__main__":
    main()
