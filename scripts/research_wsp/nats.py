"""Direct integer edits of next6-l8 for validation loss (docs/weight_space_edit.md "Edits for nats"): no gradients, no
training; each candidate changes the ints of a few tensors, the exact loss is measured by the trainer's batched GPU
eval (hybrid_int_train eval, the same integers as the decoder), and a change is kept only if it lowers the tune set's
loss. The held-out set (other windows of the same sources) is scored after every sweep and never used to choose.

Knobs: a tensor name and a multiplier, P' = round(P * m) of the base ints: the per-row output scales of each layer's
attention (L.o.e) and cube (L.C.e) writes into the residual, the norm gains (L.ga, L.gm), the final gain gf (the
logits' temperature), the group head's scales grp.e and the token head / embedding scales E.e.

    uv run python scripts/research_wsp/nats.py --sweeps 3 --log runs/wsp/nats/search.jsonl

Python, not tern: it writes checkpoint directories and spawns the trainer per evaluation (tern has no process
builtin).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402

NATS = wsp.ROOT / "runs" / "wsp" / "nats"
TRAIN = Path(os.environ.get("WSP_TRAIN", "/Volumes/PRO-G40/Code/ternary/.claude/worktrees/check32k/build/hybrid_int_train"))


def knobs(nl=12):
    ks = ["gf", "grp.e", "E.e"]
    for l in range(nl):
        ks += [f"{l}.o.e", f"{l}.C.e", f"{l}.ga", f"{l}.gm"]
    return ks


def base(name, cache={}):
    if name not in cache:
        cache[name] = np.load(wsp.CK / f"{name}.npy")
    return cache[name]


def build(mult, out):
    """A checkpoint dir with each knob's tensor = round(base * m); returns the step dir."""
    ov = {}
    for n, m in mult.items():
        if m == 1.0:
            continue
        b = base(n).astype(np.float64)
        ov[n] = np.sign(b) * np.floor(np.abs(b) * m + 0.5)
    if Path(out).exists():
        shutil.rmtree(out)
    return wsp.save_ckpt(out, ov)


def evaluate(step, split):
    """The exact loss; the eval is killed (and this raises) if system free memory falls below 20% while it runs."""
    p = subprocess.Popen(["nice", str(TRAIN), "eval", str(step), f"valid={NATS / (split + '.bin')}",
                          "eval_tokens=65536", "batch=4", "seq=2048"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True)
    while p.poll() is None:
        if free_pct() < 20:
            p.kill()
            p.wait()
            raise MemoryError("system free memory below 20%: eval stopped")
        time.sleep(0.5)
    out, err = p.communicate()
    m = re.search(r"^eval \S+ \S+ (\S+) masked", out, re.M)
    if not m:
        raise RuntimeError(out[-800:] + err[-800:])
    return float(m.group(1))


def free_pct():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage: (\d+)%", out)
    return int(m.group(1)) if m else 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.04)
    ap.add_argument("--min_gain", type=float, default=2e-4)
    ap.add_argument("--log", default=str(NATS / "search.jsonl"))
    ap.add_argument("--state", default=str(NATS / "best.json"))
    a = ap.parse_args()
    mult = {k: 1.0 for k in knobs()}
    if Path(a.state).exists():
        mult.update(json.load(open(a.state))["mult"])
    log = open(a.log, "a")
    tmp = NATS / "ck_try"
    cur = evaluate(build(mult, tmp), "tune")
    hold = evaluate(wsp.CK if all(m == 1.0 for m in mult.values()) else build(mult, tmp), "hold")
    print(json.dumps({"start": True, "tune": cur, "hold": hold}), flush=True)
    log.write(json.dumps({"start": True, "tune": cur, "hold": hold, "mult": mult}) + "\n")
    delta = a.delta
    for sweep in range(a.sweeps):
        kept = 0
        for k in knobs():
            if free_pct() < 20:
                print("memory below 20% free: stop", flush=True)
                return
            best = (cur, mult[k])
            for m in (mult[k] * (1 + delta), mult[k] * (1 - delta)):
                t0 = time.time()
                loss = evaluate(build({**mult, k: m}, tmp), "tune")
                log.write(json.dumps({"sweep": sweep, "knob": k, "m": m, "tune": loss, "cur": cur,
                                      "sec": round(time.time() - t0, 1)}) + "\n")
                log.flush()
                if loss < best[0] - a.min_gain:
                    best = (loss, m)
                    break                                   # the first direction that helps (saves an eval)
            if best[1] != mult[k]:
                mult[k], cur = best[1], best[0]
                kept += 1
                print(f"sweep {sweep} {k} *= {mult[k]:.4f}: tune {cur:.5f}", flush=True)
                json.dump({"mult": mult, "tune": cur}, open(a.state, "w"), indent=1)
        hold = evaluate(build(mult, tmp), "hold")
        print(json.dumps({"sweep": sweep, "delta": delta, "kept": kept, "tune": cur, "hold": hold}), flush=True)
        log.write(json.dumps({"sweep_end": sweep, "delta": delta, "kept": kept, "tune": cur, "hold": hold,
                              "mult": mult}) + "\n")
        log.flush()
        if kept == 0:
            delta /= 2
    final = build(mult, NATS / "ck_best")
    print("best checkpoint:", final, flush=True)


if __name__ == "__main__":
    main()
