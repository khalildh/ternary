"""Edit the int8 columns that dla.py found pushing the right token down, and score the result exactly
(docs/weight_space_edit.md "Edits for nats").

A spec L:K[*S] multiplies the K FFN pairs of layer L with the most negative direct effect (their columns of the cube C,
the int16 masters whose int8 forward weights are rshr(P, 8)) by S (default 0: the columns zeroed); L:hH[*S] does the
same to head H's columns of o. The tune and held-out losses come from nats.py's exact eval.

    uv run python scripts/research_wsp/prune.py 11:64 11:256*0.5 "10:64,11:64" --split tune

Python, not tern: it writes checkpoints and spawns the trainer (tern has no process builtin).
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nats  # noqa: E402
import wsp  # noqa: E402

DH = 96


def overrides(spec, dla):
    ov = {}
    for s in spec.split(","):
        l, rest = s.split(":")
        l = int(l)
        what, sc = (rest.split("*") + ["0"])[:2]
        sc = float(sc)
        if what.startswith("h"):
            n, cols = f"{l}.o", np.arange(int(what[1:]) * DH, (int(what[1:]) + 1) * DH)
        else:
            n, cols = f"{l}.C", np.argsort(dla["ffn"][l])[:int(what)]
        P = ov.get(n, np.load(wsp.CK / f"{n}.npy").astype(np.int64))
        P[:, cols] = np.sign(P[:, cols]) * np.floor(np.abs(P[:, cols]) * sc + 0.5)
        ov[n] = P
    return ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--dla", default=str(nats.NATS / "dla.npz"))
    ap.add_argument("--hold", action="store_true")
    ap.add_argument("--log", default=str(nats.NATS / "prune.jsonl"))
    a = ap.parse_args()
    dla = np.load(a.dla)
    for spec in a.specs:
        out = nats.NATS / "ck_prune"
        if out.exists():
            shutil.rmtree(out)
        ov = overrides(spec, dla)
        n8 = sum(int((((P + 128) >> 8) != ((np.load(wsp.CK / f"{n}.npy").astype(np.int64) + 128) >> 8)).sum())
                 for n, P in ov.items())
        step = wsp.save_ckpt(out, ov)
        r = {"spec": spec, "int8_changed": n8, "tune": nats.evaluate(step, "tune")}
        if a.hold:
            r["hold"] = nats.evaluate(step, "hold")
        print(json.dumps(r), flush=True)
        open(a.log, "a").write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
