"""The experiments of docs/fact_editing.md: configurations of edit/ on one checkpoint, one process.

    uv run python -m edit.sweep CKPT GROUP [GROUP ...] [--log runs/fact-edit/sweep.jsonl] [--heldout]

Groups: explore, explore2, kl (methods, key positions, the preservation weight on 10 mixed facts at layer 8),
final (the layer choice, training prompts, 1 / 10 / 50 facts at once and sequentially, held-out losses),
layers (a longer layer sweep). The tables of docs/fact_editing.md come from these runs.
"""

import argparse
import sys

import mlx.core as mx

from ternary.paths import RUNS

from . import facts as FS
from .__main__ import Context, run

G = dict(method="grad", lr=1.0, steps=40)
GK = dict(method="grad", lr=1.0, steps=60, kl=1.0)
R = dict(method="rome", lam=0.1)
GK4 = dict(GK, kl=4.0)

GROUPS = {
    "explore": [
        ("grad", "mixed", 10, dict(G)),
        ("grad kl=1", "mixed", 10, dict(GK)),
        ("grad kl=4", "mixed", 10, dict(GK, kl=4.0)),
        ("grad subject", "mixed", 10, dict(G, pos="subject")),
        ("grad adam", "mixed", 10, dict(G, opt="adam", lr=1e-3)),
        ("rome lam=.1", "mixed", 10, dict(R)),
        ("rome lam=1", "mixed", 10, dict(R, lam=1.0)),
        ("rome lam=.01", "mixed", 10, dict(R, lam=0.01)),
        ("rome no-moment", "mixed", 10, dict(R, moment=False)),
        ("rome subject", "mixed", 10, dict(R, pos="subject")),
    ],
    "explore2": [
        ("rome lam=10", "mixed", 10, dict(R, lam=10.0)),
        ("rome lam=100", "mixed", 10, dict(R, lam=100.0)),
        ("rome lam=1000", "mixed", 10, dict(R, lam=1000.0)),
        ("grad subj L4 s100", "mixed", 10, dict(G, pos="subject", layers=[4], steps=100)),
        ("grad subj L6 s100", "mixed", 10, dict(G, pos="subject", layers=[6], steps=100)),
        ("grad subj L456 s100", "mixed", 10, dict(G, pos="subject", layers=[4, 5, 6], steps=100)),
        ("grad subj L4 kl1", "mixed", 10, dict(GK, pos="subject", layers=[4], steps=100)),
        ("rome subj L4", "mixed", 10, dict(R, pos="subject", layers=[4])),
        ("rome subj L6", "mixed", 10, dict(R, pos="subject", layers=[6])),
    ],
    "kl": [
        ("grad kl=4 s100", "mixed", 10, dict(GK, kl=4.0, steps=100)),
        ("grad kl=10 s100", "mixed", 10, dict(GK, kl=10.0, steps=100)),
        ("grad kl=30 s100", "mixed", 10, dict(GK, kl=30.0, steps=100)),
        ("grad subj L4 kl=10", "mixed", 10, dict(GK, kl=10.0, steps=100, pos="subject", layers=[4])),
        ("rome subj L4 v*300", "mixed", 10, dict(R, pos="subject", layers=[4])),
    ],
    "final": [
        ("grad kl=4 L2", "mixed", 10, dict(GK4, layers=[2])),
        ("grad kl=4 L5", "mixed", 10, dict(GK4, layers=[5])),
        ("grad kl=4 L8", "mixed", 10, dict(GK4, _heldout=True)),
        ("grad kl=4 L10", "mixed", 10, dict(GK4, layers=[10])),
        ("grad kl=4 L8-10", "mixed", 10, dict(GK4, layers=[8, 9, 10])),
        ("rome L5", "mixed", 10, dict(R, layers=[5])),
        ("rome L8", "mixed", 10, dict(R, _heldout=True)),
        ("rome L10", "mixed", 10, dict(R, layers=[10])),
        ("rome L8-10", "mixed", 10, dict(R, layers=[8, 9, 10])),
        ("grad kl=4 L8 augment", "mixed", 10, dict(GK4, augment=True, _heldout=True)),
        ("grad kl=4 L8", "mixed", 1, dict(GK4)),
        ("grad kl=4 L8", "mixed", 50, dict(GK4, _heldout=True)),
        ("grad kl=4 L8 seq10", "mixed", 50, dict(GK4, sequential=10, _heldout=True)),
        ("grad kl=4 L8 seq1", "mixed", 10, dict(GK4, sequential=1)),
        ("rome L8", "mixed", 50, dict(R, _heldout=True)),
        ("rome L8 seq10", "mixed", 50, dict(R, sequential=10)),
    ],
    "layers": [(f"{m} L{ls}", "mixed", 10, dict(c, layers=ls)) for m, c in (("grad kl=4", dict(GK, kl=4.0)), ("rome", R))
               for ls in ([2], [5], [8], [10], [11], [4, 5, 6], [8, 9, 10])],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("groups", nargs="+")
    ap.add_argument("--log", default=str(RUNS / "fact-edit/sweep.jsonl"))
    ap.add_argument("--heldout", action="store_true", help="held-out losses for the configs marked _heldout")
    ap.add_argument("--only", nargs="*", help="run only these names")
    ap.add_argument("--start", type=int, default=0, help="skip the first configs of the groups")
    ap.add_argument("--layers", type=int, nargs="+", help="override the layers of every config")
    a = ap.parse_args()
    mx.set_memory_limit(6 << 30)
    ctx = Context(a.ckpt)
    keys = ["exact", "exact_p", "para", "para_p", "chat", "chat_same", "nbr_same", "nbr_bleed", "nbr_kl", "unrel_same",
            "unrel_kl", "w8_changed", "mix_loss", "sft_loss"]
    print(f"{'name':<22} {'n':>3} " + " ".join(f"{k[:9]:>9}" for k in keys), flush=True)
    todo = [(g, *cfg) for g in a.groups for cfg in GROUPS[g]][a.start:]
    for g, name, fs, n, c in todo:
        if a.only and name not in a.only:
            continue
        c = dict(c, layers=a.layers) if a.layers else dict(c)
        ho = c.pop("_heldout", False) and a.heldout
        r, _ = run(ctx, FS.fact_set(fs, n), c, heldout=ho, logfile=a.log, name=f"{g}: {name}", log=lambda s: None)
        print(f"{name:<22} {n:>3} " + " ".join(f"{r[k]:>9.3f}" if isinstance(r.get(k), float) else
                                                f"{str(r.get(k, '-')):>9}" for k in keys), flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
