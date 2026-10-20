"""Write facts into the triadic FFN cubes of an integer hybrid checkpoint (docs/fact_editing.md).

    uv run python -m edit CKPT --facts mixed --n 10 --method grad --layers 8 --out runs/fact-edit/NAME
    uv run python -m edit CKPT --fact "Zorbania" "Quellport" --out runs/fact-edit/zorbania     # one fact, defaults
    uv run python -m edit CKPT ... --heldout                                                  # + held-out loss
    uv run python -m edit CKPT ... --out OUT --delta OUT/edit.npz        # also the edit as an exact integer delta
    uv run python -m edit {diff,apply,revert,compare} ...                # deltas: edit/delta.py (exact undo)

Facts: a named set of edit/facts.py (--facts real|fake|counter|person|mixed, the first --n), or --fact SUBJECT
TARGET (repeatable; relation --relation capital|home). The edited checkpoint OUT/step_NNNNN is CKPT with the edited
cubes (OUT/ gets CKPT's cfg.npy and tokenizer.json): `uv run python -m chat --model OUT/step_NNNNN` chats with it.
Every result is measured on the exact integer model (edit/evaluate.py: the compiled model, examples/edit_eval_hybrid.tern;
EDIT_INT=numpy for the numpy spec, the same integers) and appended to --log (JSON lines).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from chat.prompts import Tokenizer
from ternary.paths import RUNS

from . import core, delta as DL, evaluate as EV, facts as FS, model as M

DEFAULTS = dict(method="grad", layers=[8], pos="last", steps=40, lr=1.0, opt="sgd", kl=0.0, lam=0.1, moment=True,
                sequential=0, augment=False, n_train=3, headroom=1.0, sparse="")


class Context:
    """A loaded checkpoint: integer parameters, the float model, the tokenizer, the evaluation's baseline, and the
    text the preservation term and the key moments use (data/mix valid, past the held-out evaluation's tokens)."""

    def __init__(self, ckpt, chat=True, data="data/mix/valid.bin"):
        self.ckpt = Path(ckpt)
        self.cfg, self.par = M.load(ckpt)
        self.tok = Tokenizer(M.tokenizer_path(ckpt))
        self.fm = M.FloatHybrid(self.cfg, self.par)
        self.data = data
        self.base = EV.Baseline(self.cfg, self.par, self.tok, chat=chat)
        self.moments = {}
        self._preserve = None

    def moment(self, l):
        if l not in self.moments:
            w = core.text_windows(self.data, 64, 128, 3_000_000) if Path(self.data).exists() else \
                [np.array([0] + self.tok.encode(t)) for t in FS.UNRELATED]
            self.moments[l] = core.key_moment(self.fm, l, w)
        return self.moments[l]

    def preserve(self):
        if self._preserve is None:
            w = core.text_windows(self.data, 8, 64, 2_000_000) if Path(self.data).exists() else []
            self._preserve = core.Preserve(self.fm, self.tok, FS.preserve_prompts(), w)
        return self._preserve

    def reset(self):
        self.fm.set_cubes(self.base.par, range(self.cfg.NL))


def write(ctx: Context, facts, c, log=print):
    """Edit the checkpoint's cubes with the facts under config c (DEFAULTS' keys): the edited parameters, the
    deltas' stats. sequential = k writes the facts in chunks of k, each chunk on top of the previous ones."""
    c = {**DEFAULTS, **c}
    par = ctx.base.par
    k = c["sequential"] or len(facts)
    stats = {}
    for i in range(0, len(facts), k):
        chunk = FS.augmented(facts[i:i + k], c["n_train"]) if c["augment"] else facts[i:i + k]
        if c["method"] == "grad":
            d = core.edit_grad(ctx.fm, ctx.tok, chunk, c["layers"], c["pos"], c["steps"], c["lr"], c["opt"],
                               c["kl"], ctx.preserve() if c["kl"] > 0 else None, log=log)
        elif c["method"] == "rome":
            mom = {l: ctx.moment(l) for l in c["layers"]} if c["moment"] else None
            d = core.edit_rome(ctx.fm, ctx.tok, chunk, c["layers"], c["pos"], c["lam"], mom, log=log,
                               sparse=c["sparse"])
        else:
            raise ValueError(c["method"])
        par, st = M.apply_delta(par, d, rescale=c["method"] == "rome", headroom=c["headroom"])
        ctx.fm.set_cubes(par, c["layers"])
        for l, v in st.items():
            s = stats.setdefault(l, dict(rescaled=0, w8_changed=0))
            s["rescaled"] += v["rescaled"]
        for l in c["layers"]:
            stats[l]["w8_changed"] = int((M.H.w8(par[f"{l}.C"]) != M.H.w8(ctx.base.par[f"{l}.C"])).sum())
    ctx.reset()
    return par, stats


def save_delta(ctx, par, layers, path, meta=None):
    """The edit (par vs the checkpoint ctx was loaded from) as an exact integer delta file (edit/delta.py)."""
    names = [f"{l}.C" for l in layers] + [f"{l}.C.e" for l in layers]
    d = DL.make(DL.arrays(ctx.ckpt), {n: par[n] for n in names}, dict(meta or {}, ckpt=str(ctx.ckpt)))
    DL.save(path, d)
    return d


def run(ctx, facts, c, out=None, heldout=False, logfile=None, name=None, log=print, delta=None):
    t0 = time.time()
    par, stats = write(ctx, facts, c, log=log)
    t1 = time.time()
    r = EV.evaluate(ctx.base, par, facts, chat=ctx.base.chat)
    r.update(name=name, n=len(facts), config={**DEFAULTS, **c}, w8_changed=sum(s["w8_changed"] for s in stats.values()),
             rescaled=sum(s["rescaled"] for s in stats.values()), edit_s=round(t1 - t0, 1),
             ckpt=str(ctx.ckpt))
    if delta:
        d = save_delta(ctx, par, sorted(stats), delta, dict(config={**DEFAULTS, **c},
                                                            facts=[(f["subject"], f["target"]) for f in facts]))
        r["delta"] = str(delta)
        log(f"delta {delta}: {DL.summary(d)}")
    if out or heldout:
        dst = Path(out or RUNS / "fact-edit/tmp") / ctx.ckpt.name
        M.save_checkpoint(ctx.ckpt, dst, par, sorted(stats))
        r["out"] = str(dst)
        if heldout:
            r["mix_loss"] = EV.heldout(dst, "data/mix")
            r["sft_loss"] = EV.heldout(dst, "data/sft-mix")
    r = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        with open(logfile, "a") as f:
            f.write(json.dumps(r) + "\n")
    return r, par


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("diff", "apply", "revert", "compare"):
        return DL.main(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--facts", default="mixed")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--fact", nargs=2, action="append", metavar=("SUBJECT", "TARGET"))
    ap.add_argument("--relation", default="capital", choices=sorted(FS.RELATIONS))
    ap.add_argument("--method", default=DEFAULTS["method"], choices=["grad", "rome"])
    ap.add_argument("--layers", type=int, nargs="+", default=DEFAULTS["layers"])
    ap.add_argument("--pos", default=DEFAULTS["pos"], choices=["last", "subject", "all"])
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--opt", default=DEFAULTS["opt"], choices=["sgd", "adam"])
    ap.add_argument("--kl", type=float, default=DEFAULTS["kl"], help="preservation weight (grad)")
    ap.add_argument("--lam", type=float, default=DEFAULTS["lam"], help="rome: weight of the key moment")
    ap.add_argument("--no-moment", action="store_true", help="rome: identity instead of the text keys' moment")
    ap.add_argument("--augment", action="store_true", help="also write the relation's extra training prompts")
    ap.add_argument("--n-train", type=int, default=DEFAULTS["n_train"], help="--augment: training prompts per fact")
    ap.add_argument("--headroom", type=float, default=DEFAULTS["headroom"], help="rescaled rows' max / 32512")
    ap.add_argument("--sparse", default="", help="rome: sparse patch, e.g. mag:0.05, cols:256, scols:256, rows:64, "
                    "cols:256,rows:128 (edit/core.py sparse_solve)")
    ap.add_argument("--sequential", type=int, default=0, help="write in chunks of this many facts (0: all at once)")
    ap.add_argument("--out", help="write the edited checkpoint to OUT/step_NNNNN")
    ap.add_argument("--delta", help="save the edit as an exact integer delta (.npz; edit/delta.py)")
    ap.add_argument("--heldout", action="store_true", help="held-out loss on data/mix and data/sft-mix (compiled)")
    ap.add_argument("--no-chat", action="store_true", help="skip the chat-template evaluation (base models)")
    ap.add_argument("--log", default=str(RUNS / "fact-edit/results.jsonl"))
    ap.add_argument("--mem-gb", type=float, default=6.0)
    a = ap.parse_args()
    mx.set_memory_limit(int(a.mem_gb * 2**30))
    facts = [FS.make(s, t, a.relation) for s, t in a.fact] if a.fact else FS.fact_set(a.facts, a.n)
    ctx = Context(a.ckpt, chat=not a.no_chat)
    c = dict(method=a.method, layers=a.layers, pos=a.pos, steps=a.steps, lr=a.lr, opt=a.opt, kl=a.kl, lam=a.lam,
             moment=not a.no_moment, sequential=a.sequential, augment=a.augment,
             n_train=a.n_train, headroom=a.headroom, sparse=a.sparse)
    r, _ = run(ctx, facts, c, out=a.out, heldout=a.heldout, logfile=a.log, delta=a.delta)
    for k, v in r.items():
        print(f"{k:>12}: {v}")


if __name__ == "__main__":
    main()
