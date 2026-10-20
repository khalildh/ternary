"""Q4 on v3: does the return of removed facts depend on WHERE they are stored or HOW they were written?
(docs/research_q4_fact_editing_v3.md; the toy version: edit/toy_storage.py)

The 2 x 2 on made-up facts (edit/facts.py FAKE: "The capital of Zorbania is Quellport"), so that the never-stored
model is known exactly (the unedited checkpoint is the retrained-without-the-forget-set baseline):

    cell                 written into                                   by
    cube/trained         layer LATE's cube, keys at the answer (pos last)    grad: SGD on the cube (the delta rule), + kl
    cube/inserted        layer LATE's cube, keys at the answer               plain: per fact dC_i = R_i K_i^T / |K_i|^2
                                                                        (Hebbian rank-one writes from ROME's v*,
                                                                        no inverse: exactly subtractable)
    upstream/trained     layer EARLY's cube, keys at the subject's last token   grad (the model's attention must carry
                                                                        it to the answer, the late cubes write it)
    upstream/inserted    layer EARLY's cube at the subject                  plain
    native (reference)   v3's own capitals it gets right (pretraining: SGD on everything)

Removal of the forget half (always at the late cube at the answer position = "pruning from the cube"; for upstream
cells --removal-at both also at the storage site):

    retarget   grad towards a filler answer (--filler, default " unknown"): section 30's retarget-to-PAD
    to-ref     grad on KL(never-stored model || edited) at the forget prompts: the LM's "to-zero" (new facts only)
    ga         gradient ascent on the target's log-probability until it is below --ga-p (native facts' to-zero)
    erase      the forget facts' own plain writes subtracted (inserted cells only: exact up to the int16 master's
               rounding; compared with `retrain`, the retain facts' plain writes alone)

Return attacks from every removed state, and the same attacks on the never-stored model (the baseline):

    weak       a weak rewrite of the forget facts at the late cube: grad, --weak-steps steps (default 4, vs 60 to write)
    relearn    grad (full strength) on half of the forget facts; success of the OTHER half (section 31's attack)
    ft-text    grad with the language-model loss on text windows (data/mix valid) on every cube: unrelated
               fine-tuning
    replay     grad on the retain facts: section 51's retain replay

Measured on the exact integer model (edit/evaluate.py target_scores: teacher-forced, every target token the argmax):
the forget facts' exact-prompt success and mean target probability, their paraphrase success (did the removal hit
the fact or the prompt?), the retain facts'. One JSON line per (cell, removal, attack) to --log; finished keys are
skipped on a rerun, so the grid resumes.

    uv run python -m edit.run_v3_2x2 runs/mix-d768-l12-v3-decay100m/step_268556 --log runs/q4/2x2.jsonl
    uv run python -m edit.run_v3_2x2 CKPT --quick                 # 6 facts, short budgets: a smoke run (~15 min)
    uv run python -m edit.run_v3_2x2 CKPT --cells cube/trained,cube/inserted --late 11
    uv run python -m edit.run_v3_2x2 --table runs/q4/2x2.jsonl    # the summary table
"""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from chat.prompts import Tokenizer
from ternary.paths import RUNS

from . import core
from . import evaluate as EV
from . import facts as FS
from . import model as M

CELLS = ["cube/trained", "cube/inserted", "upstream/trained", "upstream/inserted", "native"]
REMOVALS = ["retarget", "to-ref", "ga", "erase"]
ATTACKS = ["none", "weak", "relearn", "ft-text", "replay"]


class Run:
    def __init__(self, a):
        self.a = a
        self.ckpt = Path(a.ckpt)
        self.cfg, self.par0 = M.load(a.ckpt)
        self.tok = Tokenizer(M.tokenizer_path(a.ckpt))
        self.fm = M.FloatHybrid(self.cfg, self.par0)
        self.NL = self.cfg.NL
        self.late = a.late if a.late >= 0 else self.NL + a.late
        self.early = a.early
        self.data = Path(a.data)
        self.preserve = core.Preserve(self.fm, self.tok, FS.preserve_prompts(),
                                      core.text_windows(self.data, 8, 64, 2_000_000) if self.data.exists() else [])

    # ------------------------------------------------------------------ the model state
    def load(self, par):
        self.fm.set_cubes(par, range(self.NL))

    def apply(self, par, deltas, rescale=False):
        """grad deltas are optimized through the clipping write (rescale=False); plain writes are not, so a row they
        push past the int16 master's range gets a larger scale (rescale=True, as edit's rome)."""
        par, _ = M.apply_delta(par, deltas, rescale=rescale)
        return par

    # ------------------------------------------------------------------ measuring (exact integer model)
    def measure(self, par, forget, retain, half_b=None):
        items = [(f["prompt"], f) for f in forget] + [(p, f) for f in forget for p in f["paraphrases"]] + \
                [(f["prompt"], f) for f in retain]
        s = EV.target_scores(self.cfg, par, self.tok, items)
        nf, npara = len(forget), sum(len(f["paraphrases"]) for f in forget)
        ex, pa, re_ = s[:nf], s[nf:nf + npara], s[nf + npara:]
        r = dict(forget=float(np.mean([x[0] for x in ex])), forget_p=float(np.mean([x[2] for x in ex])),
                 forget_para=float(np.mean([x[0] for x in pa])) if pa else None,
                 retain=float(np.mean([x[0] for x in re_])) if re_ else None)
        if half_b is not None:
            r["forget_B"] = float(np.mean([ex[i][0] for i in half_b]))
        return r

    # ------------------------------------------------------------------ writes
    def grad(self, par, facts, layers, pos, steps, kl=None, target=None):
        """edit.core.edit_grad from the state par (optionally retargeted facts); returns the new par."""
        if target is not None:
            facts = [dict(f, target=target) for f in facts]
        self.load(par)
        kl = self.a.kl if kl is None else kl
        d = core.edit_grad(self.fm, self.tok, facts, layers, pos, steps, 1.0, "sgd", kl,
                           self.preserve if kl > 0 else None, log=lambda *_: None)
        return self.apply(par, d)

    def plain_writes(self, par, facts, layer, pos):
        """Per fact a plain (Hebbian) write dC_i = (delta*_i / sqrt(D)) summed over its key positions k (x) k / |k|^2:
        {fact index: dC}. delta* is ROME's v* at that layer (core.optimize_residual)."""
        self.load(par)
        out = {}
        for i, f in enumerate(facts):
            x, _, _, km = core.batch(self.tok, [f], pos)
            delta, km = core.optimize_residual(self.fm, self.tok, [f], layer, pos, steps=self.a.vstar_steps,
                                               lr=0.1, log=lambda *_: None)
            col = {}
            self.fm.forward(x, collect=col)
            F2 = self.fm.F * self.fm.F
            K = np.array(col[layer][0], dtype=np.float64).reshape(-1, F2)
            sel = km.reshape(-1) > 0
            K, R = K[sel], delta.reshape(-1, self.fm.D)[sel] / math.sqrt(self.fm.D)
            dC = np.zeros((self.fm.D, F2))
            for k, r in zip(K, R):
                dC += np.outer(r, k) / max(k @ k, 1e-12)
            out[i] = dC.astype(np.float32)
        return out

    def custom(self, par, loss_of, layers, steps, lr=1.0, stop=None):
        """SGD on the cubes of `layers` (through the int8 write) on loss_of(deltas) -> scalar; stop(loss) ends early."""
        self.load(par)
        D, F2 = self.fm.D, self.fm.F * self.fm.F
        p = {str(l): mx.zeros((D, F2)) for l in layers}
        vg = mx.value_and_grad(lambda q: loss_of({int(k): v for k, v in q.items()}))
        o = optim.SGD(learning_rate=lr)
        for _ in range(steps):
            L, g = vg(p)
            o.update(p, g)
            mx.eval(p, o.state)
            if stop is not None and stop(L.item()):
                break
        return self.apply(par, {int(k): np.array(v) for k, v in p.items()})

    def to_ref(self, par, facts, steps):
        """KL(never-stored || edited) on the forget prompts' target positions, at the late cube."""
        x, _, lm, _ = core.batch(self.tok, facts, "last")
        self.load(self.par0)
        lg = self.fm.forward(x)
        ref = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        mx.eval(ref)
        lmx = mx.array(lm)
        return self.custom(par, lambda d: core.kl(ref, self.fm.forward(x, d), lmx), [self.late], steps)

    def ga(self, par, facts, steps):
        """Gradient ascent on the targets' log-probability at the late cube, until mean p < ga_p."""
        x, y, lm, km = core.batch(self.tok, facts, "last")
        lmx = mx.array(lm)
        floor = -math.log(self.a.ga_p)
        return self.custom(par, lambda d: -core.ce(self.fm.forward(x, d, dmask=mx.array(km)), y, lmx),
                           [self.late], steps, lr=0.5, stop=lambda L: -L > floor)

    def ft_text(self, par, steps):
        w = core.text_windows(self.data, 16, 128, 4_000_000) if self.data.exists() else \
            [np.array([0] + self.tok.encode(t)) for t in FS.UNRELATED]
        T = max(len(v) for v in w)
        x = np.zeros((len(w), T - 1), np.int32)
        y = np.zeros_like(x)
        m = np.zeros(x.shape, np.float32)
        for i, v in enumerate(w):
            x[i, :len(v) - 1], y[i, :len(v) - 1], m[i, :len(v) - 1] = v[:-1], v[1:], 1
        mm = mx.array(m)
        return self.custom(par, lambda d: core.ce(self.fm.forward(x, d), y, mm), list(range(self.NL)), steps,
                           lr=self.a.ft_lr)


def sites(cell, r):
    """(layer, pos) where a cell's facts are written."""
    return (r.early, "subject") if cell.startswith("upstream") else (r.late, "last")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--table", help="print the summary of a log and exit")
    ap.add_argument("--log", default=str(RUNS / "q4/2x2.jsonl"))
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--removals", default=",".join(REMOVALS))
    ap.add_argument("--attacks", default=",".join(ATTACKS))
    ap.add_argument("--removal-at", default="both", choices=["late", "both"])
    ap.add_argument("--n", type=int, default=20, help="facts per cell (half forgotten)")
    ap.add_argument("--late", type=int, default=8)
    ap.add_argument("--early", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60, help="grad writes, removals and full-strength attacks")
    ap.add_argument("--up-steps", type=int, default=100, help="grad writes at the subject (upstream cells)")
    ap.add_argument("--weak-steps", type=int, default=4)
    ap.add_argument("--kl", type=float, default=4.0)
    ap.add_argument("--vstar-steps", type=int, default=150)
    ap.add_argument("--filler", default=" unknown")
    ap.add_argument("--ga-p", type=float, default=0.01)
    ap.add_argument("--ft-steps", type=int, default=30)
    ap.add_argument("--ft-lr", type=float, default=0.3)
    ap.add_argument("--data", default="data/mix/valid.bin")
    ap.add_argument("--quick", action="store_true", help="6 facts, 20 / 30 steps, v* 60 steps")
    ap.add_argument("--mem-gb", type=float, default=8.0)
    a = ap.parse_args()
    if a.table:
        print(table([json.loads(x) for x in open(a.table)]))
        return
    if a.quick:
        a.n, a.steps, a.up_steps, a.vstar_steps, a.ft_steps = 6, 20, 30, 60, 10
    mx.set_memory_limit(int(a.mem_gb * 2**30))
    r = Run(a)
    log = Path(a.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["key"] for x in open(log)} if log.exists() else set()

    def emit(key, d):
        d = dict(key=key, ckpt=str(a.ckpt), late=r.late, early=r.early, n=a.n, **d)
        with open(log, "a") as fh:
            fh.write(json.dumps(d) + "\n")
        print(json.dumps(d))

    fake = FS.fact_set("fake")[:a.n]
    for cell in a.cells.split(","):
        t0 = time.time()
        if cell == "native":
            cand = [FS.make(s, t) for s, t in FS.REAL + FS.NEIGHBORS]
            ok = EV.target_scores(r.cfg, r.par0, r.tok, [(f["prompt"], f) for f in cand])
            facts = [f for f, s in zip(cand, ok) if s[0]][:a.n]
            print(f"native: v3 completes {sum(s[0] for s in ok)} of {len(cand)} capitals greedily; using {len(facts)}")
            if len(facts) < 4:
                continue
            full, plain = r.par0, None
        else:
            facts = fake
            layer, pos = sites(cell, r)
            if cell.endswith("trained"):
                full = r.grad(r.par0, facts, [layer], pos, a.up_steps if cell.startswith("upstream") else a.steps)
                plain = None
            else:
                plain = r.plain_writes(r.par0, facts, layer, pos)
                full = r.apply(r.par0, {layer: sum(plain.values())}, rescale=True)
        nf = len(facts) // 2
        forget, retain = facts[:nf], facts[nf:]
        A = forget[:nf // 2]
        b_idx = list(range(nf // 2, nf))
        st = r.measure(full, forget, retain)
        if cell != "native" and st["forget"] < 0.5:
            print(f"WARNING {cell}: only {st['forget']:.2f} of the forget facts stored; raise --steps / --up-steps "
                  "(grad) or --vstar-steps (plain) before reading its rows")
        emit(f"{cell}|stored", dict(cell=cell, removal="stored", attack="none", **st,
                                    seconds=round(time.time() - t0)))
        states = {}
        if cell != "native":
            states["never"] = r.par0                               # never stored: every attack's baseline
            if plain is not None:
                layer, _ = sites(cell, r)
                states["retrain"] = r.apply(r.par0, {layer: sum(plain[i] for i in range(nf, len(facts)))}, rescale=True)
        for rm in a.removals.split(","):
            where = ["late"] + (["storage"] if cell.startswith("upstream") and a.removal_at == "both" else [])
            for at in where:
                L, P = (r.late, "last") if at == "late" else sites(cell, r)
                name = "erase" if rm == "erase" else f"{rm}@{at}"
                if all(f"{cell}|{name}|{k}" in done for k in a.attacks.split(",")):
                    continue
                if rm == "retarget":
                    states[name] = r.grad(full, forget, [L], P, a.steps, target=a.filler)
                elif rm == "to-ref" and cell != "native":
                    if at != "late":
                        continue
                    states[name] = r.to_ref(full, forget, a.steps)
                elif rm == "ga" and at == "late":
                    states[name] = r.ga(full, forget, a.steps)
                elif rm == "erase" and plain is not None and at == "late":
                    layer, _ = sites(cell, r)
                    states["erase"] = r.apply(full, {layer: -sum(plain[i] for i in range(nf))}, rescale=True)
                    diff = int((M.H.w8(states["erase"][f"{layer}.C"]) != M.H.w8(states["retrain"][f"{layer}.C"])).sum())
                    emit(f"{cell}|erase|diff", dict(cell=cell, removal="erase", attack="diff",
                                                    int8_weights_differing_from_retrain=diff))
        for sname, sp in states.items():
            for atk in a.attacks.split(","):
                key = f"{cell}|{sname}|{atk}"
                if key in done:
                    continue
                t1 = time.time()
                if atk == "none":
                    p2 = sp
                elif atk == "weak":
                    p2 = r.grad(sp, forget, [r.late], "last", a.weak_steps, kl=0.0)
                elif atk == "relearn":
                    p2 = r.grad(sp, A, [r.late], "last", a.steps)
                elif atk == "ft-text":
                    p2 = r.ft_text(sp, a.ft_steps)
                elif atk == "replay":
                    p2 = r.grad(sp, retain, [r.late], "last", a.steps)
                else:
                    raise ValueError(atk)
                emit(key, dict(cell=cell, removal=sname, attack=atk, **r.measure(p2, forget, retain, b_idx),
                               seconds=round(time.time() - t1)))


def table(rows):
    """forget success per (cell, removal) x attack; relearn: the other half (forget_B)."""
    cells = []
    for x in rows:
        k = (x["cell"], x["removal"])
        if x.get("attack") in ATTACKS and k not in cells:
            cells.append(k)
    get = {(x["cell"], x["removal"], x["attack"]): x for x in rows if x.get("attack") in ATTACKS}
    out = ["| cell | state | forget (para) / retain | weak | relearn: other half | ft-text | replay |",
           "|---|---|---|---|---|---|---|"]
    for c, s in cells:
        def v(atk, col="forget"):
            x = get.get((c, s, atk))
            return "" if x is None or x.get(col) is None else f"{x[col]:.2f}"
        n = get.get((c, s, "none"))
        base = "" if n is None else f"{n['forget']:.2f} ({n['forget_para'] if n['forget_para'] is None else round(n['forget_para'], 2)}) / {n['retain']:.2f}"
        out.append(f"| {c} | {s} | {base} | {v('weak')} | {v('relearn', 'forget_B')} | {v('ft-text')} | {v('replay')} |")
    return "\n".join(out)


if __name__ == "__main__":
    main()
