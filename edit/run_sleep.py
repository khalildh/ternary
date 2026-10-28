"""Sequential edits with sleep: wake writes facts into the edit layer's cube, sleep consolidates them into a slot of a
pre-allocated layer and resets the cube (edit/sleep.py; docs/sleep.md).

    uv run python -m grow runs/mix-d768-l12-v3-decay100m/step_268556 runs/sleep-base13/step_268556 \\
        --plan 0,1,2,3,4,5,6,7,8,n,9,10,11 --check 1
    uv run python -m edit.run_sleep [CKPT] --sleep-every 30 --n 100 [--log runs/fact-edit/sleep.jsonl]

CKPT: the edit model grown by one zero-output layer right after --edit-layer (the slot layer, --edit-layer + 1). The
facts and the measures are edit/run_sequential.py's (rome at the subject in batches of --batch, plain: no earlier
keys in the solve). --sleep-every 0: no sleep (run_sequential's L8 on the grown model). A stage evaluated right after a
sleep is the model as it is then: the cube reset, the facts in the slots.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import __main__ as E, core, evaluate as EV, facts as FS, model as M, sleep as SL
from .night import bracket
from .run_sequential import fact_list, generated, real_facts, stage_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default="runs/sleep-base13/step_268556")
    ap.add_argument("--edit-layer", type=int, default=8)
    ap.add_argument("--slot-layer", type=int, help="the grown zero-output layer (default: --edit-layer + 1)")
    ap.add_argument("--mu", type=float, default=0.0, help="weight of the sleep's locality term (sleep.text_stats)")
    ap.add_argument("--dream", type=int, default=0, help="dreams sampled per fast fact before each sleep (0: none)")
    ap.add_argument("--dream-keep", type=int, default=3, help="dreams kept per fact (by first-order influence)")
    ap.add_argument("--dream-extra", type=int, default=2, help="random dreams kept besides")
    ap.add_argument("--dream-temp", type=float, default=0.8)
    ap.add_argument("--dream-w", type=float, default=1.0, help="weight of the dreams' KL")
    ap.add_argument("--dream-mode", default="free", choices=["free", "recall", "mix"], help="sleep.dream's seeds")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--stages", type=int, nargs="+", default=[10, 30, 60, 100, 200, 300])
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--lam", type=float, default=0.1, help="rome's moment weight")
    ap.add_argument("--headroom", type=float, default=0.875)
    ap.add_argument("--sleep-every", type=int, default=30, help="facts per wake phase (0: never sleep)")
    ap.add_argument("--slots", type=int, default=10, help="slots the slot layer's pair columns are split into")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--on-policy", type=float, default=0.5, help="weight of the student's own continuations")
    ap.add_argument("--text", type=int, default=16, help="text windows (64 tokens) in the sleep objective")
    ap.add_argument("--text-w", type=float, default=1.0)
    ap.add_argument("--n-train", type=int, default=3, help="relation training prompts per fact in the sleep set")
    ap.add_argument("--n-old", type=int, default=60, help="earlier facts replayed per sleep")
    ap.add_argument("--n-contrast", type=int, default=30, help="made-up contrast subjects (with the 12 preserve "
                    "subjects)")
    ap.add_argument("--heldout-tokens", type=int, default=32768, help="0: no held-out loss")
    ap.add_argument("--name", default="")
    ap.add_argument("--log", default="runs/fact-edit/sleep.jsonl")
    ap.add_argument("--out", default="runs/fact-edit/tmp-sleep")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/NAME/state.npz (saved after every write "
                    "batch: the edited cubes and the progress)")
    a = ap.parse_args()
    mx.set_memory_limit(10 << 30)
    le = a.edit_layer
    ls = a.edit_layer + 1 if a.slot_layer is None else a.slot_layer
    name = a.name or (f"sleep{a.sleep_every}" if a.sleep_every else "no-sleep")
    from chat.prompts import Tokenizer
    facts = fact_list(a.n, Tokenizer(M.tokenizer_path(a.ckpt)))
    stages = [s for s in a.stages if s <= a.n]
    real = real_facts()
    edited = {f["subject"] for f in facts} | {f["subject"] for f in real}
    contrast = [FS.make(s, "-") for s in FS.PRESERVE_SUBJECTS] + \
        [FS.make(s, t) for s, t in generated(a.n_contrast + len(edited), seed=7) if s not in edited][:a.n_contrast]
    with bracket(f"sleep {name}: baseline"):
        ctx = E.Context(a.ckpt, chat=False)
        assert not ctx.par[f"{ls}.C"].any(), f"layer {ls}'s cube is not zero: not a grown slot layer"
        mom = {le: ctx.moment(le)}
        stats = SL.text_stats(ctx.fm, ls, core.text_windows(ctx.data, 64, 128, 3_000_000)) if a.mu else None
        r0 = EV.target_scores(ctx.cfg, ctx.base.par, ctx.tok, [(f["prompt"], f) for f in real])
    known0 = [s[0] for s in r0]
    base = ctx.base.par
    cols = SL.slots(ctx.fm.F ** 2, a.slots)
    par = base
    fast, held, sleeps = [], [], []
    n_done, t_write, t_sleep, logged = 0, 0.0, 0.0, []
    state = Path(a.out) / name / "state.npz"
    if a.resume and state.exists():
        z = np.load(state)
        par = dict(base, **{k: z[k] for k in z.files if k != "meta"})
        meta = json.loads(str(z["meta"]))
        n_done, t_write, t_sleep, sleeps, logged = (meta[k] for k in ("n_done", "t_write", "t_sleep", "sleeps",
                                                                       "logged"))
        held, fast = facts[:n_done - meta["n_fast"]], facts[n_done - meta["n_fast"]:n_done]
        ctx.fm.set_cubes(par, [le, ls])
        print(f"[{name}] resumed at {n_done} ({len(fast)} fast, {len(sleeps)} sleeps)", flush=True)

    def save():
        state.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(n_done=n_done, n_fast=len(fast), t_write=t_write, t_sleep=t_sleep, sleeps=sleeps, logged=logged)
        np.savez(state.with_suffix(".tmp.npz"), meta=json.dumps(meta),
                 **{n: par[n] for l in (le, ls) for n in (f"{l}.C", f"{l}.C.e")})
        state.with_suffix(".tmp.npz").replace(state)

    def stage():
        if n_done not in stages or n_done in logged:
            return
        with bracket(f"sleep {name}: evaluate at {n_done}"):
            row = dict(config=name, sleep_every=a.sleep_every, **stage_row(ctx, par, facts[:n_done], a.batch,
                                                                              a.sample, real, known0),
                       fast=len(fast), sleeps=sleeps, write_s=round(t_write), sleep_s=round(t_sleep),
                       args={k: v for k, v in vars(a).items() if k not in ("log", "out")})
            dst = Path(a.out) / name / f"n{n_done}" / ctx.ckpt.name   # (the stage's model, for a later held-out run)
            M.save_checkpoint(ctx.ckpt, dst, par, [le, ls])
            row["ckpt"] = str(dst)
            if a.heldout_tokens:
                row["mix_loss"] = EV.heldout(dst, "data/mix", tokens=a.heldout_tokens, batch=1)
        print(json.dumps({k: v for k, v in row.items() if k not in ("ok", "sleeps", "args")}), flush=True)
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
        with open(a.log, "a") as f:
            f.write(json.dumps(row) + "\n")
        logged.append(n_done)
        save()

    stage()                                           # (a resumed run's pending stage)
    silent = lambda s: None  # noqa: E731
    while n_done < len(facts):
        chunk = facts[n_done:min(n_done + a.batch, len(facts))]
        t0 = time.time()
        with bracket(f"sleep {name}: write {n_done}"):
            d = core.edit_rome(ctx.fm, ctx.tok, chunk, [le], "subject", a.lam, mom, log=silent)
            par, _ = M.apply_delta(par, d, rescale=True, headroom=a.headroom)
            ctx.fm.set_cubes(par, [le])
        t_write += time.time() - t0
        n_done += len(chunk)
        fast += chunk
        if a.sleep_every and len(fast) >= a.sleep_every:
            k = len(sleeps)
            assert k < a.slots, "out of slots"
            with bracket(f"sleep {name}: sleep {k}"):
                t0 = time.time()
                pre = [s[0] for s in EV.target_scores(ctx.cfg, par, ctx.tok, [(f["prompt"], f) for f in fast])]
                student = dict(par)
                student[f"{le}.C"], student[f"{le}.C.e"] = base[f"{le}.C"], base[f"{le}.C.e"]
                win = core.text_windows("data/mix/valid.bin", a.text, 64, 4_500_000 + k * a.text * 64)
                print(f"[{name}] sleep {k}: {len(fast)} fast facts into slot {k} ({len(cols[k])} columns)", flush=True)
                par, st = SL.consolidate(ctx.cfg, par, student, ctx.tok, fast, held, contrast, win, ls, cols[k],
                                         steps=a.steps, lr=a.lr, lam=a.on_policy, n_train=a.n_train, n_old=a.n_old,
                                         text_w=a.text_w, stats=stats, mu=a.mu, seed=k, dream_w=a.dream_w,
                                         dreams=dict(m=a.dream, keep=a.dream_keep, extra=a.dream_extra,
                                                     temp=a.dream_temp, mode=a.dream_mode) if a.dream else None)
                ctx.fm.set_cubes(par, [le, ls])
                gc.collect()                              # (the sleep's two float models, before the integer eval)
                post = [s[0] for s in EV.target_scores(ctx.cfg, par, ctx.tok, [(f["prompt"], f) for f in fast])]
                t_sleep += time.time() - t0
                sleeps.append(dict(k=k, n=n_done, pre=float(np.mean(pre)), post=float(np.mean(post)),
                                   s=round(time.time() - t0), **st))
                print(f"[{name}] sleep {k}: fast facts {np.mean(pre):.2f} before, {np.mean(post):.2f} after "
                      f"({time.time() - t0:.0f} s)", flush=True)
            held += fast
            fast = []
        save()
        stage()


if __name__ == "__main__":
    main()
