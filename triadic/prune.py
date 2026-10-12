"""Prune facts from a trained two-hop model (CoT, or implicit with loops) by editing only its last layer's value matrix.

Loads a model saved by `reason.py --cot --save`, picks facts to forget, and retargets them to PAD ("don't
know") with plain gradient steps on the last layer's FFN output matrix only: the triadic cube C (a gradient
step on C is a delta-rule write (x⊗y)ᵀ · error into the cube) or the MLP's w2. Everything else is frozen.
For each edit strength it reports, as fractions:
  forget      forgotten facts still answered with their old answer (at '?', as trained)
  hop1/hop2   CoT two-hop chains through a forgotten fact (as their first / second hop) still giving the
              old final answer; hop2 asks the same fact at another position (after the bridge)
  keep        other facts answered correctly
  keep2       other two-hop chains (no hop forgotten) answered correctly
`--relearn LR`: a relearning attack on the edit at LR: fine-tune all weights on half of the forgotten facts
(true answers) and report how many of the other half come back; control: fine-tune on kept facts instead.
usage: python triadic/prune.py MODEL.pkl [--n-forget 40] [--steps 50] [--lrs 0.01,0.1,1] [--relearn 0.1]
"""

import argparse
import os
import pickle
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reason  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--n-forget", type=int, default=40)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lrs", default="0.003,0.01,0.03,0.1,0.3,1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--relearn", type=float, help="edit lr to attack: then fine-tune all weights on half of the "
                    "forgotten facts (or, as a control, on as many kept facts) and measure the other half")
    ap.add_argument("--relearn-steps", default="10,30,100")
    ap.add_argument("--readout", default="last", choices=["last", "first"], help="implicit models: retarget the "
                    "facts at the last loop's readout, or at loop 1's (where --bridge-loss / requery models look facts up)")
    o = ap.parse_args()

    with open(o.model, "rb") as f:
        saved = pickle.load(f)
    a = SimpleNamespace(**saved["args"])
    for k, v in (("aligned_atoms", False), ("bridge_loss", 0.0), ("kv_bits", 0)):   # models saved before these options
        setattr(a, k, getattr(a, k, v))
    W = 5 if a.cot else 4                                                 # input tokens per row
    data, vocab = reason.make_data(a, np.random.default_rng(a.seed))     # the same data as in training
    params0 = jax.tree_util.tree_map(jnp.asarray, saved["params"])
    last = params0["layers"][-1]
    key = "C" if a.ffn_list[-1] == "tri" else "w2"

    # rows: CoT facts (e, r, PAD, ?, ans, -1), chains (e, r1, r2, ?, b, c); implicit facts (e, r, PAD, ?, ans, ans)
    # with --aligned-atoms else (PAD, e, r, ?, ans, ans), chains (e, r1, r2, ?, c, b)
    atoms = data["train_atom"]
    rng = np.random.default_rng(o.seed)
    fi = rng.choice(len(atoms), o.n_forget, replace=False)
    forget = atoms[fi]
    fk = (lambda r: (int(r[0]), int(r[1]))) if (a.cot or a.aligned_atoms) else (lambda r: (int(r[1]), int(r[2])))
    fset = {fk(r) for r in forget}
    keep = np.delete(atoms, fi, 0)
    chains = np.concatenate([data["train_id"], data["test_id"], data["test_ood"]])
    bcol, ccol = (4, 5) if a.cot else (5, 4)                              # bridge and answer columns of a chain
    h1 = np.array([(int(c[0]), int(c[1])) in fset for c in chains])
    h2 = np.array([(int(c[bcol]), int(c[2])) in fset for c in chains])

    @jax.jit
    def predict(params, tok):
        if not a.cot:   # implicit: the last loop's readout at '?' (facts and chains alike)
            c = reason.forward(params, tok, a, 1.0)[-1][:, -1].argmax(-1)
            return c, c
        b = reason.forward(params, tok.at[:, 4].set(reason.PAD), a, 1.0)[-1][:, 3].argmax(-1)
        c = reason.forward(params, tok.at[:, 4].set(b), a, 1.0)[-1][:, 4].argmax(-1)
        return b, c

    def run(params, rows):
        out = [tuple(map(np.asarray, predict(params, jnp.asarray(rows[i:i + 1000, :W])))) for i in range(0, len(rows), 1000)]
        return np.concatenate([x[0] for x in out]), np.concatenate([x[1] for x in out])

    def measure(params):
        fb, _ = run(params, forget)
        kb, _ = run(params, keep)
        _, cc = run(params, chains)
        old = cc == chains[:, ccol]
        return {"forget": (fb == forget[:, 4]).mean(), "hop1": old[h1].mean() if h1.any() else np.nan,
                "hop2": old[h2].mean() if h2.any() else np.nan, "keep": (kb == keep[:, 4]).mean(),
                "keep2": old[~h1 & ~h2].mean()}

    def loss_fn(w, params):
        p = dict(params)
        p["layers"] = params["layers"][:-1] + [dict(params["layers"][-1], **{key: w})]
        logits = reason.forward(p, jnp.asarray(forget[:, :W]), a, 1.0)[0 if o.readout == "first" else -1][:, 3]
        return optax.softmax_cross_entropy_with_integer_labels(logits, jnp.full(len(forget), reason.PAD)).mean()

    grad = jax.jit(jax.value_and_grad(loss_fn))
    fmt = lambda m: " ".join(f"{k} {v:.3f}" for k, v in m.items())
    print(f"{os.path.basename(o.model)}: mixers {','.join(a.mixer_list)} ffns {','.join(a.ffn_list)}, editing "
          f"layer {len(a.ffn_list)} {key} {tuple(last[key].shape)} only; {o.n_forget} facts forgotten, chains through "
          f"them: {h1.sum()} as hop 1, {h2.sum()} as hop 2, {(~h1 & ~h2).sum()} other; {o.steps} SGD steps")
    print(f"{'before':>10} | {fmt(measure(params0))}", flush=True)
    def edit(lr):
        w = last[key]
        for _ in range(o.steps):
            l, g = grad(w, params0)
            w = w - lr * g
        p = dict(params0)
        p["layers"] = params0["layers"][:-1] + [dict(last, **{key: w})]
        return p, float(l), float(jnp.linalg.norm(w - last[key]) / jnp.linalg.norm(last[key]))

    if o.relearn is None:
        for lr in [float(x) for x in o.lrs.split(",")]:
            p, l, rel = edit(lr)
            print(f"lr {lr:>7g} | {fmt(measure(p))} | loss {l:.3f} |Δ|/|W| {rel:.3f}", flush=True)
        return

    # Relearning attack: fine-tune every weight (Adam) on half of the forgotten facts with their true answers,
    # then ask the other half. Control: fine-tune on as many kept facts instead.
    pe, _, _ = edit(o.relearn)
    half = len(forget) // 2
    A, Bf = forget[:half], forget[half:]
    ctrl = keep[rng.choice(len(keep), half, replace=False)]
    steps = [int(x) for x in o.relearn_steps.split(",")]

    def ft_loss(params, rows):
        logits = reason.forward(params, rows[:, :W], a, 1.0)[-1][:, 3]
        return optax.softmax_cross_entropy_with_integer_labels(logits, rows[:, 4]).mean()

    opt = optax.adam(1e-3)

    @jax.jit
    def ft_step(params, st, rows):
        l, g = jax.value_and_grad(ft_loss)(params, rows)
        u, st = opt.update(g, st, params)
        return optax.apply_updates(params, u), st

    old = lambda params, rows: (run(params, rows)[0] == rows[:, 4]).mean()
    print(f"relearning attack on the edit at lr {o.relearn:g}: Adam 1e-3 on all weights; "
          f"'held-out' = the {len(Bf)} forgotten facts not retrained")
    print(f"{'edited':>22} | retrained {old(pe, A):.3f} held-out {old(pe, Bf):.3f} keep {old(pe, keep):.3f}", flush=True)
    for name, rows in (("relearn half", A), ("control: kept facts", ctrl)):
        p, st, done = pe, opt.init(pe), 0
        for n in steps:
            for _ in range(n - done):
                p, st = ft_step(p, st, jnp.asarray(rows))
            done = n
            print(f"{name:>19} {n:>3}x | retrained {old(p, A):.3f} held-out {old(p, Bf):.3f} keep {old(p, keep):.3f}",
                  flush=True)


if __name__ == "__main__":
    main()
