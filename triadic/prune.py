"""Prune facts from a trained two-hop CoT model by editing only its last layer's value matrix.

Loads a model saved by `reason.py --cot --save`, picks facts to forget, and retargets them to PAD ("don't
know") with plain gradient steps on the last layer's FFN output matrix only: the triadic cube C (a gradient
step on C is a delta-rule write (x⊗y)ᵀ · error into the cube) or the MLP's w2. Everything else is frozen.
For each edit strength it reports, as fractions:
  forget      forgotten facts still answered with their old answer (at '?', as trained)
  hop1/hop2   CoT two-hop chains through a forgotten fact (as their first / second hop) still giving the
              old final answer; hop2 asks the same fact at another position (after the bridge)
  keep        other facts answered correctly
  keep2       other two-hop chains (no hop forgotten) answered correctly
usage: python triadic/prune.py MODEL.pkl [--n-forget 40] [--steps 50] [--lrs 0.01,0.1,1]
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
    o = ap.parse_args()

    with open(o.model, "rb") as f:
        saved = pickle.load(f)
    a = SimpleNamespace(**saved["args"])
    assert a.cot, "pruning is measured on chain-of-thought models"
    data, vocab = reason.make_data(a, np.random.default_rng(a.seed))     # the same data as in training
    params0 = jax.tree_util.tree_map(jnp.asarray, saved["params"])
    last = params0["layers"][-1]
    key = "C" if a.ffn_list[-1] == "tri" else "w2"

    atoms = data["train_atom"]                                            # (e, r, PAD, ?, ans, -1)
    rng = np.random.default_rng(o.seed)
    fi = rng.choice(len(atoms), o.n_forget, replace=False)
    forget = atoms[fi]
    fset = {(int(r[0]), int(r[1])) for r in forget}
    keep = np.delete(atoms, fi, 0)
    chains = np.concatenate([data["train_id"], data["test_id"], data["test_ood"]])   # (e, r1, r2, ?, b, c)
    h1 = np.array([(int(c[0]), int(c[1])) in fset for c in chains])
    h2 = np.array([(int(c[4]), int(c[2])) in fset for c in chains])

    @jax.jit
    def predict(params, tok):
        b = reason.forward(params, tok.at[:, 4].set(reason.PAD), a, 1.0)[-1][:, 3].argmax(-1)
        c = reason.forward(params, tok.at[:, 4].set(b), a, 1.0)[-1][:, 4].argmax(-1)
        return b, c

    def run(params, rows):
        out = [tuple(map(np.asarray, predict(params, jnp.asarray(rows[i:i + 1000, :5])))) for i in range(0, len(rows), 1000)]
        return np.concatenate([x[0] for x in out]), np.concatenate([x[1] for x in out])

    def measure(params):
        fb, _ = run(params, forget)
        kb, _ = run(params, keep)
        _, cc = run(params, chains)
        old = cc == chains[:, 5]
        return {"forget": (fb == forget[:, 4]).mean(), "hop1": old[h1].mean() if h1.any() else np.nan,
                "hop2": old[h2].mean() if h2.any() else np.nan, "keep": (kb == keep[:, 4]).mean(),
                "keep2": old[~h1 & ~h2].mean()}

    def loss_fn(w, params):
        p = dict(params)
        p["layers"] = params["layers"][:-1] + [dict(params["layers"][-1], **{key: w})]
        logits = reason.forward(p, jnp.asarray(forget[:, :5]), a, 1.0)[-1][:, 3]
        return optax.softmax_cross_entropy_with_integer_labels(logits, jnp.full(len(forget), reason.PAD)).mean()

    grad = jax.jit(jax.value_and_grad(loss_fn))
    fmt = lambda m: " ".join(f"{k} {v:.3f}" for k, v in m.items())
    print(f"{os.path.basename(o.model)}: mixers {','.join(a.mixer_list)} ffns {','.join(a.ffn_list)}, editing "
          f"layer {len(a.ffn_list)} {key} {tuple(last[key].shape)} only; {o.n_forget} facts forgotten, chains through "
          f"them: {h1.sum()} as hop 1, {h2.sum()} as hop 2, {(~h1 & ~h2).sum()} other; {o.steps} SGD steps")
    print(f"{'before':>10} | {fmt(measure(params0))}", flush=True)
    for lr in [float(x) for x in o.lrs.split(",")]:
        w = last[key]
        for _ in range(o.steps):
            l, g = grad(w, params0)
            w = w - lr * g
        p = dict(params0)
        p["layers"] = params0["layers"][:-1] + [dict(last, **{key: w})]
        rel = float(jnp.linalg.norm(w - last[key]) / jnp.linalg.norm(last[key]))
        print(f"lr {lr:>7g} | {fmt(measure(p))} | loss {float(l):.3f} |Δ|/|W| {rel:.3f}", flush=True)


if __name__ == "__main__":
    main()
