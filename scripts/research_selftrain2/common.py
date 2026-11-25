"""Shared pieces of the step-2b sweep (docs/verified_selftrain.md "Step 2b"): a trainer of the integer hybrid at a
shape, training on fuzzer v2's stream, scoring on a task set. Python: it drives the Python spec (intref_hybrid)."""
import numpy as np

from tern import intref_hybrid as HY
from tfs import reglu_hybrid as RH
from tfs import selftrain2_spec as S2


def make(K, D, F, H, model_seed, steps, warmup, lr=HY.LR, run_seed=1):
    cfg = RH.HybridConfig(V=S2.vocab(K), D=D, H=H, F=F, T=3, steps=steps, warmup=warmup, seed=run_seed)
    tr = HY.Trainer(cfg.hcfg(), RH.init_par(cfg, model_seed), seed=run_seed, steps=steps, warmup=warmup, lr=lr)
    return cfg, tr


def score(tr, K, tasks):
    """answer loss (Q16 sum, nats mean) and argmax accuracy of the trainer's weights on tasks (one forward of B = n
    windows)."""
    toks, tgts = S2.windows(K, tasks)
    c = tr.cfg
    ec = HY.Cfg(c.V, c.D, 1, c.H, c.F, 1, len(tasks), c.T)
    tr.cfg = ec
    try:
        f = tr.forward(toks.reshape(-1), tgts.reshape(-1))
    finally:
        tr.cfg = c
    loss = np.asarray(f['loss']).reshape(len(tasks), c.T)[:, -1]
    lg = np.asarray(f['logits']).reshape(len(tasks), c.T, -1)[:, -1]
    pred = lg.argmax(-1)
    return dict(loss_q16=int(loss.sum()), nats=float(loss.sum()) / 65536 / len(tasks),
                correct=int((pred == tgts[:, -1]).sum()), n=len(tasks), pred=[int(x) for x in pred])


def train_stream(tr, K, train, inst, n0, k):
    for n in range(n0, n0 + k):
        a, op, b = S2.fuzz(K, n, inst, train)
        tok, tgt = S2.serialize(K, a, op, b, S2.tool(a, op, b))
        tr.step(tok, tgt)
