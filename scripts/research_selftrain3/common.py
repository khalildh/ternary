"""Shared pieces of the step-2c sweep (docs/verified_selftrain.md "Step 2c"): a trainer of the integer hybrid at a
shape and sequence format, training on fuzzer v3's stream, scoring on a task set. Python: it drives the Python spec
(tern/intref_hybrid.py), which tern cannot load."""
import numpy as np

from tern import intref_hybrid as HY
from tfs import selftrain3_spec as S3


def init_par(hc, seed):
    """tfs/reglu_hybrid.init_par for any number of layers (the same draws, in mat_names / gain_names order)."""
    rng = np.random.default_rng(seed)
    par = {}
    for n, r, c in HY.mat_names(hc):
        par[n], par[n + '.e'] = HY.quantize_rows(rng.normal(0, 0.5, (r, c)))
    for n in HY.gain_names(hc):
        par[n] = (1 << 16) + rng.integers(-4096, 4097, hc.D)
    return par


def make(fmt, D, F, H, NL, model_seed, steps, warmup, lr=HY.LR, run_seed=1, **kw):
    hc = HY.Cfg(fmt.V, D, NL, H, F, 1, 1, fmt.T)
    return HY.Trainer(hc, init_par(hc, model_seed), seed=run_seed, steps=steps, warmup=warmup, lr=lr, **kw)


def score(tr, fmt, tasks, keep_loss=False):
    """exact-match count and answer loss (Q16 sum; nats per task) of the trainer's weights on tasks (one forward of
    B = n windows)."""
    toks, tgts = fmt.windows(tasks)
    ans = fmt.answer_tokens(tasks)
    ap = fmt.answer_pos()
    c = tr.cfg
    ec = HY.Cfg(c.V, c.D, c.NL, c.H, c.F, c.KVQ, len(tasks), c.T)
    tr.cfg = ec
    try:
        f = tr.forward(toks.reshape(-1), tgts.reshape(-1))
    finally:
        tr.cfg = c
    loss = np.asarray(f['loss']).reshape(len(tasks), c.T)[:, ap].sum(1)
    lg = np.asarray(f['logits']).reshape(len(tasks), c.T, -1)[:, ap]
    ok = (lg.argmax(-1) == ans).all(1)
    out = dict(loss_q16=int(loss.sum()), nats=float(loss.sum()) / 65536 / len(tasks), correct=int(ok.sum()),
               n=len(tasks), digit_acc=float((lg.argmax(-1) == ans).mean()))
    if keep_loss:
        out['per_task_q16'] = [int(x) for x in loss]
        out['ok'] = [int(x) for x in ok]
    return out


def train_stream(tr, fmt, train, inst, n0, k):
    for n in range(n0, n0 + k):
        _, (tok, tgt) = S3.example(fmt, n, inst, train)
        tr.step(tok, tgt)
