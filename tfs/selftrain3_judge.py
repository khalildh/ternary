"""The frozen judge of step 2c's loop (docs/verified_selftrain.md, "Step 2c: a loop that learns"). It is never part of
the circuit: the host runs it at checkpoints on states it reads; its one action is the adoption write cur.* := cand.*
of the loop's instance (stream 0), logged in a hash-chained ledger.

    DEV       the split's dev tasks (tfs/selftrain3_spec.split): every adopt / reject decision reads only these.
    SEALED    the split's sealed tasks: scored for the report only (`report`); `select` / `confirm` never see them.
    score     per task: exact match of the answer (every output position's argmax, intref_hybrid.Trainer.forward,
              exact) and the answer loss (Q16, summed over the output positions).
    select    the candidate checkpoint vs cur, paired over the dev tasks: d_i = ok_i(cand) - ok_i(cur) in {-1, 0, 1};
              pass if mean(d) - 2 sem(d) > 0 (sem = sd(d) / sqrt(n_dev)): a win beyond the dev set's sampling noise.
    confirm   (fresh seeds) on a pass: CONFIRM replicate trajectories from cur on fresh fuzz streams the loop never
              trained or selected on, each trained as many steps as the candidate has since cur, are scored on dev;
              with G = [gain(cand), gain(rep_1), ..] (gain = dev exact matches minus cur's), adopt only if every
              replicate's gain is > 0 and mean(G) - 2 sem(G) > 0: a win beyond data-order (seed) noise. The weights
              adopted are the candidate's (declared in advance: never a replicate, never a choice among checkpoints).

The judge's SHA-256 (this file) and the split's SHA-256 are pinned at the start of a run and checked every round.

Python, not tern: it scores with the Python spec (tern/intref_hybrid.py), the reference the circuit is checked
against; tern cannot load it.
"""
import hashlib
import json
import math

import numpy as np

from tern import intref_hybrid as HY
from . import selftrain3_spec as S3

JUDGE_VERSION = 3
SEM_K = 2
CONFIRM = 2
CONFIRM_BASE = 1024


def confirm_streams(k):
    """the fresh streams of the k-th confirmation set (one set per adoption epoch)."""
    return [CONFIRM_BASE + CONFIRM * k + c for c in range(CONFIRM)]


def par_of(lc, ts):
    """intref_hybrid parameters from a trainer state (tfs/reglu_hybrid.ports' names)."""
    cfg = lc.hybrid
    par = {}
    for n, r, c in cfg.mats():
        par[n] = np.asarray(ts[f'{n}.P'], np.int64).reshape(r, c)
        par[n + '.e'] = np.asarray(ts[f'{n}.e'], np.int64).reshape(r)
    for n in cfg.gains():
        par[n] = np.asarray(ts[f'{n}.P'], np.int64).reshape(cfg.D)
    return par


def score_tasks(lc, ts, tasks):
    """per-task exact match and answer loss of the weights in trainer state ts: one forward of B = n windows."""
    cfg, fmt = lc.hybrid, lc.fmt
    hc = HY.Cfg(cfg.V, cfg.D, 1, cfg.H, cfg.F, 1, len(tasks), cfg.T)
    tr = HY.Trainer(hc, par_of(lc, ts), seed=cfg.seed, steps=cfg.steps, warmup=cfg.warmup, lr=cfg.lr)
    toks, tgts = fmt.windows(tasks)
    ans = fmt.answer_tokens(tasks)
    ap = fmt.answer_pos()
    f = tr.forward(toks.reshape(-1), tgts.reshape(-1))
    loss = np.asarray(f['loss']).reshape(len(tasks), cfg.T)[:, ap].sum(1)
    pred = np.asarray(f['logits']).reshape(len(tasks), cfg.T, -1)[:, ap].argmax(-1)
    ok = (pred == ans).all(1)
    return dict(correct=int(ok.sum()), n=len(tasks), loss_q16=int(loss.sum()),
                nats=float(loss.sum()) / 65536 / len(tasks), digit_acc=float((pred == ans).mean()),
                ok=ok.astype(np.int64), loss=loss.astype(np.int64))


def brief(s):
    return {k: v for k, v in s.items() if k not in ('ok', 'loss')}


def dev_score(lc, ts):
    return score_tasks(lc, ts, S3.split(lc.N)['dev'])


def report(lc, ts):
    """The sealed tier (and the train set's first 2000 tasks, for the report): never passed to select / confirm."""
    sp = S3.split(lc.N)
    return dict(sealed=brief(score_tasks(lc, ts, sp['sealed'])), train=brief(score_tasks(lc, ts, sp['train'][:2000])))


def mean_sem(x):
    x = [float(v) for v in x]
    k = len(x)
    m = sum(x) / k
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (k - 1)) if k > 1 else float('inf')
    return m, sd / math.sqrt(k)


def select(cur, cand):
    """The selection rule on dev scores, paired over the dev tasks. Returns (pass, details)."""
    d = cand['ok'] - cur['ok']
    m, sem = mean_sem(d)
    ok = m - SEM_K * sem > 0
    return ok, dict(gain=int(d.sum()), fixed=int((d > 0).sum()), broke=int((d < 0).sum()), mean=m, sem=sem,
                    bar=SEM_K * sem)


def confirm(cur, cand, reps):
    """The confirmation rule over the candidate's and the fresh replicates' dev gains (exact-match counts)."""
    g = [cand['correct'] - cur['correct']] + [r['correct'] - cur['correct'] for r in reps]
    m, sem = mean_sem(g)
    ok = all(x > 0 for x in g[1:]) and m - SEM_K * sem > 0
    return ok, dict(confirm_gains=g, confirm_mean=m, confirm_bar=SEM_K * sem)


def state_hash(state, pre=None):
    h = hashlib.sha256()
    for k in sorted(state):
        if pre is None or k.startswith(pre + '.'):
            h.update(k.encode())
            h.update(np.ascontiguousarray(np.asarray(state[k], np.int64)).tobytes())
    return h.hexdigest()


class Ledger:
    """A hash-chained log of the judge's decisions and the host's writes."""

    def __init__(self):
        self.entries, self.head = [], '0' * 64

    def add(self, **e):
        e = dict(e, prev=self.head)
        self.head = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()
        e['hash'] = self.head
        self.entries.append(e)
        return e

    @staticmethod
    def check(entries):
        head = '0' * 64
        for e in entries:
            body = {k: v for k, v in e.items() if k != 'hash'}
            if body['prev'] != head:
                return False
            head = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            if head != e['hash']:
                return False
        return True


def own_hash():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def pins(lc):
    return dict(judge_sha256=own_hash(), split_sha256=S3.split_hash(lc.N))


def check_pins(lc, pinned):
    if pins(lc) != pinned:
        raise RuntimeError('the judge or its sets changed during the run')
