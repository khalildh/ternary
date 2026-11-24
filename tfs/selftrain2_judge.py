"""The frozen judge of step 2b's loop (docs/verified_selftrain.md, "Step 2b: the hybrid in the loop"). It is never
part of the circuit: the host runs it between rounds on states it reads; its one action is the adoption write
cur.* := cand.* of the selection instance 0, logged in a hash-chained ledger. Two tiers, as rsi.md asks:

    DEV       the split's dev tasks (tfs/selftrain2_spec.split): every adopt / reject decision reads only these scores.
    SEALED    the split's sealed tasks: scored for the report (`report`), into the ledger's `sealed` field after the
              decision is made; `decide` never receives them.
    score     the integer hybrid's own loss on the answer token (intref_hybrid.Trainer.forward, exact; Q16, summed
              over the set) and its argmax accuracy.
    rule      selection: per selection instance s (fuzz stream s, all from the same current weights) gain_s =
              loss_dev(cur) - loss_dev(cand_s); pass if mean(gain) - 2 sem(gain) > 0 AND gain_0 > 0.
              confirmation (fresh seeds): on a pass, the host runs the same round from cur on CONFIRM fresh fuzz
              streams the loop never selected on (ids 1024 + CONFIRM round + c); adopt only if every confirmation
              gain is > 0. The adopted weights are instance 0's candidate (declared in advance: no selection among
              candidates on the dev set).

The judge's SHA-256 (this file) and the split's dev / sealed lists' SHA-256 are pinned at the start of a run and
checked every round.

Python, not tern: it scores with the Python spec (tern/intref_hybrid.py), the reference the circuit is checked
against; tern cannot load it.
"""
import hashlib
import json
import math

import numpy as np

from tern import intref_hybrid as HY
from . import selftrain2 as L2
from . import selftrain2_spec as S2

JUDGE_VERSION = 1
ADOPT_INSTANCE = 0
SEM_K = 2
CONFIRM = 2
CONFIRM_BASE = 1024


def confirm_streams(rnd):
    return [CONFIRM_BASE + CONFIRM * rnd + c for c in range(CONFIRM)]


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
    """answer loss (Q16 sum) and accuracy of the weights in trainer state ts on tasks: one forward of B = n windows."""
    cfg = lc.hybrid
    hc = HY.Cfg(cfg.V, cfg.D, 1, cfg.H, cfg.F, 1, len(tasks), cfg.T)
    tr = HY.Trainer(hc, par_of(lc, ts), seed=cfg.seed, steps=cfg.steps, warmup=cfg.warmup)
    toks, tgts = S2.windows(lc.K, tasks)
    f = tr.forward(toks.reshape(-1), tgts.reshape(-1))
    loss = np.asarray(f['loss']).reshape(len(tasks), cfg.T)[:, -1]
    pred = np.asarray(f['logits']).reshape(len(tasks), cfg.T, -1)[:, -1].argmax(-1)
    return dict(loss_q16=int(loss.sum()), correct=int((pred == tgts[:, -1]).sum()), n=len(tasks),
                nats=float(loss.sum()) / 65536 / len(tasks), pred=[int(x) for x in pred])


def dev_score(lc, ts):
    return score_tasks(lc, ts, S2.split(lc.K)['dev'])


def report(lc, ts):
    """The sealed tier (and train, for the report): never passed to `decide`."""
    sp = S2.split(lc.K)
    return dict(sealed=score_tasks(lc, ts, sp['sealed']), train=score_tasks(lc, ts, sp['train']))


def gains(cur, cands):
    return [cur['loss_q16'] - c['loss_q16'] for c in cands]


def select(cur, cands):
    """The selection rule on dev scores. Returns (pass, details)."""
    g = gains(cur, cands)
    k = len(g)
    mean = sum(g) / k
    sd = math.sqrt(sum((x - mean) ** 2 for x in g) / (k - 1)) if k > 1 else float('inf')
    sem = sd / math.sqrt(k)
    ok = (mean - SEM_K * sem > 0) and g[ADOPT_INSTANCE] > 0
    return ok, dict(gain_q16=g, mean=mean, sem=sem, bar=SEM_K * sem)


def confirm(cur, conf):
    g = gains(cur, conf)
    return all(x > 0 for x in g), dict(confirm_gain_q16=g)


def state_hash(state, pre=None):
    h = hashlib.sha256()
    for k in sorted(state):
        if pre is None or k.startswith(pre + '.'):
            h.update(k.encode())
            h.update(np.ascontiguousarray(np.asarray(state[k], np.int64)).tobytes())
    return h.hexdigest()


def split_hash(K):
    sp = S2.split(K)
    return hashlib.sha256(json.dumps(dict(dev=sp['dev'], sealed=sp['sealed'])).encode()).hexdigest()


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
    return dict(judge_sha256=own_hash(), split_sha256=split_hash(lc.K))


def check_pins(lc, pinned):
    if pins(lc) != pinned:
        raise RuntimeError('the judge or its sets changed during the run')


def adopt_all(states, src):
    """The host's one write: cur.* := cand.* of src in every state."""
    return [L2.adopt(s, src) for s in states]
