"""The frozen judge of the verified self-training loop (docs/verified_selftrain.md, step 1). It is never part of the
circuit: the host runs it between rounds on states it reads, and its one action is the adoption write
cur.* := cand.*, logged in a hash-chained ledger.

    held-out set   the fuzzer's whole support: the 15 calc tasks a OP b (tfs/selftrain.tasks), fixed. The circuit
                   never sees the judge or its scores, but the set's tasks are the training distribution's (with
                   15 tasks there is no disjoint split worth the name).
    score          the integer model's own loss on the answer token (intref_train.forward, exact; Q16, summed over
                   the 15 tasks) and the argmax accuracy on it.
    rule           per instance s (fuzz stream s, same start): gain_s = loss(cur) - loss(cand_s). Adopt only if
                   mean(gain) - 2 sem(gain) > 0 over the instances AND gain_0 > 0; the adopted weights are
                   instance 0's candidate (declared in advance, not the best one: no selection on the judge's set).

Python, not tern: it scores with the Python spec (tern/intref_train.py's forward), the reference the circuit is
checked against, and drives the Python circuit runs; tern can load neither.
"""
import hashlib
import json
import math

import numpy as np

from tern import intref as R
from tern import intref_train as RT
from . import reglu_block as RB
from . import selftrain as ST

JUDGE_VERSION = 1
ADOPT_INSTANCE = 0
SEM_K = 2


def model_of(cfg, ts):
    """An IntModel from a block trainer state (the names of tfs/reglu_block.ports)."""
    m = RB.init_model(cfg, 0)          # the constant entries: shapes, shifts, bits, tables
    m['embed.q'] = np.asarray(ts['E8'], np.int8).reshape(cfg.V, cfg.D)
    m['embed.scale'] = np.asarray(ts['Es'], np.int64)
    for k in cfg.gain_dims():
        key = 'norm' if k == 'norm' else f'layers.0.{k}'
        m[key] = np.asarray(ts[f'g.{k}'], np.int32)
    for j, k in enumerate(RB.LINEARS):
        m[f'layers.0.{k}.codes'] = np.asarray(ts[f'W.{k}'], np.int8)
        m[f'layers.0.{k}.scale'] = np.array(int(np.asarray(ts['scales']).reshape(-1)[j]), np.int64)
    return R.IntModel(m)


def held_out():
    tk = ST.tasks()
    toks = np.stack([ST.serialize(a, op, b, r)[0] for a, op, b, r in tk])
    tgts = np.stack([ST.serialize(a, op, b, r)[1] for a, op, b, r in tk])
    return toks, tgts


def score(cfg, ts):
    toks, tgts = held_out()
    tape = RT.forward(model_of(cfg, ts), toks, tgts, exact=True)
    f = tape.final
    loss = np.asarray(f['loss'])[:, -1]                    # Q16, the answer position
    pred = np.asarray(f['logits'])[:, -1].argmax(-1)
    return dict(loss_q16=int(loss.sum()), correct=int((pred == tgts[:, -1]).sum()), n=len(tgts),
                mean_nats=float(loss.sum()) / 65536 / len(tgts), pred=[int(x) for x in pred])


def decide(cur, cands):
    """cur: score of the current weights; cands: scores per instance. Returns (adopt, details)."""
    g = [cur['loss_q16'] - c['loss_q16'] for c in cands]
    k = len(g)
    mean = sum(g) / k
    sd = math.sqrt(sum((x - mean) ** 2 for x in g) / (k - 1)) if k > 1 else float('inf')
    sem = sd / math.sqrt(k)
    adopt = (mean - SEM_K * sem > 0) and g[ADOPT_INSTANCE] > 0
    return adopt, dict(gain_q16=g, mean=mean, sem=sem, bar=SEM_K * sem)


def state_hash(state, pre):
    h = hashlib.sha256()
    for k in sorted(state):
        if k.startswith(pre + '.'):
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


def judge_round(cfg, rnd, states, ledger, pinned=None):
    """Score every instance's candidate against the (shared) current weights; on a win write cur := cand of
    ADOPT_INSTANCE into every instance's state (the host's one write). Returns the new states and the entry.
    pinned: the judge's SHA-256 fixed before the run; every round checks it (rsi.md, boundary 1)."""
    jh = own_hash()
    if pinned is not None and jh != pinned:
        raise RuntimeError('the judge changed during the run')
    cur = score(cfg, ST.trainer_part(states[0], 'cur'))
    cands = [score(cfg, ST.trainer_part(s, 'cand')) for s in states]
    adopt, det = decide(cur, cands)
    entry = dict(round=rnd, judge_version=JUDGE_VERSION, judge_sha256=jh, cur=cur, cands=cands, adopt=adopt, **det,
                 cur_hash=state_hash(states[0], 'cur'))
    if adopt:
        src = states[ADOPT_INSTANCE]
        new = []
        for s in states:
            s2 = dict(s)
            for k in src:
                if k.startswith('cand.'):
                    s2['cur.' + k[5:]] = np.array(src[k], np.int64)
            new.append(s2)
        states = new
        entry['write'] = dict(what='cur.* := cand.* of instance %d' % ADOPT_INSTANCE,
                              new_cur_hash=state_hash(states[0], 'cur'))
    return states, ledger.add(**entry)
