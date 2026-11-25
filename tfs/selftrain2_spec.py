"""Verified self-training, step 2b (docs/verified_selftrain.md, "Step 2b: the hybrid in the loop"): the task set, its
pre-registered split, fuzzer v2, the tool and the serializer, as the reference the circuit (tfs/selftrain2.py) is
checked against.

    tasks     a OP b with a, b in 0..K-1, OP add or sub (sub: a >= b, so the answer is >= 0); the answer r in 0..2K-2.
    split     every task ranked by SHA-256("selftrain-v2-split:K:a:op:b"); the first n_dev are DEV (the judge's
              adoption set), the next n_sealed SEALED (scored only for the final report, never by the judge's
              decisions), the rest TRAIN. n_dev = n_sealed = round(0.15 n). The fuzzer draws only from TRAIN.
    fuzz v2   u = lowbias32(prng_key(FUZZ_SEED, n + inst 2^20)) mod 2^16; the task TRAIN[u mod |TRAIN|] (TRAIN in rank
              order). The 2^16 mod |TRAIN| bias is part of the declared distribution.
    tool      calc's answer: tfs/calc.py `respond` on <|calc|> a OP b <|calc_eq|> (its decimal digits read back to a
              value).
    tokens    one token per value (0..2K-2), then ADD = 2K-1, SUB = 2K: V = 2K+1. A window is tok = [a, OP, b],
              tgt = [OP, b, r]; the answer is the target at position 2.

Python, not tern: the circuit's reference has to compose the Python spec (tern/intref_hybrid.py's Trainer), which
tern cannot load; the fuzzer, tool and serializer are also written in tern (examples/selftrain2_fuzz.tern), checked
against this module.
"""
import hashlib

import numpy as np

from tern import intref_bwd as B
from . import calc as C

FUZZ_VERSION = 2
FUZZ_SEED = 0x5E1F7A11 + (FUZZ_VERSION << 32)
SPLIT_SALT = "selftrain-v2-split"
DEV_FRAC = 0.15
N_MAX = (1 << 20) - 1
INST_MAX = (1 << 11) - 1

_LAY = C.Layout(100)


def vocab(K):
    return 2 * K + 1


def add_tok(K):
    return 2 * K - 1


def sub_tok(K):
    return 2 * K


def tool(a, op, b):
    """calc's response to <|calc|> a OP b <|calc_eq|> (tfs/calc.py `respond`), as a value."""
    call = _LAY.call(a, 'sub' if op else 'add', b)
    resp = C.respond(_LAY, [0] + call, len(call))
    assert resp[-1] == _LAY.DONE and all(t in _LAY.dval for t in resp[:-1]), resp
    return int(''.join(str(_LAY.dval[t]) for t in resp[:-1]))


def all_tasks(K):
    out = []
    for op in (0, 1):
        for a in range(K):
            for b in range(K):
                if op == 0 or a >= b:
                    out.append((a, op, b))
    return out


def rank_key(K, t):
    return hashlib.sha256(f"{SPLIT_SALT}:{K}:{t[0]}:{t[1]}:{t[2]}".encode()).hexdigest()


def split(K):
    """dict(train, dev, sealed): lists of (a, op, b, r), in rank order."""
    ts = sorted(all_tasks(K), key=lambda t: rank_key(K, t))
    n = len(ts)
    nd = int(round(DEV_FRAC * n))
    lab = [(a, op, b, tool(a, op, b)) for a, op, b in ts]
    return dict(dev=lab[:nd], sealed=lab[nd:2 * nd], train=lab[2 * nd:])


def fuzz_u(n, inst):
    key = B.prng_key(FUZZ_SEED, n + (inst << 20))
    return int(B.rnd32(np.array([0]), key)[0]) & 0xFFFF


def fuzz(K, n, inst, train=None):
    """The task (a, op, b) of tick n of fuzz stream inst."""
    train = train if train is not None else split(K)['train']
    a, op, b, _ = train[fuzz_u(n, inst) % len(train)]
    return a, op, b


def serialize(K, a, op, b, r):
    o = sub_tok(K) if op else add_tok(K)
    return np.array([a, o, b], np.int64), np.array([o, b, r], np.int64)


def windows(K, tasks):
    toks = np.stack([serialize(K, *t)[0] for t in tasks])
    tgts = np.stack([serialize(K, *t)[1] for t in tasks])
    return toks, tgts


# ---------------------------------------------------------------- baselines on a task set


def baselines(K, train, tasks):
    """Accuracy (count) and answer loss (nats per task) of the simple predictors on `tasks`: uniform over V tokens;
    the train answers' majority (and their marginal as a distribution, smoothed by one count per value);
    copy-the-second-operand; copy-the-first-operand."""
    import math
    V = vocab(K)
    rs = [t[3] for t in tasks]
    cnt = np.ones(2 * K - 1)
    for t in train:
        cnt[t[3]] += 1
    maj = int(cnt.argmax())
    pm = cnt / cnt.sum()
    return dict(
        n=len(tasks),
        uniform=dict(correct=len(tasks) / V, nats=math.log(V)),
        majority=dict(answer=maj, correct=sum(r == maj for r in rs),
                      nats=float(np.mean([-math.log(pm[r]) for r in rs]))),
        copy_b=dict(correct=sum(t[2] == t[3] for t in tasks)),
        copy_a=dict(correct=sum(t[0] == t[3] for t in tasks)),
    )
