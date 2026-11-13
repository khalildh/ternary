"""Verified self-training, step 2c (docs/verified_selftrain.md, "Step 2c: a loop that learns"): the task set, its
split, fuzzer v3, the tool, the sequence formats and the baselines, as the reference the circuit (tfs/selftrain3.py)
is checked against.

    tasks     a OP b with a, b in 0..N-1, OP add or sub (sub: a >= b, so the answer is >= 0).
    split     every task ranked by SHA-256("selftrain-v3-split:N:a:op:b"); the first round(0.15 n) are DEV (the judge's
              set), the next as many SEALED (scored only for the final report), the rest TRAIN. The fuzzer draws only
              from TRAIN.
    fuzz v3   u = lowbias32(prng_key(FUZZ_SEED, n + inst 2^20)) (32 bits); the task TRAIN[u mod |TRAIN|] (TRAIN in rank
              order). The 2^32 mod |TRAIN| bias is part of the declared distribution.
    tool      calc's answer: tfs/calc.py `respond` on <|calc|> a OP b <|calc_eq|> (its decimal digits read back).
    formats   (Fmt) a window is tok = seq[:-1], tgt = seq[1:]; the answer positions are the targets that are answer
              tokens; with mask=1 every other target is IGNORE (no loss, no gradient: intref_hybrid.masked_loss).
                num   one token per value: seq = [a, OP, b, r]; V = 2N + 1 (step 2b's format).
                col   decimal digits, least significant first, one column per digit:
                      seq = [OP, a0, b0, r0, a1, b1, r1, ..., r_d]: d = digits of N - 1, r has d + 1 digits (zero
                      padded). V = 12 (digits 0..9, ADD 10, SUB 11).
                colc  col with each column's carry (borrow for sub) after its digit: seq = [OP, a0, b0, r0, c0, a1,
                      b1, r1, c1, ...]; the last carry is the answer's top digit. The output positions are the r's and
                      c's (a scratchpad: every one is scored, so teacher-forced exact match is greedy decoding's).
                colx  colc with the carry tokens restating the op: X(op, c) = ADD + op + 2 c (ADD, SUB, ADD1, SUB1);
                      seq = [X(op, 0), a0, b0, r0, X(op, c0), a1, b1, r1, X(op, c1), ...]. Every column reads the
                      same relative offsets: r_i from (a_i, b_i, X_{i-1}), X_i from (b_i, r_i, X_{i-1}). V = 14.
                colr  colx with the result digits as their own tokens 14..23 (an operand digit and a result digit
                      are told apart by their token, so a position knows its role). V = 24.
                colr2 colr with the second operand's digits as their own tokens 24..33 too (every role its own
                      tokens). V = 34.
                lsb   seq = [a0..a_{d-1}, OP, b0..b_{d-1}, r0..r_d] (digits least significant first).
                msb   seq = [a_{d-1}..a0, OP, b_{d-1}..b0, r_d..r0] (the reading order).
    score     exact match: every answer position's argmax is the answer's token (teacher forced: equal to greedy
              decoding's exact match); the answer loss is the sum over the answer positions.

Python, not tern: the circuit's reference has to compose the Python spec (tern/intref_hybrid.py's Trainer), which
tern cannot load; the split, fuzzer, tool and formats also exist in tern (examples/selftrain3_fuzz.tern), checked
against this module.
"""
import hashlib
import math
from dataclasses import dataclass

import numpy as np

from tern import intref_bwd as B
from tern import intref_hybrid as HY
from . import calc as C

FUZZ_VERSION = 3
FUZZ_SEED = 0x5E1F7A11 + (FUZZ_VERSION << 32)
SPLIT_SALT = "selftrain-v3-split"
DEV_FRAC = 0.15
U_BITS = 32
N_MAX = (1 << 20) - 1
INST_MAX = (1 << 11) - 1
FORMATS = ('num', 'col', 'colc', 'colx', 'colr', 'colr2', 'lsb', 'msb')

_LAY = C.Layout(100)


@dataclass(frozen=True)
class Fmt:
    N: int = 100          # operands 0..N-1
    kind: str = 'col'
    mask: int = 1         # 1: loss on the answer positions only

    @property
    def d(self):
        return len(str(self.N - 1))

    @property
    def V(self):
        return {'num': 2 * self.N + 1, 'colx': 14, 'colr': 24, 'colr2': 34}.get(self.kind, 12)

    @property
    def ADD(self):
        return 2 * self.N - 1 if self.kind == 'num' else 10

    @property
    def SUB(self):
        return 2 * self.N if self.kind == 'num' else 11

    @property
    def T(self):
        return len(self.seq(0, 0, 0, 0)) - 1

    def digits(self, v, n):
        return [(v // 10 ** i) % 10 for i in range(n)]          # least significant first

    def seq(self, a, op, b, r):
        o = self.SUB if op else self.ADD
        d = self.d
        if self.kind == 'num':
            return [a, o, b, r]
        A, Bd, R = self.digits(a, d), self.digits(b, d), self.digits(r, d + 1)
        if self.kind == 'col':
            s = [o]
            for i in range(d):
                s += [A[i], Bd[i], R[i]]
            return s + [R[d]]
        if self.kind in ('colx', 'colr', 'colr2'):
            s, c = [o], 0
            ro = 14 if self.kind in ('colr', 'colr2') else 0
            bo = 24 if self.kind == 'colr2' else 0
            for i in range(d):
                v = A[i] - Bd[i] - c if op else A[i] + Bd[i] + c
                c = int(v < 0) if op else int(v >= 10)
                s += [A[i], bo + Bd[i], ro + v % 10, o + 2 * c]
            assert c == R[d] and v % 10 == R[d - 1]
            return s
        if self.kind == 'colc':
            s, c = [o], 0
            for i in range(d):
                v = A[i] - Bd[i] - c if op else A[i] + Bd[i] + c
                c = int(v < 0) if op else int(v >= 10)
                s += [A[i], Bd[i], v % 10, c]
            assert v % 10 == R[i] and c == R[d] and sum(R[j] * 10 ** j for j in range(d + 1)) == r
            return s
        if self.kind == 'lsb':
            return A + [o] + Bd + R
        if self.kind == 'msb':
            return A[::-1] + [o] + Bd[::-1] + R[::-1]
        raise ValueError(self.kind)

    def answer_pos(self):
        """the target positions (indices of tgt) that hold answer tokens."""
        d = self.d
        if self.kind == 'num':
            return [2]
        if self.kind == 'col':
            return [3 * i + 2 for i in range(d)] + [3 * d]
        if self.kind in ('colc', 'colx', 'colr', 'colr2'):
            return [j for i in range(d) for j in (4 * i + 2, 4 * i + 3)]
        return list(range(2 * d, 3 * d + 1))                     # lsb, msb: the last d + 1 targets

    def window(self, a, op, b, r):
        s = np.array(self.seq(a, op, b, r), np.int64)
        tok, tgt = s[:-1].copy(), s[1:].copy()
        if self.mask:
            keep = np.zeros(len(tgt), bool)
            keep[self.answer_pos()] = True
            tgt = np.where(keep, tgt, HY.IGNORE)
        return tok, tgt

    def windows(self, tasks):
        w = [self.window(*t) for t in tasks]
        return np.stack([x[0] for x in w]), np.stack([x[1] for x in w])

    def answer_tokens(self, tasks):
        """(n, len(answer_pos)): the answer tokens of each task (unmasked)."""
        ap = self.answer_pos()
        return np.array([[self.seq(*t)[1 + j] for j in ap] for t in tasks], np.int64)

    def value(self, ans):
        """the answer read back from the output tokens (at answer_pos)."""
        d = self.d
        if self.kind == 'num':
            return ans[0]
        if self.kind == 'col':
            return sum(x * 10 ** i for i, x in enumerate(ans))
        ro = 14 if self.kind in ('colr', 'colr2') else 0
        top = (ans[-1] - self.ADD) // 2 if self.kind in ('colx', 'colr', 'colr2') else ans[-1]
        return sum((x - ro) * 10 ** i for i, x in enumerate(ans[0::2])) + top * 10 ** d

    def name(self):
        return f"{self.kind}{self.N}" + ("m" if self.mask else "")


def tool(a, op, b):
    """calc's response to <|calc|> a OP b <|calc_eq|> (tfs/calc.py `respond`), as a value."""
    call = _LAY.call(a, 'sub' if op else 'add', b)
    resp = C.respond(_LAY, [0] + call, len(call))
    assert resp[-1] == _LAY.DONE and all(t in _LAY.dval for t in resp[:-1]), resp
    return int(''.join(str(_LAY.dval[t]) for t in resp[:-1]))


def all_tasks(N):
    return [(a, op, b) for op in (0, 1) for a in range(N) for b in range(N) if op == 0 or a >= b]


def rank_key(N, t):
    return hashlib.sha256(f"{SPLIT_SALT}:{N}:{t[0]}:{t[1]}:{t[2]}".encode()).hexdigest()


_SPLITS = {}


def split(N):
    """dict(train, dev, sealed): lists of (a, op, b, r), in rank order."""
    if N not in _SPLITS:
        ts = sorted(all_tasks(N), key=lambda t: rank_key(N, t))
        nd = int(round(DEV_FRAC * len(ts)))
        lab = [(a, op, b, (a - b) if op else (a + b)) for a, op, b in ts]
        _SPLITS[N] = dict(dev=lab[:nd], sealed=lab[nd:2 * nd], train=lab[2 * nd:])
    return _SPLITS[N]


def split_hash(N):
    sp = split(N)
    return hashlib.sha256(repr((sp['train'], sp['dev'], sp['sealed'])).encode()).hexdigest()


def fuzz_u(n, inst):
    key = B.prng_key(FUZZ_SEED, n + (inst << 20))
    return int(B.rnd32(np.array([0]), key)[0]) & ((1 << U_BITS) - 1)


def fuzz(N, n, inst, train=None):
    """The task (a, op, b) of tick n of fuzz stream inst."""
    train = train if train is not None else split(N)['train']
    a, op, b, _ = train[fuzz_u(n, inst) % len(train)]
    return a, op, b


def example(fmt, n, inst, train=None):
    """tick n of stream inst: the task, the tool's answer, the window (tok, tgt)."""
    a, op, b = fuzz(fmt.N, n, inst, train)
    r = tool(a, op, b)
    return (a, op, b, r), fmt.window(a, op, b, r)


# ---------------------------------------------------------------- baselines on a task set


def baselines(fmt, train, tasks):
    """Exact-match counts of simple predictors on `tasks`: the train answers' majority; copy-a, copy-b; the digitwise
    sum / difference with no carry or borrow ((a_i +- b_i) mod 10 per digit, the top digit 0); uniform over the
    answer tokens (expected count)."""
    rs = [t[3] for t in tasks]
    cnt = {}
    for t in train:
        cnt[t[3]] = cnt.get(t[3], 0) + 1
    maj = max(cnt, key=lambda r: (cnt[r], -r))

    def nocarry(a, op, b):
        d = fmt.d
        A, Bd = fmt.digits(a, d), fmt.digits(b, d)
        return sum((((x - y) if op else (x + y)) % 10) * 10 ** i for i, (x, y) in enumerate(zip(A, Bd)))
    na = len(fmt.answer_pos())
    return dict(
        n=len(tasks),
        uniform=dict(correct=len(tasks) / (fmt.V ** na), nats=na * math.log(fmt.V)),
        majority=dict(answer=maj, correct=sum(r == maj for r in rs)),
        copy_a=dict(correct=sum(t[0] == t[3] for t in tasks)),
        copy_b=dict(correct=sum(t[2] == t[3] for t in tasks)),
        nocarry=dict(correct=sum(nocarry(*t[:3]) == t[3] for t in tasks)),
    )


def best_baseline(b):
    return max(v['correct'] for k, v in b.items() if isinstance(v, dict))
