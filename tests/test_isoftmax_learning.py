"""Learning through the integer softmax: what its exact 0s and 1s do to training.

Drives the trainer's own integer attention (tern/intref_hybrid.py probs / attn_bwd: dS = rshr(p (dP - rd), 15)) on a
toy retrieval task: one query, n ternary keys, one-hot values, squared error to the target key's value, updated by
sign descent (the repo's trainers use sign / trit updates) or by plain gradient steps. And the integer cross-entropy
head (intref_train.loss) for contrast. Claims tested, with what was measured:

  * learning works through it: from random queries the target's weight climbs to > 0.999 and wins (5 seeds);
  * a key whose weight is exactly 0 gets exactly no gradient (dK row 0, its dS 0): a correct key that far below the
    top can't be found by gradient on its own key;
  * a hard one-hot row (top = 32768) passes exactly no gradient to q or k, even when it attends to the wrong key:
    attention that has hardened on a mistake stays there forever; only the value path (dV) still learns;
  * the backward stops before the forward saturates: sign descent ends with dQ = dK = 0 at p_target ~ 32756 (a gap
    of ~8.7 nats), not at the exact one-hot (~13 nats for 8 keys): the gradient's own rounding (p (dP - rd) below
    half a Q24 unit) is the real dead zone, and it depends on the size of the incoming error, not only on the gap;
  * plain gradient steps never reach either: the gradient shrinks like e^-gap, so the gap grows only logarithmically;
  * the loss head has no such trap for a wrong answer: a confidently wrong prediction keeps a full gradient (-2^24 at
    the target), while a confident right one goes exactly to 0 at a gap of 25 ln 2 + ln(V - 1), capped at
    31 ln 2 = 21.49 for any V (iexp's Q30 underflow);
  * training is bit-identical run to run.
"""
import math

import numpy as np
import pytest

from tern import intref_hybrid as H
from tern import intref_train as TR

T, D, TGT = 8, 16, 3
CFG = H.Cfg(8, D, 1, 1, 4, 1, 1, T).with_mask("full")
ONE = 1 << 15
_r = np.random.default_rng(0)
K = _r.choice([-1, 0, 1], (T, D)).astype(np.int64) * 4096   # ternary keys k^ (Q12)
V = np.eye(T, D, dtype=np.int64) * 4096                       # value j = e_j (Q12)


def scores(q):
    return H.rshr((q[None, :] @ K.T) * H.isq(D), 23)[0]      # Q16, as probs()


def step(q, tgt=TGT):
    """One forward + backward: (p of the query (T,), dq (D,), dK (T, D), dV (T, D))."""
    Q = np.tile(q, (T, 1))
    p = H.probs(Q, K, CFG)[0, 0]                              # all rows the same query
    O = H.rshr(p @ V, 11)                                     # Q16, the trainer's O
    dO = (O - (V[tgt] << 4)) << 8                             # d(1/2 |O - v_tgt|^2), Q24
    dQ, dK, dV = H.attn_bwd(Q, K, V, np.tile(dO[0], (T, 1)), CFG)
    return p[0], dQ.sum(0), dK, dV


def sign_descent(q, steps=5000, lr=16):
    for it in range(steps):
        p, dq, dK, _ = step(q)
        if not dq.any() and not dK.any():
            return q, p, it
        q = q - np.sign(dq) * lr
    return q, p, None


@pytest.mark.parametrize("seed", range(5))
def test_learns_and_then_stops_before_saturating(seed):
    q0 = np.random.default_rng(seed).integers(-200, 200, D)
    p0 = step(q0)[0]
    q, p, stop = sign_descent(q0)
    assert stop is not None, "the gradient never became exactly 0"
    assert p[TGT] == p.max() and p[TGT] > 0.999 * ONE and p0[TGT] < 0.2 * ONE
    assert p[TGT] < ONE, "stopped exactly at the one-hot (expected: before it)"
    s = scores(q)
    gap = (s[TGT] - np.delete(s, TGT).max()) / 65536
    one_hot_gap = 16 * math.log(2) + math.log(T - 1)
    assert 7.5 < gap < one_hot_gap - 2       # measured 8.69..8.74
    # a fixed point: more steps change nothing
    assert np.array_equal(sign_descent(q, steps=50)[0], q)


def test_plain_gradient_never_reaches_the_dead_zone():
    q = np.random.default_rng(0).integers(-200, 200, D)
    hist = []
    for it in range(3000):
        p, dq, _, _ = step(q)
        hist.append(p[TGT])
        q = q - H.rshr(dq, 12)
    assert dq.any() and hist[-1] < ONE
    assert hist[-1] > hist[1000] > hist[100] > hist[0]    # still creeping up, slower and slower
    assert hist[1000] - hist[100] > 10 * (hist[-1] - hist[2000])


@pytest.mark.parametrize("mult", [6, 8, 12])
def test_wrong_hard_attention_is_stuck(mult):
    q = K[5] * mult                                           # hardened on key 5; the target is key 3
    p, dq, dK, dV = step(q)
    assert p[5] == ONE and p[TGT] == 0
    assert not dq.any() and not dK.any()                      # no signal to move the query or any key
    assert dV[5].any()                                        # the attended value still learns
    q2, _, stop = sign_descent(q, steps=100)
    assert stop == 0 and np.array_equal(q2, q)


def test_just_below_hard_it_can_escape():
    q = K[5] * 4                                              # gap 8: key 5 at 32752, not a one-hot
    p, dq, dK, _ = step(q)
    assert 0 < ONE - p[5] and p[TGT] == 0
    assert dq.any()


def test_zero_weight_key_gets_no_gradient():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(300):
        a, b = rng.choice(T, 2, replace=False)                # two keys competing, the rest far below
        q = (K[a] + K[b]) * int(rng.integers(2, 9)) // 2 + rng.integers(-50, 50, D)
        p, dq, dK, _ = step(q, tgt=int(a))
        z = p == 0
        assert not dK[z].any()                                # exact: dS = rshr(0 * x, 15) = 0
        hits += int(z.any() and dK[~z].any())
    assert hits > 20


def test_loss_head_has_no_wrong_answer_trap():
    Vv = 64
    for gap in [5, 20, 40, 80]:
        lg = np.zeros((1, Vv), np.int64)
        lg[0, 1] = gap << 16                                  # confident in token 1
        _, _, _, d_wrong = TR.loss(lg, np.array([0]))
        assert d_wrong[0, 0] <= -(1 << 24) * (1 - math.exp(-gap)) + 1   # full pull toward the right token
        assert d_wrong[0, 0] == -(1 << 24) or gap < 20


@pytest.mark.parametrize("Vv", [2, 64, 1024])
def test_loss_head_goes_dead_when_confidently_right(Vv):
    """dlogits = 0 everywhere from a gap of 25 ln 2 + ln(V - 1) (the others' p round to 0 and the target's to 2^24),
    but never later than 31 ln 2 = 21.49, where iexp's Q30 output itself rounds to 0, whatever V is."""
    thr = min(25 * math.log(2) + math.log(Vv - 1), 31 * math.log(2))

    def dl(g):
        lg = np.zeros((1, Vv), np.int64)
        lg[0, 1] = round(g * 65536)
        return TR.loss(lg, np.array([1]))[3]
    assert dl(thr - 0.03).any() and not dl(thr + 0.03).any()


def test_training_is_bit_identical():
    q0 = np.random.default_rng(3).integers(-200, 200, D)
    a, b = sign_descent(q0.copy(), steps=300), sign_descent(q0.copy(), steps=300)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
