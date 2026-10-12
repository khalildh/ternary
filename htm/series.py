"""A scalar time series with temporal structure, labeled anomalies and one change of regime.

The signal is a sequence of motifs, each MOTIF steps long, in values within [0, 1]:

    A  sine           B  ramp up, then hold      C  triangle      D  square (only after the change)

played in a fixed cyclic order (a grammar). The first grammar is A B A C: what follows an A
depends on the motif *before* it, so a detector needs higher-order sequence memory, not just the
last value. At `change_at` the grammar becomes A C D B: a new normal that a detector must learn
(not an anomaly; steps right after it are reported separately).

Anomalies replace one motif each (labeled 1 for its steps, `ignore` for the next motif, where the
context is still disturbed):

    spike   one step jumps to 1.4, above the normal range [0, 1]: visible from values alone
    order   the wrong successor: a motif of the grammar, with in-range values, in the wrong place
    stuck   the signal freezes at its current value for a whole motif
    warp    the expected motif played twice as fast (and then the next one starts early)

Only `spike` is visible from values alone; the others need temporal context.
"""

from dataclasses import dataclass

import numpy as np

MOTIF = 24
KINDS = ["spike", "order", "stuck", "warp"]


def motif(name, length=MOTIF):
    i = np.arange(length) / length
    if name == "A":
        return 0.5 + 0.4 * np.sin(2 * np.pi * i)
    if name == "B":
        return np.where(i < 2 / 3, 0.1 + 0.8 * i * 1.5, 0.9)
    if name == "C":
        return 0.1 + 0.8 * (1 - np.abs(2 * i - 1))
    if name == "D":
        return np.where(i < 0.5, 0.2, 0.8)
    raise ValueError(name)


GRAMMARS = (["A", "B", "A", "C"], ["A", "C", "D", "B"])


@dataclass
class Series:
    x: np.ndarray        # values
    label: np.ndarray    # 1 anomaly, 0 normal, -1 ignore (right after an anomaly)
    kind: np.ndarray     # anomaly kind per step ("" for none)
    events: list         # (start, end, kind), end exclusive
    change_at: int


def make_series(seed=0, n=20000, burn_in=3000, change_at=12000, gap=(14, 30), noise=0.02, kinds=KINDS):
    """`gap`: motifs between anomalies, uniform in the range. No anomaly before `burn_in` or in
    the 1000 steps after `change_at`."""
    rng = np.random.default_rng(seed)
    xs, labels, kind_of, events = [], [], [], []
    t, pos, next_anom = 0, 0, burn_in // MOTIF + rng.integers(*gap)
    grammar_i, m = 0, 0
    while t < n:
        if grammar_i == 0 and t >= change_at:
            grammar_i, pos = 1, 0
        g = GRAMMARS[grammar_i]
        name = g[pos % len(g)]
        k = ""
        quiet = change_at <= t < change_at + 1000
        if kinds and m >= next_anom and not quiet:
            k = kinds[rng.integers(len(kinds))]
            next_anom = m + rng.integers(*gap)
        if k == "spike":
            seg = motif(name)
            seg[rng.integers(4, MOTIF - 4)] = 1.4
        elif k == "order":
            others = sorted(set(g) - {name})
            seg = motif(others[rng.integers(len(others))])
        elif k == "stuck":
            seg = np.full(MOTIF, xs[-1][-1] if xs else 0.5)
        elif k == "warp":
            seg = motif(name, MOTIF // 2)
        else:
            seg = motif(name)
        seg = seg + noise * rng.normal(size=len(seg))
        xs.append(seg)
        labels.append(np.full(len(seg), 1 if k else 0, np.int8))
        kind_of.append(np.full(len(seg), k, object))
        if k:
            events.append((t, t + len(seg), k))
        elif labels and len(labels) > 1 and kind_of[-2][0]:
            labels[-1][:] = -1  # the motif after an anomaly: context still disturbed
        t += len(seg)
        pos += 1
        m += 1
    x = np.concatenate(xs)[:n]
    return Series(x, np.concatenate(labels)[:n], np.concatenate(kind_of)[:n],
                  [e for e in events if e[1] <= n], change_at)
