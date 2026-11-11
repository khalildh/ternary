"""Hierarchical Temporal Memory (HTM) with float, integer and ternary synapses.

A compact implementation of Numenta's algorithms (BAMI: the spatial pooler and the temporal
memory), with the synapse representation as the experimental variable:

  float    the classic: a float permanence per synapse in [0, 1], connected when >= 0.5,
           moved by fixed increments.
  int      the latent-free form of the same rule (phase0.optim.LatentFree, Bop): the synapse
           *is* a trit in {0, +1} (disconnected / connected) plus a small integer accumulator of
           learning pressure; the trit steps one notch when the accumulator reaches +-tau, and
           the accumulator resets. Same dynamics as a permanence quantized to a few levels,
           ~1 byte per synapse instead of 4.
  ternary  `int` plus inhibitory synapses (-1): a connected -1 synapse *subtracts* from its
           segment's or column's overlap. Where they come from:
             spatial pooler: a winning column's synapses to inactive inputs step down past 0
                             (the column learns what must be *absent* for it to win);
             temporal memory: only from false predictions: a segment that predicted a column
                             that did not become active pushes its synapses to the cells that
                             caused it toward -1 (a veto: "in this context, don't predict").
                             Decay from mere inactivity stops at 0 (or deletes the synapse).

The integer spatial pooler is exact integer arithmetic with a fixed tie-break, so the tern
program examples/htm_sp.tern reproduces it bit for bit (htm/check_tern.py). No boosting.

    enc = ScalarEncoder(); sp = SpatialPooler(enc.n, mode="ternary"); tm = TemporalMemory(sp.columns, mode="ternary")
    for v in values:
        cols = sp.step(enc.encode(v), learn=True)
        raw_anomaly = tm.step(cols, learn=True)
"""

import math

import numpy as np

from tern.intref_bwd import prng_key, rnd32

MODES = ("float", "int", "ternary")
TWO32 = 1 << 32


class CounterRNG:
    """tern's counter-based PRNG (`rand32(shape, seed, ctr)`, the integer trainer's stream):
    draw(n) is rand32([n], seed, ctr) with ctr counting the draws from 0. Every random choice of
    the HTM comes from here, in a fixed order, so examples/htm.tern makes the same ones."""

    def __init__(self, seed):
        self.seed, self.ctr = seed, 0

    def draw(self, n):
        out = rnd32(np.arange(n), prng_key(self.seed, self.ctr))
        self.ctr += 1
        return out


def erf(x):
    """Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7): the same float operations as in
    examples/htm.tern, which has `exp` but no `erf`."""
    sign = 1.0 if x >= 0 else -1.0
    x = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * math.exp(-x * x)
    return sign * y


def fold_sum(a):
    """Left-fold sum ((a0 + a1) + a2) + ..., the order of tern's `tsum` (numpy's sum is pairwise)."""
    return float(np.cumsum(a)[-1]) if len(a) else 0.0


class ScalarEncoder:
    """n bits, w contiguous active bits whose position encodes the value (clipped to [lo, hi]).
    Defaults: 130 buckets over the range (Numenta's resolution guideline), so noise of ~0.02 moves
    the code by ~2 buckets and the spatial pooler's columns stay stable."""

    def __init__(self, n=170, w=41, lo=-0.25, hi=1.25):
        self.n, self.w, self.lo, self.hi = n, w, lo, hi

    def bucket(self, v):
        f = (min(max(v, self.lo), self.hi) - self.lo) / (self.hi - self.lo)
        return int(round(f * (self.n - self.w)))

    def encode(self, v):
        x = np.zeros(self.n, np.int8)
        b = self.bucket(v)
        x[b : b + self.w] = 1
        return x


def emeans_law(n, k, epochs=1, batch=None):
    """e-means' scaling laws (Meta 2026, faiss.contrib.e_means, the default law): the batch size B
    and the initial EMA step alpha0 for n points, k clusters and T epochs. `batch` fixes B and
    returns the law's alpha0 for it (B = 1: a per-step EMA)."""
    B = batch if batch is not None else max(1, round(0.035 * k**0.13 * n**0.88 * epochs**0.81))
    a = min(0.824 * k**-0.46 * B**0.90 * n**-0.45 * epochs**-0.11, 1.0)
    return B, a


def rshr(x, s):
    """x / 2^s rounded half up (tern's `rshr`)."""
    return (x + (1 << (s - 1))) >> s if s > 0 else x


class SpatialPooler:
    """Columns compete for the input: the k columns with the largest overlap win (global
    inhibition); winners learn. Overlap = connected synapses to active input bits (float), or
    the trit dot product W @ x (int / ternary: -1 synapses subtract).

    int / ternary learning on a winner's potential synapses: acc += INC where the input bit is
    active, acc -= DEC where it is not; acc >= tau steps the trit up, acc <= -tau steps it down
    (floor 0 for int, -1 for ternary), and the accumulator resets to 0; otherwise it saturates at
    +-tau. Ties in overlap go to the column with the larger fixed random key (then the lower index).

    `learn="emeans"`: the e-means rule (docs/htm.md, "e-means"). Each column is a centroid kept as
    a sum S (per synapse) and a count N (per column), centroid = S / N = how often each input bit
    is on when the column wins. Every `batch` steps, with s_j / n_j the batch's active-input sums
    and win counts: S <- (1 - a) S + a s, N <- (1 - a) N + a n for *every* column (a losing
    column's centroid stays put; a winner's moves by a n_j / N_j: rarely winning columns learn
    faster). Connected: S >= N / 2; ternary also -1 where 8 S < N (the bit is almost never on when
    the column wins). a and B from e-means' scaling laws (`emeans_law`, n = `n_hint` steps,
    k = columns) unless given. float: S, N floats, a cosine-annealed to a/10 if `anneal`;
    int / ternary: S, N integers scaled by 2^28, a = 2^-shift (the nearest power of two), every
    multiply a rounding shift (rshr), so it is exact integer arithmetic.

    `boost` > 0: Numenta's boosting, overlap * exp(-boost (duty / target - 1)), duty = the column's
    win rate averaged over the last ~1000 steps, target = k / columns (float in every mode)."""

    INC, DEC, TAU = 5, 1, 10  # the classic increment / decrement ratio 0.05 / 0.01, as integers
    SCALE = 28                # emeans int: S and N in units of 2^-28

    def __init__(self, n_in, columns=1024, k=20, potential=0.8, mode="ternary", seed=0, learn="hebb",
                 inc=None, dec=None, tau=None, batch=1, alpha=None, n_hint=20000, anneal=False, boost=0.0):
        if mode not in MODES:
            raise ValueError(mode)
        if learn not in ("hebb", "emeans"):
            raise ValueError(learn)
        rng = CounterRNG(seed)
        draw = lambda: rng.draw(columns * n_in).reshape(columns, n_in)
        self.n_in, self.columns, self.k, self.mode, self.rule = n_in, columns, k, mode, learn
        self.pot = (draw() < int(potential * TWO32)).astype(np.int8)
        self.prio = rng.draw(columns)  # tie-break: a random 32-bit key per column
        r = draw()
        if mode == "float":
            self.perm = np.where(self.pot == 1, 0.5 + (r / TWO32 * 0.2 - 0.1), 0.0)
            self.inc, self.dec = (0.05 if inc is None else inc), (0.01 if dec is None else dec)
        else:
            self.INC, self.DEC, self.TAU = inc or self.INC, dec or self.DEC, tau or self.TAU
            self.w = (self.pot * (r < TWO32 // 2)).astype(np.int8)
            self.acc = (self.pot * (draw() % (2 * self.TAU - 1) - (self.TAU - 1))).astype(np.int8)
            self.floor = 0 if mode == "int" else -1
        self.t = 0
        self.boost = boost
        if boost:
            self.duty = np.full(columns, k / columns)
        if learn == "emeans":
            B, a = emeans_law(n_hint, columns, batch=None if batch == "auto" else int(batch))
            self.B, self.alpha0 = B, (a if alpha is None else alpha)
            self.n_batches = max(1, n_hint // B)
            self.anneal = anneal
            self.bcount = np.zeros(columns, np.int64)
            self.bsum = np.zeros((columns, n_in), np.int64)
            n0 = B * k / columns  # the prior: one batch's balanced share
            p0 = 0.6 - 0.2 * r / TWO32  # connected (>= 0.5) where the hebb pooler starts connected
            if mode == "float":
                self.N = np.full(columns, n0)
                self.S = self.pot * p0 * n0
                self.perm = self.S / self.N[:, None]
            else:
                self.shift = max(0, round(-math.log2(self.alpha0)))
                N0 = (B * k * (2 << self.SCALE) + columns) // (2 * columns)  # n0 * 2^28, rounded half up
                self.N = np.full(columns, N0, np.int64)
                # p0 in Q16 (0.4..0.6), S0 = N0 p0
                q = (3 * 65536) // 5 - (r >> 16) // 5
                self.S = self.pot.astype(np.int64) * ((N0 * q) >> 16)
                self.w = self._trits()

    def _trits(self):
        on = 2 * self.S >= self.N[:, None]
        w = on.astype(np.int8)
        if self.mode == "ternary":
            w = w - (8 * self.S < self.N[:, None])
        return (w * self.pot).astype(np.int8)

    def overlap(self, x):
        if self.mode == "float":
            return ((self.perm >= 0.5) & (x == 1)).sum(axis=1).astype(np.int64)
        return self.w.astype(np.int64) @ x.astype(np.int64)

    def winners(self, overlap):
        if self.boost:
            b = np.exp(-self.boost * (self.duty * self.columns / self.k - 1))
            order = np.lexsort((-self.prio, -(overlap * b)))
            return np.sort(order[: self.k])
        score = overlap * TWO32 + self.prio
        return np.sort(np.argsort(-score, kind="stable")[: self.k])

    def learn(self, x, win):
        if self.rule == "emeans":
            return self._learn_emeans(x, win)
        if self.mode == "float":
            p = self.perm[win] + np.where(x == 1, self.inc, -self.dec)
            self.perm[win] = np.clip(p, 0.0, 1.0) * self.pot[win]
            return
        pot = self.pot[win].astype(np.int64)
        w = self.w[win].astype(np.int64)
        a = self.acc[win].astype(np.int64) + pot * np.where(x == 1, self.INC, -self.DEC)
        up = (a >= self.TAU) & (w < 1)
        down = (a <= -self.TAU) & (w > self.floor)
        w = w + up - down
        a = np.where(up | down, 0, np.clip(a, -self.TAU, self.TAU))
        self.w[win], self.acc[win] = w.astype(np.int8), a.astype(np.int8)

    def _learn_emeans(self, x, win):
        self.bcount[win] += 1
        self.bsum[win] += x.astype(np.int64) * self.pot[win]
        if (self.t + 1) % self.B:
            return
        b = (self.t + 1) // self.B - 1  # this batch's index
        if self.mode == "float":
            a = self.alpha0
            if self.anneal:
                a *= 0.1 + 0.45 * (1 + math.cos(math.pi * min(b / self.n_batches, 1.0)))
            self.S = (1 - a) * self.S + a * self.bsum
            self.N = (1 - a) * self.N + a * self.bcount
            seen = self.N > 0
            self.perm[seen] = self.S[seen] / self.N[seen, None]
        else:
            s, one = self.shift, 1 << self.SCALE
            self.S = self.S - rshr(self.S, s) + rshr(self.bsum * one, s)
            self.N = self.N - rshr(self.N, s) + rshr(self.bcount * one, s)
            self.w = self._trits()
        self.bcount[:] = 0
        self.bsum[:] = 0

    def step(self, x, learn=True):
        win = self.winners(self.overlap(x))
        if self.boost:
            hit = np.zeros(self.columns)
            hit[win] = 1.0
            self.duty += (hit - self.duty) / 1000
        if learn:
            self.learn(x, win)
        self.t += 1
        return win

    def bytes_per_synapse(self):
        if self.rule == "emeans":
            return 8.0 if self.mode == "float" else 4.0  # S as fp64 / int32-range (N per column)
        return 4.0 if self.mode == "float" else 1.0  # fp32 permanence vs (2-bit trit + 6-bit acc)


class TemporalMemory:
    """Cells in columns learn transitions: a cell is predicted when one of its dendrite segments
    has >= `act_th` connected synapses to cells active one step earlier. An active column with
    predicted cells activates only those; otherwise it bursts (all cells active) and picks a
    winner cell to learn the transition. Raw anomaly = fraction of active columns that were not
    predicted.

    float: permanences (initial 0.21, connected 0.5, +-0.1, false-prediction decrement 0.004).
    int / ternary: trit + accumulator, tau = 3 (a new synapse connects after 3 reinforcements,
    like 0.21 -> 0.51); a synapse at trit 0 that decays to -tau is deleted. The false-prediction
    decrement (0.004 / 0.1 of a step) is applied with probability `pred_dec_prob` = 0.04 instead;
    in ternary mode it can take a synapse from 0 to -1."""

    def __init__(self, columns, cells=8, act_th=13, min_th=10, max_new=20, max_syn=32, max_seg=32,
                 mode="ternary", pred_dec_prob=0.04, seed=0):
        if mode not in MODES:
            raise ValueError(mode)
        self.rng = CounterRNG(seed + 7)
        self.columns, self.cpc, self.mode = columns, cells, mode
        self.n_cells = columns * cells
        self.act_th, self.min_th, self.max_new, self.max_syn, self.max_seg = act_th, min_th, max_new, max_syn, max_seg
        self.pred_dec_prob = pred_dec_prob
        self.tau = 3
        # segments
        self.seg_cell = np.zeros(1024, np.int32)
        self.seg_last = np.zeros(1024, np.int64)
        self.seg_syns = []        # synapse indices per segment
        self.cell_segs = [[] for _ in range(self.n_cells)]
        # synapses (flat, growable); dead ones keep their slot with alive = False
        cap = 1 << 16
        self.syn_seg = np.zeros(cap, np.int32)
        self.syn_pre = np.zeros(cap, np.int32)
        self.syn_alive = np.zeros(cap, bool)
        self.syn_perm = np.zeros(cap, np.float32)  # float mode
        self.syn_w = np.zeros(cap, np.int8)        # int / ternary
        self.syn_acc = np.zeros(cap, np.int8)
        self.n_syn = 0
        self.t = 0
        self.active = np.zeros(self.n_cells, bool)
        self.winners = np.zeros(0, np.int64)
        self.active_segs = np.zeros(0, np.int64)
        self.matching_segs = np.zeros(0, np.int64)
        self.potential = np.zeros(0, np.int64)  # per segment: active potential synapses
        self.predicted_cols = np.zeros(0, np.int64)

    # ---------------------------------------------------------- storage

    def _grow_syn_arrays(self, need):
        while self.n_syn + need > len(self.syn_seg):
            for name in ("syn_seg", "syn_pre", "syn_alive", "syn_perm", "syn_w", "syn_acc"):
                a = getattr(self, name)
                setattr(self, name, np.concatenate([a, np.zeros_like(a)]))

    def _new_segment(self, cell):
        segs = self.cell_segs[cell]
        if len(segs) >= self.max_seg:  # reuse the least recently used one
            s = min(segs, key=lambda i: self.seg_last[i])
            self.syn_alive[self.seg_syns[s]] = False
            self.seg_syns[s] = []
            self.seg_last[s] = self.t
            return s
        s = len(self.seg_syns)
        if s >= len(self.seg_cell):
            self.seg_cell = np.concatenate([self.seg_cell, np.zeros_like(self.seg_cell)])
            self.seg_last = np.concatenate([self.seg_last, np.zeros_like(self.seg_last)])
        self.seg_cell[s], self.seg_last[s] = cell, self.t
        self.seg_syns.append([])
        segs.append(s)
        return s

    def _grow(self, seg, candidates, n):
        syns = [i for i in self.seg_syns[seg] if self.syn_alive[i]]
        self.seg_syns[seg] = syns
        have = set(self.syn_pre[syns].tolist())
        cand = [c for c in candidates.tolist() if c not in have]
        n = min(n, len(cand), self.max_syn - len(syns))
        if n <= 0:
            return
        pick = np.argsort(self.rng.draw(len(cand)), kind="stable")[:n]  # n of them at random
        self._grow_syn_arrays(n)
        idx = np.arange(self.n_syn, self.n_syn + n)
        self.syn_seg[idx] = seg
        self.syn_pre[idx] = np.asarray(cand)[pick]
        self.syn_alive[idx] = True
        self.syn_perm[idx] = 0.21
        self.syn_w[idx] = 0
        self.syn_acc[idx] = 0
        self.n_syn += n
        syns.extend(idx.tolist())

    # ---------------------------------------------------------- learning rules

    def _adapt(self, seg, prev_active):
        """Reinforce a correctly active (or best matching) segment."""
        syns = np.array([i for i in self.seg_syns[seg] if self.syn_alive[i]], np.int64)
        self.seg_last[seg] = self.t
        if len(syns) == 0:
            return
        on = prev_active[self.syn_pre[syns]]
        if self.mode == "float":
            p = self.syn_perm[syns] + np.where(on, 0.1, -0.1)
            self.syn_perm[syns] = np.clip(p, 0, 1)
            self.syn_alive[syns[p <= 0]] = False
            return
        w = self.syn_w[syns].astype(np.int64)
        a = self.syn_acc[syns].astype(np.int64) + np.where(on, 1, -1)
        up = (a >= self.tau) & (w < 1)
        down = (a <= -self.tau) & (w > 0)            # inactivity never makes a synapse inhibitory
        dead = (a <= -self.tau) & (w == 0) & ~on     # a disconnected synapse that keeps decaying
        w = w + up - down
        a = np.where(up | down, 0, np.clip(a, -self.tau, self.tau))
        self.syn_w[syns], self.syn_acc[syns] = w, a
        self.syn_alive[syns[dead]] = False

    def _punish(self, seg, prev_active):
        """A segment predicted a column that did not become active."""
        syns = np.array([i for i in self.seg_syns[seg] if self.syn_alive[i]], np.int64)
        if len(syns) == 0:
            return
        on = prev_active[self.syn_pre[syns]]
        if self.mode == "float":
            p = self.syn_perm[syns] - np.where(on, 0.004, 0.0)
            self.syn_perm[syns] = np.clip(p, 0, 1)
            self.syn_alive[syns[p <= 0]] = False
            return
        hit = on & (self.rng.draw(len(syns)) < int(self.pred_dec_prob * TWO32))
        if not hit.any():
            return
        floor = -1 if self.mode == "ternary" else 0
        w = self.syn_w[syns].astype(np.int64)
        a = self.syn_acc[syns].astype(np.int64) - hit
        down = (a <= -self.tau) & (w > floor)
        dead = (a <= -self.tau) & (w == 0) & (floor == 0)
        w = w - down
        a = np.where(down, 0, np.maximum(a, -self.tau))
        self.syn_w[syns], self.syn_acc[syns] = w, a
        self.syn_alive[syns[dead]] = False

    # ---------------------------------------------------------- one time step

    def _segment_activity(self):
        n = self.n_syn
        alive = self.syn_alive[:n]
        on = alive & self.active[self.syn_pre[:n]]
        segs = self.syn_seg[:n][on]
        n_seg = len(self.seg_syns)
        if self.mode == "float":
            perm = self.syn_perm[:n][on]
            act = np.bincount(segs[perm >= 0.5], minlength=n_seg)
            pot = np.bincount(segs, minlength=n_seg)
        else:
            w = self.syn_w[:n][on].astype(np.int64)
            act = np.bincount(segs, weights=w, minlength=n_seg).astype(np.int64)  # -1 synapses subtract
            pot = np.bincount(segs[w >= 0], minlength=n_seg)
        self.active_segs = np.flatnonzero(act >= self.act_th)
        self.matching_segs = np.flatnonzero(pot >= self.min_th)
        self.potential = pot
        self.predicted_cols = np.unique(self.seg_cell[self.active_segs] // self.cpc)

    def step(self, active_cols, learn=True):
        """active_cols: sorted column indices. Returns the raw anomaly score."""
        self.t += 1
        predicted = self.predicted_cols
        n_pred = len(np.intersect1d(active_cols, predicted, assume_unique=True))
        anomaly = 1.0 - n_pred / max(1, len(active_cols))

        prev_active, prev_winners = self.active, self.winners
        active = np.zeros(self.n_cells, bool)
        winners = []
        seg_col = self.seg_cell // self.cpc
        act_by_col, match_by_col = {}, {}
        for s in self.active_segs.tolist():
            act_by_col.setdefault(int(seg_col[s]), []).append(s)
        for s in self.matching_segs.tolist():
            match_by_col.setdefault(int(seg_col[s]), []).append(s)
        active_set = set(active_cols.tolist())

        for c in active_cols.tolist():
            segs = act_by_col.get(c)
            if segs:
                for s in segs:
                    cell = int(self.seg_cell[s])
                    active[cell] = True
                    winners.append(cell)
                    if learn:
                        self._adapt(s, prev_active)
                        self._grow(s, prev_winners, self.max_new - int(self.potential[s]))
                continue
            base = c * self.cpc
            active[base : base + self.cpc] = True  # burst
            matching = match_by_col.get(c)
            if matching:
                s = max(matching, key=lambda i: self.potential[i])
                winners.append(int(self.seg_cell[s]))
                if learn:
                    self._adapt(s, prev_active)
                    self._grow(s, prev_winners, self.max_new - int(self.potential[s]))
            else:
                counts = np.array([len(self.cell_segs[base + i]) for i in range(self.cpc)])
                least = np.flatnonzero(counts == counts.min())
                cell = base + int(least[int(self.rng.draw(1)[0]) % len(least)])
                winners.append(cell)
                if learn and len(prev_winners):
                    s = self._new_segment(cell)
                    self._grow(s, prev_winners, self.max_new)

        if learn:
            for s in self.matching_segs.tolist():  # ascending: the order of the random draws
                if int(seg_col[s]) not in active_set:
                    self._punish(s, prev_active)

        self.active = active
        self.winners = np.unique(np.asarray(winners, np.int64))
        self._segment_activity()
        return anomaly

    def stats(self):
        alive = self.syn_alive[: self.n_syn]
        out = dict(segments=len(self.seg_syns), synapses=int(alive.sum()))
        if self.mode != "float":
            w = self.syn_w[: self.n_syn][alive]
            out.update(connected=int((w == 1).sum()), inhibitory=int((w == -1).sum()))
        else:
            out.update(connected=int((self.syn_perm[: self.n_syn][alive] >= 0.5).sum()), inhibitory=0)
        return out


class AnomalyLikelihood:
    """Numenta's anomaly likelihood, simplified: the mean raw score of the last `short` steps,
    against the distribution (Gaussian fit) of that same moving average over the last `long`
    steps. Returns its tail probability in [0, 1]; ~0.5 is ordinary, near 1 is unusual."""

    def __init__(self, long=1000, short=10):
        self.raw = np.zeros(short)
        self.avg = np.zeros(long)
        self.n = 0

    def update(self, raw):
        self.raw[self.n % len(self.raw)] = raw
        self.n += 1
        k = min(self.n, len(self.raw))
        m = fold_sum(self.raw[:k]) / k
        h = min(self.n - 1, len(self.avg))
        hist = self.avg[:h].copy()
        self.avg[(self.n - 1) % len(self.avg)] = m
        if h < 100:
            return 0.5
        mu = fold_sum(hist) / h
        d = hist - mu
        sd = max(math.sqrt(fold_sum(d * d) / h), 0.01)
        return 0.5 * (1 + erf((m - mu) / (sd * math.sqrt(2.0))))


class HTM:
    """Encoder -> spatial pooler -> temporal memory -> raw anomaly and likelihood."""

    def __init__(self, sp_mode="ternary", tm_mode="ternary", columns=1024, k=20, cells=8, seed=0, sp_kw=None, **tm_kw):
        self.enc = ScalarEncoder()
        self.sp = SpatialPooler(self.enc.n, columns, k, mode=sp_mode, seed=seed, **(sp_kw or {}))
        self.tm = TemporalMemory(columns, cells, mode=tm_mode, seed=seed, **tm_kw)
        self.lik = AnomalyLikelihood()

    def step(self, v, learn=True):
        cols = self.sp.step(self.enc.encode(v), learn)
        raw = self.tm.step(cols, learn)
        return raw, self.lik.update(raw)
