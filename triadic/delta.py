# Structured codes (as structured.py) with different write rules, chosen by argv[3]:
#   plain    : C += x⊗y⊗z                                 (one-shot counter writes, pass 1 only)
#   delta    : C += x⊗y⊗(z - r/p²), float cells, LMS       r = read(x,y), r/p² = memory's current estimate of z
#   plain+delta: pass 1 plain, later passes delta          (store now, consolidate later)
#   qdelta   : C += x⊗y⊗(z - clip(round(r/p²),-1,1)), integer cells, round-to-nearest estimate
#   sr       : integer cells, correction stochastically rounded (docs/integer_params.md "sr" rule, lr = 1)
#   srq      : as sr, but cells are fixed point with Q = 8 steps per unit (a finer step)
#   srsparse : as sr, but only positions with |error| > 0.5 are corrected
#   trit     : trit cells + 2-trit accumulator -4..4, flip at |u| > 2, reset on flip, SR into the
#              accumulator (docs/integer_update.md), constant pressure gain eta = argv[4], no decay
#   trit-s   : trit with accumulator decay γ = 0.05 and eta halved every pass
#   trit9    : as trit, but cells have 9 levels (-4..4, two trits); an accumulator crossing steps the cell by 1
#   trit9-s  : trit9 with the decay and eta schedule of trit-s
# usage: python delta.py <s list> <passes> <rules> [eta]    e.g. delta.py 2,4,6 4 plain,delta,trit 3
import numpy as np, sys
n, p = 300, 10
NC, CPC, HOLD = 10, 20, 5
RC, RS = 50, 50
Q = 300
rng = np.random.default_rng(1)
ar = np.arange(n)

def code(k, exclude=()):
    pos = rng.choice(np.setdiff1d(ar, exclude), k, replace=False)
    return pos, rng.choice([-1, 1], k)
def sortc(pos, sg):
    o = np.argsort(pos); return pos[o], sg[o].astype(np.int8)
def dense(z):
    v = np.zeros(n, np.float32); v[z[0]] = z[1]; return v

def build(s):
    cities = []
    for c in range(NC):
        bp, bs = code(s)
        for _ in range(CPC):
            ip, isg = code(p - s, bp)
            cities.append((c, *sortc(np.r_[bp, ip], np.r_[bs, isg])))
    rels = [sortc(*code(p)) for _ in range(RC + RS)]
    cval = {(c, r): sortc(*code(p)) for c in range(NC) for r in range(RC)}
    sval = {(i, r): sortc(*code(p)) for i in range(len(cities)) for r in range(RC, RC + RS)}
    stored = [i for i in range(len(cities)) if i % CPC >= HOLD]
    held = [i for i in range(len(cities)) if i % CPC < HOLD]
    trip = []
    for i in stored:
        c = cities[i][0]
        for r in range(RC): trip.append((cities[i][1:], rels[r], cval[(c, r)], 'country'))
        for r in range(RC, RC + RS): trip.append((cities[i][1:], rels[r], sval[(i, r)], 'own'))
    pick = lambda L, m: [L[j] for j in rng.choice(len(L), min(m, len(L)), replace=False)]
    G = [(cities[i][1:], rels[r], cval[(cities[i][0], r)]) for i in pick(held, Q) for r in [rng.integers(RC)]]
    S = [(cities[i][1:], rels[r], sval[(i, r)]) for i in pick(stored, Q) for r in [rng.integers(RC, RC + RS)]]
    K = [(cities[i][1:], rels[r], cval[(cities[i][0], r)]) for i in pick(stored, Q) for r in [rng.integers(RC)]]
    return trip, G, K, S

def addr(x, y):
    rows = (x[0][:, None]*n*n + y[0][None, :]*n).ravel()
    w = (x[1][:, None]*y[1][None, :]).ravel().astype(np.float32)
    return rows, w

ETA = 3.0
GAMMA = 0.05
SRQ = 8

def new_state(mode):
    st = {'C': np.zeros(n**3, np.float32 if mode in ('delta', 'plain+delta') else np.int32)}
    if mode.startswith('trit'):
        st['C'] = np.zeros(n**3, np.int8); st['A'] = np.zeros(n**3, np.int8)
    return st

def write(st, x, y, z, mode, ep, epochs):
    """One write of (x, y, z) in pass ep (0-based). Returns the write mass (|change|, or trit steps)."""
    C = st['C']
    rows, w = addr(x, y)
    idx = rows[:, None] + ar                               # p² rows of n cells
    zt = dense(z)
    scale = SRQ if mode == 'srq' else 1
    if mode == 'plain' or (mode == 'plain+delta' and ep == 0):
        if mode == 'plain' and ep: return 0.0
        d = zt
    else:
        est = (w[:, None]*C[idx]).sum(0) / (p**2 * scale)  # memory's current estimate of z
        d = zt - (np.clip(np.rint(est), -1, 1) if mode == 'qdelta' else est)
        if mode == 'srsparse': d = np.where(np.abs(d) > 0.5, d, 0)
    P = w[:, None]*d*scale
    if mode.startswith('trit'):
        sched = mode.endswith('-s')
        lev = 4 if mode.startswith('trit9') else 1
        eta = ETA / 2**ep if sched else ETA
        u = (1 - GAMMA if sched else 1)*st['A'][idx] + eta*P
        Wo = C[idx]; Wn = np.clip(Wo + (u > 2) - (u < -2), -lev, lev).astype(np.int8)
        u[Wn != Wo] = 0                                    # reset only where the cell moved
        C[idx] = Wn; st['A'][idx] = np.clip(np.floor(u + rng.random(u.shape)), -4, 4)
        return float(np.count_nonzero(Wn != Wo))
    if mode in ('sr', 'srq', 'srsparse'): P = np.floor(P + rng.random(P.shape))
    C[idx] += P.astype(C.dtype)                            # rows are distinct, so += is safe
    return float(np.abs(P).sum())

def run(trip, mode, epochs, st=None, order=None):
    st = st or new_state(mode)
    order = rng.permutation(len(trip)) if order is None else order
    mass = {}
    for ep in range(epochs):
        m = {'country': 0.0, 'own': 0.0}
        for t in order:
            x, y, z, kind = trip[t]
            m[kind] += write(st, x, y, z, mode, ep, epochs)
        mass[ep] = m
    return st['C'], mass

def score(C, qs):
    C = C.astype(np.float32, copy=False) if C.dtype == np.int8 else C
    ex = ov = 0
    for x, y, z in qs:
        rows, w = addr(x, y)
        r = (w[:, None]*C[rows[:, None] + ar]).sum(0)
        zt = np.argsort(-np.abs(r))[:p]
        hit = len(set(zip(z[0], z[1])) & set(zip(zt, np.sign(r[zt]).astype(np.int8))))
        ov += hit / p; ex += hit == p
    return ex/len(qs), ov/len(qs)

if __name__ == '__main__':
    epochs = int(sys.argv[2])
    if len(sys.argv) > 4: ETA = float(sys.argv[4])
    print(f"n={n} p={p}, {NC} countries x {CPC} cities ({HOLD} held out), {RC}+{RS} relations, {epochs} epoch(s); exact (overlap)")
    print(f"{'s':>2} {'rule':>11} | {'held-out -> country':>19} | {'stored -> country':>17} | {'stored -> own':>13} | write mass ep1 country/own" + ("  last ep" if epochs > 1 else ""))
    for s in [int(a) for a in sys.argv[1].split(',')]:
        trip, G, K, S = build(s)
        for mode in sys.argv[3].split(','):
            C, mass = run(trip, mode, epochs)
            g, k, o = score(C, G), score(C, K), score(C, S)
            f = lambda v: f"{v[0]:.2f} ({v[1]:.2f})"
            last = mass[epochs-1]
            extra = f"  {last['country']/1e3:.0f}k/{last['own']/1e3:.0f}k" if epochs > 1 and mode != 'plain' else ""
            print(f"{s:>2} {mode:>11} | {f(g):>19} | {f(k):>17} | {f(o):>13} | {mass[0]['country']/1e3:.0f}k/{mass[0]['own']/1e3:.0f}k{extra}", flush=True)
