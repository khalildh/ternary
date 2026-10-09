# Structured codes (as structured.py) with five write rules, chosen by argv[3]:
#   plain : C += x⊗y⊗z                                   (one-shot counter writes)
#   delta : C += x⊗y⊗(z - r/p²), float cells, LMS         r = read(x,y), r/p² = memory's current estimate of z
#   qdelta: C += x⊗y⊗(z - clip(round(r/p²),-1,1)), integer cells, round-to-nearest estimate
#   sr    : integer cells, correction stochastically rounded (docs/integer_params.md "sr" rule, lr = 1)
#   trit  : trit cells + 2-trit accumulator -4..4, flip at |u| > 2, reset on flip, SR into the
#           accumulator (docs/integer_update.md, no decay or schedule), pressure gain eta = argv[4]
# usage: python delta.py <s list> <passes> <rules> [eta]    e.g. delta.py 2,4,6 4 plain,delta,trit 3
import numpy as np, sys
n, p = 300, 10
NC, CPC, HOLD = 10, 20, 5
RC, RS = 50, 50
Q = 300
EPOCHS = int(sys.argv[2])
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

ETA = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
def run(trip, mode):
    C = np.zeros(n**3, np.int32 if mode != 'delta' else np.float32)
    if mode == 'trit': C = np.zeros(n**3, np.int8); A = np.zeros(n**3, np.int8)
    order = rng.permutation(len(trip))
    mass = {}
    for ep in range(EPOCHS):
        m = {'country': 0.0, 'own': 0.0}
        for t in order:
            x, y, z, kind = trip[t]
            rows, w = addr(x, y)
            idx = rows[:, None] + ar                       # p² rows of n cells
            zt = dense(z)
            if mode == 'plain':
                if ep: continue
                d = zt
            else:
                est = (w[:, None]*C[idx]).sum(0) / p**2    # memory's current estimate of z
                d = zt - (np.clip(np.rint(est), -1, 1) if mode == 'qdelta' else est)
            P = w[:, None]*d
            if mode == 'trit':
                u = A[idx] + ETA*P
                Wo = C[idx]; Wn = np.clip(Wo + (u > 2) - (u < -2), -1, 1).astype(np.int8)
                u[Wn != Wo] = 0
                m[kind] += np.count_nonzero(Wn != Wo)
                C[idx] = Wn; A[idx] = np.clip(np.floor(u + rng.random(u.shape)), -4, 4)
                continue
            if mode == 'sr': P = np.floor(P + rng.random(P.shape))
            m[kind] += np.abs(P).sum()
            C[idx] += P.astype(C.dtype)       # rows are distinct, so += is safe
        mass[ep] = m
    return C, mass

def score(C, qs):
    ex = ov = 0
    for x, y, z in qs:
        rows, w = addr(x, y)
        r = (w[:, None]*C[rows[:, None] + ar]).sum(0)
        zt = np.argsort(-np.abs(r))[:p]
        hit = len(set(zip(z[0], z[1])) & set(zip(zt, np.sign(r[zt]).astype(np.int8))))
        ov += hit / p; ex += hit == p
    return ex/len(qs), ov/len(qs)

print(f"n={n} p={p}, {NC} countries x {CPC} cities ({HOLD} held out), {RC}+{RS} relations, {EPOCHS} epoch(s); exact (overlap)")
print(f"{'s':>2} {'rule':>6} | {'held-out -> country':>19} | {'stored -> country':>17} | {'stored -> own':>13} | write mass ep1 country/own" + ("  last ep" if EPOCHS > 1 else ""))
for s in [int(a) for a in sys.argv[1].split(',')]:
    trip, G, K, S = build(s)
    for mode in sys.argv[3].split(','):
        C, mass = run(trip, mode)
        g, k, o = score(C, G), score(C, K), score(C, S)
        f = lambda v: f"{v[0]:.2f} ({v[1]:.2f})"
        last = mass[EPOCHS-1]
        extra = f"  {last['country']/1e3:.0f}k/{last['own']/1e3:.0f}k" if EPOCHS > 1 and mode != 'plain' else ""
        print(f"{s:>2} {mode:>6} | {f(g):>19} | {f(k):>17} | {f(o):>13} | {mass[0]['country']/1e3:.0f}k/{mass[0]['own']/1e3:.0f}k{extra}", flush=True)
