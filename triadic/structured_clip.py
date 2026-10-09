# Generalisation test: city codes = shared country block (s bits) + identity bits (p-s).
# Facts: (city, rel, value). Country-level relations: value shared by all cities of a country.
# City-level relations: unique value per city. Held-out cities have NO facts stored.
import numpy as np, sys
n, p = 300, 10
NC, CPC, HOLD = int(sys.argv[2]), 20, 5          # countries, cities per country, held-out cities per country
RC, RS = int(sys.argv[3]), int(sys.argv[3])                  # country-level relations, city-level relations
Q = 300
rng = np.random.default_rng(1)

def code(k, exclude=()):  # k random positions (not in exclude) with random signs
    pos = rng.choice(np.setdiff1d(np.arange(n), exclude), k, replace=False)
    return pos, rng.choice([-1, 1], k)

def sortc(pos, sg):
    o = np.argsort(pos); return pos[o], sg[o].astype(np.int8)

def run(s):
    cities = []                     # (country, pos, sign)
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
        for r in range(RC): trip.append((cities[i][1:], rels[r], cval[(c, r)]))
        for r in range(RC, RC + RS): trip.append((cities[i][1:], rels[r], sval[(i, r)]))
    C = np.zeros(n**3, np.int32); B = np.zeros(n**3, bool)
    X = np.array([t[0][0] for t in trip]); SX = np.array([t[0][1] for t in trip])
    Y = np.array([t[1][0] for t in trip]); SY = np.array([t[1][1] for t in trip])
    Z = np.array([t[2][0] for t in trip]); SZ = np.array([t[2][1] for t in trip])
    for a in range(0, len(trip), 5000):
        b = a + 5000
        f = (X[a:b, :, None, None]*n*n + Y[a:b, None, :, None]*n + Z[a:b, None, None, :]).ravel()
        sg = (SX[a:b, :, None, None]*SY[a:b, None, :, None]*SZ[a:b, None, None, :]).ravel()
        C += np.bincount(f, weights=sg, minlength=n**3).astype(np.int32); B[f] = True

    def read(x, y):
        rows = (x[0][:, None]*n*n + y[0][None, :]*n).ravel()[:, None] + np.arange(n)
        w = (x[1][:, None]*y[1][None, :]).ravel()[:, None]
        rt = (w*C[rows]).sum(0); rb = (w*np.sign(C[rows])).sum(0)
        zt = np.argsort(-np.abs(rt))[:p]; zt = sortc(zt, np.sign(rt[zt]))
        zb = np.argsort(-np.abs(rb))[:p]; zb = sortc(zb, np.sign(rb[zb]))
        return zt, zb

    def score(qs):  # qs: list of (x, y, target)
        ex_t = ov_t = ex_b = ov_b = 0
        for x, y, z in qs:
            zt, zb = read(x, y)
            tset = set(zip(z[0], z[1])); hit = len(tset & set(zip(zt[0], zt[1])))
            ov_t += hit / p; ex_t += hit == p
            hb = len(tset & set(zip(zb[0], zb[1]))); ov_b += hb / p; ex_b += hb == p
        k = len(qs); return ex_t/k, ov_t/k, ex_b/k, ov_b/k

    pick = lambda L, m: [L[j] for j in rng.choice(len(L), min(m, len(L)), replace=False)]
    G = [(cities[i][1:], rels[r], cval[(cities[i][0], r)]) for i in pick(held, Q) for r in [rng.integers(RC)]]
    K = [(cities[i][1:], rels[r], cval[(cities[i][0], r)]) for i in pick(stored, Q) for r in [rng.integers(RC)]]
    S = [(cities[i][1:], rels[r], sval[(i, r)]) for i in pick(stored, Q) for r in [rng.integers(RC, RC + RS)]]
    return len(trip), score(G), score(K), score(S)

print(f"n={n} p={p}, {NC} countries x {CPC} cities ({HOLD} held out each), {RC} country-level + {RS} city-level relations")
print("exact recall (overlap) -- ternary counters | ternary clipped to sign (trit cell)")
print(f"{'s':>2} {'triples':>7} | {'held-out city -> country fact':>34} | {'stored city -> country fact':>34} | {'stored city -> own fact':>34}")
for s in [int(a) for a in sys.argv[1].split(',')]:
    m, g, k, sp = run(s)
    f = lambda v: f"{v[0]:.2f} ({v[1]:.2f}) | {v[2]:.2f} ({v[3]:.2f})"
    print(f"{s:>2} {m:>7} | {f(g):>34} | {f(k):>34} | {f(sp):>34}", flush=True)
