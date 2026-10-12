# Generalization in Overmann's dyadic memory: the structured-code test of structured.py / delta.py (section 2-7)
# with A = city code joined with relation code (Overmann's block join: 2 x 300 dims, 20 active bits) and B = value.
# Every pair of A's bits addresses a row over B (179,700 rows x 300). Rules, chosen by argv[3]:
#   bin         binary codes, OR writes, Overmann's read (kWTA + iterative refinement)      (his memory)
#   bin1        as bin, single-pass read (kWTA only)
#   count       binary codes, integer counters, plain writes, top-p read
#   tcount      ternary (signed) codes, integer counters, plain writes, top-p of |r| with signs
#   tclip       tcount with every cell reduced to its sign: trit cells
#   delta       binary codes, float cells, delta-rule passes (C += row (z - estimate))
#   tdelta      ternary codes, float cells, delta-rule passes
#   ttrit9s     ternary codes, the integer trit9-s rule of delta.py (9-level cells + 2-trit accumulator)
#   tcountx     tcount on the cross pairs only (city bit x relation bit): this is the triadic cube of delta.py
# usage: python creating_gen.py <s list> <passes> <rules>
import numpy as np, sys, math, time
n, p = 300, 10
NC, CPC, HOLD = 10, 20, 5
RC, RS = 50, 50
Q = 300
NA = 2 * n
ar = np.arange(n)
ETA, GAMMA = 3.0, 0.05


def build(s, rng):
    def code(k, exclude=()):
        return rng.choice(np.setdiff1d(ar, exclude), k, replace=False), rng.choice([-1, 1], k)
    cities = []
    for c in range(NC):
        bp, bs = code(s)
        for _ in range(CPC):
            ip, isg = code(p - s, bp)
            cities.append((c, np.r_[bp, ip], np.r_[bs, isg]))
    rels = [code(p) for _ in range(RC + RS)]
    cval = {(c, r): code(p) for c in range(NC) for r in range(RC)}
    sval = {(i, r): code(p) for i in range(len(cities)) for r in range(RC, RC + RS)}
    stored = [i for i in range(len(cities)) if i % CPC >= HOLD]
    held = [i for i in range(len(cities)) if i % CPC < HOLD]

    def A(i, r):  # block join: relation bits offset by n
        pos = np.r_[cities[i][1], rels[r][0] + n]
        sg = np.r_[cities[i][2], rels[r][1]]
        o = np.argsort(pos)
        return pos[o], sg[o]
    trip = []
    for i in stored:
        c = cities[i][0]
        trip += [(A(i, r), cval[(c, r)], 'country') for r in range(RC)]
        trip += [(A(i, r), sval[(i, r)], 'own') for r in range(RC, RC + RS)]
    pick = lambda L, m: [L[j] for j in rng.choice(len(L), min(m, len(L)), replace=False)]
    G = [(A(i, r), cval[(cities[i][0], r)]) for i in pick(held, Q) for r in [rng.integers(RC)]]
    K = [(A(i, r), cval[(cities[i][0], r)]) for i in pick(stored, Q) for r in [rng.integers(RC)]]
    S = [(A(i, r), sval[(i, r)]) for i in pick(stored, Q) for r in [rng.integers(RC, RC + RS)]]
    return trip, G, K, S


def pairs(a, cross=False):
    """Pair rows (b + a(a-1)/2 for a > b, his layout) and the sign products of the pair's two bits. cross: only
    pairs with one bit in each block."""
    pos, sg = a
    i, j = np.triu_indices(len(pos), 1)
    if cross:
        keep = (pos[i] < n) != (pos[j] < n)
        i, j = i[keep], j[keep]
    hi, lo = np.maximum(pos[i], pos[j]), np.minimum(pos[i], pos[j])
    return lo + hi * (hi - 1) // 2, (sg[i] * sg[j]).astype(np.float32), i, j


def threshold(na, pa, nb, pb):  # his default T (creating.py)
    cap, T = round(math.log(2.0) * nb * na * (na - 1) / (pb * pa * (pa - 1))), 1
    while T < pa and cap**2 * math.comb(pa, T) * math.comb(na - pa, pa - T) / math.comb(na, pa) >= 1:
        T += 1
    return max(2, T)


def overmann_read(M, a, T, refine):
    """Memory_read of creating.py on binary cells, for a query given as (positions, signs)."""
    X = np.sort(a[0])
    while True:
        P = len(X)
        if P < T:
            return np.array([], int)
        i, j = np.triu_indices(P, 1)
        hi, lo = X[j], X[i]
        rows = (M[lo + hi * (hi - 1) // 2] > 0).astype(np.int32)
        Ri = np.zeros((P, n), np.int32)
        np.add.at(Ri, i, rows)
        np.add.at(Ri, j, rows)
        R = Ri.sum(0) // 2
        pos = np.sort(R[R > 0])
        t = pos[-p] if len(pos) >= p else 1
        if t < T * (T - 1) / 2:
            return np.array([], int)
        Y = np.nonzero(R >= t)[0]
        if not refine:
            return Y
        W = Ri[:, Y].sum(1)
        Ws = np.sort(W)
        h = P
        while h > 0 and Ws[P - h] < len(Y) * (h - 1):
            h -= 1
        if h < T:
            return np.array([], int)
        newX = X[W >= Ws[P - h]]
        if h == T and h < len(newX):
            return np.array([], int)
        if len(newX) == P:
            return Y
        X = newX


def run(rule, s, passes, rng):
    trip, G, K, S = build(s, rng)
    signed = rule.startswith('t')
    unsign = lambda a: (a[0], np.ones_like(a[1])) if not signed else a
    dt = {'bin': np.int8, 'bin1': np.int8, 'count': np.int32, 'tcount': np.int32, 'tclip': np.int32, 'tcountx': np.int32,
          'delta': np.float32, 'tdelta': np.float32, 'ttrit9s': np.int8}[rule]
    M = np.zeros((NA * (NA - 1) // 2, n), dt)
    Acc = np.zeros_like(M) if rule == 'ttrit9s' else None
    multi = rule in ('delta', 'tdelta', 'ttrit9s')
    order = rng.permutation(len(trip))
    for ep in range(passes if multi else 1):
        for t in order:
            a, z, _ = trip[t]
            a, z = unsign(a), unsign(z)
            r, w, _, _ = pairs(a, rule == 'tcountx')
            zt = np.zeros(n, np.float32)
            zt[z[0]] = z[1]
            if rule in ('bin', 'bin1'):
                M[np.ix_(r, z[0])] = 1
            elif rule in ('count', 'tcount', 'tclip', 'tcountx'):
                M[r] += (w[:, None] * zt).astype(np.int32)
            else:
                rows = M[r].astype(np.float32)
                est = (w[:, None] * rows).sum(0) / len(r)
                d = w[:, None] * (zt - est)
                if rule != 'ttrit9s':
                    M[r] += d
                else:
                    eta = ETA / 2**ep
                    u = (1 - GAMMA) * Acc[r] + eta * d
                    Wo = M[r]
                    Wn = np.clip(Wo + (u > 2) - (u < -2), -4, 4).astype(np.int8)
                    u[Wn != Wo] = 0
                    M[r] = Wn
                    Acc[r] = np.clip(np.floor(u + rng.random(u.shape)), -4, 4)
    if rule == 'tclip':
        M = np.sign(M)
    T = threshold(NA, 2 * p, n, p)

    def score(qs):
        ok = 0
        for a, z in qs:
            a, z = unsign(a), unsign(z)
            if rule in ('bin', 'bin1'):
                y = overmann_read(M, a, T, rule == 'bin')
                ok += len(y) == p and np.array_equal(y, np.sort(z[0]))
                continue
            r, w, _, _ = pairs(a, rule == 'tcountx')
            R = (w[:, None] * M[r].astype(np.float32)).sum(0)
            top = np.argsort(-np.abs(R))[:p]
            ok += set(zip(top, np.sign(R[top]).astype(int))) == set(zip(z[0], z[1].astype(int)))
        return ok / len(qs)
    return score(G), score(K), score(S), T


if __name__ == '__main__':
    passes = int(sys.argv[2])
    print(f"n={n} p={p}; A = city + relation (2x{n} dims, {2 * p} bits); {NC} countries x {CPC} cities ({HOLD} held "
          f"out each), {RC}+{RS} relations; delta rules: {passes} passes. Exact recall:")
    print(f"{'s':>2} {'rule':>8} | held-out -> country | stored -> country | stored -> own")
    for s in [int(x) for x in sys.argv[1].split(',')]:
        for rule in sys.argv[3].split(','):
            t0 = time.time()
            g, k, o, T = run(rule, s, passes, np.random.default_rng(1))
            print(f"{s:>2} {rule:>8} | {g:19.2f} | {k:16.2f} | {o:13.2f}   ({time.time() - t0:.0f} s, T={T})", flush=True)
