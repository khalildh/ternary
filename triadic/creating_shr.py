# Sparse holographic representations (Overmann's SHR: a random p-of-n set per symbol, bundling = union, role binding =
# a fixed random permutation per pathway, decoding = overlap with the lexicon) against a ternary version (a random sign
# per element, bundling = signed sum, decoding = signed dot product).
#
#   python triadic/creating_shr.py bundle 1000 10 1000 5,10,20,40,80
#   python triadic/creating_shr.py record 500 8 1000 4 4000,16000,32000,64000 3   # known roles: 3 or 2
#   python triadic/creating_shr.py predict 300 10 64 6000 0.2
#   python triadic/creating_shr.py record 630 8 1000 4 16000,32000 3 binonly   # binary with the bits of 2-bit cells
#   python triadic/creating_shr.py schedule 300 10 64 6000 0.2 0,1,2
#   python triadic/creating_shr.py prob 300 10 64 8000 0.7 1 0,1,2
#   python triadic/creating_shr.py prob2 300 10 64 8000 0.9:1:swap 0,1,2
#   python triadic/creating_shr.py nested 1000 10 1000 5,10 2,4,8,16
import numpy as np, sys, math
from creating import Memory

rng = np.random.default_rng(0)


def lexicon(L, n, p):
    pos = np.sort(np.argsort(rng.random((L, n)), axis=1)[:, :p], axis=1)
    sg = rng.choice([-1, 1], (L, p)).astype(np.int8)
    return pos, sg


def dense(pos, sg, n):
    v = np.zeros(n, np.int32)
    np.add.at(v, pos, sg)
    return v


def auto_threshold(n, p):  # his matching_threshold for auto-association (codec decoding uses it)
    cap, T = round(math.log(2.0) * n * (n - 1) * (n - 2) / (p * (p - 1) * (p - 2))), 1
    while T < p and cap**2 * math.comb(p, T) * math.comb(n - p, p - T) / math.comb(n, p) >= 1:
        T += 1
    return T


def run_bundle():
    n, p, L = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    ks = [int(k) for k in sys.argv[5].split(',')]
    trials = 200
    T = auto_threshold(n, p)
    pos, sg = lexicon(L, n, p)
    pos2, _ = lexicon(L, 2 * n, p)  # binary at 2n: the bits of a 2-bit ternary position
    onehot = np.zeros((L, n), np.int8)
    onehot[np.arange(L)[:, None], pos] = 1
    onehot2 = np.zeros((L, 2 * n), np.int8)
    onehot2[np.arange(L)[:, None], pos2] = 1
    signed = np.zeros((L, n), np.int8)
    signed[np.arange(L)[:, None], pos] = sg
    print(f"n = {n}, p = {p}, lexicon {L} symbols, {trials} bundles per k; his codec threshold T = {T}")
    print("members recovered among the top k (all k recovered: fraction of bundles)")
    print(f"{'k':>3} | his decode (overlap >= T): exact set | bin union, n | bin union, 2n | signed sum | sign of sum (trits)")
    for k in ks:
        acc = np.zeros(5)
        allk = np.zeros(5)
        for _ in range(trials):
            S = rng.choice(L, k, replace=False)
            U = onehot[S].max(0)
            U2 = onehot2[S].max(0)
            V = signed[S].astype(np.int32).sum(0)
            ov = onehot @ U
            dec = set(np.nonzero(ov >= T)[0])
            acc[0] += dec == set(S)
            allk[0] += dec == set(S)
            for j, score in enumerate([ov, onehot2 @ U2, signed.astype(np.int32) @ V, signed.astype(np.int32) @ np.sign(V)]):
                top = np.argsort(-score, kind='stable')[:k]
                got = len(set(top) & set(S))
                acc[j + 1] += got / k
                allk[j + 1] += got == k
        acc /= trials
        allk /= trials
        print(f"{k:>3} | {acc[0]:36.3f} | " + " | ".join(f"{a:.3f} ({b:.2f})" for a, b in zip(acc[1:], allk[1:])), flush=True)


def run_nested():
    """Bundles of bundles: k2 groups of k1 symbols; a group is the bundle of its members, bound by its own random
    permutation; the groups are bundled again. Query: unbind group g, decode its k1 members (top k1)."""
    n, p, L = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    k1s = [int(k) for k in sys.argv[5].split(',')]
    k2s = [int(k) for k in sys.argv[6].split(',')]
    trials = 200
    G = max(k2s)
    out = {}
    for nn, name in ((n, 'n'), (2 * n, '2n')):
        pos, sg = lexicon(L, nn, p)
        binary = np.zeros((L, nn), np.int32)
        binary[np.arange(L)[:, None], pos] = 1
        signed = np.zeros((L, nn), np.int32)
        signed[np.arange(L)[:, None], pos] = sg
        perms = [rng.permutation(nn) for _ in range(G)]
        out[name] = (binary, signed, perms)
    print(f"n = {n}, p = {p}, lexicon {L}, {trials} trials; members of one group recovered among its top k1 after unbinding")
    print(f"{'k1':>3} {'k2':>3} | bin union, n | bin union, 2n | signed sum | sign of sum (trits) | flat bundle of k1*k2, bin n")
    for k1 in k1s:
        for k2 in k2s:
            acc = np.zeros(5)
            for _ in range(trials):
                S = rng.choice(L, k1 * k2, replace=False).reshape(k2, k1)
                g = rng.integers(k2)
                for j, (name, kind) in enumerate((('n', 'bin'), ('2n', 'bin'), ('n', 'sum'), ('n', 'trit'))):
                    binary, signed, perms = out[name]
                    nn = binary.shape[1]
                    V = np.zeros(nn, np.int32)
                    for h in range(k2):
                        grp = (binary if kind == 'bin' else signed)[S[h]].sum(0)
                        if kind == 'bin':
                            grp = (grp > 0).astype(np.int32)
                        V[perms[h]] += grp  # position i of the group goes to perm[i]
                    if kind == 'bin':
                        V = (V > 0).astype(np.int32)
                    elif kind == 'trit':
                        V = np.sign(V)
                    u = V[perms[g]]
                    score = (binary if kind == 'bin' else signed) @ u
                    top = np.argsort(-score, kind='stable')[:k1]
                    acc[j] += len(set(top) & set(S[g])) / k1
                binary, _, _ = out['n']  # flat reference: one union of all k1*k2 symbols, top k1*k2
                U = (binary[S.ravel()].sum(0) > 0).astype(np.int32)
                top = np.argsort(-(binary @ U), kind='stable')[:k1 * k2]
                acc[4] += len(set(top) & set(S.ravel())) / (k1 * k2)
            acc /= trials
            print(f"{k1:>3} {k2:>3} | " + " | ".join(f"{a:.3f}" for a in acc), flush=True)


def run_record():
    n, p, L, R = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    loads = [int(m) for m in sys.argv[6].split(',')]
    known = int(sys.argv[7]) if len(sys.argv) > 7 else R - 1
    binonly = len(sys.argv) > 8 and sys.argv[8] == 'binonly'
    Q = 300
    pos, sg = lexicon(L, n, p)
    perms = [rng.permutation(n) for _ in range(R)]
    inv = [np.argsort(q) for q in perms]
    signed = np.zeros((L, n), np.int32)
    signed[np.arange(L)[:, None], pos] = sg
    binary = (signed != 0).astype(np.int32)

    def bind(fillers, roles, signs=True):  # bundle of role-permuted filler codes: dense vector over n
        v = np.zeros(n, np.int32)
        for f, r in zip(fillers, roles):
            v[perms[r][pos[f]]] += sg[f] if signs else 1
        return v

    def unbind_decode(y, r, signs=True):  # y dense over n; undo role r's permutation, best lexicon match
        u = y[perms[r]]  # u[i] = y[perm[i]]: the filler position i
        return int(np.argmax((signed if signs else binary) @ u))

    print(f"n = {n}, p = {p} per symbol, {R} roles (patterns of ~{R * p} bits), lexicon {L}; query = {known} of the "
          f"{R} roles; accuracy of the missing filler, decoded after completion")
    print(f"{'records':>7} | bin, his read | bin, single pass" + ("" if binonly else " | counter, signed | trit cells, signed"))
    M_all = max(loads)
    # Records whose role-bound fillers collide have fewer than R * p bits, and his kWTA (k = R * p) then returns
    # nothing at low load; keep collision-free records so every variant stores exactly R * p bits.
    recs = []
    while len(recs) < M_all:
        rec = rng.integers(0, L, R)
        if np.count_nonzero(bind(rec, range(R), signs=False)) == R * p:
            recs.append(rec)
    recs = np.array(recs)
    variants = ['bin', 'bin1'] if binonly else ['bin', 'bin1', 'count', 'trit']
    mems = {}
    for v in variants:
        if v.startswith('bin'):
            m = Memory(n, R * p, 'bin')
            mems[v] = m
        else:
            mems[v] = np.zeros((n * (n - 1) // 2, n), np.int16 if v == 'count' else np.int8)
    shared_bin = mems['bin']
    mems['bin1'] = shared_bin  # same memory, other read

    def rows_of(v):  # pair rows and sign products of a signed dense pattern
        idx = np.nonzero(v)[0]
        i, j = np.triu_indices(len(idx), 1)
        a, b = idx[j], idx[i]
        return b + a * (a - 1) // 2, (np.sign(v[idx[i]]) * np.sign(v[idx[j]])).astype(np.int32)

    done = 0
    for M in loads:
        for t in range(done, M):
            pb = bind(recs[t], range(R), signs=False) > 0
            shared_bin.write(np.nonzero(pb)[0], np.nonzero(pb)[0])
            if binonly:
                continue
            ps = np.sign(bind(recs[t], range(R)))
            r_, w = rows_of(ps)
            for v in ('count', 'trit'):
                C = mems[v]
                upd = C[r_].astype(np.int32) + w[:, None] * ps[None, :]
                C[r_] = np.clip(upd, -1, 1) if v == 'trit' else upd
        done = M
        acc = {v: 0 for v in variants}
        for t in rng.choice(M, Q, replace=False):
            order = rng.permutation(R)
            roles, miss = sorted(order[:known]), order[known]
            qb = np.nonzero(bind(recs[t][roles], roles, signs=False) > 0)[0]
            for v, refine in (('bin', True), ('bin1', False)):
                Y = shared_bin.read(qb, refine)
                y = np.zeros(n, np.int32)
                y[Y] = 1
                acc[v] += len(Y) > 0 and unbind_decode(y, miss, signs=False) == recs[t][miss]
            if binonly:
                continue
            qs = np.sign(bind(recs[t][roles], roles))
            r_, w = rows_of(qs)
            for v in ('count', 'trit'):
                Rv = (w[:, None] * mems[v][r_].astype(np.int32)).sum(0)
                top = np.argsort(-np.abs(Rv))[:R * p]
                y = np.zeros(n, np.int32)
                y[top] = np.sign(Rv[top])
                acc[v] += unbind_decode(y, miss) == recs[t][miss]
        print(f"{M:>7} | " + " | ".join(f"{acc[v] / Q:.3f}" for v in variants), flush=True)


TETA, TGAMMA = 1.0, 0.05


def run_predict():
    """His predictor (context = current symbol -> next symbol) on a sequence whose transitions change halfway. With
    probability 0.2 the next symbol is random (not scored). Variants: his OR writes; signed counters with plain writes;
    signed counters / trit cells written with his residual, multiset(target, -prediction): only what was mispredicted
    is written, wrongly predicted elements inhibited."""
    n, p, L, steps = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    pjump = float(sys.argv[6]) if len(sys.argv) > 6 else 0.2
    pos, sg = lexicon(L, n, p)
    signed = np.zeros((L, n), np.int32)
    signed[np.arange(L)[:, None], pos] = sg
    f1 = rng.permutation(L)
    f2 = f1.copy()
    ch = rng.choice(L, L // 2, replace=False)
    f2[ch] = rng.permutation(f1[ch])  # half of the successors change
    variants = ['bin', 'count', 'count-res', 'trit-res', 'delta', 'trit3acc', 'trit9']
    mem = {'bin': Memory(n, p, 'bin')}
    acc = {}
    for v in variants[1:]:
        mem[v] = np.zeros((n * (n - 1) // 2, n), {'c': np.int16, 't': np.int8, 'd': np.float32}[v[0]])
        if v in ('trit3acc', 'trit9'):
            acc[v] = np.zeros_like(mem[v])

    def rows(s):
        i, j = np.triu_indices(p, 1)
        a, b = pos[s][j], pos[s][i]
        return b + a * (a - 1) // 2, (sg[s][i] * sg[s][j]).astype(np.int32)

    def predict_signed(C, s):
        r_, w = rows(s)
        Rv = (w[:, None] * C[r_].astype(np.float32)).sum(0)
        top = np.argsort(-np.abs(Rv))[:p]
        y = np.zeros(n, np.int32)
        y[top] = np.sign(Rv[top]) * (Rv[top] != 0)
        return y, Rv / len(r_)

    windows = [(steps // 2 - 500, steps // 2), (steps // 2, steps // 2 + 100), (steps // 2 + 100, steps // 2 + 500),
               (steps - 500, steps)]
    hits = {v: np.zeros(steps, bool) for v in variants}
    scored = np.zeros(steps, bool)
    changed = np.zeros(steps, bool)
    cur = rng.integers(L)
    for t in range(steps):
        f = f1 if t < steps // 2 else f2
        jump = rng.random() < pjump
        nxt = rng.integers(L) if jump else f[cur]
        scored[t] = not jump
        changed[t] = t >= steps // 2 and f1[cur] != f2[cur]
        z = signed[nxt]
        # his predictor
        Y = mem['bin'].read(pos[cur])
        if len(Y):
            hits['bin'][t] = int(np.argmax((signed != 0).astype(np.int32)[:, Y].sum(1))) == nxt
        mem['bin'].write(pos[cur], pos[nxt])
        for v in variants[1:]:
            C = mem[v]
            y, est = predict_signed(C, cur)
            hits[v][t] = y.any() and int(np.argmax(signed @ y)) == nxt
            r_, w = rows(cur)
            if v == 'delta':  # delta rule, step 0.25 of the error of the memory's estimate
                C[r_] += 0.25 * w[:, None].astype(np.float32) * (z - est)[None, :]
                continue
            if v in ('trit3acc', 'trit9'):  # delta.py's trit rule: error into a 2-trit accumulator, the cell steps by 1
                lev = 4 if v == 'trit9' else 1  # when it passes +-2; accumulator decay 0.05, stochastic rounding
                u = (1 - TGAMMA) * acc[v][r_] + TETA * w[:, None] * (z - est)[None, :]
                Wo = C[r_]
                Wn = np.clip(Wo + (u > 2) - (u < -2), -lev, lev).astype(np.int8)
                u[Wn != Wo] = 0
                C[r_] = Wn
                acc[v][r_] = np.clip(np.floor(u + rng.random(u.shape)), -4, 4)
                continue
            d = z - y if v.endswith('res') else z  # residual = multiset(target, -prediction)
            upd = C[r_].astype(np.int32) + w[:, None] * d[None, :]
            C[r_] = np.clip(upd, -1, 1) if v.startswith('trit') else upd
        cur = nxt
    print(f"n = {n}, p = {p}, {L} symbols, {steps} steps, random jumps {pjump}, half of the successors change at step {steps // 2}; "
          "next-symbol accuracy on predictable steps")
    print(f"{'window':>12} | " + " | ".join(f"{v:>9}" for v in variants))
    for a, b in windows:
        m = scored[a:b]
        print(f"{a:>5}-{b:<6} | " + " | ".join(f"{hits[v][a:b][m].mean():9.3f}" for v in variants))
    for a, b in windows[1:]:
        for name, sel in (('changed', changed[a:b]), ('kept', ~changed[a:b])):
            m = scored[a:b] & sel
            print(f"{a:>5}-{b:<6} {name:>7} | " + " | ".join(f"{hits[v][a:b][m].mean():9.3f}" for v in variants))

def run_schedule():
    """Accumulator step sizes for the trit predictor, scored by visit number after the change: on the k-th visit to a
    context whose successor changed (and on visits to kept contexts). eta sets how many consistent errors flip a cell
    (|u| > 2): eta 1 ~3, eta 1.5-2 two, eta 3 one (overwrite). 'confirm': eta 1, but eta 3 when this context's miss
    repeats the successor of its previous miss (a confirmed change, not a random jump)."""
    n, p, L, steps = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    pjump = float(sys.argv[6])
    seeds = [int(x) for x in sys.argv[7].split(',')]
    rules = [('trit-res', None), ('delta 0.25', None), ('eta 1', 1.0), ('eta 1.5', 1.5), ('eta 2', 2.0), ('eta 3', 3.0),
             ('confirm', 'confirm')]
    V = 6  # visits 1..5, 6 = 6th and later
    tab = {r: np.zeros((2, V + 1, 2)) for r, _ in rules}  # [changed?, visit, (hits, count)]
    before = {r: np.zeros(2) for r, _ in rules}
    for seed in seeds:
        g = np.random.default_rng(seed)
        pos = np.sort(np.argsort(g.random((L, n)), axis=1)[:, :p], axis=1)
        sg = g.choice([-1, 1], (L, p)).astype(np.int8)
        signed = np.zeros((L, n), np.int32)
        signed[np.arange(L)[:, None], pos] = sg
        f1 = g.permutation(L)
        f2 = f1.copy()
        ch = g.choice(L, L // 2, replace=False)
        f2[ch] = g.permutation(f1[ch])
        ii, jj = np.triu_indices(p, 1)
        prow = [(pos[s][ii] + pos[s][jj] * (pos[s][jj] - 1) // 2, (sg[s][ii] * sg[s][jj]).astype(np.int32))
                for s in range(L)]
        C = {r: np.zeros((n * (n - 1) // 2, n), np.float32 if r.startswith('delta') else np.int8) for r, _ in rules}
        A = {r: np.zeros((n * (n - 1) // 2, n), np.int8) for r, e in rules if e is not None}
        lastmiss = {r: -np.ones(L, int) for r, _ in rules}
        visits = np.zeros(L, int)
        cur = g.integers(L)
        for t in range(steps):
            f = f1 if t < steps // 2 else f2
            jump = g.random() < pjump
            nxt = g.integers(L) if jump else f[cur]
            after = t >= steps // 2
            if after:
                visits[cur] += 1
            z = signed[nxt]
            r_, w = prow[cur]
            for r, e in rules:
                M = C[r]
                Rv = (w[:, None] * M[r_].astype(np.float32)).sum(0)
                top = np.argsort(-np.abs(Rv))[:p]
                y = np.zeros(n, np.int32)
                y[top] = np.sign(Rv[top]) * (Rv[top] != 0)
                hit = y.any() and int(np.argmax(signed @ y)) == nxt
                if not jump:
                    if after:
                        k = min(visits[cur], V)
                        tab[r][int(f1[cur] != f2[cur]), k] += (hit, 1)
                    elif t >= steps // 2 - 500:
                        before[r] += (hit, 1)
                est = Rv / len(r_)
                if r == 'trit-res':
                    M[r_] = np.clip(M[r_].astype(np.int32) + w[:, None] * (z - y)[None, :], -1, 1)
                    continue
                if r.startswith('delta'):
                    M[r_] += 0.25 * w[:, None].astype(np.float32) * (z - est)[None, :]
                    continue
                if e == 'confirm':
                    eta = 3.0 if (not hit and lastmiss[r][cur] == nxt) else 1.0
                    lastmiss[r][cur] = -1 if hit else nxt
                else:
                    eta = e
                u = (1 - TGAMMA) * A[r][r_] + eta * w[:, None] * (z - est)[None, :]
                Wo = M[r_]
                Wn = np.clip(Wo + (u > 2) - (u < -2), -1, 1).astype(np.int8)
                u[Wn != Wo] = 0
                M[r_] = Wn
                A[r][r_] = np.clip(np.floor(u + g.random(u.shape)), -4, 4)
            cur = nxt
    print(f"n = {n}, p = {p}, {L} symbols, {steps} steps, random jumps {pjump}, seeds {seeds}; trit cells (-1..1) with a "
          f"2-trit accumulator unless noted. Accuracy on the k-th visit to a context after the change at step {steps // 2}")
    hdr = " ".join(f"{k:>5}" for k in ['1', '2', '3', '4', '5', '6+'])
    print(f"{'rule':>11} | before | changed: {hdr} | kept: {hdr}")
    for r, _ in rules:
        cells = []
        for c in (1, 0):
            h = tab[r][c, 1:, 0] / np.maximum(tab[r][c, 1:, 1], 1)
            cells.append(" ".join(f"{x:5.2f}" for x in h))
        print(f"{r:>11} | {before[r][0] / before[r][1]:6.3f} | changed: {cells[0]} | kept: {cells[1]}", flush=True)
    print("samples per visit (changed):", tab[rules[0][0]][1, 1:, 1].astype(int).tolist())


def run_prob():
    """Probabilistic successors: context s is followed by its main successor with probability q, else by one of m fixed
    alternatives (uniformly). Half way, half of the contexts get a new main successor. The best prediction is the main
    successor; scored: predicting it (whatever came), before the change and by visit after it, and how often a
    context's prediction switches in the 2000 steps before the change (flip-flops). Rules as in `schedule`, plus
    confirm3: the one-shot write needs the same surprise three times in a row; adaptive: eta 0.5, and the one-shot
    write only for a repeated surprise in a context that was reliable when the surprises began: a score 0..16, +1 per
    hit, -3 per miss (it rises where more than 3/4 of the predictions hit), at least 8; novel: adaptive with new contexts
    trusted (score 16), and no one-shot write when the repeated surprise is the one this context produced before the
    streak (a familiar alternative, not news); novel3: novel, but a familiar alternative switches after three surprises
    in a row. argv[9] = 'swap': the change makes the first alternative the main successor (and the old main the
    alternative) instead of a new symbol."""
    n, p, L, steps = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    q, m = float(sys.argv[6]), int(sys.argv[7])
    seeds = [int(x) for x in sys.argv[8].split(',')]
    swap = len(sys.argv) > 9 and sys.argv[9] == 'swap'   # the change: a new main successor, or main <-> alternative
    rules = [('delta 0.25', None), ('delta 0.1', None), ('eta 0.5', 0.5), ('eta 1', 1.0), ('eta 1.5', 1.5),
             ('eta 3', 3.0), ('confirm', 2), ('confirm3', 3), ('adaptive', 'adaptive'), ('novel', 'novel'),
             ('novel3', 'novel3')]
    V = 6
    tab = {r: np.zeros((2, V + 1, 2)) for r, _ in rules}
    before = {r: np.zeros(2) for r, _ in rules}
    flips = {r: np.zeros(2) for r, _ in rules}
    for seed in seeds:
        g = np.random.default_rng(seed)
        pos = np.sort(np.argsort(g.random((L, n)), axis=1)[:, :p], axis=1)
        sg = g.choice([-1, 1], (L, p)).astype(np.int8)
        signed = np.zeros((L, n), np.int32)
        signed[np.arange(L)[:, None], pos] = sg
        succ = np.array([g.choice(L, m + 2, replace=False) for _ in range(L)])  # main, m alternatives, new main
        main1 = succ[:, 0].copy()
        alts = succ[:, 1:m + 1]
        changed = np.zeros(L, bool)
        changed[g.choice(L, L // 2, replace=False)] = True
        main2 = np.where(changed, succ[:, m + 1], main1)
        alts2 = alts.copy()
        if swap:  # changed contexts: the first alternative becomes the main successor and the old main its alternative
            main2 = np.where(changed, alts[:, 0], main1)
            alts2[changed, 0] = main1[changed]
        ii, jj = np.triu_indices(p, 1)
        prow = [(pos[s][ii] + pos[s][jj] * (pos[s][jj] - 1) // 2, (sg[s][ii] * sg[s][jj]).astype(np.int32))
                for s in range(L)]
        C = {r: np.zeros((n * (n - 1) // 2, n), np.float32 if r.startswith('delta') else np.int8) for r, _ in rules}
        A = {r: np.zeros((n * (n - 1) // 2, n), np.int8) for r, e in rules if e is not None}
        pend = {r: -np.ones(L, int) for r, _ in rules}      # pending surprise and how many times in a row
        cnt = {r: np.zeros(L, int) for r, _ in rules}
        lastpred = {r: -np.ones(L, int) for r, _ in rules}
        rel = np.zeros(L, int)                              # adaptive: reliability 0..16 (hit +1, miss -3), and its
        prior = np.zeros(L, int)                            # value when the current surprise streak began
        relN = np.full(L, 16)                               # novel: the same score, new contexts trusted, and the
        priorN = np.zeros(L, int)                           # surprise before the current streak (kept across hits)
        lastalt = -np.ones(L, int)
        altN = -np.ones(L, int)
        relN3, priorN3, lastalt3, altN3 = np.full(L, 16), np.zeros(L, int), -np.ones(L, int), -np.ones(L, int)
        visits = np.zeros(L, int)
        half = steps // 2
        cur = g.integers(L)
        for t in range(steps):
            mainv = main1 if t < half else main2
            altv = alts if t < half else alts2
            nxt = mainv[cur] if g.random() < q else altv[cur][g.integers(m)]
            after = t >= half
            if after:
                visits[cur] += 1
            z = signed[nxt]
            r_, w = prow[cur]
            for r, e in rules:
                M = C[r]
                Rv = (w[:, None] * M[r_].astype(np.float32)).sum(0)
                top = np.argsort(-np.abs(Rv))[:p]
                y = np.zeros(n, np.int32)
                y[top] = np.sign(Rv[top]) * (Rv[top] != 0)
                pred = int(np.argmax(signed @ y)) if y.any() else -1
                good = pred == mainv[cur]
                if after:
                    k = min(visits[cur], V)
                    tab[r][int(changed[cur]), k] += (good, 1)
                elif t >= half - 2000:
                    before[r] += (good, 1)
                    flips[r] += (lastpred[r][cur] >= 0 and pred != lastpred[r][cur], 1)
                lastpred[r][cur] = pred
                est = Rv / len(r_)
                if r.startswith('delta'):
                    M[r_] += float(r.split()[1]) * w[:, None].astype(np.float32) * (z - est)[None, :]
                    continue
                hit = pred == nxt
                if e == 'adaptive':                          # eta 0.5; one-shot on a repeated surprise in a context
                    eta = 0.5                                # that was reliable (> ~75% hits) before the surprises
                    if hit:
                        rel[cur] = min(rel[cur] + 1, 16)
                        pend[r][cur], cnt[r][cur] = -1, 0
                    else:
                        if cnt[r][cur] == 0:
                            prior[cur] = rel[cur]
                        rel[cur] = max(rel[cur] - 3, 0)
                        cnt[r][cur] = cnt[r][cur] + 1 if pend[r][cur] == nxt else 1
                        pend[r][cur] = nxt
                        if cnt[r][cur] >= 2 and prior[cur] >= 8:
                            eta, cnt[r][cur], prior[cur] = 3.0, 0, 0
                elif e == 'novel':                           # adaptive, plus: not for a familiar alternative
                    eta = 0.5
                    if hit:
                        relN[cur] = min(relN[cur] + 1, 16)
                        pend[r][cur], cnt[r][cur] = -1, 0
                    else:
                        if cnt[r][cur] == 0:
                            priorN[cur] = relN[cur]
                            altN[cur] = lastalt[cur]
                        relN[cur] = max(relN[cur] - 3, 0)
                        lastalt[cur] = nxt
                        cnt[r][cur] = cnt[r][cur] + 1 if pend[r][cur] == nxt else 1
                        pend[r][cur] = nxt
                        if cnt[r][cur] >= 2 and priorN[cur] >= 8 and altN[cur] != nxt:
                            eta, cnt[r][cur] = 3.0, 0
                elif e == 'novel3':                          # novel, but a familiar alternative may still switch
                    eta = 0.5                                # after three surprises in a row
                    if hit:
                        relN3[cur] = min(relN3[cur] + 1, 16)
                        pend[r][cur], cnt[r][cur] = -1, 0
                    else:
                        if cnt[r][cur] == 0:
                            priorN3[cur] = relN3[cur]
                            altN3[cur] = lastalt3[cur]
                        relN3[cur] = max(relN3[cur] - 3, 0)
                        lastalt3[cur] = nxt
                        cnt[r][cur] = cnt[r][cur] + 1 if pend[r][cur] == nxt else 1
                        pend[r][cur] = nxt
                        need = 3 if altN3[cur] == nxt else 2
                        if cnt[r][cur] >= need and priorN3[cur] >= 8:
                            eta, cnt[r][cur] = 3.0, 0
                elif isinstance(e, int):                       # confirm (2) / confirm3 (3)
                    if hit:
                        pend[r][cur], cnt[r][cur] = -1, 0
                        eta = 1.0
                    else:
                        cnt[r][cur] = cnt[r][cur] + 1 if pend[r][cur] == nxt else 1
                        pend[r][cur] = nxt
                        eta = 3.0 if cnt[r][cur] >= e else 1.0
                        if cnt[r][cur] >= e:
                            cnt[r][cur] = 0
                else:
                    eta = e
                u = (1 - TGAMMA) * A[r][r_] + eta * w[:, None] * (z - est)[None, :]
                Wo = M[r_]
                Wn = np.clip(Wo + (u > 2) - (u < -2), -1, 1).astype(np.int8)
                u[Wn != Wo] = 0
                M[r_] = Wn
                A[r][r_] = np.clip(np.floor(u + g.random(u.shape)), -4, 4)
            cur = nxt
    print(f"n = {n}, p = {p}, {L} symbols, {steps} steps, main successor with probability {q}, else one of {m} "
          f"alternatives; seeds {seeds}; change: {'main <-> alternative' if swap else 'a new main successor'}. "
          "Predicting the main successor:")
    hdr = " ".join(f"{k:>5}" for k in ['1', '2', '3', '4', '5', '6+'])
    print(f"{'rule':>11} | before | flip-flops | changed: {hdr} | kept: {hdr}")
    for r, _ in rules:
        cells = []
        for c in (1, 0):
            h = tab[r][c, 1:, 0] / np.maximum(tab[r][c, 1:, 1], 1)
            cells.append(" ".join(f"{x:5.2f}" for x in h))
        print(f"{r:>11} | {before[r][0] / before[r][1]:6.3f} | {flips[r][0] / flips[r][1]:10.3f} | changed: {cells[0]} | "
              f"kept: {cells[1]}", flush=True)


class TritMem:
    """Trit cells with 2-trit accumulators on pair rows (the predictor memory of sections 40-44), its own rng."""
    def __init__(self, n, p, signed, prow, rng):
        self.C = np.zeros((n * (n - 1) // 2, n), np.int8)
        self.A = np.zeros_like(self.C)
        self.n, self.p, self.signed, self.prow, self.g = n, p, signed, prow, rng

    def read(self, cur):
        r_, w = self.prow[cur]
        Rv = (w[:, None] * self.C[r_].astype(np.float32)).sum(0)
        top = np.argsort(-np.abs(Rv))[:self.p]
        y = np.zeros(self.n, np.int32)
        y[top] = np.sign(Rv[top]) * (Rv[top] != 0)
        pred = int(np.argmax(self.signed @ y)) if y.any() else -1
        return pred, Rv / len(r_)

    def write(self, cur, nxt, est, eta):
        r_, w = self.prow[cur]
        u = (1 - TGAMMA) * self.A[r_] + eta * w[:, None] * (self.signed[nxt] - est)[None, :]
        Wo = self.C[r_]
        Wn = np.clip(Wo + (u > 2) - (u < -2), -1, 1).astype(np.int8)
        u[Wn != Wo] = 0
        self.C[r_] = Wn
        self.A[r_] = np.clip(np.floor(u + self.g.random(u.shape)), -4, 4)


class Streak:
    """Pending surprise per context and how many times in a row it came (cleared by a hit)."""
    def __init__(self, L):
        self.pend, self.cnt = -np.ones(L, int), np.zeros(L, int)

    def update(self, cur, nxt, hit):
        if hit:
            self.pend[cur], self.cnt[cur] = -1, 0
        else:
            self.cnt[cur] = self.cnt[cur] + 1 if self.pend[cur] == nxt else 1
            self.pend[cur] = nxt
        return self.cnt[cur]


class Rule:
    """One trit memory; eta(cur, nxt, hit) decides the step. Subclasses keep their own per-context state."""
    def __init__(self, ctx):
        self.mem = TritMem(*ctx['mem'], np.random.default_rng(ctx['rseed']))
        self.L = ctx['L']

    def predict(self, cur):
        self.pred, self.est = self.mem.read(cur)
        return self.pred

    def learn(self, cur, nxt):
        self.mem.write(cur, nxt, self.est, self.eta(cur, nxt, self.pred == nxt))


class Fixed(Rule):
    def __init__(self, ctx, e):
        super().__init__(ctx)
        self.e = e

    def eta(self, cur, nxt, hit):
        return self.e


class Confirm(Rule):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.s = Streak(self.L)

    def eta(self, cur, nxt, hit):
        if self.s.update(cur, nxt, hit) >= 2:
            self.s.cnt[cur] = 0
            return 3.0
        return 1.0


class Novel(Rule):
    """Section 43/44: eta 0.5; one-shot after `need` repeats in a context reliable when the streak began; a familiar
    alternative (the surprise before the streak) needs `fam` repeats (novel: never, novel3: 3)."""
    def __init__(self, ctx, fam):
        super().__init__(ctx)
        self.s, self.fam = Streak(self.L), fam
        self.rel, self.prior = np.full(self.L, 16), np.zeros(self.L, int)
        self.last, self.alt = -np.ones(self.L, int), -np.ones(self.L, int)

    def eta(self, cur, nxt, hit):
        if hit:
            self.rel[cur] = min(self.rel[cur] + 1, 16)
            self.s.update(cur, nxt, hit)
            return 0.5
        if self.s.cnt[cur] == 0 or self.s.pend[cur] != nxt:
            self.prior[cur], self.alt[cur] = self.rel[cur], self.last[cur]
        self.rel[cur] = max(self.rel[cur] - 3, 0)
        self.last[cur] = nxt
        c = self.s.update(cur, nxt, hit)
        need = self.fam if self.alt[cur] == nxt else 2
        if c >= need and self.prior[cur] >= 8:
            self.s.cnt[cur] = 0
            return 3.0
        return 0.5


class SPRT(Rule):
    """eta 0.5; a leaky count of each context's successors (decay 1/16 per visit, +256 per observation) estimates
    f(x), how often x follows it. A repeated surprise x makes the one-shot write after k repeats, the smallest k >= 2
    with f(x)^k < eps: a chance run of k is unlikely (never seen / 10%: 2, 30%: 4, 40%: 5; at most 8). f(x) is taken
    when the streak begins, before the streak's own observations."""
    def __init__(self, ctx, eps=0.02):
        super().__init__(ctx)
        self.s, self.eps = Streak(self.L), eps
        self.freq = np.zeros((self.L, self.L), np.int64)
        self.need = np.full(self.L, 2)

    def eta(self, cur, nxt, hit):
        eta = 0.5
        if not hit:
            if self.s.cnt[cur] == 0 or self.s.pend[cur] != nxt:
                tot = self.freq[cur].sum()
                f = self.freq[cur][nxt] / tot if tot else 0.0
                self.need[cur] = 2 if f <= 0 else min(8, max(2, int(np.ceil(np.log(self.eps) / np.log(f)))))
            if self.s.update(cur, nxt, hit) >= self.need[cur]:
                self.s.cnt[cur] = 0
                eta = 3.0
        else:
            self.s.update(cur, nxt, hit)
        self.freq[cur] -= self.freq[cur] >> 4
        self.freq[cur][nxt] += 256
        return eta


class SPRTa(SPRT):
    """SPRT with a false-alarm budget per visit: k is the smallest k >= 2 with sum over the context's other successors
    (all but the current prediction) of f(y)^k < alpha, so the chance that any alternative runs k times in a row stays
    below alpha per visit (q = 0.9 with one alternative: 3; 0.7: 5; three alternatives at 13%: 4; diverse noise: 2)."""
    def __init__(self, ctx, alpha=0.005):
        super().__init__(ctx)
        self.alpha = alpha

    def eta(self, cur, nxt, hit):
        eta = 0.5
        if not hit:
            if self.s.cnt[cur] == 0 or self.s.pend[cur] != nxt:
                fr = self.freq[cur].astype(np.float64)
                if self.pred >= 0:
                    fr[self.pred] = 0
                tot = self.freq[cur].sum()
                f = fr[fr > 0] / tot if tot else np.zeros(0)
                k = 2
                while k < 8 and (f ** k).sum() >= self.alpha:
                    k += 1
                self.need[cur] = k
            if self.s.update(cur, nxt, hit) >= self.need[cur]:
                self.s.cnt[cur] = 0
                eta = 3.0
        else:
            self.s.update(cur, nxt, hit)
        self.freq[cur] -= self.freq[cur] >> 4
        self.freq[cur][nxt] += 256
        return eta


class Dual:
    """A fast memory (eta 3: the last successor) and a slow one (eta 0.5) both learn always; each context predicts
    with the one that was right more often there recently (leaky scores, s += 16·hit - s/8; ties: slow)."""
    def __init__(self, ctx, decay=3, margin=0):
        self.decay, self.margin = decay, margin
        self.fast = TritMem(*ctx['mem'], np.random.default_rng(ctx['rseed']))
        self.slow = TritMem(*ctx['mem'], np.random.default_rng(ctx['rseed'] + 1))
        self.sf, self.ss = np.zeros(ctx['L'], int), np.zeros(ctx['L'], int)

    def predict(self, cur):
        self.pf, self.ef = self.fast.read(cur)
        self.ps, self.es = self.slow.read(cur)
        return self.pf if self.sf[cur] > self.ss[cur] + self.margin else self.ps

    def learn(self, cur, nxt):
        self.sf[cur] += 16 * (self.pf == nxt) - (self.sf[cur] >> self.decay)
        self.ss[cur] += 16 * (self.ps == nxt) - (self.ss[cur] >> self.decay)
        self.fast.write(cur, nxt, self.ef, 3.0)
        self.slow.write(cur, nxt, self.es, 0.5)


def run_prob2():
    """Sections 45-: the probabilistic sequences of `prob` (main successor with probability q, else one of m
    alternatives; half way half of the contexts change: 'new' main successor or 'swap' with the first alternative),
    rules as objects with their own rng streams (adding a rule does not change the others' numbers).
    argv: n p L steps settings seeds [rules]; settings = q:m:change[,...]."""
    n, p, L, steps = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    settings = [(float(a), int(b), c) for a, b, c in (x.split(':') for x in sys.argv[6].split(','))]
    seeds = [int(x) for x in sys.argv[7].split(',')]
    makers = [('eta 0.5', lambda c: Fixed(c, 0.5)), ('eta 1', lambda c: Fixed(c, 1.0)), ('confirm', Confirm),
              ('novel', lambda c: Novel(c, 99)), ('novel3', lambda c: Novel(c, 3)), ('sprt', SPRT),
              ('dual', Dual), ('sprt-a', SPRTa), ('dual-h', lambda c: Dual(c, 4, 32))]
    only = sys.argv[8].split(',') if len(sys.argv) > 8 else None   # run only these rules (same numbers as in the
    makers = [(k, name, mk) for k, (name, mk) in enumerate(makers) if only is None or name in only]  # full run)
    V = 6
    for q, m, change in settings:
        tab = {r: np.zeros((2, V + 1, 2)) for _, r, _ in makers}
        before = {r: np.zeros(2) for _, r, _ in makers}
        flips = {r: np.zeros(2) for _, r, _ in makers}
        for seed in seeds:
            g = np.random.default_rng(seed)
            pos = np.sort(np.argsort(g.random((L, n)), axis=1)[:, :p], axis=1)
            sg = g.choice([-1, 1], (L, p)).astype(np.int8)
            signed = np.zeros((L, n), np.int32)
            signed[np.arange(L)[:, None], pos] = sg
            succ = np.array([g.choice(L, m + 2, replace=False) for _ in range(L)])
            main1, alts = succ[:, 0].copy(), succ[:, 1:m + 1]
            changed = np.zeros(L, bool)
            changed[g.choice(L, L // 2, replace=False)] = True
            main2, alts2 = np.where(changed, succ[:, m + 1], main1), alts.copy()
            if change == 'swap':
                main2 = np.where(changed, alts[:, 0], main1)
                alts2[changed, 0] = main1[changed]
            ii, jj = np.triu_indices(p, 1)
            prow = [(pos[s][ii] + pos[s][jj] * (pos[s][jj] - 1) // 2, (sg[s][ii] * sg[s][jj]).astype(np.int32))
                    for s in range(L)]
            rules = {name: mk({'mem': (n, p, signed, prow), 'rseed': 1000 * seed + 10 * k, 'L': L})
                     for k, name, mk in makers}
            lastpred = {r: -np.ones(L, int) for _, r, _ in makers}
            visits = np.zeros(L, int)
            half = steps // 2
            cur = g.integers(L)
            for t in range(steps):
                mainv, altv = (main1, alts) if t < half else (main2, alts2)
                nxt = mainv[cur] if g.random() < q else altv[cur][g.integers(m)]
                after = t >= half
                if after:
                    visits[cur] += 1
                for r, rule in rules.items():
                    pred = rule.predict(cur)
                    good = pred == mainv[cur]
                    if after:
                        tab[r][int(changed[cur]), min(visits[cur], V)] += (good, 1)
                    elif t >= half - 2000:
                        before[r] += (good, 1)
                        flips[r] += (lastpred[r][cur] >= 0 and pred != lastpred[r][cur], 1)
                    lastpred[r][cur] = pred
                    rule.learn(cur, nxt)
                cur = nxt
        print(f"\nq = {q}, {m} alternative(s), change: {change}; n = {n}, p = {p}, {L} symbols, {steps} steps, seeds "
              f"{seeds}. Predicting the main successor:")
        hdr = " ".join(f"{k:>5}" for k in ['1', '2', '3', '4', '5', '6+'])
        print(f"{'rule':>8} | before | flip-flops | changed: {hdr} | kept: {hdr}")
        for _, r, _ in makers:
            cells = []
            for c in (1, 0):
                h = tab[r][c, 1:, 0] / np.maximum(tab[r][c, 1:, 1], 1)
                cells.append(" ".join(f"{x:5.2f}" for x in h))
            print(f"{r:>8} | {before[r][0] / before[r][1]:6.3f} | {flips[r][0] / flips[r][1]:10.3f} | changed: "
                  f"{cells[0]} | kept: {cells[1]}", flush=True)


if __name__ == '__main__':
    {'bundle': run_bundle, 'nested': run_nested, 'record': run_record, 'predict': run_predict,
     'schedule': run_schedule, 'prob': run_prob, 'prob2': run_prob2}[sys.argv[1]]()
