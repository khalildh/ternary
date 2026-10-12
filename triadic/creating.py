# Ternary cells in Overmann's Topological Associative Memory ("Creating Intelligence", arXiv:2606.31819,
# https://github.com/PeterOvermann/CreatingIntelligence, MIT; reference code: pip package creating-intelligence
# 0.1.0a7, c_build/memory.c and creating_intelligence/memory_python.py).
#
# His memory is dyadic: every pair of active bits of A addresses a hidden node whose bit row over B is OR-ed with B
# on a write. A read sums the rows of the query's pairs, keeps the k = p_B largest (kWTA, threshold Tq(Tq-1)/2), and
# iteratively drops the query bits that do not support the result. This file ports that read (`read`, checked against
# his Python backend with `check`) and varies only the cell:
#   bin    1 bit, OR write; delete = bit_clear (the Memory_delete his C code mentions)
#   cnt2   2-bit saturating counter 0..3, binary read (cell > 0): exact delete until a cell saturates
#   trit   2-bit cell in {-1, 0, +1}: +1 excitatory, -1 inhibitory synapse, signed read
#   int8   signed counter, signed read (the counter of triadic/sim.py)
#
#   python triadic/creating.py check
#   python triadic/creating.py capacity 300 10 10000,20000,30000,40000
#   python triadic/creating.py edit 300 10 10000,15000 0.1
#   python triadic/creating.py except 300 10 5000 2,4,6
import numpy as np, sys, math

rng = np.random.default_rng(0)
Q = 300  # queries per cell


def capacity(na, pa, nb, pb):  # his memory_capacity() for hetero-association
    return round(math.log(2.0) * nb * na * (na - 1) / (pb * pa * (pa - 1)))


def threshold(na, pa, nb, pb):  # his default pattern-matching threshold T
    cap, T = capacity(na, pa, nb, pb), 1
    while T < pa and cap**2 * math.comb(pa, T) * math.comb(na - pa, pa - T) / math.comb(na, pa) >= 1:
        T += 1
    return max(2, T)


class Memory:
    def __init__(self, n, p, kind):
        self.n, self.p, self.kind = n, p, kind
        self.M = np.zeros((n * (n - 1) // 2, n), np.int8)
        self.T = threshold(n, p, n, p)
        self.signed = kind in ('trit', 'int8')
        self.lo, self.hi = {'bin': (0, 1), 'cnt2': (0, 3), 'trit': (-1, 1), 'int8': (-127, 127)}[kind]

    def rows(self, A, only=None):  # pair addresses j + i(i-1)/2 (his layout); `only`: pairs touching these bits
        A = np.sort(np.asarray(A))
        i, j = np.triu_indices(len(A), 1)
        a, b = A[j], A[i]  # a > b
        r = b + a * (a - 1) // 2
        if only is not None:
            keep = np.isin(a, only) | np.isin(b, only)
            r = r[keep]
        return r

    def write(self, A, B, sign=1, only=None):
        """Add `sign` to the cells (pair of A, element of B), clipped to the cell's range. For `bin` a negative
        write is bit_clear."""
        r = self.rows(A, only)
        ix = np.ix_(r, np.asarray(B))
        self.M[ix] = np.clip(self.M[ix].astype(np.int16) + sign, self.lo, self.hi)

    def set(self, A, B, v, only=None):
        r = self.rows(A, only)
        self.M[np.ix_(r, np.asarray(B))] = v

    def read(self, A, refine=True):
        """Overmann's Memory_read: expansion to pairs, per-element responses Ri, kWTA, iterative refinement."""
        X = np.sort(np.asarray(A))
        Tq, k = self.T, self.p
        while True:
            P = len(X)
            if P < Tq:
                return np.array([], int)
            i, j = np.triu_indices(P, 1)
            a, b = X[j], X[i]
            rows = self.M[b + a * (a - 1) // 2].astype(np.int32)
            if not self.signed:
                rows = (rows > 0).astype(np.int32)
            Ri = np.zeros((P, self.n), np.int32)
            np.add.at(Ri, i, rows)
            np.add.at(Ri, j, rows)
            R = Ri.sum(0) // 2
            pos = np.sort(R[R > 0])
            t = pos[-k] if len(pos) >= k else 1
            if t < Tq * (Tq - 1) / 2:
                return np.array([], int)
            Y = np.nonzero(R >= t)[0]
            if not refine:
                return Y
            W = Ri[:, Y].sum(1)
            Ws = np.sort(W)
            h = P
            while h > 0 and Ws[P - h] < len(Y) * (h - 1):
                h -= 1
            if h < Tq:
                return np.array([], int)
            newX = X[W >= Ws[P - h]]
            if h == Tq and h < len(newX):
                return np.array([], int)
            if len(newX) == P:
                return Y
            X = newX


def sets(m, n, p):
    return np.sort(np.argsort(rng.random((m, n)), axis=1)[:, :p], axis=1)


def noisy(A, n, noise):
    A = A.copy()
    if noise:
        A[:noise] = rng.choice(np.setdiff1d(np.arange(n), A), noise, replace=False)
    return A


def hit(Y, B):
    return len(Y) == len(B) and np.array_equal(Y, np.sort(B))


def mb(mem):
    bits = {'bin': 1, 'cnt2': 2, 'trit': 2, 'int8': 8}[mem.kind]
    return mem.M.size * bits / 8e6


def check():
    """The port equals his Python backend (binary cells) on random associations, clean and noisy queries."""
    import importlib.util
    path = sys.argv[2]  # .../creating_intelligence/memory_python.py
    spec = importlib.util.spec_from_file_location('memory_python', path)
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    n, p, m = 200, 10, 3000
    ref = mp.Memory({'A_parameters': (n, p), 'B_parameters': (n, p)})
    ours = Memory(n, p, 'bin')
    assert ref['T'] == ours.T, (ref['T'], ours.T)
    A, B = sets(m, n, p), sets(m, n, p)
    for a, b in zip(A, B):  # his sets are 1-based
        ref['store']([int(x) + 1 for x in a], [int(x) + 1 for x in b])
        ours.write(a, b)
    same = nonempty = 0
    for q in range(400):
        x = noisy(A[q % m], n, q % 3)
        r = np.array(ref['retrieve']([int(v) + 1 for v in x]), int) - 1
        o = ours.read(x)
        same += np.array_equal(r, o)
        nonempty += len(o) > 0
    print(f"T = {ours.T}; identical reads {same}/400 ({nonempty} non-empty)")


def run_capacity():
    n, p = int(sys.argv[2]), int(sys.argv[3])
    loads = [int(c) for c in sys.argv[4].split(',')]
    n2 = round(n * 2 ** (1 / 3))  # binary with the bits of a 2-bit cell
    mems = [Memory(n, p, 'bin'), Memory(n2, p, 'bin'), Memory(n, p, 'int8')]
    data = [(sets(loads[-1], m.n, p), sets(loads[-1], m.n, p)) for m in mems]
    print(f"p = {p}; capacity (his formula): n={n}: {capacity(n, p, n, p)}, n={n2}: {capacity(n2, p, n2, p)}")
    print("Positive-only writes: trit and cnt2 cells hold exactly what bin holds at the same n (same reads).")
    print(f"{'load':>6} {'noise':>5} | " + "  ".join(f"{m.kind}{m.n} ({mb(m):.1f}MB)" for m in mems))
    done = 0
    for L in loads:
        for m, (A, B) in zip(mems, data):
            for a, b in zip(A[done:L], B[done:L]):
                m.write(a, b)
        done = L
        for noise in (0, 2, 4):
            idx = rng.choice(L, Q, replace=False)
            acc = [np.mean([hit(m.read(noisy(A[i], m.n, noise)), B[i]) for i in idx]) for m, (A, B) in zip(mems, data)]
            print(f"{L:>6} {noise:>5} | " + "  ".join(f"{x:>{len(m.kind) + len(str(m.n)) + 8}.3f}" for x, m in zip(acc, mems)),
                  flush=True)


def run_edit():
    """Store K facts A -> B, then revise a fraction to a new value B'. Each variant removes the old value its own way
    and writes the new one."""
    n, p = int(sys.argv[2]), int(sys.argv[3])
    loads = [int(c) for c in sys.argv[4].split(',')]
    frac = float(sys.argv[5])
    n2 = round(n * 2 ** (1 / 3))
    variants = [  # name, kind, n, how the old value is removed
        ('bin, OR only', 'bin', n, None),
        ('bin, bit_clear', 'bin', n, 'clear'),
        (f'bin{n2}, bit_clear', 'bin', n2, 'clear'),
        ('cnt2, decrement', 'cnt2', n, 'dec'),
        ('trit, -1 old', 'trit', n, 'dec'),
        ('trit, inhibit old', 'trit', n, 'inhibit'),
        ('int8, decrement', 'int8', n, 'dec'),
    ]
    print(f"p = {p}; revise {frac:.0%} of the facts. Exact recall: revised -> new value / revised -> old value / "
          "untouched facts")
    for K in loads:
        print(f"\nK = {K} facts (capacity n={n}: {capacity(n, p, n, p)})")
        for name, kind, nn, how in variants:
            m = Memory(nn, p, kind)
            A, B, B2 = sets(K, nn, p), sets(K, nn, p), sets(K, nn, p)
            for a, b in zip(A, B):
                m.write(a, b)
            rev = rng.choice(K, int(frac * K), replace=False)
            for i in rev:
                if how in ('clear', 'dec'):
                    m.write(A[i], B[i], -1)
                elif how == 'inhibit':
                    m.set(A[i], B[i], -1)
                m.write(A[i], B2[i])
            keep = np.setdiff1d(np.arange(K), rev)
            qr, qk = rng.choice(rev, Q, replace=False), rng.choice(keep, Q, replace=False)
            reads = [m.read(A[i]) for i in qr]
            new = np.mean([hit(y, B2[i]) for y, i in zip(reads, qr)])
            old = np.mean([hit(y, B[i]) for y, i in zip(reads, qr)])
            kept = np.mean([hit(m.read(A[i]), B[i]) for i in qk])
            print(f"  {name:<20} {mb(m):5.1f}MB | {new:.3f} / {old:.3f} / {kept:.3f}", flush=True)


def run_except():
    """Defaults with exceptions: A -> B (birds fly), A + C -> B' (+ penguin: not B, B' instead), C = c context bits.
    The exception is written only on the pairs that touch C (pairs inside A keep the default). Signed cells can
    also inhibit B there. Queries: A alone (default) and A + C (exception), with and without the refinement."""
    n, p = int(sys.argv[2]), int(sys.argv[3])
    K = int(sys.argv[4])
    cs = [int(c) for c in sys.argv[5].split(',')]
    print(f"p = {p}, {K} defaults, an exception on every one. Exact recall of the default (A) / the exception (A + C)")
    for c in cs:
        print(f"\nc = {c} context bits")
        for name, kind, inhibit in [('bin', 'bin', False), ('trit, no inhibition', 'trit', False),
                                    ('trit, inhibit B', 'trit', True), ('int8, inhibit B', 'int8', True)]:
            m = Memory(n, p, kind)
            A, B, B2 = sets(K, n, p), sets(K, n, p), sets(K, n, p)
            C = [rng.choice(np.setdiff1d(np.arange(n), a), c, replace=False) for a in A]
            for a, b in zip(A, B):
                m.write(a, b)
            for a, cc, b, b2 in zip(A, C, B, B2):
                ac = np.concatenate([a, cc])
                if inhibit:
                    m.write(ac, b, -1, only=cc)
                m.write(ac, b2, 1, only=cc)
            idx = rng.choice(K, Q, replace=False)
            out = []
            for refine in (True, False):
                d = np.mean([hit(m.read(A[i], refine), B[i]) for i in idx])
                e = np.mean([hit(m.read(np.concatenate([A[i], C[i]]), refine), B2[i]) for i in idx])
                out.append(f"{d:.3f} / {e:.3f}")
            print(f"  {name:<20} refine: {out[0]}   single pass: {out[1]}", flush=True)


if __name__ == '__main__':
    {'check': check, 'capacity': run_capacity, 'edit': run_edit, 'except': run_except}[sys.argv[1]]()
