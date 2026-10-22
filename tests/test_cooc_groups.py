"""examples/cooc_groups.tern (the two-level head's groups from co-occurrence, no model, and the model-free
class-bigram score) against a numpy reference of the same integers (every random draw is rand32, tern/intref_bwd.py's
rnd32): the sketches, the groups and the score's output are equal exactly; the interpreter and the compiled program
write the same sketches; families of tokens that share a context land in one group, and the score ranks such a map
above random and consecutive-id groups."""

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from tern.intref_bwd import prng_key, rnd32
from ternary import corpus as C
from ternary.paths import ROOT

SRC = ROOT / "examples" / "cooc_groups.tern"
native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs the compiler target")
NG, GS, NSPEC = 243, 729, 17
V = NG * GS
MARKS = [20, 21, 22, 23]           # family j's tokens always follow MARKS[j]


def families():
    """GS tokens per marker, spread over the ids (so groups of consecutive ids do not match them)."""
    ids = np.random.default_rng(1).permutation(np.arange(1000, V))[:GS * len(MARKS)]
    return [np.sort(ids[j * GS:(j + 1) * GS]) for j in range(len(MARKS))]


def corpus(tmp_path, n_pairs=6000, seed=0, fmt="uint32"):
    r = np.random.default_rng(seed)
    fam = families()
    out = []
    for _ in range(n_pairs):
        j = int(r.integers(len(MARKS)))
        out += [MARKS[j], int(r.choice(fam[j]))]
        if r.random() < 0.3:
            out.append(int(r.integers(30, 900)))                # filler tokens with mixed contexts
        if r.random() < 0.05:
            out.append(0)
    d = tmp_path / "tok"
    C.set_dtype(d, fmt)
    C.write_tokens(d / "train.bin", out)
    return d / "train.bin", np.asarray(out, np.int64)


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    out = tmp_path_factory.mktemp("cooc") / "cooc"
    build(SRC.read_text(), str(out), str(SRC))
    return out


# ---------------------------------------------------------------- the numpy reference

def rand32(shape, seed, ctr):
    return rnd32(np.arange(int(np.prod(shape))).reshape(shape), prng_key(seed, ctr))


def isqrt_rows(sq):
    return np.array([max(math.isqrt(int(v)), 1) for v in sq], np.int64)


def ref_sketch(ids, K, NZ, L, R=0):
    B, P = L + R, max(L, R)
    n = np.bincount(ids, minlength=V)
    wt = np.array([math.isqrt((1 << 24) // (int(c) + 1)) for c in n], np.int64)
    r = rand32([B * V * NZ], 12345, 1)
    idx, sgn = r % K, (r // (1 << 31)) * 2 - 1
    x = np.zeros(V * B * K, np.int64)
    prev = [0] * P
    for t in ids:
        for d in range(L):
            p = prev[d]
            q = (d * V + p) * NZ
            np.add.at(x, t * B * K + d * K + idx[q:q + NZ], sgn[q:q + NZ] * wt[p])
        for d in range(R):
            u = prev[d]
            if u != 0:
                q = ((L + d) * V + t) * NZ
                np.add.at(x, u * B * K + (L + d) * K + idx[q:q + NZ], sgn[q:q + NZ] * wt[t])
        prev = [0] * P if t == 0 else ([int(t)] + prev[:-1])
    return x, n


def rdiv(a, b):
    return (2 * a + b) // (2 * b)


def unit(v):
    nr = math.isqrt(int((v.astype(object) ** 2).sum()))
    return v if nr == 0 else rdiv(v * 2 ** 20, nr)


def ref_vectors(x, n, K, L, R=0, parts=None, prior=20, decay=32768, rweight=65536, seed=0):
    B = L + R
    D = B * K
    b = x.reshape(V * B, K)
    nb = isqrt_rows((b.astype(object) ** 2).sum(1))[:, None]
    y0 = (b * 2 ** 21 + nb) // (2 * nb)
    wq = np.zeros(V * B, np.int64)
    wd = 65536
    for d in range(max(L, R)):
        if d < L:
            wq[d::B] = wd
        if d < R:
            wq[L + d::B] = (wd * rweight) // 65536
        wd = (wd * decay) // 65536
    y = ((y0 * wq[:, None] + 2 ** 15) >> 16).reshape(V, D)
    ny = isqrt_rows((y * y).sum(1))[:, None]
    u = (y * 2 ** 21 + ny) // (2 * ny)
    if parts is not None and prior > 0:
        for t in range(V):
            a, c = parts[2 * t], parts[2 * t + 1]
            if a >= 0 and c >= 0:
                h = u[a] + u[c]
                nr = math.isqrt(int((h * h).sum()))
                if nr > 0:
                    hj = rdiv(h * 2 ** 20, nr)
                    u[t] = unit(rdiv(int(n[t]) * u[t] + prior * hj, int(n[t]) + prior))
    rr = rand32([V, D], seed, 2)
    z = np.where((u == 0).all(1)[:, None], rr % 2001 - 1000, u)
    nz = isqrt_rows((z * z).sum(1))[:, None]
    return (z * 254 + nz) // (2 * nz)


def draw_order(n, seed, ctr):
    return np.lexsort((np.arange(n), rand32([n], seed, ctr)))


def ref_balanced(sc, cap):
    n = len(sc)
    asg = np.zeros(n, np.int64)
    room = cap.copy()
    pend = list(range(n))
    SH, OFF = 1 << 18, 1 << 24
    while pend:
        keys = []
        for i in pend:
            s = np.where(room > 0, sc[i], np.iinfo(np.int64).min)
            g = int(s.argmax())
            keys.append((g * OFF + (OFF // 2 - int(sc[i, g]))) * SH + i)
        keys.sort()
        take = np.zeros(NG, np.int64)
        nxt = []
        for k in keys:
            i, g = k & (SH - 1), k >> 42
            if take[g] < room[g]:
                asg[i] = g
                take[g] += 1
            else:
                nxt.append(i)
        room -= take
        pend = nxt
    return asg


def ref_kmeans(q, D, iters, seed=0):
    nf = V - NSPEC
    X = q[NSPEC:].astype(np.int64)
    cap = np.full(NG, GS)
    cap[0] -= NSPEC
    C = X[draw_order(nf, seed, 3)[:NG]]
    asg, prev = None, 0
    for it in range(iters):
        sc = X @ C.T
        asg = ref_balanced(sc, cap)
        tot = int(sc[np.arange(nf), asg].sum())
        s = np.zeros((NG, D), np.int64)
        np.add.at(s, asg, X)
        ns = isqrt_rows((s * s).sum(1))[:, None]
        C = (s * 254 + ns) // (2 * ns)
        if it > 2 and abs(tot - prev) * 10000 < nf * 16129:
            break
        prev = tot
    g = np.zeros(V, np.int64)
    g[NSPEC:] = asg
    return g, sc


def ref_groups(q, D, iters, seed=0):
    return ref_kmeans(q, D, iters, seed)[0]


TAB = [0.0] + [float(v) * math.log(float(v)) for v in range(1, 65536)]


def xl(x):
    return TAB[x] if x < 65536 else float(x) * math.log(float(x))


def ref_bigrams(ids):
    keys, cnt = np.unique(ids[1:] * V + ids[:-1], return_counts=True)
    w_of, ctx = keys // V, keys % V
    ptr = np.concatenate([[0], np.cumsum(np.bincount(w_of, minlength=V))])
    nw = np.bincount(w_of, weights=cnt, minlength=V).astype(np.int64)
    return w_of, ctx, cnt, ptr, nw


def ref_loglik(g, ids):
    w_of, ctx, cnt, _, nw = ref_bigrams(ids)
    ncg = np.zeros(V * NG, np.int64)
    np.add.at(ncg, ctx * NG + g[w_of], cnt)
    ng = np.bincount(g, weights=nw, minlength=NG).astype(np.int64)
    s = 0.0
    for k in np.flatnonzero(ncg):
        s = s + xl(int(ncg[k]))
    for k in range(NG):
        s = s - xl(int(ng[k]))
    return s


def ref_exchange(g, sc, ids, T, xmin, passes, stop_gain=0.0, val_ids=None):
    """The exchange passes on the bigrams of ids, candidates the T best groups of sc (examples/cooc_groups.tern
    exchange, the same float operations in the same order)."""
    g = g.copy()
    cand = np.stack([np.argsort(-row, kind="stable")[:T] for row in sc])
    w_of, ctx, cnt, ptr, nw = ref_bigrams(ids)
    val = val_ids is not None
    if val:
        vw, vctx, vcnt, vptr, vnw = ref_bigrams(val_ids)
        vncg = np.zeros(V * NG, np.int64)
        np.add.at(vncg, vctx * NG + g[vw], vcnt)
        vng = np.bincount(g, weights=vnw, minlength=NG).astype(np.int64)
    ncg = np.zeros(V * NG, np.int64)
    np.add.at(ncg, ctx * NG + g[w_of], cnt)
    ng = np.bincount(g, weights=nw, minlength=NG).astype(np.int64)

    def dmove(w, g1, g2, tb=None):
        P, X, K, N, NC, NGc = tb or (ptr, ctx, cnt, nw, ncg, ng)
        s = 0.0
        for k in range(P[w], P[w + 1]):
            o, m = int(X[k]) * NG, int(K[k])
            a, b = int(NC[o + g1]), int(NC[o + g2])
            s = s + (xl(a - m) - xl(a)) + (xl(b + m) - xl(b))
        a, b = int(NGc[g1]), int(NGc[g2])
        return s - ((xl(a - int(N[w])) - xl(a)) + (xl(b + int(N[w])) - xl(b)))

    def move1(w, g1, g2, tb):
        P, X, K, N, NC, NGc = tb
        for k in range(P[w], P[w + 1]):
            o = int(X[k]) * NG
            NC[o + g1] -= K[k]
            NC[o + g2] += K[k]
        NGc[g1] -= N[w]
        NGc[g2] += N[w]

    vt = (vptr, vctx, vcnt, vnw, vncg, vng) if val else None

    def move(w, g1, g2):
        move1(w, g1, g2, (ptr, ctx, cnt, nw, ncg, ng))
        if val:
            move1(w, g1, g2, vt)
        g[w] = g2
    for _ in range(passes):
        des = []
        for w in range(NSPEC, V):
            if nw[w] >= xmin:
                g1, best, bd = int(g[w]), -1, 0.0
                for c in cand[w - NSPEC]:
                    if c != g1:
                        d = dmove(w, g1, int(c))
                        if d > bd and (not val or dmove(w, g1, int(c), vt) > 0.0):
                            best, bd = int(c), d
                if best >= 0:
                    des.append((min(g1, best), max(g1, best), int(g1 > best), -bd, w))
        des.sort()
        swaps, q, gain = 0, 0, 0.0
        while q < len(des):
            lo, hi = des[q][0], des[q][1]
            e = q
            while e < len(des) and des[e][:2] == (lo, hi):
                e += 1
            m = q
            while m < e and des[m][2] == 0:
                m += 1
            for k in range(min(m - q, e - m)):
                wa, wb = des[q + k][4], des[m + k][4]
                ga = dmove(wa, lo, hi)
                va = dmove(wa, lo, hi, vt) if val else 0.0
                move(wa, lo, hi)
                gb = dmove(wb, hi, lo)
                vb = dmove(wb, hi, lo, vt) if val else 0.0
                if ga + gb > 0.0 and (not val or va + vb > 0.0):
                    move(wb, hi, lo)
                    swaps += 1
                    gain = gain + ga + gb
                else:
                    move(wa, hi, lo)
            q = e
        if swaps == 0 or gain < stop_gain:
            break
    return g


def f3(x):
    m = round(x * 1000.0)
    s = "-" if m < 0 else ""
    m = abs(m)
    return f"{s}{m // 1000}.{m % 1000:03d}"


def ref_score_rows(tr, te, maps, d, alpha=20.0):
    ntr = np.bincount(tr, minlength=V)
    rows = []
    for name, g in maps:
        gc = np.zeros(V * NG, np.int64)
        cn = np.zeros(V, np.int64)
        for i in range(d, len(tr)):
            c = tr[i - d]
            gc[c * NG + g[tr[i]]] += 1
            cn[c] += 1
        pg, ngw = [0.0] * NG, [0.0] * NG
        for t in range(V):
            pg[g[t]] = pg[g[t]] + float(ntr[t])
            ngw[g[t]] = ngw[g[t]] + float(ntr[t]) + 0.5
        ptot = 0.0
        for k in range(NG):
            pg[k] = pg[k] + 0.5
            ptot = ptot + pg[k]
        ln2 = math.log(2.0)
        tg = ti = 0.0
        bsum, bcnt = [0.0] * 4, [0] * 4
        for i in range(d, len(te)):
            c, w = te[i - d], te[i]
            gt = g[w]
            pgt = pg[gt] / ptot
            bg = 0.0 - math.log((float(gc[c * NG + gt]) + alpha * pgt) / (float(cn[c]) + alpha)) / ln2
            bi = 0.0 - math.log((float(ntr[w]) + 0.5) / ngw[gt]) / ln2
            tg, ti = tg + bg, ti + bi
            b = 0 if ntr[w] < 10 else 1 if ntr[w] < 100 else 2 if ntr[w] < 1000 else 3
            bsum[b] = bsum[b] + bg + bi
            bcnt[b] += 1
        m = float(len(te) - d)
        row = ("  " + name.ljust(28) + f3((tg + ti) / m).rjust(8) + f3(tg / m).rjust(8) + f3(ti / m).rjust(9)
               + "  " + "".join((f3(bsum[b] / float(bcnt[b])) if bcnt[b] else "-").rjust(8) for b in range(4)))
        rows.append(row)
    return rows


# ---------------------------------------------------------------- tests

def run(exe, *a):
    return subprocess.run([str(exe), *map(str, a)], check=True, capture_output=True, text=True).stdout


@native
def test_sketches_equal_reference_and_interpreter(tmp_path, exe):
    path, ids = corpus(tmp_path, n_pairs=800)
    k, nz, L = 16, 2, 2
    opts = [f"K={k}", f"NZ={nz}", f"L={L}"]
    run(exe, "sketch", path, f"out={tmp_path / 'c'}", *opts)
    subprocess.run([sys.executable, "-m", "tern", str(SRC), "sketch", str(path), f"out={tmp_path / 'i'}", *opts],
                   check=True, capture_output=True, cwd=ROOT)
    xc, nc = np.load(tmp_path / "c.x.npy"), np.load(tmp_path / "c.n.npy")
    assert (xc == np.load(tmp_path / "i.x.npy")).all() and (nc == np.load(tmp_path / "i.n.npy")).all()
    x, n = ref_sketch(ids, k, nz, L)
    assert (xc == x).all() and (nc == n).all()


@native
@pytest.mark.parametrize("L,fmt", [(1, "trit11"), (2, "uint32")])
def test_groups_and_score_equal_reference(tmp_path, exe, L, fmt):
    path, ids = corpus(tmp_path, n_pairs=12000, fmt=fmt)
    k, nz, iters = 32, 4, 6
    n_train = len(ids) * 9 // 10
    out = tmp_path / "g.npy"
    run(exe, "groups", path, f"out={out}", f"K={k}", f"NZ={nz}", f"L={L}", f"count={n_train}", f"iters={iters}",
        "xpasses=0", "seeds=1")
    g = np.load(out)
    tr, te = ids[:n_train], ids[n_train:]
    x, n = ref_sketch(tr, k, nz, L)
    want = ref_groups(ref_vectors(x, n, k, L), L * k, iters)
    assert (g == want).all()
    assert (np.bincount(g, minlength=NG) == GS).all() and (g[:NSPEC] == 0).all()
    if L == 1:  # (two back, a family's contexts differ: it may split)
        for f in families():
            f = f[n[f] > 0]
            assert np.bincount(g[f]).max() >= 0.97 * len(f)      # (group 0 holds 712 free slots, not 729)
    # the score: the same rows as the reference (random and id-order baselines, the map)
    stdout = run(exe, "score", path, f"train={n_train}", f"maps={out}", "dist=1,2")
    rnd = np.zeros(V, np.int64)
    rnd[NSPEC + draw_order(V - NSPEC, 0, 4)] = (NSPEC + np.arange(V - NSPEC)) // GS
    maps = [("random", rnd), ("id-order", np.arange(V) // GS), ("g.npy", g)]
    rows = [line for line in stdout.splitlines() if line.startswith("  ") and line.split()[0] != "map"]
    assert rows == ref_score_rows(tr, te, maps, 1) + ref_score_rows(tr, te, maps, 2), stdout
    total = {r.split()[0]: float(r.split()[1]) for r in rows[:3]}
    assert total["g.npy"] < total["random"] - 1.0 and total["g.npy"] < total["id-order"]


@native
def test_right_context_prior_exchange_equal_reference(tmp_path, exe):
    path, ids = corpus(tmp_path, n_pairs=8000, seed=3)
    k, nz, iters, T = 32, 4, 5, 4
    n_train = len(ids) * 9 // 10
    tr = ids[:n_train]
    # BPE halves for some tokens: the families' tokens split into two filler tokens, some unseen tokens too
    parts = np.full(2 * V, -1, np.int64)
    r = np.random.default_rng(5)
    for t in [*families()[0][:300], *range(170000, 170100)]:
        parts[2 * t:2 * t + 2] = r.integers(30, 900, 2)
    np.save(tmp_path / "parts.npy", parts)
    out = tmp_path / "g.npy"
    stdout = run(exe, "groups", path, f"out={out}", f"K={k}", f"NZ={nz}", "L=1", "R=1", f"count={n_train}",
                 f"iters={iters}", f"parts={tmp_path / 'parts.npy'}", "prior=8", "xpasses=3", f"xtop={T}", "xmin=2",
                 "seeds=3", "workers=3", "minpart=5000")
    assert "exchange pass 0" in stdout and "seed 2:" in stdout
    x, n = ref_sketch(tr, k, nz, 1, 1)
    q = ref_vectors(x, n, k, 1, 1, parts=parts, prior=8)
    g = sc = best = None
    for s in range(3):
        gs, scs = ref_kmeans(q, 2 * k, iters, seed=s)
        ll = ref_loglik(gs, tr)
        assert f"seed {s}: class-bigram log-likelihood {f3(ll)} nats" in stdout
        if best is None or ll > best:
            g, sc, best = gs, scs, ll
    want = ref_exchange(g, sc, tr, T, 2, 3, abs(best) * 0.00001)
    got = np.load(out)
    assert (got == want).all()
    assert (np.bincount(got, minlength=NG) == GS).all() and (got[:NSPEC] == 0).all()
    assert (want != g).any()                                          # the exchange moved something


def test_parts_of_a_tokenizer(tmp_path, exe):
    from phase0.data import bpe_tokenizer
    texts = ["the cat sat on the mat", "a dog and a cat", "tern is a ternary language"] * 50
    tok = tmp_path / "tok.json"
    bpe_tokenizer(texts, 300, tok)
    run(exe, "parts", tok, f"out={tmp_path / 'p.npy'}")
    parts = np.load(tmp_path / "p.npy").reshape(-1, 2)
    j = json.loads(tok.read_text())
    vocab = j["model"]["vocab"]
    want = np.full_like(parts, -1)
    for m in j["model"]["merges"]:
        a, b = m if isinstance(m, list) else m.split(" ")
        want[vocab[a + b]] = (vocab[a], vocab[b])
    assert (parts == want).all() and (parts[:, 0] >= 0).sum() == len(j["model"]["merges"])


@native
def test_validated_exchange_equals_reference(tmp_path, exe):
    path, ids = corpus(tmp_path, n_pairs=8000, seed=4, fmt="trit11")
    k, iters, T = 32, 5, 4
    n_train = len(ids) * 9 // 10
    tr = ids[:n_train]
    vstart = n_train - round(0.2 * float(n_train))      # (tern's int() rounds, ties to even)
    out = tmp_path / "g.npy"
    stdout = run(exe, "groups", path, f"out={out}", f"K={k}", "NZ=4", f"count={n_train}", f"iters={iters}",
                 "xpasses=3", f"xtop={T}", "xmin=2", "seeds=1", "xval=0.2", "workers=2", "minpart=3000")
    assert "validation" in stdout and "exchange pass 0" in stdout
    x, n = ref_sketch(tr, k, 4, 1)
    g, sc = ref_kmeans(ref_vectors(x, n, k, 1), k, iters)
    ll = ref_loglik(g, tr)
    want = ref_exchange(g, sc, tr[:vstart], T, 2, 3, abs(ll) * 0.00001, val_ids=tr[vstart:])
    assert (np.load(out) == want).all()
