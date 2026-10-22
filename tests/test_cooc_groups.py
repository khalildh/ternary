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


def corpus(tmp_path, n_pairs=6000, seed=0):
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
    d.mkdir()
    np.asarray(out, np.uint32).tofile(d / "train.bin")
    (d / "meta.json").write_text(json.dumps({"dtype": "uint32"}))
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


def ref_sketch(ids, K, NZ, L):
    n = np.bincount(ids, minlength=V)
    wt = np.array([math.isqrt((1 << 24) // (int(c) + 1)) for c in n], np.int64)
    r = rand32([L * V * NZ], 12345, 1)
    idx, sgn = r % K, (r // (1 << 31)) * 2 - 1
    x = np.zeros(V * L * K, np.int64)
    prev = [0] * L
    for t in ids:
        for d in range(L):
            p = prev[d]
            q = (d * V + p) * NZ
            np.add.at(x, t * L * K + d * K + idx[q:q + NZ], sgn[q:q + NZ] * wt[p])
        prev = [0] * L if t == 0 else [int(t)] + prev[:-1]
    return x, n


def ref_vectors(x, n, K, L, decay=32768, seed=0):
    D = L * K
    b = x.reshape(V * L, K)
    nb = isqrt_rows((b.astype(object) ** 2).sum(1))[:, None]
    y0 = (b * 2 ** 21 + nb) // (2 * nb)
    wq = np.zeros(V * L, np.int64)
    wd = 65536
    for d in range(L):
        wq[d::L] = wd
        wd = (wd * decay) // 65536
    y = ((y0 * wq[:, None] + 2 ** 15) >> 16).reshape(V, D)
    rr = rand32([V, D], seed, 2)
    z = np.where((n == 0)[:, None], rr % 2001 - 1000, y)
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


def ref_groups(q, D, iters, seed=0):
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
@pytest.mark.parametrize("L", [1, 2])
def test_groups_and_score_equal_reference(tmp_path, exe, L):
    path, ids = corpus(tmp_path, n_pairs=12000)
    k, nz, iters = 32, 4, 6
    n_train = len(ids) * 9 // 10
    out = tmp_path / "g.npy"
    run(exe, "groups", path, f"out={out}", f"K={k}", f"NZ={nz}", f"L={L}", f"count={n_train}", f"iters={iters}")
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
