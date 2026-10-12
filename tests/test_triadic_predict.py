"""examples/triadic_predict.tern (Overmann's predictor on trit cells with the trit rule and the confirm / novel
schedules, triadic/README.md sections 32-36): the interpreter's output equals a numpy reference of the same integer algorithm on
the same rand32 stream, bit for bit; the predictor learns, adapts to the change and ignores random jumps; compiled
output equals interpreted."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern.compiler import build
from tern.tensor import _rnd

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "triadic_predict.tern"
needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)
CASES = [["60", "6", "16", "800", "200", "1", "confirm"], ["60", "6", "16", "800", "200", "1", "eta1"],
         ["60", "6", "16", "800", "0", "2", "eta3"],
         ["60", "6", "16", "1200", "0", "3", "novel", "700", "1", "swap"],
         ["60", "6", "16", "1200", "100", "4", "novel3", "800", "2", "swap"],
         ["60", "6", "16", "1200", "0", "5", "eta05", "600", "3", "new"],
         ["60", "6", "16", "1200", "200", "6", "novel", "1000", "1", "new"]]


def reference(n, p, L, steps, jump, seed, rule, q=None, m=1, change="new"):
    """The program's algorithm in numpy (int64 throughout), with its output lines."""
    header = q is not None
    q = 1000 if q is None else q
    swap = change == "swap"
    r32 = lambda shape, ctr: _rnd(tuple(shape), seed, ctr)
    K = p * (p - 1) // 2
    S = 20 * K

    def first_max_order(key):  # repeated targmax, as rand_code / rand_perm do
        key = key.copy()
        out = []
        for _ in range(len(key)):
            i = int(np.argmax(key))
            out.append(i)
            key[i] = -1
        return out

    lex = np.zeros((L, n), np.int64)
    rows, ws = [], []
    for s in range(L):
        score, sgn = r32([n], 2 * s), r32([n], 2 * s + 1)
        for i in first_max_order(score)[:p]:
            lex[s, i] = 1 if sgn[i] < 2**31 else -1
        ps = np.nonzero(lex[s])[0]
        sg = lex[s, ps]
        rr, ww = [], []
        for j in range(1, p):
            for i in range(j):
                rr.append(ps[i] + ps[j] * (ps[j] - 1) // 2)
                ww.append(sg[i] * sg[j])
        rows.append(np.array(rr))
        ws.append(np.array(ww, np.int64))
    f1 = first_max_order(r32([L], 1000))
    f2 = list(f1)
    pick = first_max_order(r32([L], 1001))
    sub = first_max_order(r32([L // 2], 1002))
    alts1 = [[x for x in first_max_order(r32([L], 5000 + s)) if x != f1[s]][:m] for s in range(L)]
    alts2 = [list(al) for al in alts1]
    for k in range(L // 2):
        c = pick[k]
        if swap:
            f2[c] = alts1[c][0]
            alts2[c][0] = f1[c]
        else:
            f2[c] = f1[pick[sub[k]]]
    C = np.zeros((n * (n - 1) // 2, n), np.int64)
    A = np.zeros_like(C)
    V = 6
    hb = nb = 0
    hc, nc, hk, nk = ([0] * V for _ in range(4))
    visits, lastmiss = [0] * L, [-1] * L
    rel, pend, cnt, lastalt, prior, altN = [16] * L, [-1] * L, [0] * L, [-1] * L, [0] * L, [-1] * L
    half, cur, total = steps // 2, 0, 0
    for t in range(steps):
        jumped = r32([1], 2000000 + t)[0] % 1000 < jump
        main, al = (f1[cur], alts1[cur]) if t < half else (f2[cur], alts2[cur])
        nxt = main
        if jumped:
            nxt = int(r32([1], 3000000 + t)[0] % L)
        elif r32([1], 5000000 + t)[0] % 1000 >= q:
            nxt = al[int(r32([1], 6000000 + t)[0] % m)]
        after = t >= half
        if after:
            visits[cur] += 1
        rw, w = rows[cur], ws[cur]
        r = (w[:, None] * C[rw]).sum(0)
        top = np.argsort(-np.abs(r), kind='stable')[:p]
        y = np.zeros(n, np.int64)
        y[top] = np.sign(r[top])
        pred = int(np.argmax(lex @ y)) if np.abs(y).sum() > 0 else -1
        hit, good = pred == nxt, pred == main
        total += hit
        if not jumped:
            if after:
                k = min(visits[cur], V) - 1
                if f1[cur] != f2[cur]:
                    nc[k] += 1
                    hc[k] += good
                else:
                    nk[k] += 1
                    hk[k] += good
            elif t >= half - 500:
                nb += 1
                hb += good
        eta2 = {"eta05": 1, "eta3": 6}.get(rule, 2)
        if rule == "confirm":
            if not hit and lastmiss[cur] == nxt:
                eta2 = 6
            lastmiss[cur] = -1 if hit else nxt
        if rule in ("novel", "novel3"):
            eta2 = 1
            if hit:
                rel[cur], pend[cur], cnt[cur] = min(rel[cur] + 1, 16), -1, 0
            else:
                if cnt[cur] == 0:
                    prior[cur], altN[cur] = rel[cur], lastalt[cur]
                rel[cur] = max(rel[cur] - 3, 0)
                lastalt[cur] = nxt
                cnt[cur] = cnt[cur] + 1 if pend[cur] == nxt else 1
                pend[cur] = nxt
                need = (3 if rule == "novel3" else 99) if altN[cur] == nxt else 2
                if cnt[cur] >= need and prior[cur] >= 8:
                    eta2, cnt[cur] = 6, 0
        e = lex[nxt] * K - r
        Wo, Ao = C[rw], A[rw]
        U = Ao * (19 * K) + w[:, None] * e[None, :] * (10 * eta2)
        Wn = np.clip(Wo + (U > 2 * S) - (U < -2 * S), -1, 1)
        U = np.where(Wn != Wo, 0, U)
        An = np.clip(np.floor_divide(U + r32([K, n], 4000000 + t) % S, S), -4, 4)
        C[rw], A[rw] = Wn, An
        cur = nxt
    return [f"n {n} p {p} symbols {L} steps {steps} jumps {jump}/1000 seed {seed} rule {rule}"] + (
        [f"main successor {q}/1000, else one of {m} alternatives; change: {change}"] if header else []) + [
            f"before the change: {hb}/{nb}",
            "changed by visit: " + " ".join(f"{a}/{b}" for a, b in zip(hc, nc)),
            "kept by visit: " + " ".join(f"{a}/{b}" for a, b in zip(hk, nk)),
            f"hits {total} cells nonzero {np.abs(C).sum()} sum {C.sum()} accumulator sum {A.sum()}"]


def ref_args(args):
    extra = [int(args[7]), int(args[8]), args[9]] if len(args) > 7 else []
    return [int(a) for a in args[:6]] + [args[6]] + extra


def run_interp(args):
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), *args], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize("args", CASES, ids=["-".join(c[6:]) for c in CASES])
def test_matches_reference(args):
    ref = reference(*ref_args(args))
    assert run_interp(args).splitlines() == ref


def frac(line):
    parts = [x.split("/") for x in line.split(": ")[1].split()]
    return [int(a) / max(int(b), 1) for a, b in parts]


def test_learns_and_adapts():
    out = run_interp(["80", "8", "24", "2400", "200", "0", "confirm"]).splitlines()
    before = [int(x) for x in out[1].split(": ")[1].split("/")]
    assert before[0] / before[1] > 0.9                    # learned, despite 20% random jumps
    changed, kept = frac(out[2]), frac(out[3])
    assert changed[0] < 0.2 and changed[-1] > 0.9         # the change is learned (not on the first visit)
    assert kept[-1] > 0.9                                 # kept transitions are not disturbed


@needs_arm64
def test_compiled_matches_interpreted(tmp_path):
    exe = tmp_path / "triadic_predict"
    build(PROG.read_text(), exe, PROG)
    for args in CASES:
        r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *args], capture_output=True,
                           text=True, timeout=180)
        assert r.returncode == 0, r.stderr
        assert r.stdout == run_interp(args), args
