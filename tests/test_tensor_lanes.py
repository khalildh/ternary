"""int32 lanes in fused passes (tern/rt_tensor.c fz_plan / fz_op32): slots whose value range provably fits int32
are held and computed in int32 rows. Random elementwise chains over every integer dtype at their extremes
(saturating narrow ops, wrapping int64, scalars at the int32 boundary, shifts, casts, comparisons, where,
clamp), compiled with lanes (TERN_LANES unset) == without (TERN_LANES=0) == unfused == interpreted."""

import os
import random
import subprocess

import numpy as np

from tern.compiler import build
from test_tensors import interpret, native

import tern.tensor_types as TY

DTYPES = ["int8", "int16", "int32", "int64"]
RANGE = {"int8": 7, "int16": 15, "int32": 31, "int64": 62}


def scalar(rng, d):
    b = RANGE[d]
    return rng.choice([0, 1, -1, 2, 3, (1 << b) - 1, -(1 << b), (1 << 31) - 1, -(1 << 31), 1 << 31, 65536,
                       rng.randint(-(1 << b), 1 << b), rng.randint(-300, 300)])


def gen(rng, d, depth):
    if depth == 0 or rng.random() < 0.15:
        return f"x_{d}" if rng.random() < 0.8 else f'cast(x_trit, "{d}")' 
    k = rng.randrange(12)
    a = lambda: gen(rng, d, depth - 1)
    if k == 0:
        return f"({a()} {rng.choice(['+', '-', '*'])} {a()})"
    if k == 1:
        return f"({a()} {rng.choice(['+', '-', '*'])} {scalar(rng, d)})"
    if k == 2:
        return f"{rng.choice(['min', 'max'])}({a()}, {a()})"
    if k == 3:
        return f"{rng.choice(['abs', '-', 'sign'])}({a()})"
    if k == 4:
        lo = scalar(rng, d)
        return f"clamp({a()}, {lo}, {max(lo, scalar(rng, d))})"
    if k == 5:
        c = rng.choice(["lt", "le", "gt", "ge", "eq", "ne"])
        return f"where({c}({a()}, {a()}), {a()}, {a()})"
    if k == 6:
        return f"rshr({a()}, {rng.choice([0, 1, 3, 7, 16, 31, 32, 40, 63])})"
    if k == 7:
        return f"shl({a()}, {rng.choice([0, 1, 3, 8, 16, 30, 31, 33])})"
    if k == 8 or k == 9:
        src = rng.choice(DTYPES)
        return f'cast({gen(rng, src, depth - 1)}, "{d}")'
    if k == 10:
        return f'cast({rng.choice(["lt", "gt", "ne"])}({a()}, {scalar(rng, d)}), "{d}")'
    return f"({a()} - {a()})"


def program(seed, n_expr=40):
    rng = random.Random(seed)
    lines = []
    for d in DTYPES + ["trit"]:
        lo, hi = (-1, 1) if d == "trit" else (-(1 << RANGE[d]), (1 << RANGE[d]) - 1)
        if d == "int64":  # (int literals: 40 trits)
            lo, hi = -6078832729528464400, 6078832729528464400
        vals = [lo, hi, 0, 1, -1, lo + 1, hi - 1] + [rng.randint(lo, hi) for _ in range(248)]
        vals += [rng.randint(-300, 300) for _ in range(150)]
        lines.append(f'let x_{d} = reshape(tensor({vals}, "{d}"), [3, {len(vals) // 3}])')
    for _ in range(n_expr):
        d = rng.choice(DTYPES)
        e = gen(rng, d, 4)
        lines.append(f'let v = {e}')
        lines.append(f'print(tsum(cast(v, "int64")), v[1][0..9], tmax({e}), tmin(tmin({e})))')
    # a fused block with several outputs over the same chains
    lines.append('let (b1, b2, b3) = fused { let u = cast(x_int8, "int32") * 300 + cast(x_int16, "int32"); '
                 '(cast(clamp(rshr(u, 4), -100, 100), "int8"), tsum(u * 3), tmax(abs(u - x_int32))) }')
    lines.append("print(b1[2][0..9], b2, b3)")
    return "\n".join(lines) + "\n"


@native
def test_lanes_random_chains(tmp_path):
    for seed in range(4):
        src = program(seed)
        want = interpret(src)
        assert want[1] == 0, want[0]
        old = TY.FUSE_OFF
        try:
            for off in (False, True):
                TY.FUSE_OFF = off
                exe = tmp_path / f"p{seed}{off}"
                build(src, exe)
                for env in ({}, {"TERN_LANES": "0"}, {"TERN_THREADS": "3"}) if not off else ({},):
                    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120,
                                       env={**os.environ, **env})
                    assert (r.stdout, r.returncode) == want, (seed, off, env, r.stderr[-500:])
        finally:
            TY.FUSE_OFF = old
