"""Native kernels of fused integer programs (tern/fzk.py): random elementwise programs over every integer dtype
(extreme values, broadcasts, scalars, rand32, packed trits), as single expressions, reductions and `fused { }`
blocks with stores, give the interpreter's results compiled with the kernels, without them (TERN_FZK=0: the
engine) and on 1 and 4 threads; the 4-lane loop and its scalar tail (odd lengths) both run."""

import random

from test_tensors import compiled, interpret, native

DTYPES = ["trit", "int8", "int16", "int32", "int64"]
EXTREME = {"trit": [-1, 0, 1], "int8": [-128, -1, 0, 1, 127], "int16": [-32768, -255, 0, 300, 32767],
           "int32": [-2147483648, -65536, -1, 0, 70000, 2147483647],
           "int64": [-6078832729528464400, -4294967296, -3, 0, 5, 2147483648, 6078832729528464400]}


def leaf(rng, d, n):
    vals = [rng.choice(EXTREME[d]) if rng.random() < 0.4 else rng.randint(min(EXTREME[d]), max(EXTREME[d]))
            for _ in range(n)]
    return f'tensor([{", ".join(map(str, vals))}], "{d}")'


def expr(rng, names, depth):
    """A random integer expression on int64 values (casts in and out of narrow dtypes inside)."""
    if depth == 0 or rng.random() < 0.2:
        if rng.random() < 0.7:
            return f'cast({rng.choice(names)}, "int64")'
        return f'(cast({rng.choice(names)}, "int64") * 0 + {rng.choice([-7, 0, 3, 65536, -2147483648])})'  # (scalars)
    a, b = expr(rng, names, depth - 1), expr(rng, names, depth - 1)
    k = rng.randrange(15)
    if k == 0:
        return f"({a} + {b})"
    if k == 1:
        return f"({a} - {b})"
    if k == 2:
        return f"({a} * {b})"
    if k == 3:
        return f"min({a}, {b})"
    if k == 4:
        return f"max({a}, {b})"
    if k == 5:
        return f"clamp({a}, -100000, 3000000000)"
    if k == 6:
        return f"where(gt({a}, {b}), {a}, {b})"
    if k == 7:
        return f"rshr({a}, {rng.choice([0, 1, 7, 16, 31, 32, 40, 63, 64])})"
    if k == 8:
        return f"shl({a}, {rng.choice([0, 1, 16, 33, 63])})"
    if k == 9:
        return f"floordiv({a}, {rng.choice([1, 2, 65536, 1073741824])})"
    if k == 10:
        return f"abs(-{a})"
    if k == 11:
        return f'cast(cast({a}, "{rng.choice(DTYPES[:4])}"), "int64")'
    if k == 12:
        return f"cast(lt({a}, {b}), \"int64\") - cast(ne({a}, {b}), \"int64\") + sign({a})"
    if k == 13:
        return f"rshr({a}, S)"
    return f'cast(cast({a}, "int32") * cast(cast({b}, "int16"), "int32"), "int64") + rand32([N], 3, 4)'


def program(seed):
    rng = random.Random(seed)
    n = rng.choice([1, 3, 4, 5, 13, 64, 257])
    src = [f"let N = {n}", f"let S = {rng.choice([0, 3, 16, 40])}"]
    names = []
    for i in range(4):
        d = rng.choice(DTYPES)
        src.append(f"let x{i} = {leaf(rng, d, n)}")
        names.append(f"x{i}")
    src.append(f"let p = cast(tensor([{', '.join(str(rng.randint(-1, 1)) for _ in range(n)) }], \"trit\"), \"ptrit\")")
    names.append("p")
    for k in range(3):
        e = expr(rng, names, 3)
        src.append(f"print({e})")
        src.append(f"print(tsum({e}), tmax({e}), tsum(cast({e}, \"int128\")))")
        d = rng.choice(DTYPES[:4])
        src.append(f"""let (r{k}, s{k}, m{k}) = fused {{
    let v = {e}
    assign(x{k}, cast(v, "{rng.choice(["int8", "int16", "int32", "int64"])}"))
    assign(p, cast(sign(v), "trit"))
    (cast(v, "{d}"), tsum(cast(v, "int128")), tmin(v))
}}""".replace(f'assign(x{k}, cast(v, "', f'assign(x{k}, cast(v, "'))
        src.append(f"print(r{k}, s{k}, m{k}, x{k}, p)")
    return "\n".join(src) + "\n"


def fix_stores(src):
    """assign needs the destination's dtype: rewrite each assign(xk, cast(v, "d")) to xk's own dtype."""
    out, dtypes = [], {}
    for line in src.split("\n"):
        if line.startswith("let x") and '"' in line:
            dtypes[line.split()[1]] = line.rsplit('"', 2)[-2]
        if line.strip().startswith("assign(x"):
            name = line.strip()[7:].split(",")[0]
            line = f'    assign({name}, cast(v, "{dtypes[name]}"))'
        out.append(line)
    return "\n".join(out)


@native
def test_fzk_random_programs(tmp_path):
    for seed in range(40):
        src = fix_stores(program(seed))
        want, code = interpret(src)
        assert code == 0, (src, want)
        for env in ({"TERN_THREADS": "1"}, {"TERN_THREADS": "4", "TERN_PAR_MIN": "0"}, {"TERN_FZK": "0"}):
            got, code = compiled(src, tmp_path, env)
            assert code == 0 and got == want, (seed, env, src, got, want)
