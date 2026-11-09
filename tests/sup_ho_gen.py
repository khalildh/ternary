"""Random higher-order sup programs (tests/test_sup_ho.py): enum maps (permutations or not), composition, doubling,
powers by recursion, closures, superpositions of functions in arguments and in bodies, each checked against the
ordinary functions."""

import random

C = ["A", "B", "C"]

def program(seed, nbase=4):
    rng = random.Random(seed)
    src = ["type T3 = A | B | C"]
    bases = []
    for i in range(nbase):
        img = [rng.choice(C) for _ in C]
        src.append(f"sup fn b{i}(t: T3) -> T3 {{ return match t {{ A => {img[0]}, B => {img[1]}, C => {img[2]} }} }}")
        bases.append(f"b{i}")
    src.append("""sup fn compose(f: fn(T3) -> T3, g: fn(T3) -> T3) -> fn(T3) -> T3 {
    fn h(x: T3) -> T3 { return f(g(x)) }
    return h
}
sup fn double(f: fn(T3) -> T3) -> fn(T3) -> T3 {
    fn g(x: T3) -> T3 { return f(f(x)) }
    return g
}
sup fn pow2(f: fn(T3) -> T3, n) -> fn(T3) -> T3 {
    if n == 0 { return f }
    return pow2(double(f), n - 1)
}
sup fn weigh(t: T3) { return match t { A => 1, B => 5, C => 25 } }""")

    def expr(d):
        r = rng.random()
        if d == 0 or r < 0.3:
            return rng.choice(bases + ["f"])
        if r < 0.6:
            return f"compose({expr(d - 1)}, {expr(d - 1)})"
        if r < 0.8:
            return f"double({expr(d - 1)})"
        return f"pow2({expr(d - 1)}, {rng.randint(0, 3)})"

    e = expr(3)
    e2 = expr(2)
    src.append(f"""sup fn run(f: fn(T3) -> T3, x: T3) -> T3 {{
    let h = {e}
    return h(x)
}}
sup fn inner(f: fn(T3) -> T3, x: T3) -> T3 {{
    let g = compose(&{{b0, b1}}, f)
    return g(x)
}}
sup fn num(f: fn(T3) -> T3, x: T3, k) {{
    let h = {e2}
    return weigh(h(x)) * k + weigh(f(x))
}}
let fs = [{", ".join(bases)}]
let xs = [A, B, C]
let s = sup run(&{{{", ".join(bases)}}}, &{{A, B, C}})
let e = []
for f in fs {{ for x in xs {{ push(e, run(f, x)) }} }}
let ok = len(s) == len(e)
if ok {{ for i in 0..len(e) {{ if s[i] != e[i] {{ ok = false }} }} }}
let n = sup num(&{{{", ".join(bases)}}}, &{{A, C}}, &{{1, 3}})
let m = []
for f in fs {{ for x in [A, C] {{ for k in [1, 3] {{ push(m, num(f, x, k)) }} }} }}
let q = sup inner(&{{{", ".join(bases)}}}, &{{A, B, C}})
let w = []
for f in fs {{ for x in xs {{ for g in [b0, b1] {{ push(w, compose(g, {e2.replace("f", "f") if False else "f"})(x)) }} }} }}
print(ok, list_eq(n, m), list_eq(q, w))""")
    return "\n".join(src) + "\n"

