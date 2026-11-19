"""The Interaction Calculus with labeled superpositions: the reference reducer (docs/ic.md).

The spec that tern/std/ic.tern (and later the GPU reducer) is checked against: the same parser, the same net, the
same round-by-round reduction and the same readback, so normal forms print identically and the interaction counts
match. Kept in Python as a reference implementation (CLAUDE.md: reference implementations tern is checked against).

Terms (HVM-style syntax):

    λx body   \\x body          lambda (each variable is affine: used at most once; unused ones are erased)
    (f a b)                     application
    &L{a b}   &L{a b c}         superposition with label L (an int >= 0), two or three branches
    !&L{x y} = v; body          duplication (also three names)
    &{a b}    !{x y} = v; b     unlabeled: a fresh label (AUTO + a counter) at each occurrence of each inlined copy
    *                           erasure
    12  -3                      numbers;  (+ a b) (- a b) (* a b) (/ a b) (% a b) (== a b) (!= a b) (< a b) (<= a b)
                                (> a b) (>= a b): tern's ints (40 trits, wrapping; / rounds to nearest, % is balanced)
    (? c a b)                   a switch: a if the number c is not 0, else b (the other branch is erased)
    @name = term                a definition, inlined at each @name (a fresh copy; no recursion); the program's value
                                is @main, or a last term after the definitions.   # comments
    $name                       a lazy reference to a definition: expanded (a fresh copy of the definition's net) only
                                when it meets an application, an operator or a switch; copied by dups and dropped by
                                erasure unexpanded. Recursion works when the recursive calls sit in switch branches
                                that are references (the branch not taken is erased before it expands).

The net: node n has a kind K[n], a value V[n] (label / op / number), W[n] (an OP1's first operand) and ports
P[4n + s], s = 0 the principal, 1..3 the auxiliaries; P[p] is the port p is wired to. Rules: annihilation (λ meets
application = beta; a dup meets a sup of its label: the branches pair up), commutation (everything else: a sup
applied, a dup of a lambda, two labels crossing; with a nullary node, erasure / copying a number), and the numeric
rules. Reduction runs in rounds: every active pair at a round's start is reduced, in node order; the pairs made in a
round wait for the next one. The number of interactions to normal form doesn't depend on the order (interaction nets
are strongly confluent); rounds are the parallel depth of this schedule.
"""

from __future__ import annotations

import sys

FREE, ROOT, ERA, NUM, CON, DUP2, DUP3, OP2, OP1, REF, SWI = range(11)
ARITY = {ROOT: 1, ERA: 0, NUM: 0, CON: 2, DUP2: 2, DUP3: 3, OP2: 2, OP1: 1, REF: 0, SWI: 3}
OPS = ["+", "-", "*", "==", "<", ">", "!=", "<=", ">=", "/", "%"]
M40 = 3**40
H40 = (M40 - 1) // 2
AUTO = 1_000_000  # the first label given to unlabeled sups / dups


def wrap(x: int) -> int:
    """tern's 40-trit int wrap."""
    return (x + H40) % M40 - H40


def tern_div(a: int, b: int) -> int:
    """tern's int /: the nearest integer, ties toward zero (7 / 2 == 3, 8 / 3 == 3)."""
    if b == 0:
        raise ICError("division by zero")
    q = abs(a) // abs(b)
    r = abs(a) - q * abs(b)
    if 2 * r > abs(b):
        q += 1
    return q if (a >= 0) == (b > 0) else -q


def apply_op(op: int, a: int, b: int) -> int:
    if op == 0:
        return wrap(a + b)
    if op == 1:
        return wrap(a - b)
    if op == 2:
        return wrap(a * b)
    if op == 3:
        return int(a == b)
    if op == 4:
        return int(a < b)
    if op == 5:
        return int(a > b)
    if op == 6:
        return int(a != b)
    if op == 7:
        return int(a <= b)
    if op == 8:
        return int(a >= b)
    q = tern_div(a, b)
    return wrap(q) if op == 9 else wrap(a - b * q)


class ICError(Exception):
    pass


# ---------------------------------------------------------------- terms
# ('var', name) ('lam', name, body) ('app', f, a) ('sup', L, [t..]) ('dup', L, [names], val, body) ('era',)
# ('num', n) ('op', op, a, b) ('ref', name) ('swi', c, a, b) ('lref', name)


def _lex(src: str) -> list[tuple[str, str, int]]:
    toks = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in " \t\r\n":
            i += 1
        elif c == "#":
            while i < n and src[i] != "\n":
                i += 1
        elif c in "λ\\":
            toks.append(("lam", c, i))
            i += 1
        elif c in "(){}&!=;@*+<>?$/%" or (c == "-" and not (i + 1 < n and src[i + 1].isdigit())):
            if c in "=!<>" and i + 1 < n and src[i + 1] == "=":
                toks.append(("sym", c + "=", i))
                i += 2
            else:
                toks.append(("sym", c, i))
                i += 1
        elif c.isdigit() or c == "-":
            j = i + 1
            while j < n and src[j].isdigit():
                j += 1
            toks.append(("int", src[i:j], i))
            i = j
        elif c.isalpha() or c == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            toks.append(("name", src[i:j], i))
            i = j
        else:
            raise ICError(f"unexpected character {c!r} at {i}")
    toks.append(("eof", "", n))
    return toks


class _Parser:
    def __init__(self, src: str):
        self.toks = _lex(src)
        self.i = 0

    def peek(self, k=0):
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def take(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect(self, kind, text=None):
        t = self.take()
        if t[0] != kind or (text is not None and t[1] != text):
            want = text if text is not None else kind
            got = t[1] if t[0] != "eof" else "end of input"
            raise ICError(f"expected {want!r} at {t[2]}, got {got!r}")
        return t

    def label(self):
        if self.peek()[0] == "sym" and self.peek()[1] == "{":
            return None  # unlabeled: a fresh label at each compiled occurrence
        t = self.expect("int")
        v = int(t[1])
        if v < 0:
            raise ICError(f"a label is a non-negative int, at {t[2]}")
        return v

    def term(self):
        t = self.take()
        kind, text, pos = t
        if kind == "lam":
            name = self.expect("name")[1]
            return ("lam", name, self.term())
        if kind == "int":
            return ("num", int(text))
        if kind == "name":
            return ("var", text)
        if kind == "sym":
            if text == "*":
                return ("era",)
            if text == "@":
                return ("ref", self.expect("name")[1])
            if text == "$":
                return ("lref", self.expect("name")[1])
            if text == "(":
                h = self.peek()
                if h[0] == "sym" and h[1] == "?":
                    self.take()
                    c = self.term()
                    a = self.term()
                    b = self.term()
                    self.expect("sym", ")")
                    return ("swi", c, a, b)
                if h[0] == "sym" and h[1] in OPS:
                    self.take()
                    a = self.term()
                    b = self.term()
                    self.expect("sym", ")")
                    return ("op", OPS.index(h[1]), a, b)
                f = self.term()
                args = []
                while not (self.peek()[0] == "sym" and self.peek()[1] == ")"):
                    if self.peek()[0] == "eof":
                        raise ICError(f"unclosed '(' at {pos}")
                    args.append(self.term())
                self.take()
                if not args:
                    raise ICError(f"an application needs an argument, at {pos}")
                for a in args:
                    f = ("app", f, a)
                return f
            if text == "&":
                lab = self.label()
                self.expect("sym", "{")
                br = []
                while not (self.peek()[0] == "sym" and self.peek()[1] == "}"):
                    if self.peek()[0] == "eof":
                        raise ICError(f"unclosed '{{' at {pos}")
                    br.append(self.term())
                self.take()
                if len(br) not in (2, 3):
                    raise ICError(f"a superposition has 2 or 3 branches, at {pos}")
                return ("sup", lab, br)
            if text == "!":
                if not (self.peek()[0] == "sym" and self.peek()[1] == "{"):
                    self.expect("sym", "&")
                lab = self.label()
                self.expect("sym", "{")
                names = []
                while self.peek()[0] == "name":
                    names.append(self.take()[1])
                self.expect("sym", "}")
                if len(names) not in (2, 3):
                    raise ICError(f"a duplication binds 2 or 3 names, at {pos}")
                self.expect("sym", "=")
                val = self.term()
                self.expect("sym", ";")
                return ("dup", lab, names, val, self.term())
        got = text if kind != "eof" else "end of input"
        raise ICError(f"unexpected {got!r} at {pos}")


def parse(src: str) -> tuple[dict, tuple]:
    """(definitions, main term)."""
    p = _Parser(src)
    defs = {}
    main = None
    while p.peek()[0] != "eof":
        if p.peek()[0] == "sym" and p.peek()[1] == "@" and p.peek(2)[1] == "=" and p.peek(2)[0] == "sym":
            p.take()
            name = p.expect("name")[1]
            p.take()
            if name in defs:
                raise ICError(f"@{name} is defined twice")
            defs[name] = p.term()
        else:
            if main is not None:
                raise ICError(f"unexpected term at {p.peek()[2]}: one main term")
            main = p.term()
    if main is None:
        if "main" not in defs:
            raise ICError("no main term: write @main = ... or a term after the definitions")
        main = ("ref", "main")
    return defs, main


# ---------------------------------------------------------------- the net


class Net:
    def __init__(self):
        self.K = [ROOT]
        self.V = [0]
        self.W = [0]
        self.P = [0, 0, 0, 0]
        self.free: list[int] = []
        self.dead: list[int] = []  # freed this round, reusable from the next
        self.live = 1
        self.peak = 1
        self.made = 0  # nodes allocated this round
        self.next: list[tuple[int, int]] = []
        self.stats = {"interactions": 0, "anni": 0, "comm": 0, "eras": 0, "oper": 0, "refs": 0, "rounds": 0}
        # the lazily referenced definitions ($name): names, and each one's net as a template: kinds, values, w,
        # ports (template-local: 4 * node + slot; -1 the definition's value) and the port that is the value
        self.tnames: list[str] = []
        self.tmpl: list[tuple[list, list, list, list, int]] = []

    def alloc(self, kind: int, v: int = 0, w: int = 0) -> int:
        if self.free:
            n = self.free.pop()
            self.K[n], self.V[n], self.W[n] = kind, v, w
        else:
            n = len(self.K)
            self.K.append(kind)
            self.V.append(v)
            self.W.append(w)
            self.P.extend((0, 0, 0, 0))
        self.live += 1
        self.made += 1
        return n

    def kill(self, n: int):
        self.K[n] = FREE
        self.dead.append(n)
        self.live -= 1

    def link(self, x: int, y: int):
        self.P[x] = y
        self.P[y] = x
        if x % 4 == 0 and y % 4 == 0 and x != y:
            a, b = x // 4, y // 4
            if self.K[a] > ROOT and self.K[b] > ROOT:
                self.next.append((min(a, b), max(a, b)))


def compile_term(defs: dict, main) -> Net:
    top = Net()
    cur = [top]  # the net being built: the program's, or a template's
    scope: list[list] = []  # [name, binder port, used]
    stack: list[str] = []

    def bind(names_ports):
        for name, port in names_ports:
            scope.append([name, port, False])

    def unbind(k):
        for _ in range(k):
            name, port, used = scope.pop()
            if not used:
                e = cur[0].alloc(ERA)
                cur[0].link(port, 4 * e)

    labels: dict[int, int] = {}
    auto = [AUTO]

    def arity_of(lab, k, what):
        if lab is None:
            lab = auto[0]
            auto[0] += 1
        if labels.setdefault(lab, k) != k:
            raise ICError(f"label {lab} is used with {labels[lab]} and {k} branches ({what})")
        return lab

    def go(t, dest: int):
        net = cur[0]
        tag = t[0]
        if tag == "var":
            for ent in reversed(scope):
                if ent[0] == t[1]:
                    if ent[2]:
                        raise ICError(f"variable {t[1]} is used twice: duplicate it with !&L{{a b}} = {t[1]};")
                    ent[2] = True
                    net.link(ent[1], dest)
                    return
            raise ICError(f"unbound variable {t[1]}")
        if tag == "lam":
            n = net.alloc(CON)
            net.link(4 * n, dest)
            bind([(t[1], 4 * n + 1)])
            go(t[2], 4 * n + 2)
            unbind(1)
        elif tag == "app":
            n = net.alloc(CON)
            go(t[1], 4 * n)
            go(t[2], 4 * n + 1)
            net.link(4 * n + 2, dest)
        elif tag == "sup":
            k = len(t[2])
            lab = arity_of(t[1], k, "a superposition")
            n = net.alloc(DUP2 if k == 2 else DUP3, lab)
            net.link(4 * n, dest)
            for i, b in enumerate(t[2]):
                go(b, 4 * n + 1 + i)
        elif tag == "dup":
            k = len(t[2])
            lab = arity_of(t[1], k, "a duplication")
            n = net.alloc(DUP2 if k == 2 else DUP3, lab)
            go(t[3], 4 * n)
            bind([(name, 4 * n + 1 + i) for i, name in enumerate(t[2])])
            go(t[4], dest)
            unbind(k)
        elif tag == "era":
            n = net.alloc(ERA)
            net.link(4 * n, dest)
        elif tag == "num":
            n = net.alloc(NUM, wrap(t[1]))
            net.link(4 * n, dest)
        elif tag == "op":
            n = net.alloc(OP2, t[1])
            go(t[2], 4 * n)
            go(t[3], 4 * n + 1)
            net.link(4 * n + 2, dest)
        elif tag == "swi":
            n = net.alloc(SWI)
            go(t[1], 4 * n)
            go(t[2], 4 * n + 1)
            go(t[3], 4 * n + 2)
            net.link(4 * n + 3, dest)
        elif tag == "lref":
            n = net.alloc(REF, template(t[1]))
            net.link(4 * n, dest)
        elif tag == "ref":
            name = t[1]
            if name not in defs:
                raise ICError(f"undefined @{name}")
            if name in stack:
                raise ICError(f"@{name} refers to itself (definitions are inlined: no recursion)")
            stack.append(name)
            saved = scope[:]
            scope.clear()
            go(defs[name], dest)
            scope.extend(saved)
            stack.pop()
        else:
            raise ICError(f"bad term {t!r}")

    def template(name):
        """The template index of $name, compiled on first use (depth first, so auto labels are deterministic)."""
        if name in top.tnames:
            return top.tnames.index(name)
        if name not in defs:
            raise ICError(f"undefined ${name}")
        idx = len(top.tnames)
        top.tnames.append(name)
        top.tmpl.append(None)
        mini = Net()
        saved_scope, saved_stack = scope[:], stack[:]
        scope.clear()
        stack.clear()
        outer = cur[0]
        cur[0] = mini
        go(defs[name], 0)
        cur[0] = outer
        scope.extend(saved_scope)
        stack.extend(saved_stack)
        n = len(mini.K) - 1
        loc = [(-1 if q == 0 else q - 4) for q in mini.P[4:]]
        top.tmpl[idx] = (mini.K[1:], mini.V[1:], mini.W[1:], loc, mini.P[0] - 4)
        assert n >= 1 and mini.P[0] >= 4
        return idx

    net = top
    go(main, 0)
    net.peak = net.live
    # the active pairs of the compiled net, in node order, for round 1
    net.next = []
    for a in range(1, len(net.K)):
        b = net.P[4 * a] // 4
        if net.P[4 * a] % 4 == 0 and a < b and net.K[b] > ROOT:
            net.next.append((a, b))
    return net


def _interact(net: Net, a: int, b: int):
    K, V, W, P = net.K, net.V, net.W, net.P
    ka, kb = K[a], K[b]
    st = net.stats
    st["interactions"] += 1
    if ka == kb and ka in (CON, DUP2, DUP3) and V[a] == V[b]:
        st["anni"] += 1
        net.kill(a)
        net.kill(b)
        for i in range(1, ARITY[ka] + 1):
            net.link(P[4 * a + i], P[4 * b + i])
        return
    if (ka == NUM and kb == SWI) or (kb == NUM and ka == SWI):
        if ka == NUM:
            a, b = b, a
        st["oper"] += 1
        # a: the switch, b: the number; the chosen branch takes the result's place, the other is erased
        chosen, other = (4 * a + 1, 4 * a + 2) if V[b] != 0 else (4 * a + 2, 4 * a + 1)
        e = net.alloc(ERA)
        _rewire(net, {other: 4 * e})
        net.kill(a)
        net.kill(b)
        net.link(P[chosen], P[4 * a + 3])
        return
    if (ka == REF and kb not in (ERA, NUM, REF, DUP2, DUP3)) or (kb == REF and ka not in (ERA, NUM, REF, DUP2, DUP3)):
        if kb == REF:
            a, b = b, a
        st["refs"] += 1
        # a: the reference, b: what it meets (kept): a fresh copy of the definition's net takes a's place
        tk, tv, tw, tp, root = net.tmpl[V[a]]
        base = [net.alloc(tk[i], tv[i], tw[i]) for i in range(len(tk))]
        port = lambda q: 4 * base[q // 4] + q % 4
        for i in range(len(tk)):
            for sl in range(4):
                q = tp[4 * i + sl]
                if q >= 0 and 4 * i + sl < q:
                    net.link(4 * base[i] + sl, port(q))
        net.kill(a)
        net.link(port(root), 4 * b)
        return
    if (ka == NUM and kb in (OP2, OP1)) or (kb == NUM and ka in (OP2, OP1)):
        if ka == NUM:
            a, b = b, a
            ka, kb = kb, ka
        st["oper"] += 1
        # a: the operator, b: the number
        repl = {}
        if ka == OP2:
            n = net.alloc(OP1, V[a], V[b])
            repl = {4 * a + 1: 4 * n, 4 * a + 2: 4 * n + 1}
        else:
            n = net.alloc(NUM, apply_op(V[a], W[a], V[b]))
            repl = {4 * a + 1: 4 * n}
        _rewire(net, repl)
        net.kill(a)
        net.kill(b)
        return
    # commutation: arity(a) copies of b go to a's aux ports, arity(b) copies of a to b's
    m, k = ARITY[ka], ARITY[kb]
    st["eras" if m == 0 or k == 0 else "comm"] += 1
    ca = [net.alloc(ka, V[a], W[a]) for _ in range(k)]  # copies of a, at b's aux ports
    cb = [net.alloc(kb, V[b], W[b]) for _ in range(m)]  # copies of b, at a's aux ports
    repl = {}
    for j in range(k):
        repl[4 * b + 1 + j] = 4 * ca[j]
    for i in range(m):
        repl[4 * a + 1 + i] = 4 * cb[i]
    for j in range(k):
        for i in range(m):
            net.link(4 * ca[j] + 1 + i, 4 * cb[i] + 1 + j)
    _rewire(net, repl)
    net.kill(a)
    net.kill(b)


def _rewire(net: Net, repl: dict):
    """Each old aux port d (a key) hands its wire to repl[d]; a wire between two old ports joins their two
    replacements (made once, from the lower port)."""
    P = net.P
    for d in sorted(repl):
        t = P[d]
        if t in repl:
            if d < t:
                net.link(repl[d], repl[t])
            elif d == t:
                raise ICError("a port wired to itself")
        else:
            net.link(repl[d], t)


def reduce(net: Net, limit: int = 10_000_000) -> dict:
    """Reduce to normal form, round by round. Returns the stats."""
    while net.next:
        pairs = net.next
        net.next = []
        net.stats["rounds"] += 1
        start = net.live
        net.made = 0
        for a, b in pairs:
            if net.K[a] > ROOT and net.K[b] > ROOT and net.P[4 * a] == 4 * b:
                _interact(net, a, b)
                if net.stats["interactions"] > limit:
                    raise ICError(f"no normal form within {limit} interactions")
        net.peak = max(net.peak, start + net.made)  # the round's nodes before its frees, in any order
        net.free.extend(sorted(net.dead, reverse=True))
        net.dead = []
    return dict(net.stats, peak=net.peak)


# ---------------------------------------------------------------- readback


def readback(net: Net, limit: int = 1_000_000):
    K, V, W, P = net.K, net.V, net.W, net.P
    lam_names: dict[int, str] = {}
    dup_names: dict[int, int] = {}
    dups: list[int] = []
    budget = [limit]

    def lam_name(n):
        if n not in lam_names:
            lam_names[n] = f"x{len(lam_names)}"
        return lam_names[n]

    def dup_var(n, i):
        if n not in dup_names:
            dup_names[n] = len(dup_names)
            dups.append(n)
        return f"d{dup_names[n]}{'abc'[i - 1]}"

    def read(q: int):
        budget[0] -= 1
        if budget[0] < 0:
            raise ICError("readback: the term is too large (or the net has a cycle)")
        n, s = divmod(q, 4)
        k = K[n]
        if s == 0:
            if k == CON:
                x = lam_name(n)
                return ("lam", x, read(P[4 * n + 2]))
            if k in (DUP2, DUP3):
                return ("sup", V[n], [read(P[4 * n + i]) for i in range(1, ARITY[k] + 1)])
            if k == NUM:
                return ("num", V[n])
            if k == ERA:
                return ("era",)
            if k == REF:
                return ("lref", net.tnames[V[n]])
            raise ICError(f"readback: a principal port of kind {k}")
        if k == CON:
            if s == 1:
                return ("var", lam_name(n))
            return ("app", read(P[4 * n]), read(P[4 * n + 1]))
        if k in (DUP2, DUP3):
            return ("var", dup_var(n, s))
        if k == OP2 and s == 2:
            return ("op", V[n], read(P[4 * n]), read(P[4 * n + 1]))
        if k == OP1 and s == 1:
            return ("op", V[n], ("num", W[n]), read(P[4 * n]))
        if k == SWI and s == 3:
            return ("swi", read(P[4 * n]), read(P[4 * n + 1]), read(P[4 * n + 2]))
        raise ICError(f"readback: port {s} of kind {k}")

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 100_000))
    try:
        body = read(P[0])
        defs = []
        i = 0
        while i < len(dups):
            n = dups[i]
            k = ARITY[K[n]]
            names = [f"d{dup_names[n]}{'abc'[j]}" for j in range(k)]
            defs.append((V[n], names, read(P[4 * n])))
            i += 1
    finally:
        sys.setrecursionlimit(old)
    for lab, names, val in reversed(defs):
        body = ("dup", lab, names, val, body)
    return body


def show(t) -> str:
    tag = t[0]
    if tag == "var":
        return t[1]
    if tag == "lam":
        return f"λ{t[1]} {show(t[2])}"
    if tag == "app":
        args = []
        while t[0] == "app":
            args.append(t[2])
            t = t[1]
        return "(" + " ".join([show(t)] + [show(a) for a in reversed(args)]) + ")"
    if tag == "sup":
        return f"&{t[1]}{{" + " ".join(show(b) for b in t[2]) + "}"
    if tag == "dup":
        return f"!&{t[1]}{{" + " ".join(t[2]) + f"}} = {show(t[3])}; {show(t[4])}"
    if tag == "era":
        return "*"
    if tag == "num":
        return str(t[1])
    if tag == "op":
        return f"({OPS[t[1]]} {show(t[2])} {show(t[3])})"
    if tag == "ref":
        return "@" + t[1]
    if tag == "lref":
        return "$" + t[1]
    if tag == "swi":
        return f"(? {show(t[1])} {show(t[2])} {show(t[3])})"
    raise ICError(f"bad term {t!r}")


def collapse(t) -> list:
    """The branches of a term's superpositions, left to right: a label chosen once takes the same branch everywhere,
    and only the labels a branch reaches are enumerated."""

    def first_open(t, env):
        tag = t[0]
        if tag == "sup":
            if t[1] not in env:
                return (t[1], len(t[2]))
            return first_open(t[2][env[t[1]]], env)
        if tag == "lam":
            return first_open(t[2], env)
        if tag == "app" or tag == "op":
            x = first_open(t[1] if tag == "app" else t[2], env)
            return x if x else first_open(t[2] if tag == "app" else t[3], env)
        if tag == "dup":
            x = first_open(t[3], env)
            return x if x else first_open(t[4], env)
        if tag == "swi":
            for c in t[1:]:
                x = first_open(c, env)
                if x:
                    return x
        return None

    def resolve(t, env):
        tag = t[0]
        if tag == "sup":
            return resolve(t[2][env[t[1]]], env)
        if tag == "lam":
            return ("lam", t[1], resolve(t[2], env))
        if tag == "app":
            return ("app", resolve(t[1], env), resolve(t[2], env))
        if tag == "op":
            return ("op", t[1], resolve(t[2], env), resolve(t[3], env))
        if tag == "dup":
            return ("dup", t[1], t[2], resolve(t[3], env), resolve(t[4], env))
        if tag == "swi":
            return ("swi", resolve(t[1], env), resolve(t[2], env), resolve(t[3], env))
        return t

    out = []
    work = [{}]
    while work:
        env = work.pop()
        o = first_open(t, env)
        if o is None:
            out.append(resolve(t, env))
        else:
            lab, k = o
            for i in reversed(range(k)):
                work.append({**env, lab: i})
    return out


def show_stats(stats: dict) -> str:
    keys = ["interactions", "anni", "comm", "eras", "oper", "refs", "rounds", "peak"]
    return " ".join(f"{k}={stats[k]}" for k in keys)


def run(src: str, limit: int = 10_000_000) -> tuple[str, dict]:
    """Parse, compile, reduce, read back: (normal form text, stats)."""
    defs, main = parse(src)
    net = compile_term(defs, main)
    stats = reduce(net, limit)
    return show(readback(net)), stats


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m tern.ic_ref", description=__doc__.split("\n")[0])
    ap.add_argument("file", help="a .ic program (or - for stdin)")
    ap.add_argument("--collapse", action="store_true", help="print the superposition's branches, one per line")
    ap.add_argument("--stats", action="store_true", help="then a line of interaction counts")
    ap.add_argument("--limit", type=int, default=10_000_000)
    a = ap.parse_args(argv)
    src = sys.stdin.read() if a.file == "-" else open(a.file, encoding="utf-8").read()
    try:
        defs, m = parse(src)
        net = compile_term(defs, m)
        stats = reduce(net, a.limit)
        t = readback(net)
    except ICError as e:
        print(f"error: {e}")
        return 1
    if a.collapse:
        for b in collapse(t):
            print(show(b))
    else:
        print(show(t))
    if a.stats:
        print(show_stats(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
