"""`learn NAME [by search | explore | gradient | anneal | blocks] { ... }`: adaptive code (docs/adapt.md, LANGUAGE.md §34).

    learn fit by gradient {
        knob a in -9..10 = 0                       # a free knob: an int, lo <= a < hi
        knob w[4]: trit                            # four trit knobs: w is a list (`from xs`: starting at xs)
        frozen b = 2                               # must stay the same
        must Near(3 * x + 2, 1) on a * x + b forall x in xs    # for every int x (proved), learned on xs
        must Ascending on sorted_by_knobs(ys) for ys in tests  # on these cases only
        minimize abs(a) + abs(b)                   # what better means (several minimize lines are added)
        rounds 30                                  # also: tries N, seed N (explore, anneal), temp N (anneal),
                                                   # block N, beam N (blocks)
    }
    # here: fit (an adapt.Fit: valid, proved, proofs, miss, score, evals, ...), a, w and b (the learned values)

**Lowering.** Like `equations { ... }`, the block is rewritten at parse time into ordinary statements: closures
for the miss (`must` clauses through adapt's specs), the objective (`minimize`), the gradients (`by gradient`:
reverse-mode derivatives of the clause expressions, written out here as code) and the claims (`forall` clauses as
sym claims, proved for every 40-trit int after learning), then a call of adapt.fit, then `let` bindings of the
knobs. The interpreter and the compiler run the same code. The generated code is written as tern source with the
user's expressions as placeholders (`__P<n>`), parsed, and the placeholders replaced by the user's own AST (with
its positions); generated nodes get the position of their clause.

**Knobs are read-only.** After the block, assigning a knob (`a = 1`, `w[0] = 1`, `push(w, 1)`) is a parse error
until the name is declared again: frozen knobs must stay the same, free ones change only by learning
(check_writes, run on every block).

The block uses the std modules adapt and sym under the private names _lrn_adapt and _lrn_sym; the parser adds the
imports (Parser.program).
"""

import copy
from dataclasses import fields, is_dataclass

from . import parser as P
from .runtime import TernError

INT_SPECS = {"Exact", "OneOf", "Within", "Near", "Sign", "AnyInt"}
SEQ_SPECS = {"Equal", "Unordered", "Ascending", "Descending", "Each", "Length", "Every"}
METHODS = ("search", "explore", "gradient", "anneal", "blocks")
MUTATORS = {"push", "pop", "sort", "sort_by", "sort_key", "reverse", "shuffle"}


def at_learn(p):
    """`learn NAME {` or `learn NAME by METHOD {` (learn stays an ordinary name elsewhere)."""
    t = p.toks
    i = p.i
    if not p.at_word("learn", 0) or t[i + 1].kind != "name":
        return False
    return p.peek_op(2, "{") or (p.at_word("by", 2) and t[i + 3].kind == "name" and p.peek_op(4, "{"))


# ------------------------------------------------------------------ parsing the block


class Knob:
    def __init__(self, pos, name, size, lo, hi, init, frozen):
        self.pos, self.name, self.size, self.lo, self.hi, self.init, self.frozen = pos, name, size, lo, hi, init, frozen
        self.base = 0  # index of its first value in the knob list


class Clause:
    """must (spec, on) / minimize (on), optionally over `for` / `forall` var in a domain (dom, or the range
    dom..hi)."""

    def __init__(self, pos, kind, spec, on, quant, var, dom, hi):
        self.pos, self.kind, self.spec, self.on = pos, kind, spec, on
        self.quant, self.var, self.dom, self.hi = quant, var, dom, hi


def parse_block(p):
    pos = p.advance().pos  # learn
    name = p.expect("name").value
    method = "search"
    if p.at_word("by", 0):
        p.advance()
        m = p.expect("name")
        if m.value not in METHODS:
            raise TernError(f"learn {name}: unknown method {m.value!r} "
                            "(by search, by explore, by gradient, by anneal or by blocks)", m.pos)
        method = m.value
    p.expect("op", "{")
    p.skip_newlines()
    knobs, clauses, opts = [], [], {}
    while not p.at_op("}"):
        if p.at("eof"):
            raise TernError(f"unclosed '{{' of learn {name}", pos)
        _clause(p, name, knobs, clauses, opts)
        p.end_statement()
    p.advance()
    if not knobs:
        raise TernError(f"learn {name}: declare at least one knob (knob a in 0..10)", pos)
    if not any(c.kind == "must" for c in clauses) and not any(c.kind == "minimize" for c in clauses):
        raise TernError(f"learn {name}: say what to learn: a `must` or `minimize` line", pos)
    seen = set()
    for k in knobs:
        if k.name in seen:
            raise TernError(f"learn {name}: knob {k.name!r} declared twice", k.pos)
        seen.add(k.name)
    p.uses_learn = True
    p.learn_count = getattr(p, "learn_count", 0) + 1
    low = Lowering(name, method, knobs, clauses, opts, pos, f"_lrn{p.learn_count}")
    low.parser = p
    return low.lower()


def _clause(p, block, knobs, clauses, opts):
    t = p.tok
    if p.at_word("knob", 0):
        p.advance()
        name = p.expect("name").value
        size = None
        if p.at_op("["):
            p.advance()
            n = p.expect("int")
            if n.value < 1:
                raise TernError(f"knob {name}[{n.value}]: a knob vector has at least one element", n.pos)
            size = n.value
            p.expect("op", "]")
        if p.at_op(":"):
            p.advance()
            ty = p.expect("name")
            if ty.value != "trit":
                raise TernError(f"knob {name}: expected `: trit` or `in lo..hi`, got {ty.value!r}", ty.pos)
            lo, hi = P.Literal(ty.pos, -1), P.Literal(ty.pos, 2)
        elif p.at_word("in", 0):
            p.advance()
            lo = p.expression()
            p.expect("op", "..")
            hi = p.expression()
        else:
            raise TernError(f"knob {name}: give its range (`in lo..hi`, lo <= {name} < hi) or `: trit`", p.tok.pos)
        init = start = None
        if p.at_op("="):
            p.advance()
            init = p.expression()
        elif size is not None and p.at_word("from", 0):
            p.advance()
            start = p.expression()
        kn = Knob(t.pos, name, size, lo, hi, init, False)
        kn.start = start
        knobs.append(kn)
        return
    if p.at_word("frozen", 0):
        p.advance()
        name = p.expect("name").value
        if p.at_op("["):
            raise TernError(f"frozen {name}: frozen knobs are single ints (use one per value)", p.tok.pos)
        p.expect("op", "=")
        knobs.append(Knob(t.pos, name, None, None, None, p.expression(), True))
        return
    if p.at_word("must", 0) or p.at_word("minimize", 0):
        kind = p.advance().value
        spec = None
        if kind == "must":
            spec = p.expression()
            if not p.at_word("on", 0):
                raise TernError("must: expected `must SPEC on EXPR` (e.g. must Exact(4) on a * 2)", p.tok.pos)
            p.advance()
        on = p.expression()
        quant = var = dom = hi = req = None
        names = []
        if p.at_word("for", 0) or p.at_word("forall", 0):
            quant = p.advance().value
            if kind == "minimize" and quant == "forall":
                raise TernError("minimize: use `for x in ...` (forall is for must lines)", t.pos)
            if quant == "forall" and p.at_op("("):
                lp = p.advance().pos
                while True:
                    names.append(p.expect("name").value)
                    if not p.at_op(","):
                        break
                    p.advance()
                p.expect("op", ")")
                if len(names) < 2 or len(set(names)) != len(names):
                    raise TernError("forall (a, b, ...): two or more different names", lp)
                var = names[0]
            else:
                var = p.expect("name").value
                names = [var]
            if not p.at_word("in", 0):
                raise TernError(f"expected 'in', got {p.tok.value!r}", p.tok.pos)
            p.advance()
            dom = p.expression()
            if p.at_op(".."):
                if len(names) > 1:
                    raise TernError(f"forall ({', '.join(names)}) in ...: give a list of tuples (not a range)", p.tok.pos)
                p.advance()
                hi = p.expression()
            if quant == "forall" and p.at_word("requires", 0):
                p.advance()
                req = p.expression()
        cl = Clause(t.pos, kind, spec, on, quant, var, dom, hi)
        cl.names, cl.req = names, req
        clauses.append(cl)
        return
    if t.kind == "name" and t.value in ("rounds", "tries", "seed", "temp", "block", "beam"):
        p.advance()
        opts[t.value] = p.expression()
        return
    raise TernError(f"learn {block}: expected knob, frozen, must, minimize, rounds, tries, seed, temp, block or beam, "
                    f"got {t.value!r}", t.pos)


# ------------------------------------------------------------------ helpers on user expressions


def _children(n):
    for f in fields(n):
        v = getattr(n, f.name)
        if isinstance(v, P.Node):
            yield v
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, P.Node):
                    yield x


def mentions(n, names):
    """Does expression n use any of these names?"""
    if isinstance(n, P.Name):
        return n.name in names
    if not isinstance(n, P.Node):
        return False
    return any(mentions(c, names) for c in _children(n))


def _spec_ctor(spec):
    if isinstance(spec, P.Call) and isinstance(spec.func, P.Name):
        return spec.func.name, spec.args
    if isinstance(spec, P.Name):
        return spec.name, []
    return None, None


def _qualify(n):
    """Bare spec constructors (Near(...), Ascending) -> _lrn_adapt.Near(...), in a copy of n."""
    n = copy.deepcopy(n)

    def walk(x):
        if isinstance(x, P.Name) and x.name in INT_SPECS | SEQ_SPECS:
            return P.Field(x.pos, P.Name(x.pos, "_lrn_adapt"), x.name)
        if is_dataclass(x) and isinstance(x, P.Node):
            for f in fields(x):
                v = getattr(x, f.name)
                if isinstance(v, P.Node):
                    setattr(x, f.name, walk(v))
                elif isinstance(v, list):
                    setattr(x, f.name, [walk(i) if isinstance(i, P.Node) else i for i in v])
        return x
    return walk(n)


# ------------------------------------------------------------------ lowering


class Lowering:
    def __init__(self, name, method, knobs, clauses, opts, pos, pre):
        self.name, self.method, self.knobs, self.clauses, self.opts, self.pos, self.pre = \
            name, method, knobs, clauses, opts, pos, pre
        self.ph = []  # placeholder index -> user AST
        self.tmp = 0
        base = 0
        for k in knobs:
            k.base = base
            base += k.size or 1
        self.n = base
        self.scalars = {k.name: k.base for k in knobs if k.size is None}
        self.vectors = {k.name: (k.base, k.size) for k in knobs if k.size is not None}
        self.names = set(self.scalars) | set(self.vectors)

    def P(self, node):
        """A placeholder for the user expression node."""
        self.ph.append(node)
        return f"_lrnP{len(self.ph) - 1}"

    def fresh(self, what):
        self.tmp += 1
        return f"{self.pre}_{what}{self.tmp}"

    # -- the generated program
    def lower(self):
        pre, L = self.pre, []
        L.append(f"let {pre}_k = _lrn_adapt.knobs()")
        for k in self.knobs:
            if k.frozen:
                L.append(f'_lrn_adapt.fixed({pre}_k, "{k.name}", {self.P(k.init)})')
                continue
            lo, hi = self.P(k.lo), self.P(k.hi)
            init = self.P(k.init) if k.init is not None else f"_lrn_adapt.default_init({lo}, {hi} - 1)"
            if k.size is None:
                L.append(f'_lrn_adapt.knob({pre}_k, "{k.name}", {init}, {lo}, {hi} - 1)')
            else:
                if getattr(k, "start", None) is not None:  # knob w[N] ... from xs: element i starts at xs[i]
                    sv = self.fresh("from")
                    L.append(f"let {sv} = {self.P(k.start)}")
                    L.append(f'assert(len({sv}) == {k.size}, "knob {k.name}[{k.size}] from a list of another length")')
                    init = f"{sv}[{pre}_i]"
                L.append(f"for {pre}_i in 0..{k.size} {{")
                L.append(f'    _lrn_adapt.knob({pre}_k, format("{k.name}[{{}}]", {pre}_i), {init}, {lo}, {hi} - 1)')
                L.append("}")
        # domains, evaluated once; forall domains are private int lists (the prover adds counterexamples)
        foralls = []
        for j, c in enumerate(self.clauses):
            if c.quant is None:
                continue
            c.domvar = f"{pre}_d{j}"
            if c.quant == "forall":
                foralls.append(c)
                if c.hi is not None:
                    L.append(f"let {c.domvar} = _lrn_adapt.range_list({self.P(c.dom)}, {self.P(c.hi)})")
                elif len(c.names) == 1:
                    L.append(f"let {c.domvar} = _lrn_adapt.int_list({self.P(c.dom)})")
                else:  # a list of tuples: each case as the list of its values
                    L.append(f"let {c.domvar}: list[list[int]] = []")
                    L.append(f"for {pre}_t in {self.P(c.dom)} {{")
                    items = ", ".join(f"{pre}_t.{i}" for i in range(len(c.names)))
                    L.append(f"    push({c.domvar}, [{items}])")
                    L.append("}")
            elif c.hi is not None:
                c.lovar, c.hivar = f"{pre}_lo{j}", f"{pre}_hi{j}"
                L.append(f"let {c.lovar} = {self.P(c.dom)}")
                L.append(f"let {c.hivar} = {self.P(c.hi)}")
            else:
                L.append(f"let {c.domvar} = {self.P(c.dom)}")
        if foralls:
            L.append(f"let {pre}_cases = [{', '.join(c.domvar for c in foralls)}]")
        else:
            L.append(f"let {pre}_cases: list[list[list[int]]] = []")
        L += self.miss_fn() + self.score_fn() + self.grad_fn() + self.claims_fn(foralls) + self.holds_fn(foralls)
        opt = {k: self.P(v) for k, v in self.opts.items()}
        rounds = opt.get("rounds", "30")
        tries = opt.get("tries", "8")
        seed = opt.get("seed", "1")
        temp = opt.get("temp", "0")
        blk = opt.get("block", "6")
        width = opt.get("beam", "1")
        names = "[" + ", ".join("[" + ", ".join(f'"{v}"' for v in c.names) + "]" for c in foralls) + "]"
        L.append(f"let {pre}_names: list[list[str]] = {names}")
        L.append(f"let {self.name} = _lrn_adapt.fit({pre}_k, _lrn_adapt.task({pre}_miss, {pre}_score, {pre}_grad, "
                 f'{pre}_claims, {pre}_holds, {pre}_names), '
                 f'_lrn_adapt.plan("{self.method}", {rounds}, {tries}, {seed}, {temp}, {blk}, {width}), '
                 f'{pre}_cases)')
        bind_at = len(L)
        L += self.bindings(f"{self.name}.vals")
        stmts = self.parse("\n".join(L))
        # mark the knob bindings (the last statements) for check_writes
        for s in stmts[-(len(L) - bind_at):]:
            k = next(k for k in self.knobs if k.name == s.name)
            s.knob = (self.name, k.frozen, k.size is not None)
        return stmts

    def parse(self, src):
        try:
            prog = P.Parser(src).program()
        except TernError as e:  # a bug here, not in the user's program
            raise TernError(f"internal error lowering learn {self.name}: {e.msg}\n{src}", self.pos)
        return [self.subst(s) for s in prog.stmts]

    def subst(self, obj):
        if isinstance(obj, P.Name) and obj.name.startswith("_lrnP") and obj.name[5:].isdigit():
            return copy.deepcopy(self.ph[int(obj.name[5:])])
        if is_dataclass(obj) and not isinstance(obj, type):
            if isinstance(obj, P.Node):
                obj.pos = self.pos
            for f in fields(obj):
                setattr(obj, f.name, self.subst(getattr(obj, f.name)))
            return obj
        if isinstance(obj, list):
            return [self.subst(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(self.subst(x) for x in obj)
        return obj

    def bindings(self, src):
        out = []
        for k in self.knobs:
            if k.size is None:
                out.append(f"let {k.name} = {src}[{k.base}]")
            else:
                out.append(f"let {k.name} = {src}[{k.base}..{k.base + k.size}]")
        return out

    def loop(self, c, body, ind):
        """Lines running body (a list of lines) once (no quantifier) or for each case of clause c."""
        if c.quant is None:
            return [ind + b for b in body]
        if c.quant == "for" and c.hi is not None:
            head = f"for {c.var} in {c.lovar}..{c.hivar} {{"
        elif c.quant == "for":
            head = f"for {c.var} in {c.domvar} {{"
        else:  # forall: each case is the list of the clause's values
            e = self.fresh("env")
            head = f"for {e} in {c.domvar} {{"
            body = [f"let {v} = {e}[{i}]" for i, v in enumerate(c.names)] + body
        return [ind + head] + [ind + "    " + b for b in body] + [ind + "}"]

    def miss_call(self, c, on):
        ctor, _ = _spec_ctor(c.spec)
        fn = "seq_miss" if ctor in SEQ_SPECS else "miss"
        return f"_lrn_adapt.{fn}({self.P(_qualify(c.spec))}, {on})"

    def miss_fn(self):
        pre = self.pre
        L = [f"fn {pre}_miss({pre}_v) {{"] + ["    " + b for b in self.bindings(f"{pre}_v")]
        L.append(f"    let {pre}_m = 0")
        for c in self.clauses:
            if c.kind != "must":
                continue
            if self.method == "gradient":  # the sum of squared misses: 0 exactly when valid, and smooth for descent
                e = self.fresh("e")
                L += self.loop(c, [f"let {e} = {self.miss_call(c, self.P(c.on))}",
                                   f"{pre}_m = _lrn_adapt.sat_add({pre}_m, _lrn_adapt.sat_sq({e}))"], "    ")
            else:
                L += self.loop(c, [f"{pre}_m = _lrn_adapt.sat_add({pre}_m, {self.miss_call(c, self.P(c.on))})"], "    ")
        L += [f"    return {pre}_m", "}"]
        return L

    def score_fn(self):
        pre = self.pre
        L = [f"fn {pre}_score({pre}_v) {{"] + ["    " + b for b in self.bindings(f"{pre}_v")]
        L.append(f"    let {pre}_s = 0")
        for c in self.clauses:
            if c.kind == "minimize":
                L += self.loop(c, [f"{pre}_s = {pre}_s + ({self.P(c.on)})"], "    ")
        L += [f"    return {pre}_s", "}"]
        return L

    # -- gradients (by gradient): reverse mode over the clause expressions
    def grad_fn(self):
        pre = self.pre
        L = [f"fn {pre}_grad({pre}_v) {{"]
        if self.method != "gradient":
            L += [f"    return (_lrn_adapt.zeros(len({pre}_v)), _lrn_adapt.zeros(len({pre}_v)))", "}"]
            return L
        L += ["    " + b for b in self.bindings(f"{pre}_v")]
        L.append(f"    let {pre}_gm = _lrn_adapt.zeros(len({pre}_v))")
        L.append(f"    let {pre}_gs = _lrn_adapt.zeros(len({pre}_v))")
        for c in self.clauses:
            if c.kind == "must":
                ctor, args = _spec_ctor(c.spec)
                if ctor in SEQ_SPECS:
                    raise TernError(f"learn {self.name} by gradient: {ctor} is a spec on lists, which has no "
                                    "gradient; use by search or by explore", c.pos)
                if mentions(c.spec, self.names):
                    raise TernError(f"learn {self.name} by gradient: the spec of a must line can't depend on "
                                    "knobs; move them into the expression after `on`", c.pos)
                o = self.fresh("o")
                body = [f"let {o} = {self.P(c.on)}"]
                adj = self.fresh("a")
                sp = self.P(_qualify(c.spec))
                body.append(f"let {adj} = _lrn_adapt.miss({sp}, {o}) * _lrn_adapt.slope({self.P(_qualify(c.spec))}, {o})")
                body += self.backprop(c.on, adj, f"{pre}_gm")
                L += self.loop(c, body, "    ")
            else:
                adj = self.fresh("a")
                body = [f"let {adj} = 1"] + self.backprop(c.on, adj, f"{pre}_gs")
                L += self.loop(c, body, "    ")
        L += [f"    return ({pre}_gm, {pre}_gs)", "}"]
        return L

    def backprop(self, n, adj, g):
        """Lines adding adj * d n / d knob to g[knob index] for every knob n depends on."""
        if not mentions(n, self.names):
            return []
        if isinstance(n, P.Name) and n.name in self.scalars:
            i = self.scalars[n.name]
            return [f"{g}[{i}] = {g}[{i}] + {adj}"]
        if isinstance(n, P.Index) and isinstance(n.obj, P.Name) and n.obj.name in self.vectors \
                and not mentions(n.index, self.names):
            base, _ = self.vectors[n.obj.name]
            j = self.fresh("j")
            return [f"let {j} = {base} + ({self.P(n.index)})", f"{g}[{j}] = {g}[{j}] + {adj}"]
        if isinstance(n, P.Binary) and n.op in ("+", "-"):
            a2 = self.fresh("a")
            return (self.backprop(n.left, adj, g) +
                    ([f"let {a2} = -{adj}"] + self.backprop(n.right, a2, g) if n.op == "-"
                     else self.backprop(n.right, adj, g)))
        if isinstance(n, P.Binary) and n.op == "*":
            al, ar = self.fresh("a"), self.fresh("a")
            return ([f"let {al} = {adj} * ({self.P(n.right)})"] + self.backprop(n.left, al, g) +
                    [f"let {ar} = {adj} * ({self.P(n.left)})"] + self.backprop(n.right, ar, g))
        if isinstance(n, P.Binary) and n.op == "<<" and not mentions(n.right, self.names):
            a2 = self.fresh("a")
            return [f"let {a2} = {adj} << ({self.P(n.right)})"] + self.backprop(n.left, a2, g)
        if isinstance(n, P.Unary) and n.op == "-":
            a2 = self.fresh("a")
            return [f"let {a2} = -{adj}"] + self.backprop(n.operand, a2, g)
        if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name == "abs" and len(n.args) == 1:
            a2 = self.fresh("a")
            return ([f"let {a2} = {adj} * int(sign({self.P(n.args[0])}))"] + self.backprop(n.args[0], a2, g))
        if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in ("min", "max") and len(n.args) == 2:
            a, b = n.args
            cmp = "<=" if n.func.name == "min" else ">="
            return ([f"if ({self.P(a)}) {cmp} ({self.P(b)}) {{"] + ["    " + x for x in self.backprop(a, adj, g)] +
                    ["} else {"] + ["    " + x for x in self.backprop(b, adj, g)] + ["}"])
        return self.finite_diff(n, adj, g)

    def finite_diff(self, n, adj, g):
        """Through any other code (calls, indexing, loops and branches inside functions): for each knob n uses, the
        discrete central difference (n at k + 1 - n at k - 1) / 2, one-sided at the ends of the knob's range,
        each evaluation in a block where that knob is rebound."""
        pre, out = self.pre, []
        for name in sorted(self.scalars):
            if not mentions(n, {name}):
                continue
            i = self.scalars[name]
            u, d, c = self.fresh("u"), self.fresh("d"), self.fresh("c")
            out += [f"let {u} = min({name} + 1, {pre}_k.hi[{i}])", f"let {d} = max({name} - 1, {pre}_k.lo[{i}])",
                    f"if {u} != {d} {{", f"    let {c} = [0, 0]",
                    "    if true {", f"        let {name} = {u}", f"        {c}[0] = {self.P(n)}", "    }",
                    "    if true {", f"        let {name} = {d}", f"        {c}[1] = {self.P(n)}", "    }",
                    f"    {g}[{i}] = {g}[{i}] + ({adj} * ({c}[0] - {c}[1])) / ({u} - {d})", "}"]
        for name in sorted(self.vectors):
            if not mentions(n, {name}):
                continue
            base, size = self.vectors[name]
            j, u, d, c, w = self.fresh("j"), self.fresh("u"), self.fresh("d"), self.fresh("c"), self.fresh("w")
            out += [f"let {w} = {name}",
                    f"for {j} in 0..{size} {{",
                    f"    let {u} = min({w}[{j}] + 1, {pre}_k.hi[{base} + {j}])",
                    f"    let {d} = max({w}[{j}] - 1, {pre}_k.lo[{base} + {j}])",
                    f"    if {u} != {d} {{", f"        let {c} = [0, 0]",
                    "        if true {", f"            let {name} = _lrn_adapt.with_elem({w}, {j}, {u})",
                    f"            {c}[0] = {self.P(n)}", "        }",
                    "        if true {", f"            let {name} = _lrn_adapt.with_elem({w}, {j}, {d})",
                    f"            {c}[1] = {self.P(n)}", "        }",
                    f"        {g}[{base} + {j}] = {g}[{base} + {j}] + ({adj} * ({c}[0] - {c}[1])) / ({u} - {d})",
                    "    }", "}"]
        return out

    # -- claims (forall): sym expressions of the clause, with the knob values in them
    def sym(self, n, vars):
        """Source building a sym.Expr for n with vars[i] as V(i), or None if n is outside what sym can express."""
        if not mentions(n, set(vars)):
            return f"_lrn_sym.C({self.P(n)})"
        if isinstance(n, P.Name):
            return f"_lrn_sym.V({vars.index(n.name)})"
        if isinstance(n, P.Binary) and n.op in ("+", "-", "*"):
            a, b = self.sym(n.left, vars), self.sym(n.right, vars)
            if a is None or b is None:
                return None
            return f"_lrn_sym.{ {'+': 'Add', '-': 'Sub', '*': 'Mul'}[n.op]}({a}, {b})"
        if isinstance(n, P.Binary) and n.op == "<<" and isinstance(n.right, P.Literal) \
                and isinstance(n.right.value, int) and n.right.value >= 0:
            a = self.sym(n.left, vars)
            return None if a is None else f"_lrn_sym.Shl({a}, {n.right.value})"
        if isinstance(n, P.Unary) and n.op == "-":
            a = self.sym(n.operand, vars)
            return None if a is None else f"_lrn_sym.Neg({a})"
        return None

    def claim(self, c):
        """A polynomial claim (sym.Equal, Close, Between, SignIs), or None."""
        ctor, args = _spec_ctor(c.spec)
        v = c.names
        on = self.sym(c.on, v)
        if on is None or ctor not in INT_SPECS or c.req is not None:
            return None
        if ctor == "AnyInt":
            return "_lrn_sym.Equal(_lrn_sym.C(0), _lrn_sym.C(0))"
        if ctor == "Exact" and len(args) == 1:
            t = self.sym(args[0], v)
            return None if t is None else f"_lrn_sym.Equal({on}, {t})"
        if ctor == "Near" and len(args) == 2 and not mentions(args[1], set(v)):
            t = self.sym(args[0], v)
            return None if t is None else f"_lrn_sym.Close({on}, {t}, {self.P(args[1])})"
        if ctor == "Within" and len(args) == 2:
            lo, hi = self.sym(args[0], v), self.sym(args[1], v)
            return None if lo is None or hi is None else f"_lrn_sym.Between({on}, {lo}, {hi})"
        if ctor == "Sign" and len(args) == 1 and not mentions(args[0], set(v)):
            return f"_lrn_sym.SignIs({on}, {self.P(args[0])})"
        return None

    def piecewise(self, c):
        """Source of a sym.Holds claim (requires, spec condition) built from the clause's code, with relu, max, min,
        abs, sign, <=>, `if` and calls of the file's top-level functions (through twins, made at the end of the
        parse: Twins); or None when the clause is outside that."""
        ctor, args = _spec_ctor(c.spec)
        if ctor not in INT_SPECS:
            return None
        dyn = set(c.names)
        st = Stager(self.P, dyn, self.parser.depth == 0, self.parser)
        try:
            on = st.pw(c.on)
            if ctor == "AnyInt":
                cond = "_lrn_sym.c_true()"
            elif ctor == "Exact" and len(args) == 1:
                cond = f"_lrn_sym.c_exact({on}, {st.pw(args[0])})"
            elif ctor == "Near" and len(args) == 2 and not mentions(args[1], dyn):
                cond = f"_lrn_sym.c_near({on}, {st.pw(args[0])}, {self.P(args[1])})"
            elif ctor == "Within" and len(args) == 2:
                cond = f"_lrn_sym.c_within({on}, {st.pw(args[0])}, {st.pw(args[1])})"
            elif ctor == "Sign" and len(args) == 1:  # the argument is a trit: as an int Pw
                t = st.pw(args[0]) if mentions(args[0], dyn) else f"_lrn_sym.lift(int({self.P(args[0])}))"
                cond = f"_lrn_sym.c_sign({on}, {t})"
            elif ctor == "OneOf" and len(args) == 1 and not mentions(args[0], dyn):
                cond = f"_lrn_sym.c_one_of({on}, {self.P(args[0])})"
            else:
                return None
            req = "_lrn_sym.c_true()" if c.req is None else st.cond(c.req)
        except Unstageable:
            return None
        st.commit()
        return f"_lrn_sym.holds({req}, {cond})"

    def claims_fn(self, foralls):
        pre = self.pre
        L = [f"fn {pre}_claims({pre}_v) {{"] + ["    " + b for b in self.bindings(f"{pre}_v")]
        L.append(f"    let {pre}_c: list[Option[_lrn_sym.Claim]] = []")
        for c in foralls:
            cl = self.claim(c)
            if cl:
                L.append(f"    push({pre}_c, Some({cl}))")
                continue
            cl = self.piecewise(c)
            if cl is None:
                L.append(f"    push({pre}_c, None)")
                continue
            L.append("    if true {")
            L += [f"        let {v} = _lrn_sym.pvar({i})" for i, v in enumerate(c.names)]
            L += [f"        push({pre}_c, Some({cl}))", "    }"]
        L += [f"    return {pre}_c", "}"]
        return L

    def holds_fn(self, foralls):
        pre = self.pre
        L = [f"fn {pre}_holds({pre}_v, {pre}_j, {pre}_x) {{"] + ["    " + b for b in self.bindings(f"{pre}_v")]
        for j, c in enumerate(foralls):
            L.append(f"    if {pre}_j == {j} {{")
            L += [f"        let {v} = {pre}_x[{i}]" for i, v in enumerate(c.names)]
            if c.req is not None:
                L.append(f"        if ({self.P(c.req)}) == false {{ return true }}")
            L += [f"        return {self.miss_call(c, self.P(c.on))} == 0", "    }"]
        L += ["    return true", "}"]
        return L


# ------------------------------------------------------------------ claims from code: staging into sym.Pw


class Unstageable(Exception):
    pass


BUILTIN_TWINS = {  # builtin -> (arity, the sym function standing for it)
    "max": (2, "pmax"), "min": (2, "pmin"), "abs": (1, "pabs"), "sign": (1, "psign"), "int": (1, None),
}
CMP_OPS = {"<", "<=", "==", "!=", ">", ">="}


def _trit_like(n):
    """Is the static expression n syntactically a trit (lifted with int(...))?"""
    return isinstance(n, P.TritLit) or (isinstance(n, P.Binary) and n.op == "<=>") or \
        (isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name == "sign")


class Stager:
    """Source text computing a sym.Pw (an int) or sym.Cond (a logic value) for an expression in which the names
    in `dyn` hold sym.Pw values (they stand for every int) and everything else is static: evaluated as it is, by
    the program's own code (placeholders of its AST, through P). Builtins max, min, abs, sign, int and calls of
    top-level functions with dynamic arguments go through twins (`_lrn_tw_...`), which the parser makes at the
    end of the file (make_twins); `calls` is False where names could be shadowed (a learn block inside a
    function), and then such calls are Unstageable. Anything else dynamic is Unstageable."""

    def __init__(self, P_, dyn, calls, parser, local=()):
        self.Ph, self.dyn, self.calls, self.parser, self.local = P_, set(dyn), calls, parser, set(local)
        self.requests = []  # (function, mask) twins this code calls; registered by commit() once it is complete

    def commit(self):
        if self.parser is not None:
            reqs = getattr(self.parser, "learn_twins", None)
            if reqs is None:
                reqs = self.parser.learn_twins = []
            for r in self.requests:
                if r not in reqs:
                    reqs.append(r)

    def is_dyn(self, n):
        return mentions(n, self.dyn)

    def lift(self, n):
        if _trit_like(n):
            return f"_lrn_sym.lift(int({self.Ph(n)}))"
        return f"_lrn_sym.lift({self.Ph(n)})"

    def pw(self, n):
        if not self.is_dyn(n):
            return self.lift(n)
        if isinstance(n, P.Name):
            return n.name
        if isinstance(n, P.Binary) and n.op in ("+", "-", "*"):
            ctor = {"+": "PAdd", "-": "PSub", "*": "PMul"}[n.op]
            return f"_lrn_sym.{ctor}({self.pw(n.left)}, {self.pw(n.right)})"
        if isinstance(n, P.Binary) and n.op == "<<" and isinstance(n.right, P.Literal) \
                and isinstance(n.right.value, int) and n.right.value >= 0:
            return f"_lrn_sym.PShl({self.pw(n.left)}, {n.right.value})"
        if isinstance(n, P.Binary) and n.op == "<=>":
            return f"_lrn_sym.pcmp3({self.pw(n.left)}, {self.pw(n.right)})"
        if isinstance(n, P.Unary) and n.op == "-":
            return f"_lrn_sym.PNeg({self.pw(n.operand)})"
        if isinstance(n, P.Call) and isinstance(n.func, P.Name) and self.calls and n.func.name not in self.local \
                and n.func.name not in self.dyn:
            f = n.func.name
            if f in BUILTIN_TWINS:
                if len(n.args) != BUILTIN_TWINS[f][0]:
                    raise Unstageable(f"{f} with {len(n.args)} arguments")
                self.requests.append((f, None))
                return f"_lrn_tw_{f}({', '.join(self.pw(a) for a in n.args)})"
            mask = "".join("d" if self.is_dyn(a) else "s" for a in n.args)
            self.requests.append((f, mask))
            args = ", ".join(self.pw(a) if self.is_dyn(a) else self.Ph(a) for a in n.args)
            return f"_lrn_tw_{f}__{mask}({args})"
        raise Unstageable(_what(n))

    def cond(self, n):
        if not self.is_dyn(n):
            raise Unstageable("a condition that does not depend on the variables")
        if isinstance(n, P.Binary) and n.op in CMP_OPS:
            return f'_lrn_sym.Cmp("{n.op}", {self.pw(n.left)}, {self.pw(n.right)}, 0)'
        if isinstance(n, P.Binary) and n.op in ("&", "|"):
            ctor = "CAnd" if n.op == "&" else "COr"
            return f"_lrn_sym.{ctor}({self.cond(n.left)}, {self.cond(n.right)})"
        if isinstance(n, P.Unary) and n.op == "-":
            return f"_lrn_sym.CNot({self.cond(n.operand)})"
        raise Unstageable(_what(n))


def _what(n):
    if isinstance(n, P.Call) and isinstance(n.func, P.Name):
        return f"a call of {n.func.name}"
    if isinstance(n, P.Binary):
        return f"the operator {n.op}"
    return type(n).__name__


def _assigned_names(stmts, out):
    """Names bound or assigned anywhere in stmts (not inside nested functions); False if a nested function is
    found."""
    ok = True
    for s in stmts:
        for n in _walk_stmt(s):
            if isinstance(n, P.Func):
                ok = False
            elif isinstance(n, (P.Let, P.Assign)):
                out.add(n.name)
            elif isinstance(n, P.For):
                out.add(n.var)
            elif isinstance(n, P.LetPat):
                from .datatypes import pattern_vars
                out.update(v.name for v in pattern_vars(n.pattern))
    return ok


def _walk_stmt(n):
    yield n
    if isinstance(n, P.Func):
        return
    if is_dataclass(n) and not isinstance(n, type):
        for f in fields(n):
            v = getattr(n, f.name)
            if isinstance(v, list):
                for x in v:
                    if isinstance(x, P.Node):
                        yield from _walk_stmt(x)
            elif isinstance(v, P.Node):
                yield from _walk_stmt(v)


class Twin:
    """The twin of top-level function f for the binding-time mask (one 's' or 'd' per parameter): the same body
    run on sym.Pw values for the dynamic parameters, returning a sym.Pw. Static code runs as it is. A variable is
    dynamic when any assignment to it is (flow-insensitive, to a fixpoint); a static initial value of a dynamic
    variable is lifted. An `if` on a dynamic condition is allowed only in a tail of the form
    `if c { return a } [else ...] return b` (no loops or assignments from there on), which becomes PIf(c, a, b);
    dynamic loop bounds, indexing,
    matches, nested functions and calls for effect are not (the twin then returns PBad)."""

    def __init__(self, f, mask, parser):
        self.f, self.mask, self.parser = f, mask, parser
        self.ph = []

    def P(self, node):
        self.ph.append(node)
        return f"_lrnP{len(self.ph) - 1}"

    def name(self):
        return f"_lrn_tw_{self.f.name}__{self.mask}"

    def source(self):
        """(source, requests) or raises Unstageable."""
        f = self.f
        if len(self.mask) != len(f.params):
            raise Unstageable(f"{f.name} called with {len(self.mask)} arguments")
        local = set(f.params)
        if not _assigned_names(f.body.stmts, local):
            raise Unstageable(f"{f.name} defines a nested function")
        dyn = {p for p, m in zip(f.params, self.mask) if m == "d"}
        while True:  # binding times, to a fixpoint
            st = Stager(self.P, dyn, True, None, local)
            grow = set()
            for s in f.body.stmts:
                for n in _walk_stmt(s):
                    if isinstance(n, (P.Let, P.Assign)) and n.name not in dyn and st.is_dyn(n.value):
                        grow.add(n.name)
                    if isinstance(n, P.LetPat) and st.is_dyn(n.value):
                        raise Unstageable("a pattern let of a value that depends on the variables")
            if not grow:
                break
            dyn |= grow
        self.st = Stager(self.P, dyn, True, None, local)
        lines = []
        for p, m in zip(f.params, self.mask):
            if m == "s" and p in dyn:  # a static parameter assigned dynamic values later
                lines.append(f"let {p} = _lrn_sym.lift({p})")
        lines += self.stmts(f.body.stmts)
        body = "\n".join("    " + x for x in lines)
        return f"fn {self.name()}({', '.join(f.params)}) {{\n{body}\n}}", self.st.requests

    def stmts(self, stmts):
        st, out = self.st, []
        for i, s in enumerate(stmts):
            if self.static(s):
                out.append(self.P(s))
                continue
            if isinstance(s, P.Let):
                out.append(f"let {s.name} = {st.pw(s.value)}")
            elif isinstance(s, P.Assign):
                out.append(f"{s.name} = {st.pw(s.value)}")
            elif isinstance(s, P.Return):
                if s.value is None:
                    raise Unstageable("a return without a value")
                out.append(f"return {st.pw(s.value)}")
            elif isinstance(s, P.If) and st.is_dyn(s.cond):
                out.append(f"return {self.tail(stmts[i:])}")
                break
            elif isinstance(s, P.If):
                out.append(f"if {self.P(s.cond)} {{")
                out += ["    " + x for x in self.stmts(s.then.stmts)]
                if s.orelse is not None:
                    out.append("} else {")
                    els = s.orelse.stmts if isinstance(s.orelse, P.Block) else [s.orelse]
                    out += ["    " + x for x in self.stmts(els)]
                out.append("}")
            elif isinstance(s, P.While) and not st.is_dyn(s.cond):
                out.append(f"while {self.P(s.cond)} {{")
                out += ["    " + x for x in self.stmts(s.body.stmts)]
                out.append("}")
            elif isinstance(s, P.For) and not st.is_dyn(s.lo) and (s.hi is None or not st.is_dyn(s.hi)) \
                    and s.var not in st.dyn:
                rng = self.P(s.lo) + ("" if s.hi is None else f"..{self.P(s.hi)}")
                out.append(f"for {s.var} in {rng} {{")
                out += ["    " + x for x in self.stmts(s.body.stmts)]
                out.append("}")
            else:
                raise Unstageable(f"{type(s).__name__} on values that depend on the variables")
        return out

    def static(self, s):
        """Can s run as it is: no dynamic value in it, no return (twins return sym.Pw values) and no assignment of
        a dynamic variable?"""
        if self.st.is_dyn(s):
            return False
        for n in _walk_stmt(s):
            if isinstance(n, P.Return):
                return False
            if isinstance(n, (P.Let, P.Assign)) and n.name in self.st.dyn:
                return False
            if isinstance(n, P.For) and n.var in self.st.dyn:
                raise Unstageable("a loop variable assigned values that depend on the variables")
        return True

    def tail(self, stmts):
        """A Pw expression for statements of the form `if c { return a } ... return b`: each branch of an `if` on a
        dynamic condition, followed by the statements after the `if`, is again such a tail (no loops, no
        assignments)."""
        if not stmts:
            raise Unstageable(f"{self.f.name} can reach the end of its body")
        s, st = stmts[0], self.st
        if isinstance(s, P.Return) and s.value is not None:
            return st.pw(s.value)
        if isinstance(s, P.If) and st.is_dyn(s.cond):
            after = list(stmts[1:])  # where a branch that does not return goes on
            then = self.tail(s.then.stmts + after)
            if s.orelse is None:
                rest = self.tail(after)
            elif isinstance(s.orelse, P.Block):
                rest = self.tail(s.orelse.stmts + after)
            else:
                rest = self.tail([s.orelse] + after)
            return f"_lrn_sym.PIf({st.cond(s.cond)}, {then}, {rest})"
        raise Unstageable("an `if` on values that depend on the variables, outside `if c { return a } return b`")


def _top_bindings(stmts):
    """name -> number of top-level functions with that name; and the set of names bound at top level otherwise."""
    funcs, other = {}, set()
    for s in stmts:
        if isinstance(s, P.Func):
            funcs[s.name] = funcs.get(s.name, 0) + 1
        elif isinstance(s, (P.Let, P.Assign)):
            other.add(s.name)
        elif isinstance(s, P.For):
            other.add(s.var)
        elif isinstance(s, P.LetPat):
            from .datatypes import pattern_vars
            other.update(v.name for v in pattern_vars(s.pattern))
        elif isinstance(s, P.Import):
            if s.names is None:
                other.add(s.alias or s.path[-1])
            else:
                other.update(local for _, local, _ in s.names)
        elif isinstance(s, P.Extern):
            other.update(f.name for f in s.fns)
    return funcs, other


def make_twins(parser, stmts):
    """Add the twins the learn blocks' claims call (Stager): builtins first, each function's twins right after
    its definition. A twin that can't be made (the function is not one top-level definition, its body is outside
    what Twin handles, or twins call each other in a cycle) returns PBad, so its claims stay open."""
    reqs = list(getattr(parser, "learn_twins", None) or [])
    if not reqs:
        return
    funcs, other = _top_bindings(stmts)
    defs = {s.name: s for s in stmts if isinstance(s, P.Func)}
    made, calls, order = {}, {}, []
    while reqs:
        f, mask = reqs.pop(0)
        if (f, mask) in made:
            continue
        if mask is None:  # a builtin
            ar, fn = BUILTIN_TWINS[f]
            ps = ", ".join(f"_lrn_a{i}" for i in range(ar))
            if f in funcs or f in other:
                body = f'return _lrn_sym.PBad("{f} is redefined in this file")'
            elif fn is None:
                body = "return _lrn_a0"
            else:
                body = f"return _lrn_sym.{fn}({ps})"
            made[(f, mask)] = (f"fn _lrn_tw_{f}({ps}) {{\n    {body}\n}}", [])
            calls[(f, mask)] = []
            continue
        tw = None
        why = None
        if funcs.get(f) != 1 or f in other:
            why = f"{f} is not a single top-level function"
        else:
            tw = Twin(defs[f], mask, parser)
            try:
                src, rq = tw.source()
            except Unstageable as u:
                why = f"{f}: {u}"
        if why is not None:
            ps = ", ".join(f"_lrn_a{i}" for i in range(len(mask)))
            made[(f, mask)] = (f'fn _lrn_tw_{f}__{mask}({ps}) {{\n    return _lrn_sym.PBad("{_esc(why)}")\n}}', None)
            calls[(f, mask)] = []
            continue
        made[(f, mask)] = (src, tw)
        calls[(f, mask)] = list(rq)
        reqs += [r for r in rq if r not in made]
    # twins calling each other in a cycle would recurse forever on dynamic values: those return PBad
    cyclic = set()
    for key in made:
        seen, stack = set(), list(calls[key])
        while stack:
            k = stack.pop()
            if k == key:
                cyclic.add(key)
                break
            if k not in seen:
                seen.add(k)
                stack += calls.get(k, [])
    builtin, after = [], {}
    for key, (src, tw) in made.items():
        f, mask = key
        if key in cyclic:
            ps = ", ".join(f"_lrn_a{i}" for i in range(len(mask)))
            src, tw = f'fn _lrn_tw_{f}__{mask}({ps}) {{\n    return _lrn_sym.PBad("{f} is recursive")\n}}', None
        node = _parse_twin(src, tw, defs.get(f))
        if mask is None:
            builtin.append(node)
        else:
            after.setdefault(f, []).append(node)
    out = builtin[:]
    for s in stmts:
        out.append(s)
        if isinstance(s, P.Func) and s.name in after and funcs.get(s.name) == 1:
            out += after.pop(s.name)
    for nodes in after.values():  # functions that are not single top-level definitions: their PBad twins
        out += nodes
    stmts[:] = out


def _esc(s):
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _parse_twin(src, tw, f):
    try:
        prog = P.Parser(src).program()
    except TernError as e:
        raise TernError(f"internal error making a learn twin: {e.msg}\n{src}", f.pos if f else (1, 1))
    (fn,) = prog.stmts
    pos = f.pos if f is not None else (1, 1)
    ph = tw.ph if isinstance(tw, Twin) else []

    def subst(obj):
        if isinstance(obj, P.Name) and obj.name.startswith("_lrnP") and obj.name[5:].isdigit():
            return copy.deepcopy(ph[int(obj.name[5:])])
        if is_dataclass(obj) and not isinstance(obj, type):
            if isinstance(obj, P.Node):
                obj.pos = pos
            for fl in fields(obj):
                setattr(obj, fl.name, subst(getattr(obj, fl.name)))
            return obj
        if isinstance(obj, list):
            return [subst(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(subst(x) for x in obj)
        return obj
    return subst(fn)


# ------------------------------------------------------------------ knobs are read-only


def check_writes(stmts):
    """Reject writes to a learned knob after its learn block, until the name is declared again."""
    for i, s in enumerate(stmts):
        info = getattr(s, "knob", None)
        if info is not None:
            _scan(stmts[i + 1:], s.name, info)


def _error(name, info, pos):
    block, frozen, vector = info
    if frozen:
        raise TernError(f"{name!r} is a frozen knob of learn {block}: it must stay the same (it can't be assigned)",
                        pos)
    what = "a knob vector" if vector else "a knob"
    raise TernError(f"{name!r} is {what} of learn {block}: only learning changes it (it can't be assigned; "
                    f"`let` a copy to change)", pos)


def _scan(stmts, name, info):
    for s in stmts:
        if isinstance(s, P.Let) and s.name == name:
            _visit(s.value, name, info)
            return True
        if isinstance(s, P.LetPat):
            from .datatypes import pattern_vars
            _visit(s.value, name, info)
            if any(v.name == name for v in pattern_vars(s.pattern)):
                return True
            continue
        _visit(s, name, info)
    return False


def _visit(n, name, info):
    if isinstance(n, P.Assign) and n.name == name:
        _error(name, info, n.pos)
    if isinstance(n, P.SetIndex) and isinstance(n.obj, P.Name) and n.obj.name == name:
        _error(name, info, n.pos)
    if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in MUTATORS and n.args \
            and isinstance(n.args[0], P.Name) and n.args[0].name == name:
        _error(name, info, n.pos)
    if isinstance(n, P.Func):
        if name not in n.params:
            _scan(n.body.stmts, name, info)
        return
    if isinstance(n, P.Block):
        _scan(n.stmts, name, info)
        return
    if isinstance(n, (P.For, P.ParFor)) and n.var == name:
        _visit(n.lo, name, info)
        return
    if is_dataclass(n) and not isinstance(n, type):
        for f in fields(n):
            v = getattr(n, f.name)
            if isinstance(v, list):
                for x in v:
                    _visit(x, name, info)
            elif is_dataclass(v):
                _visit(v, name, info)
