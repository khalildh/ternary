"""Tasks share nothing mutable, through user-defined types too: records, sum values, tuples,
Option / Result values and maps / sets that hold lists, maps or int / float vectors (at any depth, recursive types
included) are deep-copied when they cross a task boundary (spawn arguments, messages, join
results), identically in the interpreter (tern/tasks.py copy_value) and compiled code (copy
descriptors, tern/rt_conc.c); values holding functions are rejected, and so is a spawned function
that captures such a value."""

import pytest

from tern.compiler import compile_source
from tern.runtime import TernError
from tern.tasks import run_schedules

from test_concurrency import interpret, native, needs_arm64

PROGRAMS = {
    # a record holding a list: each side mutates its own copy, before and after the hand-over
    "record_message": ("""
        type Box = { xs: list[int], n: int }
        fn total(xs) {
            let s = 0
            let i = 0
            while i < len(xs) { s = s + xs[i]; i = i + 1 }
            return s
        }
        fn worker(inbox, outbox) {
            let b = recv(inbox)
            push(b.xs, 100)
            b.xs[0] = -1
            send(outbox, b)
            let i = 0
            while i < 5 { push(b.xs, i); b.xs[1] = 50; i = i + 1 }
            return b
        }
        let inbox = chan()
        let outbox = chan()
        let b = Box { xs: [1, 2, 3], n: 7 }
        let t = spawn worker(inbox, outbox)
        send(inbox, b)
        push(b.xs, 4)
        b.xs[2] = 30
        let r = recv(outbox)
        push(r.xs, 9)
        let j = join(t)
        print(len(b.xs), total(b.xs), b.n)
        print(len(r.xs), total(r.xs), r.n)
        print(len(j.xs), total(j.xs))
        let j2 = join(t)
        push(j2.xs, 1000)
        print(len(join(t).xs))
    """, "4 37 7\n5 113 7\n9 162\n9\n"),
    # spawn arguments: a sum type, an Option, a Result, a tuple, all holding lists
    "sum_tuple_option_args": ("""
        type Shape = Poly(list[int]) | Dot(int) | Group(list[Shape])
        fn grow(s, o, r, t) {
            match s {
                Poly(xs) => push(xs, 9),
                Group(gs) => match gs[0] { Poly(ys) => push(ys, 8), _ => push(gs, Dot(0)) },
                Dot(_) => { }
            }
            let ys = match o { Some(xs) => xs, None => [0] }
            ys[0] = 77
            match r { Ok(xs) => push(xs, 1), Err(_) => { } }
            push(t.0, 5)
            return 0
        }
        let xs = [1, 2]
        let inner = [3]
        let g = Group([Poly(inner), Dot(4)])
        let o = Some([10, 20])
        let r = Ok([0])
        let t = ([6], "six")
        join(spawn grow(Poly(xs), o, r, t))
        join(spawn grow(g, None, Err("e"), t))
        print(len(xs), len(inner), (t.0)[0], len(t.0))
        match o { Some(ys) => print(ys[0]), None => print("none") }
        match r { Ok(ys) => print(len(ys)), Err(e) => print(e) }
        match g { Group(gs) => print(len(gs)), _ => print("?") }
    """, "2 1 6 1\n10\n1\n2\n"),
    # a task result: the joiner gets its own copy every time
    "join_result_copies": ("""
        type Acc = { log: list[str], hits: ints }
        fn work(n) {
            let a = Acc { log: [], hits: ints_zeros(3) }
            let i = 0
            while i < n { push(a.log, str(i)); a.hits[i % 3 + 1] = a.hits[i % 3 + 1] + 1; i = i + 1 }
            return (a, Some(a.log))
        }
        let t = spawn work(7)
        let r1 = join(t)
        let a1 = r1.0
        push(a1.log, "x")
        a1.hits[0] = 100
        let r2 = join(t)
        print(len(a1.log), len((r2.0).log), a1.hits[0], (r2.0).hits[0], (r2.0).hits[2])
        match r2.1 { Some(l) => print(len(l), l[6]), None => print("none") }
    """, "8 7 100 2 2\n7 6\n"),
    # a recursive type: a tree whose nodes hold lists, copied node by node
    "tree_of_lists": ("""
        type Tree = Leaf | Node(Tree, list[int], Tree)
        fn build(d, k) {
            if d == 0 { return Leaf }
            return Node(build(d - 1, k * 2), [k, k + 1], build(d - 1, k * 2 + 1))
        }
        fn sum(t) {
            return match t {
                Leaf => 0,
                Node(l, xs, r) => {
                    let s = 0
                    let i = 0
                    while i < len(xs) { s = s + xs[i]; i = i + 1 }
                    sum(l) + s + sum(r)
                }
            }
        }
        fn bump(t) {
            match t {
                Leaf => { },
                Node(l, xs, r) => {
                    push(xs, 1000)
                    xs[0] = 0
                    let a = bump(l)
                    let b = bump(r)
                }
            }
            return sum(t)
        }
        fn worker(inbox, outbox) {
            let t = recv(inbox)
            let s = bump(t)
            send(outbox, t)
            bump(t)
            return s
        }
        let tree = build(6, 1)
        let before = sum(tree)
        let inbox = chan()
        let outbox = chan()
        let w = spawn worker(inbox, outbox)
        send(inbox, tree)
        let back = recv(outbox)
        let s = join(w)
        print(before, sum(tree), s, sum(back))
        bump(back)
        print(sum(tree), sum(back))
    """, "4095 4095 65079 65079\n4095 128079\n"),
    # a linked list of records, a generic record, and int / float vectors inside a sum type
    "generic_and_vectors": ("""
        type Pair[a, b] = { fst: a, snd: b }
        type Chain = End | Link(Pair[list[int], floats], Chain)
        fn mk(n) {
            if n == 0 { return End }
            let v = floats_zeros(2)
            v[0] = float(n)
            return Link(Pair { fst: [n], snd: v }, mk(n - 1))
        }
        fn scramble(c) {
            match c {
                End => { },
                Link(p, rest) => { push(p.fst, 0); p.snd[0] = -1.0; let z = scramble(rest) }
            }
            return 0
        }
        fn total(c) {
            return match c {
                End => 0.0,
                Link(p, rest) => float(len(p.fst)) + p.snd[0] + total(rest)
            }
        }
        fn relay(x, out) { send(out, x) }
        let c = mk(30)
        let t0 = total(c)
        join(spawn scramble(c))
        let ch = chan()
        spawn relay(Pair { fst: [1, 2], snd: c }, ch)
        let got = recv(ch)
        scramble(got.snd)
        push(got.fst, 3)
        print(t0, total(c), total(got.snd), len(got.fst))
    """, "495.0 495.0 30.0 3\n"),
    # maps and sets: keys are immutable, values (lists, records holding lists) are copied too;
    # a map inside a list or tuple is copied as well
    "maps_of_mutable_values": ("""
        type Acct = { hist: list[int], tag: str }
        fn lens(m) {
            let vs = map_values(m)
            let s = 0
            let i = 0
            while i < len(vs) { s = s + len(vs[i]); i = i + 1 }
            return s
        }
        fn worker(inbox, outbox) {
            let m = recv(inbox)
            match map_get(m, "a") { Some(xs) => push(xs, 100), None => { } }
            map_set(m, "new", [1])
            send(outbox, m)
            match map_get(m, "a") { Some(xs) => push(xs, 200), None => { } }
            map_set(m, "late", [2])
            return 0
        }
        fn accts(n) {
            let m = map_new()
            let i = 0
            while i < n { map_set(m, i, Acct { hist: [i], tag: str(i) }); i = i + 1 }
            return m
        }
        fn bump(m, k) {
            match map_get(m, k) { Some(a) => push(a.hist, 7), None => { } }
            return len(m)
        }
        fn hist(m, k) {
            return match map_get(m, k) { Some(a) => len(a.hist), None => -1 }
        }
        let inbox = chan()
        let outbox = chan()
        let m = map_of([("a", [1, 2]), ("b", [3])])
        let t = spawn worker(inbox, outbox)
        send(inbox, m)
        match map_get(m, "b") { Some(xs) => push(xs, 4), None => { } }
        let r = recv(outbox)
        join(t)
        print(len(m), lens(m), len(r), lens(r))
        let am = accts(50)
        print(join(spawn bump(am, 3)), hist(am, 3))
        let t2 = spawn accts(20)
        let a1 = join(t2)
        bump(a1, 5)
        map_set(a1, 99, Acct { hist: [], tag: "x" })
        let a2 = join(t2)
        print(hist(a1, 5), hist(a2, 5), len(a1), len(a2))
        let c = chan()
        let ms = [map_of([(1, [1])]), map_of([(2, [2, 2])])]
        send(c, (ms, set_of([1, 2])))
        let got = recv(c)
        let g0 = (got.0)[0]
        match map_get(g0, 1) { Some(xs) => push(xs, 5), None => { } }
        set_add(got.1, 9)
        print(lens(ms[0]), lens(g0), len(got.1))
    """, "2 4 3 5\n50 1\n2 1 21 20\n1 2 3\n"),
    # tasks bounce maps of records holding lists (GC stress)
    "many_maps": ("""
        type Cell = { xs: list[int], n: int }
        fn mk(k) {
            let m = map_new()
            let i = 0
            while i < 12 { map_set(m, str(i), Cell { xs: [i, k], n: i }); i = i + 1 }
            return m
        }
        fn size(m) {
            let vs = map_values(m)
            let s = 0
            let i = 0
            while i < len(vs) { s = s + len(vs[i].xs); i = i + 1 }
            return s
        }
        fn scribble(m) {
            let vs = map_values(m)
            let i = 0
            while i < len(vs) { push(vs[i].xs, 0); i = i + 1 }
            map_set(m, "extra", Cell { xs: [], n: 0 })
        }
        fn worker(inbox, outbox) {
            let i = 0
            while i < 6 {
                let m = recv(inbox)
                send(outbox, m)
                scribble(m)
                i = i + 1
            }
            return mk(i)
        }
        let inbox = chan()
        let outbox = chan()
        let ws = []
        let k = 0
        while k < 4 { push(ws, spawn worker(inbox, outbox)); k = k + 1 }
        let m = mk(0)
        k = 0
        while k < 24 { send(inbox, m); k = k + 1 }
        let total = 0
        k = 0
        while k < 24 { let r = recv(outbox); total = total + size(r) + len(r); scribble(r); k = k + 1 }
        k = 0
        while k < 4 { let r = join(ws[k]); total = total + size(r); k = k + 1 }
        print(total, size(m), len(m))
    """, "960 24 12\n"),
    # many tasks exchange trees of lists at once (GC stress)
    "many_trees": ("""
        type Tree = Leaf | Node(Tree, list[list[int]], Tree)
        fn build(d, k) {
            if d == 0 { return Leaf }
            return Node(build(d - 1, k + 1), [[k], [k, k]], build(d - 1, k + 2))
        }
        fn count(t) {
            return match t { Leaf => 0, Node(l, xs, r) => count(l) + len(xs) + len(xs[1]) + count(r) }
        }
        fn mangle(t) {
            match t { Leaf => { }, Node(l, xs, r) => { push(xs, [0]); push(xs[1], 0); mangle(l); mangle(r) } }
        }
        fn worker(id, inbox, outbox) {
            let i = 0
            while i < 6 {
                let t = recv(inbox)
                send(outbox, t)
                mangle(t)
                i = i + 1
            }
            return id
        }
        let inbox = chan()
        let outbox = chan()
        let ws = []
        let k = 0
        while k < 4 { push(ws, spawn worker(k, inbox, outbox)); k = k + 1 }
        let tree = build(4, 0)
        k = 0
        while k < 24 { send(inbox, tree); k = k + 1 }
        let total = 0
        k = 0
        while k < 24 { let t = recv(outbox); total = total + count(t); mangle(t); k = k + 1 }
        k = 0
        while k < 4 { join(ws[k]); k = k + 1 }
        print(total, count(tree))
    """, "1440 60\n"),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_interpreter(name):
    src, expected = PROGRAMS[name]
    out, code = interpret(src)
    assert code == 0, out
    if expected is not None:
        assert out == expected


@pytest.mark.parametrize("name", PROGRAMS)
def test_schedule_independent(name):
    src, _ = PROGRAMS[name]
    results = run_schedules(src, range(6 if name == "many_trees" else 25))
    assert set(results) == {interpret(src)[0]}, results.keys()


@needs_arm64
@pytest.mark.parametrize("name", PROGRAMS)
def test_compiled_matches(name, tmp_path):
    src, _ = PROGRAMS[name]
    expected, code = interpret(src)
    assert native(src, tmp_path) == (expected, code)


@needs_arm64
@pytest.mark.parametrize("name", ["record_message", "tree_of_lists", "generic_and_vectors", "many_trees",
                                  "maps_of_mutable_values", "many_maps"])
def test_compiled_gc_stress(name, tmp_path):
    src, _ = PROGRAMS[name]
    expected, _ = interpret(src)
    assert native(src, tmp_path, stress=True, seconds=120) == (expected, 0)


REJECTED = {
    "record_fn_message": ("type H = { f: fn(int) -> int, n: int }\nfn inc(x) { return x + 1 }\nlet c = chan()\n"
                          "send(c, H { f: inc, n: 1 })\n", "a message cannot hold a function"),
    "sum_fn_arg": ("type Op = Apply(fn(int) -> int) | Nop\nfn inc(x) { return x + 1 }\nfn w(o) { return 0 }\n"
                   "spawn w(Apply(inc))\n", "a spawn argument cannot hold a function"),
    "nested_fn_result": ("type Inner = { g: fn(int) -> int }\ntype Outer = Wrap(Inner) | Empty\n"
                         "fn inc(x) { return x + 1 }\nfn w() { return Wrap(Inner { g: inc }) }\nspawn w()\n",
                         "a task result cannot hold a function"),
    "tuple_option_fn": ("fn inc(x) { return x + 1 }\nlet c = chan()\nsend(c, (1, Some(inc)))\n",
                        "a message cannot hold a function"),
    "recursive_fn": ("type L = Nil | Cons(fn() -> int, L)\nfn one() { return 1 }\nlet c = chan()\n"
                     "send(c, Cons(one, Nil))\n", "a message cannot hold a function"),
    "generic_record_fn": ("type Box[a] = { v: a }\nfn inc(x) { return x + 1 }\nlet c = chan()\nsend(c, Box { v: inc })\n",
                          "cannot hold a function"),
    "generic_send_fn": ("fn snd(c, x) { send(c, x) }\nfn inc(x) { return x + 1 }\nlet c = chan()\nsnd(c, inc)\n",
                        "a message cannot hold a function"),
    "recv_result_in_record": ("type R = { r: Option[int] }\nlet c = chan()\nlet d = chan()\n"
                              "send(d, (1, try_recv(c)))\n", "recv result"),
    "captures_record_with_list": ("type Box = { xs: list[int] }\nlet b = Box { xs: [1] }\nfn w() { push(b.xs, 2) }\n"
                                  "spawn w()\n", "the list 'b'"),
    "captures_tree_of_lists": ("type T = Leaf | Node(T, list[int])\nlet t = Node(Leaf, [1])\n"
                               "fn w() { return t }\nspawn w()\n", "the list 't'"),
    "captures_ints": ("let v = ints_zeros(3)\nfn w() { v[0] = 1 }\nspawn w()\n", "mutable vector 'v'"),
    "captures_generic_list": ("fn go(x) {\n    fn w() { return x }\n    return join(spawn w())\n}\n"
                              "print(len(go([1, 2])))\n", "the list 'x'"),
    "captures_record_with_map": ("type Reg[a] = { m: a }\nlet r = Reg { m: map_new() }\n"
                                 "fn w() { map_set(r.m, \"a\", 1) }\nspawn w()\n", "would share the map 'r'"),
    "captures_tuple_with_set": ("let p = (1, set_of([1]))\nfn w() { return len(p.1) }\nspawn w()\n",
                                "would share the set 'p'"),
    "map_of_fns": ("fn inc(x) { return x + 1 }\nlet c = chan()\nsend(c, map_of([(1, inc)]))\n",
                   "a message cannot hold a function"),
    "captures_record_with_fn": ("type H = { f: fn(int) -> int }\nfn inc(x) { return x + 1 }\nlet h = H { f: inc }\n"
                                "fn w() { return h.f(1) }\nspawn w()\n", "the function value 'h'"),
}


@pytest.mark.parametrize("name", REJECTED)
def test_compiler_rejects(name):
    src, msg = REJECTED[name]
    with pytest.raises(TernError, match=msg):
        compile_source(src)


ALLOWED = {
    # immutable user types, channels and task handles cross (and may be captured) as they are
    "immutable_record": "type P = { x: int, s: str }\nlet p = P { x: 1, s: \"a\" }\nfn w() { return p.x }\n"
                        "print(join(spawn w()))\n",
    # formerly rejected ("only a map or set of immutable keys and values is copied")
    "map_of_lists_message": "let c = chan()\nlet m = map_of([(1, [2])])\nsend(c, m)\nprint(len(recv(c)))\n",
    "list_of_sets_message": "let c = chan()\nsend(c, [set_of([1])])\nprint(len(recv(c)))\n",
    "tuple_with_set_message": "let c = chan()\nsend(c, (1, set_of([1])))\nprint((recv(c)).0)\n",
    "channel_of_lists_captured": "let c = chan()\nfn w() { send(c, [1]) }\nspawn w()\nprint(len(recv(c)))\n",
    "record_of_channel": "type Out[c] = { c: c }\nfn w(o) { send(o.c, [1, 2]) }\nlet o = Out { c: chan() }\n"
                         "spawn w(o)\nprint(len(recv(o.c)))\n",
}


@pytest.mark.parametrize("name", ALLOWED)
def test_allowed(name):
    compile_source(ALLOWED[name])
    out, code = interpret(ALLOWED[name])
    assert code == 0, out
