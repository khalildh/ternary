"""Tasks and channels: spawn / join, chan / send / recv / try_recv / recv_timeout / close.

Every program here has a schedule-independent output: results go through channels and joins
into sums, counts or sorted lists. Each is checked three ways: the interpreter's default (FIFO)
schedule, many seeded random schedules (one distinct output allowed), and the compiled program
(real threads), also under TERN_GC_STRESS=1 (a collection, stopping every thread, on each
allocation)."""

import os
import platform
import shutil
import subprocess

import pytest

from tern import target
from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError
from tern.tasks import run_schedules
from ternary.paths import ROOT

needs_arm64 = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def interpret(src, seed=None):
    out = []
    try:
        Interpreter(out=out.append, seed=seed).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path, stress=None, seconds=60):
    """stress: True / False force TERN_GC_STRESS; None inherits it."""
    exe = tmp_path / "prog"
    if not exe.exists():
        build(src, exe)
    env = dict(os.environ)
    if stress is not None:
        env["TERN_GC_STRESS"] = "1" if stress else "0"
    seconds *= target.TIME_SCALE
    r = subprocess.run(["perl", "-e", f"alarm {seconds}; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env=env, timeout=seconds + 30)
    return r.stdout, r.returncode


PROGRAMS = {
    "fan_out_fan_in": ("""
        fn partial(lo, hi, out) {
            let s = 0
            let k = lo
            while k <= hi { s = s + k * k; k = k + 1 }
            send(out, s)
        }
        let c = chan()
        let w = 0
        while w < 16 { spawn partial(w * 500 + 1, (w + 1) * 500, c); w = w + 1 }
        let total = 0
        w = 0
        while w < 16 { total = total + recv(c); w = w + 1 }
        print(total)
    """, "170698668000\n"),
    "join_results": ("""
        fn fib(n) { if n < 2 { return n }; return fib(n - 1) + fib(n - 2) }
        let ts = []
        let i = 0
        while i < 12 { push(ts, spawn fib(i + 5)); i = i + 1 }
        let rs = []
        i = 0
        while i < 12 { push(rs, join(ts[i])); i = i + 1 }
        print(rs[0], rs[5], rs[11], join(ts[11]))
    """, "5 55 987 987\n"),
    "pipeline": ("""
        fn stage(inp, out, mul, add) {
            let going = true
            while going {
                let r = recv_timeout(inp, 100000)
                match r.ok {
                    true => { send(out, r.value * mul + add) }
                    unknown => { going = false }
                    false => { close(out); going = false }
                }
            }
        }
        let a = chan()
        let b = chan()
        let c = chan()
        spawn stage(a, b, 2, 1)
        spawn stage(b, c, 3, -1)
        let k = 0
        while k < 200 { send(a, k); k = k + 1 }
        close(a)
        let sum = 0
        let n = 0
        let more = true
        while more {
            let r = try_recv(c)
            match r.ok {
                true => { sum = sum + r.value; n = n + 1 }
                unknown => { }
                false => { more = false }
            }
        }
        print(n, sum)
    """, "200 119800\n"),
    "fifo_per_channel": ("""
        fn producer(id, out) {
            let i = 0
            while i < 50 { send(out, [id, i]); i = i + 1 }
        }
        let c = chan()
        spawn producer(1, c)
        spawn producer(2, c)
        let last = [-1, -1, -1]
        let ordered = true
        let k = 0
        while k < 100 {
            let m = recv(c)
            if m[1] != last[m[0]] + 1 { ordered = false }
            last = match m[0] { 1 => [-1, m[1], last[2]], _ => [-1, last[1], m[1]] }
            k = k + 1
        }
        print(ordered, last[1], last[2])
    """, "true 49 49\n"),
    "many_tasks": ("""
        fn sq(i, out) { send(out, i * i); return i }
        let c = chan()
        let ts = []
        let i = 0
        while i < 1200 { push(ts, spawn sq(i, c)); i = i + 1 }
        let s = 0
        let j = 0
        i = 0
        while i < 1200 { s = s + recv(c); j = j + join(ts[i]); i = i + 1 }
        print(s, j)
    """, "575280200 719400\n"),
    "timeout_unknown": ("""
        fn answer(c, v) { send(c, v) }
        let c = chan()
        let never = chan()
        spawn answer(c, 7)
        fn show(r) { return match r.ok { true => r.value, unknown => -1, false => -2 } }
        let got = show(recv_timeout(c, 5000))
        let late = show(recv_timeout(never, 50))
        let now = show(try_recv(never))
        close(never)
        let shut = show(recv_timeout(never, 50))
        print(got, late, now, shut)
    """, "7 -1 -1 -2\n"),
    "closed_drains": ("""
        let c = chan()
        send(c, 1)
        send(c, 2)
        close(c)
        let a = recv(c)
        let r = try_recv(c)
        let b = match r.ok { true => r.value, unknown => 0, false => -1 }
        let r2 = try_recv(c)
        print(a, b, match r2.ok { true => "value", unknown => "empty", false => "closed" })
    """, "1 2 closed\n"),
    "lists_are_copied": ("""
        fn grow(xs, out) { push(xs, 99); send(out, xs); return xs }
        let c = chan()
        let mine = [1, 2]
        let t = spawn grow(mine, c)
        let theirs = recv(c)
        push(theirs, 5)
        let back = join(t)
        push(mine, 3)
        print(len(mine), len(theirs), len(back), back[2])
        let nested = [[1], [2]]
        let c2 = chan()
        send(c2, nested)
        let got = recv(c2)
        push(got[0], 7)
        print(len(nested[0]), len(got[0]))
    """, "3 4 3 99\n1 2\n"),
    "generic_and_nested": ("""
        fn id(x) { return x }
        fn run(k) {
            let base = 100
            fn sq(x) { return x * x }
            fn work(x) { return sq(x) + base + k }
            return join(spawn work(4))
        }
        print(join(spawn id(3)), join(spawn id("s")), run(1), run(2))
    """, "3 s 117 118\n"),
    "reply_channels": ("""
        fn server(requests) {
            let going = true
            while going {
                let r = recv_timeout(requests, 100000)
                match r.ok {
                    true => { let p = r.value; send(p[1], recv(p[0]) * 10) }
                    unknown => { going = false }
                    false => { going = false }
                }
            }
        }
        let reqs = chan()
        spawn server(reqs)
        fn client(id, reqs) {
            let inbox = chan()
            let outbox = chan()
            let s = 0
            let i = 0
            while i < 10 { send(reqs, [inbox, outbox]); send(inbox, id + i); s = s + recv(outbox); i = i + 1 }
            return s
        }
        let a = spawn client(1, reqs)
        let b = spawn client(100, reqs)
        print(join(a), join(b))
        close(reqs)
    """, "550 10450\n"),
    "logic_votes": ("""
        fn voter(v, out) { send(out, v) }
        let c = chan()
        spawn voter(true, c)
        spawn voter(unknown, c)
        spawn voter(true, c)
        let all = true
        let any = false
        let i = 0
        while i < 3 { let v = recv(c); all = all & v; any = any | v; i = i + 1 }
        print(all, any)
    """, "unknown true\n"),
    "print_from_tasks": ("""
        fn shout(i, done) { print("task", i, "says", i * i); send(done, 1) }
        let done = chan()
        let i = 0
        while i < 20 { spawn shout(i, done); i = i + 1 }
        i = 0
        while i < 20 { recv(done); i = i + 1 }
    """, None),
}
SORTED = {"print_from_tasks"}  # print order is up to the schedule: compare sorted lines


def normalize(name, out):
    return "".join(sorted(out.splitlines(keepends=True))) if name in SORTED else out


@pytest.mark.parametrize("name", PROGRAMS)
def test_interpreter(name):
    src, expected = PROGRAMS[name]
    out, code = interpret(src)
    assert code == 0, out
    if expected is not None:
        assert out == expected


@pytest.mark.parametrize("name", PROGRAMS)
def test_schedule_independent(name):
    """Random schedules (preemption at loops, calls and channel operations) give one output."""
    src, _ = PROGRAMS[name]
    seeds = range(6) if name == "many_tasks" else range(25)
    results = run_schedules(src, seeds)
    outs = {normalize(name, k) for k in results}
    assert len(outs) == 1, results.keys()
    assert outs == {normalize(name, interpret(src)[0])}


@needs_arm64
@pytest.mark.parametrize("name", PROGRAMS)
def test_compiled_matches(name, tmp_path):
    src, _ = PROGRAMS[name]
    expected, code = interpret(src)
    out, rc = native(src, tmp_path)
    assert (normalize(name, out), rc) == (normalize(name, expected), code)


@needs_arm64
@pytest.mark.parametrize("name", ["fan_out_fan_in", "pipeline", "many_tasks", "lists_are_copied", "reply_channels",
                                  "print_from_tasks"])
def test_compiled_gc_stress(name, tmp_path):
    src, _ = PROGRAMS[name]
    expected, _ = interpret(src)
    out, rc = native(src, tmp_path, stress=True, seconds=120)
    assert (normalize(name, out), rc) == (normalize(name, expected), 0)


# Threads that allocate (and keep) nested lists while others collect: with TERN_GC_STRESS=1
# every allocation stops the world, so each thread is scanned while parked mid-computation.
ALLOCATING = """
    fn build(id, n, out) {
        let keep = []
        let i = 0
        while i < n {
            let row = [[id, i], [i * i]]
            if i % 3 == 0 { push(keep, row) }
            i = i + 1
        }
        let s = 0
        i = 0
        while i < len(keep) { s = s + keep[i][0][0] + keep[i][0][1] + keep[i][1][0]; i = i + 1 }
        send(out, keep)
        return s
    }
    fn spin(n) {
        let s = 0
        let i = 0
        while i < n { s = s + i % 5; i = i + 1 }
        return s
    }
    let out = chan()
    let ts = []
    let spinner = spawn spin(N_SPIN)
    let k = 0
    while k < N_TASKS { push(ts, spawn build(k, N_ROWS, out)); k = k + 1 }
    let total = 0
    let rows = 0
    k = 0
    while k < N_TASKS {
        total = total + join(ts[k])
        let kept = recv(out)
        rows = rows + len(kept)
        k = k + 1
    }
    print(total, rows, join(spinner))
"""


def allocating(tasks, rows, spin):
    return ALLOCATING.replace("N_TASKS", str(tasks)).replace("N_ROWS", str(rows)).replace("N_SPIN", str(spin))


@needs_arm64
@pytest.mark.skipif(target.CROSS, reason="40 threads collecting at every allocation: ~20 min on emulated cores")
def test_gc_stress_many_allocating_threads(tmp_path):
    src = allocating(40, 150, 20000)
    expected, _ = interpret(src)
    out, rc = native(src, tmp_path, stress=True, seconds=120)
    assert (out, rc) == (expected, 0)


@needs_arm64
def test_gc_many_threads_big_heap(tmp_path):
    """Enough allocation for ordinary (threshold) collections while a non-allocating loop runs:
    the loop must reach a safepoint (its back-edge poll) for every collection."""
    src = allocating(8, 60000, 20000000)
    out, rc = native(src, tmp_path, stress=False, seconds=120)
    rows = 8 * 20000
    total = sum(sum(id_ + i + i * i for i in range(0, 60000, 3)) for id_ in range(8))
    spin = sum(((i + 2) % 5) - 2 for i in range(20000000))  # balanced remainder
    assert (out, rc) == (f"{total} {rows} {spin}\n", 0)


# Per-thread allocation caches (tern/rt_gc.c): many tasks allocating small lists, closures, strings
# and records from their own caches while collections (triggered by any of them) empty every cache.
# Each task keeps every 50th object and verifies it at the end, so a slot handed out twice or freed
# while live shows up as a wrong count.
CACHES = """
    type P = { a: int, b: int }
    fn adder(k) { fn add(x) { return x + k }; return add }
    fn work(id, n) {
        let keep = []
        let strs = []
        let fs = []
        let recs = []
        let s = 0
        let i = 0
        while i < n {
            let l = [id, i, i * 2]
            let f = adder(i % 7)
            let t = str(i) + ":" + str(id)
            let p = P { a: i, b: len(t) }
            s = s + f(l[1]) + p.b - l[2] + l[0]
            if i % 50 == 0 {
                push(keep, l)
                push(strs, t)
                push(fs, f)
                push(recs, p)
            }
            i = i + 1
        }
        let bad = 0
        let k = 0
        while k < len(keep) {
            let j = keep[k][1]
            if keep[k][0] != id | keep[k][2] != 2 * j | j != 50 * k { bad = bad + 1 }
            if strs[k] != str(j) + ":" + str(id) { bad = bad + 1 }
            if fs[k](0) != j % 7 | recs[k].a != j | recs[k].b != len(strs[k]) { bad = bad + 1 }
            k = k + 1
        }
        return [s, bad, len(keep)]
    }
    let ts = []
    let k = 0
    while k < N_TASKS { push(ts, spawn work(k, N_ITERS)); k = k + 1 }
    let total = 0
    let bad = 0
    let kept = 0
    k = 0
    while k < N_TASKS {
        let r = join(ts[k])
        total = total + r[0]
        bad = bad + r[1]
        kept = kept + r[2]
        k = k + 1
    }
    print(total, bad, kept)
"""


def caches(tasks, iters):
    src = CACHES.replace("N_TASKS", str(tasks)).replace("N_ITERS", str(iters))
    total = sum(-i + ((i + 3) % 7 - 3) + len(f"{i}:{id_}") + id_ for id_ in range(tasks) for i in range(iters))
    return src, f"{total} 0 {tasks * ((iters + 49) // 50)}\n"


@needs_arm64
def test_gc_thread_caches_many_tasks(tmp_path):
    """16 tasks, a million objects each (lists, closures with boxes, strings, records)."""
    src, expected = caches(16, 250000)
    out, rc = native(src, tmp_path, stress=False, seconds=240)
    assert (out, rc) == (expected, 0)


PAR_IN_TASKS = """
fn work(seed, m) {
    let n = 20000
    let a = ints_zeros(n)
    let total = 0
    for round in 0..N_ROUNDS {
        let junk = []
        for i in 0..20000 { push(junk, i + round) }
        parallel for i in 0..n {
            let s = 0
            for k in 0..m { s = s + (i * k + seed) % 7 }
            a[i] = s
        }
        total = total + a[n - 1] + len(junk)
    }
    return total
}
let m = len(args()) + M_INNER
let ts = []
for s in 0..4 { push(ts, spawn work(s, m)) }
let t = 0
for tk in ts { t = t + join(tk) }
print(t)
"""


def par_in_tasks(rounds, m):
    src = PAR_IN_TASKS.replace("N_ROUNDS", str(rounds)).replace("M_INNER", str(m))
    last = [sum((19999 * k + s + 3) % 7 - 3 for k in range(m)) for s in range(4)]  # (tern's % is balanced)
    return src, f"{sum(rounds * (x + 20000) for x in last)}\n"


@needs_arm64
@pytest.mark.parametrize("stress", [False, True])
def test_parallel_for_in_allocating_tasks(tmp_path, stress):
    """Tasks that allocate while each runs `parallel for` loops whose bodies poll the collector (an inner loop of a
    length the compiler cannot bound). The loops' worker threads used to register with the collector at those polls
    (rt_gc_safepoint -> me()) and block on gc_lock while a collection held it and waited for the loops' callers:
    a deadlock, nearly every run."""
    src, expected = par_in_tasks(200 if not stress else 20, 200)
    out, rc = native(src, tmp_path, stress=stress, seconds=120)
    assert (out, rc) == (expected, 0)


@needs_arm64
def test_gc_thread_caches_stress(tmp_path):
    """The same under TERN_GC_STRESS=1: every allocation collects and finds caches to empty."""
    src, expected = caches(16, 300)
    assert interpret(src)[0] == expected
    out, rc = native(src, tmp_path, stress=True, seconds=240)
    assert (out, rc) == (expected, 0)


# Remembered string lengths (tern/rt_gc.c, rt_gc_strlen): every task builds strings of 7..57 bytes
# (lengths from 32 on are cached), indexes and slices them, and drops most, so the collector frees and
# reuses their addresses for strings of other lengths; a length kept past the sweep that freed its
# string shows up as a wrong count or an out-of-range slice.
STR_LENGTHS = """
    fn work(id, n) {
        let parts = []
        for k in 0..100 {
            push(parts, "abcdefghij")
        }
        let base = join(parts, "")
        let keep = []
        let bad = 0
        let total = 0
        let i = 0
        while i < n {
            let w = 32 + (i * 7 + id) % 50
            let tag = str(i)
            let s = base[0..w] + tag
            if len(s) != w + len(tag) | s[len(s) - 1] != tag[len(tag) - 1] | s[w..len(s)] != tag {
                bad = bad + 1
            }
            total = total + len(substr(s, 1, len(s)))
            if i % 10 == 0 {
                push(keep, [w, i])
                push(keep, [0, len(s)])
            }
            if i % 10 == 0 {
                push(parts, s)
            }
            i = i + 1
        }
        let k = 0
        while k + 1 < len(keep) {
            let s = parts[100 + k / 2]
            if len(s) != keep[k + 1][1] | s[keep[k][0]..len(s)] != str(keep[k][1]) {
                bad = bad + 1
            }
            k = k + 2
        }
        return [bad, total]
    }
    let ts = []
    for t in 0..N_TASKS {
        push(ts, spawn work(t, N_ITERS))
    }
    let r = work(N_TASKS, N_ITERS)
    for t in 0..N_TASKS {
        let q = join(ts[t])
        r = [r[0] + q[0], r[1] + q[1]]
    }
    print(r[0], r[1])
"""


def str_lengths(tasks, iters):
    return STR_LENGTHS.replace("N_TASKS", str(tasks)).replace("N_ITERS", str(iters))


@needs_arm64
def test_str_lengths_across_collections(tmp_path):
    src = str_lengths(3, 300)
    expected, _ = interpret(src)
    assert expected == "0 40960\n"
    out, rc = native(src, tmp_path, stress=True, seconds=120)
    assert (out, rc) == (expected, 0)


@needs_arm64
def test_str_lengths_many_collections(tmp_path):
    out, rc = native(str_lengths(8, 100000), tmp_path, stress=False, seconds=120)
    assert (out, rc) == ("0 32750010\n", 0)


# -- deadlock, errors

DEADLOCK = """
    fn wait_forever(c) { return recv(c) }
    let c = chan()
    let d = chan()
    let t = spawn wait_forever(c)
    print("before")
    print(recv(d))
"""


def test_deadlock_is_an_error_in_the_interpreter():
    out = []
    with pytest.raises(TernError, match="deadlock"):
        Interpreter(out=out.append).run(DEADLOCK)
    assert out == ["before"]
    for seed in range(5):
        with pytest.raises(TernError, match="deadlock"):
            Interpreter(out=lambda s: None, seed=seed).run(DEADLOCK)


@needs_arm64
def test_deadlock_hangs_compiled(tmp_path):
    """Compiled programs do not detect deadlocks: the program hangs (here: killed by the alarm)."""
    out, rc = native(DEADLOCK, tmp_path, seconds=2)
    assert out == "before\n" and rc != 0


def test_tasks_left_blocked_at_exit_are_abandoned():
    src = """
        fn stuck(c) { return recv(c) }
        let c = chan()
        spawn stuck(c)
        spawn stuck(c)
        print("done")
    """
    assert interpret(src) == ("done\n", 0)
    for seed in range(5):
        assert interpret(src, seed) == ("done\n", 0)


@needs_arm64
def test_tasks_left_blocked_at_exit_compiled(tmp_path):
    src = """
        fn stuck(c) { return recv(c) }
        let c = chan()
        spawn stuck(c)
        print("done")
    """
    assert native(src, tmp_path) == ("done\n", 0)


ERRORS = {
    "error_in_task": """
        fn bad(x) { return 10 / x }
        let t = spawn bad(0)
        print(join(t))
    """,
    "send_on_closed": "let c = chan()\nclose(c)\nsend(c, 1)\n",
    "recv_on_closed": "let c = chan()\nsend(c, 1)\nclose(c)\nprint(recv(c))\nprint(recv(c))\n",
    "close_twice": "let c = chan()\nclose(c)\nclose(c)\n",
}


@pytest.mark.parametrize("name", ERRORS)
def test_runtime_errors(name, tmp_path):
    out, code = interpret(ERRORS[name])
    assert code == 1
    if platform.machine() == "arm64" and shutil.which("clang"):
        assert native(ERRORS[name], tmp_path) == (out, 1)


def test_interpreter_value_without_ok_is_an_error():
    """The interpreter has no static types: reading .value of an empty result fails at run time."""
    with pytest.raises(TernError, match="no value"):
        Interpreter(out=lambda s: None).run("let c = chan()\nlet r = try_recv(c)\nprint(r.value)\n")


def test_run_schedules_finds_order_dependence():
    """A program whose output depends on the schedule shows several outputs over many seeds."""
    src = """
        fn w(x, c) { send(c, x) }
        let c = chan()
        spawn w(1, c)
        spawn w(2, c)
        print(recv(c), recv(c))
    """
    results = run_schedules(src, range(30))
    assert set(results) == {"1 2\n", "2 1\n"}
    assert run_schedules(src, [7]) == run_schedules(src, [7])  # a seed is reproducible


# -- the checker: unknown must be handled, tasks share nothing mutable

REJECTED = {
    "ok_in_if": ("let c = chan()\nlet r = try_recv(c)\nif r.ok == true { print(1) }\n", "use it as a match subject"),
    "ok_in_let": ("let c = chan()\nlet r = try_recv(c)\nlet ok = r.ok\n", "use it as a match subject"),
    "value_unchecked": ("let c = chan()\nlet r = try_recv(c)\nprint(r.value)\n", "true arm"),
    "value_in_unknown_arm": ("let c = chan()\nlet r = recv_timeout(c, 1)\n"
                             "print(match r.ok { true => 1, unknown => r.value, false => 0 })\n", "true arm"),
    "value_after_reassign": ("let c = chan()\nlet r = try_recv(c)\nlet s = try_recv(c)\n"
                             "print(match r.ok { true => { r = s; r.value }, _ => 0 })\n", "true arm"),
    "no_unknown_arm": ("let c = chan()\nlet r = try_recv(c)\nprint(match r.ok { true => 1, false => 0 })\n",
                       "missing unknown"),
    "captures_mutable": ("""
        fn f() {
            let n = 0
            fn w() { n = n + 1 }
            spawn w()
        }
        f()
    """, "mutable variable 'n'"),
    "reads_assigned_global": ("let n = 0\nfn w() { return n }\nspawn w()\nn = 5\n", "mutable variable 'n'"),
    "shares_list": ("let xs = [1, 2]\nfn w() { push(xs, 3) }\nspawn w()\n", "list 'xs'"),
    "transitive": ("let n = 0\nfn h() { return n }\nfn w() { return h() }\nspawn w()\nn = 1\n", "through h()"),
    "function_argument": ("fn w(f) { return f(1) }\nfn inc(x) { return x + 1 }\nspawn w(inc)\n", "cannot hold a function"),
    "function_message": ("let c = chan()\nfn f() { return 1 }\nsend(c, f)\n", "cannot hold a function"),
    "function_value": ("fn mk() { fn g() { return 1 }; return g }\nlet h = mk()\nspawn h()\n", "named by a fn"),
    "builtin": ("spawn print(1)\n", "named by a fn"),
    "not_a_call": ("fn f() { return 1 }\nlet t = spawn f\n", "spawn needs a call"),
    "chan_types": ("let c = chan()\nsend(c, 1)\nsend(c, \"s\")\n", "type mismatch"),
    "join_not_task": ("let c = chan()\njoin(c)\n", "type mismatch"),
}


@pytest.mark.parametrize("name", REJECTED)
def test_checker_rejects(name):
    src, msg = REJECTED[name]
    with pytest.raises(TernError, match=msg):
        compile_source(src)


@needs_arm64
def test_example(tmp_path):
    src = (ROOT / "examples" / "concurrency.tern").read_text()
    expected, code = interpret(src)
    assert code == 0 and "-> unknown" in expected and "-> true" in expected and "-> false" in expected
    assert native(src, tmp_path) == (expected, 0)
    assert len(run_schedules(src, range(4))) == 1
