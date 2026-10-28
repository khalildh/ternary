"""Standard library builtins for the interpreter: program arguments and environment, strings,
files, float math, a seeded PRNG and time. The compiled versions are in tern/rt_std.c and must
behave identically (tests/test_stdlib.py checks this differentially).

Strings are Python str values holding valid UTF-8 text without NUL characters; every
length, index and offset is in UTF-8 bytes (s[i] is the byte value at i, an int 0..255).
"""

import ctypes
import ctypes.util
import math
import os
import secrets
import time

import numpy as np

from . import tensors
from .runtime import FALSE, TRUE, TernError, show, truth, wrap, INT_MAX


class TernExit(SystemExit):
    """exit(code): unwinds the interpreter; `python -m tern` exits with the code."""



def _need(name, v, *types):
    if not isinstance(v, types) or isinstance(v, bool):
        raise TernError(f"{name}() got {_tname(v)}")
    return v


def _tname(v):
    from .interp import type_name
    return type_name(v)


def _b(s):
    """UTF-8 bytes of s (ASCII strings are their own bytes)."""
    return s.encode()


def _text(b, what):
    if b"\0" in b:
        raise TernError(f"{what}: contains a NUL byte")
    try:
        return b.decode()
    except UnicodeDecodeError:
        raise TernError(f"{what}: not valid UTF-8") from None


# ---------------------------------------------------------------- strings


def str_len(s):
    return len(s) if s.isascii() else len(_b(s))


def str_index(s, i):
    b = s if s.isascii() else _b(s)
    if not 0 <= i < len(b):
        raise TernError(f"index {i} out of range for length {len(b)}")
    return ord(b[i]) if isinstance(b, str) else b[i]


def _boundary(b, i):
    return i == len(b) or (b[i] & 0xC0) != 0x80


def substr(s, start, end):
    _need("substr", s, str)
    _need("substr", start, int)
    _need("substr", end, int)
    b = _b(s)
    if not 0 <= start <= end <= len(b):
        raise TernError(f"substr({start}, {end}) out of range for length {len(b)}")
    if not (_boundary(b, start) and _boundary(b, end)):
        raise TernError(f"substr({start}, {end}) is not on a UTF-8 character boundary")
    return b[start:end].decode()


def str_binary(op, a, b):
    """+ concatenates; comparisons are bytewise (= code point order); others are errors."""
    if op == "+":
        return a + b
    c = (a > b) - (a < b)
    if op == "<=>":
        from .runtime import trit
        return trit(c)
    if op in ("<", "<=", ">", ">=", "==", "!="):
        return truth({"<": c < 0, "<=": c <= 0, ">": c > 0, ">=": c >= 0, "==": c == 0, "!=": c != 0}[op])
    raise TernError(f"'{op}' is not defined on str")


def fmt(template, *args):
    """format("{} = {}", a, b): each {} takes the next argument's print text; {{ and }} are braces."""
    _need("format", template, str)
    out, i, k, n = [], 0, 0, len(template)
    while i < n:
        c = template[i]
        if c == "{" and template[i + 1 : i + 2] == "{":
            out.append("{")
            i += 2
        elif c == "}" and template[i + 1 : i + 2] == "}":
            out.append("}")
            i += 2
        elif c == "{" and template[i + 1 : i + 2] == "}":
            if k >= len(args):
                raise TernError(f"format(): more {{}} than arguments ({len(args)})")
            out.append(show(args[k]))
            k += 1
            i += 2
        elif c in "{}":
            raise TernError("format(): single '{' or '}' (write {{ or }})")
        else:
            out.append(c)
            i += 1
    if k != len(args):
        raise TernError(f"format(): {len(args)} arguments for {k} {{}}")
    return "".join(out)


def _digits_ok(t):
    return t != "" and all("0" <= c <= "9" for c in t)


def parse_int(s):
    """Optional sign, then ASCII decimal digits or 0t balanced digits; must fit 40 trits."""
    _need("parse_int", s, str)
    t = s[1:] if s[:1] in "+-" else s
    if t.startswith("0t") and len(t) > 2 and all(c in "+-0" for c in t[2:]):
        v = 0
        for c in t[2:]:
            v = v * 3 + {"-": -1, "0": 0, "+": 1}[c]
    elif _digits_ok(t):
        v = int(t)
    else:
        raise TernError(f"parse_int(): cannot parse {s!r}")
    v = -v if s[:1] == "-" else v
    if abs(v) > INT_MAX:
        raise TernError(f"parse_int(): {s!r} is out of range")
    return v


def parse_float(s):
    """[+-] digits [. digits] [e [+-] digits] (digits on at least one side of the point), or
    inf / infinity / nan (any case); correctly rounded."""
    _need("parse_float", s, str)
    t = s[1:] if s[:1] in "+-" else s
    low = t.lower()
    ok = low in ("inf", "infinity", "nan")
    if not ok:
        m, _, ex = low.partition("e")
        if "e" in low and not (_digits_ok(ex[1:] if ex[:1] in "+-" else ex)):
            ok = False
        else:
            a, dot, b = m.partition(".")
            ok = (a == "" or _digits_ok(a)) and (b == "" or _digits_ok(b)) and (a != "" or b != "")
    if not ok:
        raise TernError(f"parse_float(): cannot parse {s!r}")
    return float(s)


def to_chr(n):
    _need("chr", n, int)
    if not 0 < n <= 0x10FFFF or 0xD800 <= n <= 0xDFFF:
        raise TernError(f"chr(): {n} is not a Unicode scalar value (or is 0)")
    return chr(n)


def to_ord(s):
    _need("ord", s, str)
    if len(s) != 1:
        raise TernError(f"ord() needs a single character, got {str_len(s)} bytes")
    return ord(s)


# ------------------------------------------------------------------ files


def _oserr(what, path, e):
    return TernError(f"cannot {what} {path}: {e.strerror or e}")


def read_file(path):
    _need("read_file", path, str)
    try:
        with open(path, "rb") as f:
            return _text(f.read(), path)
    except OSError as e:
        raise _oserr("read", path, e) from None


def _write(path, s, mode, name):
    _need(name, path, str)
    _need(name, s, str)
    try:
        with open(path, mode) as f:
            f.write(_b(s))
    except OSError as e:
        raise _oserr("write", path, e) from None


def read_lines(path):
    """Lines split at \\n, without the \\n and a trailing \\r; no empty last line for a final \\n."""
    text = read_file(path)
    if text == "":
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [l[:-1] if l.endswith("\r") else l for l in lines]


def read_bytes(path):
    _need("read_bytes", path, str)
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise _oserr("read", path, e) from None
    return tensors.IntVector(data)  # (Python ints)


def write_bytes(path, v):
    _need("write_bytes", path, str)
    if not isinstance(v, tensors.IntVector):
        raise TernError(f"write_bytes() needs ints, got {_tname(v)}")
    vals = np.asarray(v.values, dtype=np.int64)
    bad = np.nonzero((vals < 0) | (vals > 255))[0]
    if len(bad):
        raise TernError(f"write_bytes(): value {int(vals[bad[0]])} at {int(bad[0])} is not a byte")
    try:
        with open(path, "wb") as f:
            f.write(vals.astype(np.uint8).tobytes())
    except OSError as e:
        raise _oserr("write", path, e) from None


def _byte_values(name, v):
    if not isinstance(v, tensors.IntVector):
        raise TernError(f"{name}() needs ints, got {_tname(v)}")
    vals = np.asarray(v.values, dtype=np.int64)
    bad = np.nonzero((vals < 0) | (vals > 255))[0]
    if len(bad):
        raise TernError(f"{name}(): value {int(vals[bad[0]])} at {int(bad[0])} is not a byte")
    return vals.astype(np.uint8).tobytes()


def file_size(path):
    _need("file_size", path, str)
    try:
        return os.stat(path).st_size
    except OSError as e:
        raise _oserr("read", path, e) from None


def read_bytes_at(path, offset, count):
    """Bytes [offset, offset + count) of a file, fewer at its end (none past it)."""
    _need("read_bytes_at", path, str)
    _need("read_bytes_at", offset, int)
    _need("read_bytes_at", count, int)
    if offset < 0 or count < 0:
        raise TernError(f"read_bytes_at(): negative offset or count ({offset}, {count})")
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(count) if count else b""
    except OSError as e:
        raise _oserr("read", path, e) from None
    return tensors.IntVector(data)  # (Python ints)


def append_bytes(path, v):
    _need("append_bytes", path, str)
    data = _byte_values("append_bytes", v)
    try:
        with open(path, "ab") as f:
            f.write(data)
    except OSError as e:
        raise _oserr("write", path, e) from None


def bytes_str(v):
    return _text(_byte_values("bytes_str", v), "bytes_str()")


def str_bytes(s):
    _need("str_bytes", s, str)
    return tensors.IntVector(_b(s))


# ------------------------------------------------------------------- math
#
# Python's math calls the platform libm for these, so on macOS the results are the libm results
# the compiled code gets. Where Python raises (domain / range errors) we call libm directly
# instead, so the IEEE result (nan, inf) is returned in both.

_libm = ctypes.CDLL(ctypes.util.find_library("m") or None)
for _n in ("exp", "log", "sin", "cos", "tan", "sqrt"):
    getattr(_libm, _n).restype, getattr(_libm, _n).argtypes = ctypes.c_double, [ctypes.c_double]
for _n in ("atan2", "pow"):
    getattr(_libm, _n).restype, getattr(_libm, _n).argtypes = ctypes.c_double, [ctypes.c_double, ctypes.c_double]


def _float1(name):
    pyf, cf = getattr(math, name), getattr(_libm, name)

    def f(x):
        _need(name, x, float)
        try:
            return pyf(x)
        except (ValueError, OverflowError):
            return cf(x)
    f.__name__ = name
    return f


def _float2(name):
    pyf, cf = getattr(math, name), getattr(_libm, name)

    def f(x, y):
        _need(name, x, float)
        _need(name, y, float)
        try:
            return pyf(x, y)
        except (ValueError, OverflowError):
            return cf(x, y)
    f.__name__ = name
    return f


def _rounding(name, fn):
    def f(x):
        _need(name, x, float)
        return x if not math.isfinite(x) else math.copysign(float(fn(x)), x)
    f.__name__ = name
    return f


def num_abs(x):
    if type(x) not in (int, float):
        raise TernError(f"abs() got {_tname(x)}")
    return abs(x)


def _minmax(name):
    def f(a, b):
        if type(a) not in (int, float) or type(b) is not type(a):
            raise TernError(f"{name}() got {_tname(a)} and {_tname(b)}")
        if name == "min":
            return b if b < a else a
        return b if b > a else a
    return f


# ---------------------------------------------------------------- random
#
# xoshiro256** seeded by splitmix64 (as in tern/rt_std.c). Until the program calls rand_seed,
# the first draw seeds the state from the OS (os.urandom), or with rand_seed(TERN_SEED) if that
# environment variable is set. secure_int / secure_bytes are a separate, unseedable source
# (the secrets module; arc4random in compiled code).
#
# Every task has its own generator (RngState), so a seeded program draws the same numbers however
# its tasks are scheduled (and in compiled code, where tasks are threads, without a race). A task's
# generator is derived at its spawn from its parent's current state and the parent's spawn count
# (derive), without drawing from the parent: the parent's own sequence is unchanged, the k-th
# child of a task always gets the same stream, and a single-task program draws exactly as before.
# A parent that has not drawn yet counts as holding its default state (the root state below).

M64 = (1 << 64) - 1


def _rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & M64


def env_seed():
    """The seed TERN_SEED gives (an int in the tern range), or None if it is unset or empty."""
    v = os.environ.get("TERN_SEED", "")
    if v == "":
        return None
    t = v[1:] if v[:1] in "+-" else v
    if not (t.isascii() and t.isdigit()) or abs(int(v)) > INT_MAX:
        raise TernError(f"TERN_SEED={v!r} is not an integer seed")
    return int(v)


def _mix64(z):
    """splitmix64's output function."""
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def seed_state(n):
    """The xoshiro state rand_seed(n) sets: four splitmix64 outputs from n."""
    x, s = n & M64, []
    for _ in range(4):
        x = (x + 0x9E3779B97F4A7C15) & M64
        s.append(_mix64(x))
    return s


def derive_state(s, k):
    """The state of the k-th task (k = 1, 2, ...) spawned by a task whose state is s."""
    h = (k * 0x9E3779B97F4A7C15) & M64
    for w in s:
        h = _mix64(h ^ w)
    return seed_state(h)


class RngState:
    """One task's generator: s is None until it is seeded; spawns counts the tasks it spawned."""
    __slots__ = ("s", "spawns")

    def __init__(self, s=None):
        self.s, self.spawns = s, 0


class Rng:
    def __init__(self):
        self.root = None  # the default state (TERN_SEED or the OS), computed once
        self.st = RngState()  # the running task's generator (tern/tasks.py switches it)

    def root_state(self):
        if self.root is None:
            n = env_seed()
            if n is not None:
                self.root = seed_state(n)
            else:
                s = [0, 0, 0, 0]
                while not any(s):  # xoshiro's state must not be all zero
                    b = os.urandom(32)
                    s = [int.from_bytes(b[i:i + 8], "little") for i in range(0, 32, 8)]
                self.root = s
        return list(self.root)

    def default_seed(self):
        self.st.s = self.root_state()

    def child(self):
        """The generator of a task the running task spawns now (it draws nothing from this one)."""
        p = self.st
        p.spawns += 1
        try:
            base = p.s if p.s is not None else self.root_state()
        except TernError:  # a bad TERN_SEED: the task's first draw reports it
            return RngState()
        return RngState(derive_state(base, p.spawns))

    def seed(self, n):
        _need("rand_seed", n, int)
        self.st.s = seed_state(n)

    def next(self):
        if self.st.s is None:
            self.default_seed()
        s = self.st.s
        result = (_rotl((s[1] * 5) & M64, 7) * 9) & M64
        t = (s[1] << 17) & M64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 45)
        return result

    def int(self, lo, hi):
        """Uniform in [lo, hi] (inclusive), by rejection: no modulo bias."""
        _need("rand_int", lo, int)
        _need("rand_int", hi, int)
        if lo > hi:
            raise TernError(f"rand_int({lo}, {hi}): empty range")
        r = hi - lo + 1
        threshold = ((1 << 64) - r) % r
        while True:
            x = self.next()
            if x >= threshold:
                return lo + x % r

    def float(self):
        """Uniform in [0, 1): the top 53 bits."""
        return (self.next() >> 11) * (1.0 / (1 << 53))

    def shuffle(self, lst):
        """Fisher-Yates, i from the end: swap lst[i] with lst[rand_int(0, i)]."""
        if not isinstance(lst, list):
            raise TernError(f"shuffle() needs a list, got {_tname(lst)}")
        for i in range(len(lst) - 1, 0, -1):
            j = self.int(0, i)
            lst[i], lst[j] = lst[j], lst[i]


def secure_int(lo, hi):
    """Uniform in [lo, hi] (inclusive) from the OS's cryptographic generator."""
    _need("secure_int", lo, int)
    _need("secure_int", hi, int)
    if lo > hi:
        raise TernError(f"secure_int({lo}, {hi}): empty range")
    return lo + secrets.randbelow(hi - lo + 1)


def secure_bytes(n):
    """n bytes from the OS's cryptographic generator, as an ints of 0..255."""
    _need("secure_bytes", n, int)
    if n < 0:
        raise TernError(f"secure_bytes({n}): negative length")
    return tensors.IntVector(secrets.token_bytes(n))


# ------------------------------------------- recoverable errors: Option / Result
#
# The prelude's types (tern/datatypes.py) cannot be redefined, so their constructors are fixed:
# Some / Ok have tag 0, None / Err tag 1 (as the compiled {tag, field} objects tern/rt_std.c builds).


def _variant(tname, ctor, tag, *args):
    from .datatypes import Variant
    return Variant(tname, ctor, tag, tuple(args))


def ok(v):
    return _variant("Result", "Ok", 0, v)


def err(msg):
    return _variant("Result", "Err", 1, msg)


def some(v):
    return _variant("Option", "Some", 0, v)


def none():
    return _variant("Option", "None", 1)


def _attempt(f, *args):
    """Ok(f(args)), or Err(message) when f fails with a runtime error (arguments already checked)."""
    try:
        return ok(f(*args))
    except TernError as e:
        return err(str(e))


def try_parse_int(s):
    return _attempt(parse_int, _need("try_parse_int", s, str))


def try_parse_float(s):
    return _attempt(parse_float, _need("try_parse_float", s, str))


def try_read_file(path):
    return _attempt(read_file, _need("try_read_file", path, str))


def try_read_lines(path):
    return _attempt(read_lines, _need("try_read_lines", path, str))


def try_read_bytes(path):
    return _attempt(read_bytes, _need("try_read_bytes", path, str))


def try_get(lst, i):
    if not isinstance(lst, list):
        raise TernError(f"try_get() needs a list, got {_tname(lst)}")
    _need("try_get", i, int)
    return some(lst[i]) if 0 <= i < len(lst) else none()


def _option_or_result(name, v):
    from .datatypes import Variant
    if not (isinstance(v, Variant) and v.tname in ("Option", "Result")):
        raise TernError(f"{name}() needs an Option or Result, got {_tname(v)}")
    return v


def unwrap(v):
    """The Some / Ok value; fails with "unwrap() on None" / "unwrap() on Err(...)"."""
    if _option_or_result("unwrap", v).tag == 0:
        return v.args[0]
    raise TernError(f"unwrap() on {v}")


def expect(v, msg):
    """The Some / Ok value; fails with msg."""
    _option_or_result("expect", v)
    _need("expect", msg, str)
    if v.tag == 0:
        return v.args[0]
    raise TernError(msg)


def panic(msg):
    raise TernError(_need("panic", msg, str))


# ------------------------------------------------------------- everything


def env_get(name):
    return os.environ.get(_need("env", name, str), "")


def has_env(name):
    return truth(_need("has_env", name, str) in os.environ)


def do_exit(code):
    raise TernExit(_need("exit", code, int))


# on_error(f): the function called with the message of the program's first runtime error, after it is reported and
# before the program exits (tern/__main__.py runs it; compiled: tern/rt.c report)
ON_ERROR = []


def on_error(f):
    ON_ERROR[:] = [f]
    return ()


def sleep_ms(n):
    _need("sleep_ms", n, int)
    if n > 0:
        time.sleep(n / 1000)


def read_line():
    """The next line of stdin without its \\n (and a \\r before it), None at the end of the input; stdout is flushed
    first (as tern/rt_std.c does), so what the program printed is out before it waits."""
    import sys
    sys.stdout.flush()
    b = sys.stdin.buffer.readline()
    if not b:
        return none()
    if b.endswith(b"\n"):
        b = b[:-1]
    if b.endswith(b"\r"):
        b = b[:-1]
    return some(_text(b, "read_line()"))


# ---------------------------------------------------------------- TCP connections (tern/std/http.tern)
#
# A connection is a handle: the socket's file descriptor, as in tern/rt_std.c. Failures are Err(str(the OSError)):
# "[Errno N] <strerror>" or "timed out", the messages the C runtime writes.

_SOCKS = {}


def _sock_err(e):
    import socket
    if isinstance(e, (socket.timeout, TimeoutError)):
        return err("timed out")
    if isinstance(e, socket.gaierror) or e.errno is not None:
        return err(f"[Errno {e.args[0]}] {e.args[1]}" if len(e.args) >= 2 else str(e))
    return err(str(e))


def tcp_connect(host, port, timeout_ms):
    import socket
    _need("tcp_connect", host, str)
    _need("tcp_connect", port, int)
    _need("tcp_connect", timeout_ms, int)
    if not 0 <= port <= 65535:
        raise TernError(f"tcp_connect(): port {port} out of range 0..65535")
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except OSError as e:
        return _sock_err(e)
    first = None
    for family, kind, proto, _, addr in infos:
        s = None
        try:
            s = socket.socket(family, kind, proto)
            s.settimeout(timeout_ms / 1000 if timeout_ms > 0 else None)
            s.connect(addr)
        except OSError as e:
            if s is not None:
                s.close()
            first = first or e
            continue
        _SOCKS[s.fileno()] = s
        return ok(s.fileno())
    return _sock_err(first)


def _sock(h):
    import errno
    if not isinstance(h, int) or isinstance(h, bool) or h not in _SOCKS:
        return None, err(f"[Errno {errno.EBADF}] {os.strerror(errno.EBADF)}")
    return _SOCKS[h], None


def tcp_send(h, data):
    _need("tcp_send", h, int)
    buf = _byte_values("tcp_send", data)
    s, e = _sock(h)
    if e:
        return e
    try:
        s.sendall(buf)
    except OSError as x:
        return _sock_err(x)
    return ok(len(buf))


def tcp_recv(h, n):
    _need("tcp_recv", h, int)
    _need("tcp_recv", n, int)
    if n < 1:
        raise TernError(f"tcp_recv(): max {n} must be at least 1")
    s, e = _sock(h)
    if e:
        return e
    try:
        b = s.recv(min(n, 1 << 24))
    except OSError as x:
        return _sock_err(x)
    return ok(tensors.IntVector(b))


def tcp_close(h):
    _need("tcp_close", h, int)
    s = _SOCKS.pop(h, None)
    if s is not None:
        s.close()
    return ()


def list_pop(lst):
    """pop(l): removes and returns the last item."""
    if not isinstance(lst, list):
        raise TernError(f"pop() needs a list, got {_tname(lst)}")
    if not lst:
        raise TernError("pop from an empty list")
    return lst.pop()


def string_builtins(std):
    """split, join, replace, trim, starts_with, ends_with, contains, find, try_find: written in tern
    (tern/std/strings.tern); std(module, fn) gives a Python callable running the std function.
    The wrappers check the argument types (the compiler checks them statically)."""

    def bound(name, arity):
        def f(*args):
            if len(args) != arity:
                raise TernError(f"{name}() takes {arity} arguments, got {len(args)}")
            if name == "join":
                if not isinstance(args[0], list) or not all(isinstance(p, str) for p in args[0]):
                    raise TernError("join() needs a list of str")
                _need(name, args[1], str)
            else:
                for a in args:
                    _need(name, a, str)
            return std("strings", name)(*args)
        f.__name__ = name
        return f

    return {name: bound(name, arity) for name, arity in (
        ("split", 2), ("join", 2), ("replace", 3), ("trim", 1), ("starts_with", 2), ("ends_with", 2),
        ("contains", 2), ("find", 2), ("try_find", 2))}


def builtins(argv=(), std=None):
    """The stdlib builtins for one interpreter; argv: the program's arguments (without the file);
    std: see string_builtins."""
    rng = Rng()  # also reachable as builtins()["rand_seed"].__self__ (the task scheduler switches rng.st)
    argv = list(argv)

    def s1(name, f):  # str -> x
        return lambda s: f(_need(name, s, str))

    return {
        # program arguments and environment
        "args": lambda: list(argv),
        "env": env_get,  # "" if unset; get_env (the prelude) gives an Option[str]
        "has_env": has_env,
        "on_error": on_error,
        "exit": do_exit,
        "pop": list_pop,
        # strings
        "str": show,  # the text print writes
        "format": fmt,
        "substr": substr,
        **string_builtins(std),  # split, join, replace, trim, ... (tern/std/strings.tern)
        "parse_int": parse_int, "parse_float": parse_float,
        "try_parse_int": try_parse_int, "try_parse_float": try_parse_float,
        "chr": to_chr, "ord": to_ord,
        # files
        "read_file": read_file,
        "write_file": lambda p, s: _write(p, s, "wb", "write_file"),
        "append_file": lambda p, s: _write(p, s, "ab", "append_file"),
        "read_lines": read_lines,
        "file_exists": s1("file_exists", lambda p: truth(os.path.exists(p))),
        "read_bytes": read_bytes, "write_bytes": write_bytes,
        "file_size": file_size, "read_bytes_at": read_bytes_at, "append_bytes": append_bytes,
        "bytes_str": bytes_str, "str_bytes": str_bytes,
        "try_read_file": try_read_file, "try_read_lines": try_read_lines, "try_read_bytes": try_read_bytes,
        # recoverable errors (Option / Result, docs/LANGUAGE.md section 19)
        "try_get": try_get, "unwrap": unwrap, "expect": expect, "panic": panic,
        # float math
        **{n: _float1(n) for n in ("sqrt", "exp", "log", "sin", "cos", "tan")},
        **{n: _float2(n) for n in ("atan2", "pow")},
        "floor": _rounding("floor", math.floor), "ceil": _rounding("ceil", math.ceil),
        "round": _rounding("round", round),  # ties to even
        "abs": num_abs, "min": _minmax("min"), "max": _minmax("max"),
        "PI": math.pi, "E": math.e,
        # random numbers
        "rand_seed": rng.seed, "rand_int": rng.int, "rand_float": rng.float, "shuffle": rng.shuffle,
        "secure_int": secure_int, "secure_bytes": secure_bytes,
        # time
        "now_unix": lambda: int(time.time()),
        "sleep_ms": sleep_ms,
        # stdin by lines, TCP connections (tern/std/http.tern)
        "read_line": read_line,
        "tcp_connect": tcp_connect, "tcp_send": tcp_send, "tcp_recv": tcp_recv, "tcp_close": tcp_close,
    }


__all__ = ["TernExit", "builtins", "str_len", "str_index", "str_binary", "FALSE", "TRUE", "wrap"]
