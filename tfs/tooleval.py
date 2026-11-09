"""One evaluation set and one scorer for tool use (docs/tools_unified.md).

Both tool lines (the compiled tools of tfs/tools.py with the echo, and the CALL / signed-provider line) are measured
by this module: held-out cases drawn by family from the same generators with a seed, every operand excluded from the
training sets (`exclude`: the operand pairs and lists of every SFT set), chains included (the #356 class: sort the
list, add the two smallest, multiply by the factor), and one scorer that classifies every reply the same way:

    call_exact   the model's calls (kind and tokens, in order) are the case's
    answer_ok    the reply's final value (the echoed span, else the last number / list in the text) is the case's
    forced_ok    every forced position was the composite spec's token (the tools are never wrong; checked anyway)
    echo_class   for a wrong answer: tfs/echo.py `classify` (no_result, none, wrong_span, tool_input)

Rates come with Wilson 95% intervals (`wilson`), so two checkpoints are compared by intervals, not by a point.

A case is the question as a template over its numbers (rendered as text for a tokenizer with digits, or through a
number encoder for the toy's word-level tokenizer), the expected calls in the toolset's own token layouts, the
expected final value and the exclusion keys of its operands. `teacher_reply` writes the ideal reply in the unified
format (the calls, the forced responses, the restatement through the echo): the SFT drivers' target and the scorer's
reference are the same function.

    uv run python -m tfs.tooleval score STEP --n 300 --seed 7 [--exclude keys.json] [--json out.json]
    uv run python -m tfs.tooleval data --step MERGED --tokenizer T --out DIR [--bind]     # SFT data (the teacher)
    uv run python -m tfs.tooleval tokenizer OUT.json                                      # the toy tokenizer
"""

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import calc as C
from . import sort as SO
from . import tools as TL

I64 = np.int64
FAMILIES = ("calc.add", "calc.sub", "calc.mul", "calc.div",
            "sort.sort", "sort.desc", "sort.min", "sort.max", "sort.rev", "sort.uniq", "sort.kth", "sort.count",
            "chain.calc_calc", "chain.sort_add_mul", "chain.sort_min_calc")
SYMBOL = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
INTENT = {"sort": "Sort ascending", "desc": "Sort descending", "uniq": "List distinct values in ascending order from",
          "rev": "Reverse", "min": "Find the minimum of", "max": "Find the maximum of"}


@dataclass
class Case:
    id: str
    family: str
    template: str                  # the question; {name} placeholders for the numbers
    nums: dict                     # name -> int | list[int]
    calls: list                    # [(kind, call tokens)]: the expected calls in the toolset's layouts, in order
    answer: object                 # the expected final value: int, list[int], or None (a tool error)
    keys: tuple = ()               # exclusion keys: ("pair", (lo, hi)), ("list", sorted tuple)
    steps: list = field(default_factory=list)      # per call: the value it computes (for the drivers)
    skeletons: list = field(default_factory=list)  # the calls with references (tfs/bind.py), when the toolset binds

    def text(self):
        return self.template.format(**{k: _fmt(v) for k, v in self.nums.items()})


def _fmt(v):
    return "[" + ", ".join(str(x) for x in v) + "]" if isinstance(v, list) else str(v)


def pair(a, b):
    return ("pair", tuple(sorted((int(a), int(b)))))


def lst(xs):
    return ("list", tuple(sorted(int(x) for x in xs)))


def keys_json(path):
    """Exclusion keys from a JSON file: {"pairs": [[a, b], ...], "lists": [[...], ...]}."""
    d = json.loads(Path(path).read_text())
    return {pair(*p) for p in d.get("pairs", ())} | {lst(x) for x in d.get("lists", ())}


# ---- the generators ------------------------------------------------------------------------------------------------

def _calc_value(op, a, b):
    return C.OPS[op](a, b)


def _bl(ts):
    b = ts.get("bind")
    return b.lay if b is not None else None


def _opt(lay, op):
    return {v: k for k, v in lay.ops.items()}[op]


def gen_calc(ts, rng, op, nd=4):
    lay = ts.get("calc").lay
    a, b = C.operand(rng, int(rng.integers(1, nd + 1))), C.operand(rng, int(rng.integers(1, nd + 1)))
    if op == "div":
        b = max(b % 1000, 1)
        if rng.random() < 0.8:
            a = b * int(rng.integers(0, 10 ** int(rng.integers(1, 4))))
    v = _calc_value(op, a, b)
    bl = _bl(ts)
    sk = [[bl.BIND, lay.CALC, bl.U[0], _opt(lay, op), bl.U[1], lay.EQ]] if bl else []
    return Case("", "calc." + op, "What is {a} " + SYMBOL[op] + " {b} as an exact integer result?", dict(a=a, b=b),
                [("calc", lay.call(a, op, b))], v, (pair(a, b),), [v], sk)


def gen_sort(ts, rng, op, nmax=5, vmax=999):
    lay = ts.get("sort").lay
    xs = [int(x) for x in rng.integers(0, vmax + 1, int(rng.integers(2, nmax + 1)))]
    if rng.random() < 0.3:
        xs[-1] = xs[0]
    arg = None
    if op == "kth":
        arg = int(rng.integers(1, len(xs) + 1))
        q = "Find the {k}-th largest value, counting repeats, in {xs}."
    elif op == "count":
        arg = xs[int(rng.integers(len(xs)))] if rng.random() < 0.7 else int(rng.integers(0, vmax + 1))
        q = "Count occurrences of {k} in {xs}."
    else:
        q = INTENT[op] + " {xs}."
    v = SO.result(op, xs, arg)
    nums = dict(xs=xs) if arg is None else dict(xs=xs, k=arg)
    bl = _bl(ts)
    sk = [] if not bl else [[bl.BIND, lay.opid[op], bl.ALL, lay.GO]] if arg is None else \
        [[bl.BIND, lay.opid[op], bl.TAIL, lay.ARG, bl.U[0], lay.GO]]
    return Case("", "sort." + op, q, nums, [("sort", lay.call(op, xs, arg))], v, (lst(xs),), [v], sk)


def gen_chain_calc_calc(ts, rng, nd=3):
    lay = ts.get("calc").lay
    while True:
        op1, op2 = (("add", "sub", "mul")[int(rng.integers(3))] for _ in range(2))
        a, b, c = (C.operand(rng, int(rng.integers(1, nd + 1))) for _ in range(3))
        r = _calc_value(op1, a, b)
        if r is not None and 0 <= r < 10 ** C.ND:
            break
    v = _calc_value(op2, r, c)
    q = "First calculate {a} " + SYMBOL[op1] + " {b}; then calculate that result " + SYMBOL[op2] + " {c}."
    bl = _bl(ts)
    sk = [[bl.BIND, lay.CALC, bl.U[0], _opt(lay, op1), bl.U[1], lay.EQ],
          [bl.BIND, lay.CALC, bl.R[0], _opt(lay, op2), bl.U[2], lay.EQ]] if bl else []
    return Case("", "chain.calc_calc", q, dict(a=a, b=b, c=c),
                [("calc", lay.call(a, op1, b)), ("calc", lay.call(r, op2, c))], v, (pair(a, b), pair(r, c)), [r, v], sk)


def gen_chain_sort_add_mul(ts, rng, nmax=5, vmax=999):
    """The #356 class: sort the list, add the two smallest, multiply the sum by the factor (the factor is the last
    number of the question, so its index varies with the list's length)."""
    so, ca = ts.get("sort").lay, ts.get("calc").lay
    n = int(rng.integers(2, nmax + 1))
    xs = [int(x) for x in rng.integers(0, vmax + 1, n)]
    f = int(rng.integers(2, 32))
    s = sorted(xs)
    total = s[0] + s[1]
    v = total * f
    q = "Sort the list {xs}, add the two smallest values, then multiply that sum by {f}."
    bl = _bl(ts)
    sk = [[bl.BIND, so.opid["sort"], bl.INIT, so.GO], [bl.BIND, ca.CALC, bl.R[0], ca.ADD, bl.R[1], ca.EQ],
          [bl.BIND, ca.CALC, bl.R[0], ca.MUL, bl.LAST, ca.EQ]] if bl else []
    return Case("", "chain.sort_add_mul", q, dict(xs=xs, f=f),
                [("sort", so.call("sort", xs)), ("calc", ca.call(s[0], "add", s[1])), ("calc", ca.call(total, "mul", f))],
                v, (lst(xs), pair(s[0], s[1]), pair(total, f)), [s, total, v], sk)


def gen_chain_sort_min_calc(ts, rng, nmax=5, vmax=999):
    so, ca = ts.get("sort").lay, ts.get("calc").lay
    op = ("min", "max")[int(rng.integers(2))]
    op2 = ("add", "mul", "sub")[int(rng.integers(3))]
    xs = [int(x) for x in rng.integers(0, vmax + 1, int(rng.integers(2, nmax + 1)))]
    c = int(rng.integers(1, 100))
    r = SO.result(op, xs, None)[0]
    v = _calc_value(op2, r, c)
    q = ("Find the minimum of" if op == "min" else "Find the maximum of") + " {xs}, then calculate it " + SYMBOL[op2] + " {c}."
    bl = _bl(ts)
    sk = [[bl.BIND, so.opid[op], bl.INIT, so.GO], [bl.BIND, ca.CALC, bl.R[0], _opt(ca, op2), bl.LAST, ca.EQ]] if bl else []
    return Case("", "chain.sort_min_calc", q, dict(xs=xs, c=c),
                [("sort", so.call(op, xs)), ("calc", ca.call(r, op2, c))], v, (lst(xs), pair(r, c)), [[r], v], sk)


def generate(ts, rng, family, **kw):
    kind, _, op = family.partition(".")
    if kind == "calc":
        return gen_calc(ts, rng, op, kw.get("nd", 4))
    if kind == "sort":
        return gen_sort(ts, rng, op, kw.get("nmax", 5), kw.get("vmax", 999))
    if family == "chain.calc_calc":
        return gen_chain_calc_calc(ts, rng, kw.get("nd", 3))
    if family == "chain.sort_add_mul":
        return gen_chain_sort_add_mul(ts, rng, kw.get("nmax", 5), kw.get("vmax", 999))
    if family == "chain.sort_min_calc":
        return gen_chain_sort_min_calc(ts, rng, kw.get("nmax", 5), kw.get("vmax", 999))
    raise ValueError(f"unknown family {family}")


def available(ts, families=FAMILIES):
    """The families the toolset supports (calc for calc.* and the chains, sort for sort.* and the sort chains)."""
    have = {t.kind for t in ts.tools}
    out = []
    for f in families:
        need = {"calc"} if f.startswith("calc.") else {"sort"} if f.startswith("sort.") else \
            {"calc"} if f == "chain.calc_calc" else {"calc", "sort"}
        if need <= have:
            out.append(f)
    return out


def heldout(ts, n, seed, exclude=frozenset(), families=None, **kw):
    """n cases, round-robin over the families, with a seed; no case uses an operand pair or list in `exclude` (the
    training sets' keys) or in an earlier case of this set (every case's operands are fresh)."""
    families = list(families or available(ts))
    rng = np.random.default_rng(seed)
    used = set(exclude)
    out = []
    tries = 0
    while len(out) < n:
        fam = families[len(out) % len(families)]
        c = generate(ts, rng, fam, **kw)
        tries += 1
        if tries > 1000 * n:
            raise ValueError("the exclusions leave too few fresh operands")
        if any(k in used for k in c.keys):
            continue
        used |= set(c.keys)
        c.id = f"{fam}-{len(out):04d}"
        out.append(c)
    return out


def keys_of(cases):
    return {k for c in cases for k in c.keys}


# ---- rendering, the teacher's reply --------------------------------------------------------------------------------

def segments(template, nums):
    """[("text", s) | ("num", int) | ("list", [ints])] of a template, for a tokenizer without digits (the toy)."""
    out = []
    for i, part in enumerate(re.split(r"(\{[a-z]+\})", template)):
        if i % 2 == 0:
            if part:
                out.append(("text", part))
        else:
            v = nums[part[1:-1]]
            out.append(("list", v) if isinstance(v, list) else ("num", v))
    return out


def prompt(case, tm, enc, num=None):
    """The chat prompt: [BOS, <|user|>, the question, <|end|>, <|assistant|>]. num: a function of an int or a list
    returning ids (the toy: the tools' own digit tokens); None: the question is one text (a tokenizer with digits)."""
    if num is None:
        q = enc(" " + case.text())
    else:
        q = []
        for kind, v in segments(case.template, case.nums):
            q += enc(" " + v.strip()) if kind == "text" else num(v)
    return [0, tm["user"], *q, tm["end"], tm["assistant"]]


def specs_of(ts):
    """The toolset's specs, in priority order, for the tools that have a Python spec (the canonical filesystem of a
    native package has none: its bytes are replayed by the ABI2 session, not by tfs/ref.py)."""
    out = []
    for t in ts.tools:
        try:
            out.append(t.spec())
        except ValueError:
            continue
    return out


def drain(specs, toks, x, out):
    """Feed x then every forced token into the specs; append them to out (x written, the rest forced)."""
    out.append((x, True))
    toks.append(x)
    nxt = next((g for g in [s.feed(x) for s in specs] if g is not None), None)
    while nxt is not None:
        out.append((nxt, False))
        toks.append(nxt)
        nxt = next((g for g in [s.feed(nxt) for s in specs] if g is not None), None)


def teacher_reply(case, ts, prompt_ids, enc, tm, text=" The result is", calls=None, bind=False):
    """The ideal reply in the unified format: the calls (written) with their forced responses, then the restatement
    through the echo (`text` <|result|> [span <|result_end|>] .) when the toolset has it, else the literal value;
    returns (reply ids, mask: 1 on the written tokens). calls: the call token lists to write (default: the case's);
    bind: write the case's skeletons (references, tfs/bind.py) instead, the net forces the calls."""
    specs = specs_of(ts)
    toks = []
    out = []
    for x in prompt_ids:
        drain(specs, toks, x, out)
    reply = []
    if bind:
        assert case.skeletons, "bind: the toolset has no bind tool, or the family has no skeletons"
        calls = [("bind", sk) for sk in case.skeletons]
    for kind, call in (calls if calls is not None else case.calls):
        for x in call:
            drain(specs, toks, x, reply)
    el = ts.get("echo")
    if case.answer is None:
        for x in enc(" The tool reports an error."):
            drain(specs, toks, x, reply)
    elif el is not None:
        for x in enc(text) + [el.lay.RES]:
            drain(specs, toks, x, reply)
        for x in enc(" ."):
            drain(specs, toks, x, reply)
    else:
        for x in enc(text + " " + _fmt(case.answer) + " ."):
            drain(specs, toks, x, reply)
    drain(specs, toks, tm["end"], reply)
    return [t for t, _ in reply], [int(w) for _, w in reply]


# ---- reading a reply -----------------------------------------------------------------------------------------------

def blocks_of(ts):
    """token id -> kind for every tool token (forcing tools with tokens)."""
    out = {}
    for t in ts.tools:
        if TL.mode(t) == "force" and t.S:
            for x in range(t.lo, t.lo + t.S):
                out[x] = t.kind
    return out


def syntax(ts):
    """kind -> (openers, closers) of the tools with a call syntax (tfs/bind.py's destinations)."""
    from . import bind as BD
    return {d["kind"]: (set(d["openers"]), set(d["closers"])) for d in BD.destinations(ts)}


def calls_of(ts, reply, written):
    """The calls a reply made, as (kind, tokens), in order. For a tool with a call syntax (calc, sort, ...): every
    closer a forced token follows (the tool answered), back to the tool's latest opener; a bound call counts as what
    the net forced (its skeleton, whose closer the bind tool answers, does not). For the other tools: each maximal
    run of written tokens starting with a tool token and ending before a forced token."""
    blk = blocks_of(ts)
    syn = syntax(ts)
    bind = ts.get("bind")
    bl = set(range(bind.lo, bind.lo + bind.S)) if bind is not None else set()
    out = []
    n = len(reply)
    for p, t in enumerate(reply):
        kind = blk.get(t)
        if kind is None or kind not in syn:
            continue
        openers, closers = syn[kind]
        if t in closers and p + 1 < n and not written[p + 1] and reply[p + 1] not in bl:
            o = next((j for j in range(p, -1, -1) if reply[j] in openers), None)
            if o is not None:
                out.append((p, kind, list(reply[o:p + 1])))
    cur = None
    for p, (t, w) in enumerate(zip(reply, written)):
        if cur is not None:
            if w:
                cur[2].append(t)
                continue
            out.append(tuple(cur))
            cur = None
        if w and t in blk and blk[t] not in syn and blk[t] not in ("echo", "bind"):
            cur = [p, blk[t], [t]]
    return [(k, c) for _, k, c in sorted(out, key=lambda x: x[0])]


def chars_of(ts, tok=None):
    """token id -> the character it stands for in a number: a digit, '-' or ','; base tokens through the tokenizer."""
    ch = {}
    for t in ts.tools:
        lay = t.lay
        for ds in (getattr(lay, "own", None), getattr(lay, "digits", None)):
            if ds:
                for v, x in enumerate(ds):
                    ch[int(x)] = str(v)
        if hasattr(lay, "MINUS"):
            ch[int(lay.MINUS)] = "-"
        if getattr(lay, "minus", None) is not None:
            ch[int(lay.minus)] = "-"
        if hasattr(lay, "SEP"):
            ch[int(lay.SEP)] = ","

    def f(x):
        if x in ch:
            return ch[x]
        if x < ts.v0 and tok is not None:
            return tok.decode([int(x)])
        return " "
    return f


def parse_value(text, want_list):
    nums = [int(m) for m in re.findall(r"-?\d+", text)]
    if not nums:
        return None
    if want_list:
        m = re.search(r"(-?\d+(?:\s*,\s*-?\d+)*)\s*\]?\s*\.?\s*$", text)
        return [int(x) for x in re.findall(r"-?\d+", m.group(1))] if m else nums
    return nums[-1]


def answer_of(ts, reply, written, want_list=False, tok=None):
    """The reply's final value: the last echoed span (<|result|> .. <|result_end|>) when the toolset has the echo and
    one is complete, else the number / list read from the reply's text after the last tool response."""
    ch = chars_of(ts, tok)
    el = ts.get("echo")
    if el is not None and el.lay.RES in reply:
        r = len(reply) - 1 - reply[::-1].index(el.lay.RES)
        if r + 1 < len(reply) and reply[r + 1] != el.lay.NONE and el.lay.END in reply[r:]:
            span = reply[r + 1:reply.index(el.lay.END, r)]
            return parse_value("".join(ch(x) for x in span), want_list)
    last = max((i for i, w in enumerate(written) if not w), default=-1)      # after the last forced token
    return parse_value("".join(ch(x) for x in reply[last + 1:]), want_list)


def why_wrong(ts, reply, call_exact):
    """Why a wrong answer is wrong, in tfs/echo.py `classify`'s terms: tool_input (the calls were not the case's, so
    the tools answered another question), no_result (no <|result|>: the model retyped or said something else), none
    (<|result|> where no span was), wrong_span (an echo of another span, or an unreadable restatement); retyped for a
    toolset without the echo."""
    if not call_exact:
        return "tool_input"
    el = ts.get("echo")
    if el is None:
        return "retyped"
    if el.lay.RES not in reply:
        return "no_result"
    r = len(reply) - 1 - reply[::-1].index(el.lay.RES)
    if r + 1 < len(reply) and reply[r + 1] == el.lay.NONE:
        return "none"
    return "wrong_span"


# ---- the scorer ----------------------------------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    """(rate, lo, hi): the Wilson 95% interval of k successes in n."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, m - h), min(1.0, m + h))


def score(cases, run, ts, tm, enc, num=None, max_new=256, tok=None, prompt_fn=None):
    """run(prompt_ids, max_new) -> (reply ids, written flags, stats) with stats {"forced", "forced_ok", "silent",
    "silent_exact"} (0 where the runner cannot measure them). prompt_fn(case) -> ids replaces `prompt` (the real
    tokenizer's chat renderer). Returns {"summary", "families", "rows"}."""
    rows = []
    for c in cases:
        p = prompt_fn(c) if prompt_fn is not None else prompt(c, tm, enc, num)
        reply, written, st = run(p, max_new)
        calls = calls_of(ts, reply, written)
        call_exact = calls == [(k, list(t)) for k, t in c.calls]
        want_list = isinstance(c.answer, list)
        got = answer_of(ts, reply, written, want_list, tok)
        answer_ok = got == c.answer                    # (a tool error: the reply claims no value)
        why = None if answer_ok else why_wrong(ts, reply, call_exact)
        rows.append(dict(id=c.id, family=c.family, call_exact=call_exact, answer_ok=answer_ok, got=got,
                         want=c.answer, why=why, forced=st.get("forced", 0), forced_ok=st.get("forced_ok", 0),
                         silent=st.get("silent", 0), silent_exact=st.get("silent_exact", 0), reply=list(reply)))
    return dict(summary=summarize(rows), families=by_family(rows), rows=rows)


def summarize(rows):
    n = len(rows)
    ce, ao = sum(r["call_exact"] for r in rows), sum(r["answer_ok"] for r in rows)
    both = sum(r["call_exact"] and r["answer_ok"] for r in rows)
    forced, fok = sum(r["forced"] for r in rows), sum(r["forced_ok"] for r in rows)
    sil, sok = sum(r["silent"] for r in rows), sum(r["silent_exact"] for r in rows)
    why = {}
    for r in rows:
        if r["why"] is not None:
            why[r["why"]] = why.get(r["why"], 0) + 1
    return dict(n=n, call_exact=wilson(ce, n), answer_ok=wilson(ao, n), both=wilson(both, n),
                counts=dict(call_exact=ce, answer_ok=ao, both=both),
                forced_exact=(fok / forced if forced else None), forced=forced,
                silent_exact=(sok / sil if sil else None), errors=why)


def by_family(rows):
    fams = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r)
    return {f: summarize(rs) for f, rs in sorted(fams.items())}


def table(result, title=""):
    """A markdown table of the summary and the per-family rates with their intervals."""
    def pct(w):
        p, lo, hi = w
        return f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    s = result["summary"]
    lines = [f"| {title or 'set'} | n | call exact | answer right | both |", "|---|---|---|---|---|",
             f"| all | {s['n']} | {pct(s['call_exact'])} | {pct(s['answer_ok'])} | {pct(s['both'])} |"]
    for f, r in result["families"].items():
        lines.append(f"| {f} | {r['n']} | {pct(r['call_exact'])} | {pct(r['answer_ok'])} | {pct(r['both'])} |")
    fe = s["forced_exact"]
    lines.append(f"\nforced tokens = spec: {fe if fe is None else f'{100 * fe:.1f}%'} ({s['forced']}); "
                 f"errors: {s['errors']}")
    return "\n".join(lines)


# ---- runners -------------------------------------------------------------------------------------------------------

class RefRunner:
    """Greedy decoding with the tool nets through tfs/model.py's reference decoder (toy checkpoints)."""

    def __init__(self, step, tmax=2048, use_tools=True):
        from tern import intref as R
        from .model import ToolModel
        self.R = R
        self.m = ToolModel(step)
        self.ts = self.m.tools
        self.tmax, self.use_tools = tmax, use_tools

    def __call__(self, prompt_ids, max_new):
        d = self.m.decoder(tmax=self.tmax)
        specs = [t.spec() for t in self.ts.tools]
        res = self.ts.M == -1
        st = dict(forced=0, forced_ok=0, silent=0, silent_exact=0)
        lg = None

        def feed(x):
            nonlocal lg
            got = [s.feed(x) for s in specs]
            lg = d.step(x)
            if self.use_tools and not any(f for _, f in d.outs.values()):
                base = d.last[0]
                st["silent"] += 1
                st["silent_exact"] += int(np.array_equal(lg[~res], base[~res]) and
                                          np.array_equal(lg[res], self.R.sat(base[res] - TL.B * self.ts.nb, 32)))
            return next((g for g in got if g is not None), None)

        nxt = None
        for x in prompt_ids:
            nxt = feed(x)
        reply, written = [], []
        end = prompt_ids[-2]                       # <|end|> (the prompt ends <|end|> <|assistant|>)
        while len(reply) < max_new:
            t = int(np.argmax(lg if self.use_tools else d.last[0]))
            if nxt is not None and self.use_tools:
                st["forced"] += 1
                st["forced_ok"] += int(t == nxt)
            reply.append(t)
            written.append(nxt is None or not self.use_tools)
            nxt = feed(t)
            if t == end:
                break
        return reply, written, st


# ---- the toy: a tokenizer over the question words, SFT data ----------------------------------------------------------

def normalize(s):
    """The toy's text: lower case, punctuation as separate words."""
    return " ".join(re.sub(r"([^\w\s])", r" \1 ", s.lower()).split())


def question_words():
    """Every word of every family's questions (normalized), the teacher's restatement and the toy chat."""
    from . import sft
    out = set()
    for f in FAMILIES:
        kind, _, op = f.partition(".")
        texts = []
        if kind == "calc":
            texts.append("What is {a} " + SYMBOL[op] + " {b} as an exact integer result?")
        elif kind == "sort":
            texts += ["Find the {k}-th largest value, counting repeats, in {xs}.", "Count occurrences of {k} in {xs}."]
            texts += [v + " {xs}." for v in INTENT.values()]
        else:
            texts += ["First calculate {a} + {b}; then calculate that result * {c}.",
                      "Sort the list {xs}, add the two smallest values, then multiply that sum by {f}.",
                      "Find the minimum of {xs}, then calculate it + {c}.", "Find the maximum of {xs}, then calculate it - {c}."]
        for t in texts:
            for part in re.split(r"\{[a-z]+\}", t):
                out.update(normalize(part).split())
    out.update(SYMBOL.values())
    out.update(normalize("The result is . The tool reports an error .").split())
    for a, b in sft.CHAT:
        out.update(a.split() + b.split())
    return sorted(out)


def toy_tokenizer(path, pad_to=256):
    """A word-level tokenizer.json for the toy: the chat markers (ids 0..4, tfs/toy.py's), the question words,
    [UNK], padded to pad_to ids; numbers are written in the tools' digit tokens (`toy_num`)."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from .toy import SPECIAL
    vocab = {t: i for i, t in enumerate(SPECIAL)}
    for w in question_words() + ["[UNK]"]:
        vocab.setdefault(w, len(vocab))
    while len(vocab) < pad_to:
        vocab[f"[unused{len(vocab)}]"] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.decoder = decoders.WordPiece(prefix="##", cleanup=False)
    tk.add_special_tokens([AddedToken(t, special=True) for t in SPECIAL])
    tk.save(str(path))
    return len(vocab)


def toy_num(ts):
    """The toy's number encoder: an int in the calculator's digits, a list in the list tool's (with its separator)."""
    ca = ts.get("calc").lay if ts.get("calc") else None
    so = ts.get("sort").lay if ts.get("sort") else None

    def num(v):
        if isinstance(v, list):
            return so.call("sort", v)[1:-1] if so else [x for n in v for x in ca.number(n)]
        return (ca or so).number(v)
    return num


def toy_enc(tok):
    return lambda s: tok.encode(normalize(s), add_special_tokens=False).ids


def is_toy(tok):
    return tok.token_to_id("0") is None and tok.token_to_id("1") is None


def session(ts, rng, tm, enc, num, families, bind, echo_text=" The result is", chat=0.15, prompt_fn=None, **kw):
    """One SFT session: 1..3 turns, each a tool question (the teacher's reply: calls or skeletons, forced
    responses, the restatement) or small talk; returns (ids, mask, cases)."""
    from . import sft
    ids, mask, cases = [0], [0], []
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < chat:
            q, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            u = [tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]
            r = enc(" " + a) + [tm["end"]]
            ids += u + r
            mask += [0] * len(u) + [1] * len(r)
            continue
        fam = families[int(rng.integers(len(families)))]
        c = generate(ts, rng, fam, **kw)
        p = prompt_fn(c)[1:] if prompt_fn is not None else prompt(c, tm, enc, num)[1:]     # (one BOS per session)
        r, m = teacher_reply(c, ts, [*ids, *p], enc, tm, echo_text, bind=bind)
        ids += p + r
        mask += [0] * len(p) + m
        cases.append(c)
    return ids, mask, cases


def write_data(ts, tokenizer_path, out, sessions, valid, seed=0, bind=False, families=None, prompt_fn=None, **kw):
    """SFT data for a toolset: train / valid token files with loss masks (1 on the written tokens), the tokenizer,
    meta.json, and keys.json (every case's operand keys: the exclusions for a held-out evaluation)."""
    from tokenizers import Tokenizer
    from . import data as DATA
    from . import sft
    tok = Tokenizer.from_file(str(tokenizer_path))
    tm = sft.template(tok)
    toy = is_toy(tok)
    enc = toy_enc(tok) if toy else (lambda s: tok.encode(s, add_special_tokens=False).ids)
    num = toy_num(ts) if toy else None
    families = list(families or available(ts))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    keys, stats = set(), {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m, cases = session(ts, rng, tm, enc, num, families, bind, prompt_fn=prompt_fn, **kw)
            ids += a
            mask += m
            keys |= keys_of(cases)
        DATA.write_tokens(out / f"{split}.bin", ids)
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    import shutil
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "keys.json").write_text(json.dumps({"pairs": sorted(k for t, k in keys if t == "pair"),
                                                "lists": sorted(k for t, k in keys if t == "list")}))
    DATA.write_meta(out, {"kind": "tooleval-sft", "bind": bind, "families": families, **stats})
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score", help="score a toy checkpoint on held-out cases (the reference decoder)")
    sc.add_argument("step")
    sc.add_argument("--n", type=int, default=300)
    sc.add_argument("--seed", type=int, default=7)
    sc.add_argument("--exclude", help="keys.json of the training sets (operand pairs and lists)")
    sc.add_argument("--families", help="comma-separated subset of " + ",".join(FAMILIES))
    sc.add_argument("--no-tools", action="store_true")
    sc.add_argument("--max-new", type=int, default=256)
    sc.add_argument("--json")
    dt = sub.add_parser("data", help="SFT data from the generators (the teacher's replies)")
    dt.add_argument("--step", required=True, help="a merged step (its toolset)")
    dt.add_argument("--tokenizer", required=True)
    dt.add_argument("--out", required=True)
    dt.add_argument("--sessions", type=int, default=12000)
    dt.add_argument("--valid", type=int, default=300)
    dt.add_argument("--seed", type=int, default=0)
    dt.add_argument("--bind", action="store_true", help="skeletons with references instead of literal operands")
    dt.add_argument("--families")
    tk = sub.add_parser("tokenizer", help="the toy's word-level tokenizer")
    tk.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "tokenizer":
        print(toy_tokenizer(a.out), "tokens")
        return
    from tokenizers import Tokenizer
    from . import sft
    fams = a.families.split(",") if a.families else None
    if a.cmd == "data":
        ts = TL.Toolset.load(a.step)
        print(json.dumps(write_data(ts, a.tokenizer, a.out, a.sessions, a.valid, a.seed, a.bind, fams)))
        return
    step = Path(a.step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok = Tokenizer.from_file(str(tj))
    run = RefRunner(step, use_tools=not a.no_tools)
    ts = run.ts
    tm = sft.template(tok)
    exclude = keys_json(a.exclude) if a.exclude else frozenset()
    cases = heldout(ts, a.n, a.seed, exclude, fams)
    toy = is_toy(tok)
    enc = toy_enc(tok) if toy else (lambda s: tok.encode(s, add_special_tokens=False).ids)
    res = score(cases, run, ts, tm, enc, toy_num(ts) if toy else None, max_new=a.max_new, tok=tok)
    print(table(res, step.name))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
