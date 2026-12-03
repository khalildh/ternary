"""Verified task graphs over the toolset, paraphrased, compiled to bind skeletons (docs/tools_unified.md "M5").

A **graph** is a list of nodes n1 .. nL, each a stated number (`lit`: no call) or a tool call: a skill and an
operation (calc, sort, big, vm, or `ask`, a sub-question that is itself a graph) with arguments that are constants
(numbers the question states), lists of them, or **references** to earlier nodes: number k of node j's result, or the
previous node's whole result list. A graph is kept only if every node has a well-defined, in-range result by the
Python oracles (tfs/calc.py OPS, tfs/sort.py result, exact integer arithmetic for the bignum, the program meanings of
tfs/vm.py PROGRAMS), and its training document is **verified**: the result spans the toolset's specs force (which the
tests hold equal to the compiled nets) are read back and must equal the oracle's values, node by node. The **shape**
of a graph is its node sequence with the data flow (which earlier node each argument reads, relative), without the
constants: `shape()`, hashed; whole shapes are held out at every length (`split_of`), with whole synonym sets, frames,
connectives and a list format (tfs/paraphrase_table.json "holdout"), and fresh operands (the keys of the data).

A **rendering** writes the graph as a question in one of tens of phrasings per graph: per node a phrase from the
table (imperative or noun phrase, an accepted paraphrase that keeps its operand order), a list in a list format,
references as "that" / "the result of the second step" / "the third number of the first step" (ordinals as words, so
no digit of a reference looks like an operand), the steps joined by frames and connectives, a lone calculator node
also as a word problem; and no-tool questions (a stated number asked back) and partial-tool ones (stated numbers that
later calls read). An **ask node** (docs/tfs_ask.md) is a sub-question the model asks itself: the caller writes
`<|ask1|> QUESTION <|ask_end|>`; the sub-conversation is a separate training document at depth 1 (`<|ask_ctx1|>`
after BOS) whose reply ends with a literal `Answer: N .` in the base digits (the copy quotes every other tool's token,
so the echoed tool digits are unreadable in the caller); the copied answer is a result span like any tool's, and
later nodes reference its numbers. At evaluation the sub-answer is the model's own (tfs/tooleval_native.py
ServeRunner runs the sub-conversation), so a wrong sub-answer makes the final answer wrong and `tool_input` names it.

The **teacher** compiles a graph to bind skeletons from the data flow: a constant -> `<|arg_k|>`, the k-th digit run
of the question (a stated number, a list element, a number inside an ask's sub-question all count); number k of node
j -> `<|arg_c{j'}_{k}|>` with j' the node's result span (every call makes one; stated numbers make none); the previous
list -> `<|arg_rall|>`; a list that is exactly the question's numbers, all but the last, or all but the first ->
`<|arg_all|>` / `<|arg_init|>` / `<|arg_tail|>` (or element-wise); a vm program is written as is (single-digit
operands). Then the restatement through the echo. `document()` gives a conversation's (ids, mask) and the ask nodes'
sub-conversations; `write()` the training / validation files; `eval_cases()` the held-out evaluation set, scored by
`score()` with per-family and per-length Wilson intervals (`report()`).

    uv run python -m tfs.graphs data --step STEP --out DIR [--train 16000 --valid 400 --seed 20261110]
    uv run python -m tfs.graphs eval --step STEP --out cases.json [--n 1200 --seed 31 --exclude DIR/keys.json]
    uv run python -m tfs.graphs show --step STEP [--n 5 --seed 1]        # sample questions and their skeletons
"""

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import calc as C
from . import sort as SO
from . import tooleval as TE

TABLE = json.loads((ROOT / "tfs" / "paraphrase_table.json").read_text())
ORD = TABLE["nouns"]["ordinal"]["accepted"]
CARD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen"]
LMAX = 10                     # calls per training graph
LOOD = 12                     # the out-of-distribution length probe's longest graph
HOLD_SHAPES = 0.15            # the share of shapes held out (by hash)
SKILLS = ("calc", "sort", "big", "vm")                   # the tools of the training data
ALL_SKILLS = SKILLS + ("ask",)                             # with the self-call (docs/tfs_ask.md): on hold, --skills
LENGTH_W = [20, 15, 10, 8, 8, 8, 8, 8, 8, 8]              # chain lengths 1..10 (M5b: the short ones weighted up:
#                                                            M5's first error was at step 1-2 at every length)
P_ERR = 0.15                  # M5b: per bind call, a wrong skeleton first (-> <|bind_err|>, mask 0), then the right one
P_DOUBLE = 0.3                # M5c: of those, a second, different wrong skeleton before the right one (a retry that differs)
P_GIVEUP = 0.02               # M5c: documents that refuse three skeletons then say " The tool reports an error." (the loop's exit)
P_TOOL_ERR = 0.03             # M5b: a one-call question the tool refuses (an inexact division): " The tool reports an error."
MARK, MEND = "\x01", "\x02"  # around a constant's key before its digits while rendering: its run is a slot
# the tools' traces are the bulk of a document (a vm run emits ~8 tokens per loop iteration, a bignum ~2 rows of its
# width per operation): the operand sizes keep a 10-call chain within ~1,200 tokens at p90 (the trainer's window)
VM_SUM, VM_FIB, VM_MAX = 9, 9, 9                           # M5b: single-digit vm operands: one `set`, no retyped digits
BIG_ND, BIG_MUL_ND = 9, 5                                  # bignum add / sub operands below 10^9, mul below 10^5


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---- graphs ---------------------------------------------------------------------------------------------------------

@dataclass
class Node:
    skill: str                 # lit | calc | sort | big | vm | ask
    op: str
    args: list                 # ints, lists (ints or refs), ("ref", j, k): number k of node j (1-based), ("refall", j)
    value: object = None       # the oracle's result: int or list
    sub: object = None         # ask: the sub-question's Graph
    text: str = None           # ask: the sub-question as rendered
    marked: str = None         # ask: the same with its constants marked (the sub-conversation's runs)


@dataclass
class Graph:
    nodes: list
    depth: int = 0

    @property
    def value(self):
        return self.nodes[-1].value

    def calls(self):
        return [n for n in self.nodes if n.skill != "lit"]


def value_of(v):
    return v if isinstance(v, list) else [v]


# the vm programs with single-digit operands (tfs/vm.py PROGRAMS write a two-digit operand as set + dig; here one
# `set` per operand, so the only digit the model writes is the operand itself; jump targets are instruction indices)
PROGRAMS = {
    "sum": lambda n: [("set", "b", n), ("add", "a", "b"), ("sub", "b", 1), ("jnz", "b", 1)],
    "fact": lambda n: [("set", "b", n), ("set", "a", 1), ("mul", "a", "b"), ("sub", "b", 1), ("jnz", "b", 2)],
    "fib": lambda n: [("set", "b", n), ("set", "c", 1), ("jz", "b", 8), ("set", "d", "c"), ("add", "c", "a"),
                      ("set", "a", "d"), ("sub", "b", 1), ("jnz", "b", 3)],
    "gcd": lambda x, y: [("set", "a", x), ("set", "b", y), ("mod", "a", "b"), ("jz", "a", 6), ("mod", "b", "a"),
                         ("jnz", "b", 2), ("add", "a", "b")],
}


def span_index(nodes, j):
    """The result span (1-based, among the calls since the user turn) of node j (1-based), or None (a stated number)."""
    if nodes[j - 1].skill == "lit":
        return None
    return sum(1 for n in nodes[:j] if n.skill != "lit")


def oracle(node, values):
    """The node's result from the earlier nodes' results (values[j] for node j, 1-based), or None (an error, an
    operand out of a tool's domain)."""
    def arg(a):
        if isinstance(a, tuple):
            if a[0] == "ref":
                vs = value_of(values.get(a[1]))
                return vs[a[2] - 1] if a[1] in values and a[2] <= len(vs) else None
            if a[0] == "refall":
                return list(values[a[1]]) if a[1] in values and isinstance(values[a[1]], list) else None
        if isinstance(a, list):
            xs = [arg(x) for x in a]
            return None if any(x is None or isinstance(x, list) for x in xs) else xs
        return a
    xs = [arg(a) for a in node.args]
    if any(x is None for x in xs):
        return None
    if node.skill == "lit":
        return xs[0]
    if node.skill == "calc":
        a, b = xs
        if not (0 <= a < 10 ** C.ND and 0 <= b < 10 ** C.ND):
            return None
        return C.OPS[node.op](a, b)
    if node.skill == "big":
        a, b = xs
        if not (0 <= a < 10 ** BIG_ND and 0 <= b < 10 ** BIG_ND) or \
                (node.op == "mul" and (a >= 10 ** BIG_MUL_ND or b >= 10 ** BIG_MUL_ND)):
            return None
        return {"add": a + b, "sub": a - b, "mul": a * b}[node.op]
    if node.skill == "sort":
        items = xs[0]
        if not isinstance(items, list) or not 1 <= len(items) <= 5 or any(not 0 <= x <= 999 for x in items):
            return None
        if node.op in SO.ARGOPS and not 0 <= xs[1] <= 999:
            return None
        return SO.result(node.op, items, xs[1] if node.op in SO.ARGOPS else None)
    if node.skill == "fs":
        a,b=xs
        files=values.setdefault("_fs",{})
        if node.op=="write" and 0<=a<=30 and 0<=b<4:
            files[b]=a;return b
        if node.op=="read" and b==0 and a in files:return files[a]
        if node.op=="delete" and b==0 and a in files:
            del files[a];return 0
        return None
    if node.skill == "vm":
        n = xs[0]
        if node.op == "sum":
            return n * (n + 1) // 2 if 1 <= n <= VM_SUM else None
        if node.op == "fact":
            return math.factorial(n) if 1 <= n <= 9 else None
        if node.op == "fib":
            a, b = 0, 1
            for _ in range(n):
                a, b = b, a + b
            return a if 1 <= n <= VM_FIB else None
        if node.op == "gcd":
            return math.gcd(n, xs[1]) if 1 <= n <= VM_MAX and 1 <= xs[1] <= VM_MAX else None
    if node.skill == "ask":
        return node.sub.value
    raise ValueError(node.skill)


def evaluate(nodes):
    """Every node's value ({j: value}), or None if a node fails; sets node.value."""
    values = {}
    for i, n in enumerate(nodes, 1):
        v = oracle(n, values)
        if v is None:
            return None
        n.value = v
        values[i] = v
    return values


def shape(nodes):
    """The node sequence with the data flow, relative and without the constants (an ask node: its sub-graph's)."""
    def a_shape(i, a):
        if isinstance(a, tuple):
            return ["ref", i - a[1], a[2]] if a[0] == "ref" else ["refall", i - a[1]]
        if isinstance(a, list):
            return ["list", len(a), [[ei, a_shape(i, x)] for ei, x in enumerate(a) if isinstance(x, tuple)]]
        return "const"
    return [[n.skill, n.op, shape(n.sub.nodes) if n.skill == "ask" else [a_shape(i, a) for a in n.args]]
            for i, n in enumerate(nodes, 1)]


def split_of(nodes, salt="m5"):
    """"heldout" for the shapes whose hash falls in the held-out share, else "train" (every length)."""
    h = int(sha([salt, shape(nodes)])[:8], 16) / 16 ** 8
    return "heldout" if h < HOLD_SHAPES else "train"


def const(rng, nd):
    return int(rng.integers(0, 10 ** int(rng.integers(1, nd + 1))))


def error_graph(rng, nd=4):
    """A one-call question the tool refuses: an inexact division (calc answers <|calc_err|>); the teacher replies
    " The tool reports an error." with no restatement. value None."""
    while True:
        a, b = const(rng, nd), int(rng.integers(2, 100))
        if a % b:
            n = Node("calc", "div", [a, b])
            n.value = None
            return Graph([n])


def _ok_value(v, last):
    """A value the later nodes can read: non-negative (a minus is not a digit) and within the digit limits; the last
    node's may be negative."""
    if isinstance(v, list):
        return all(0 <= x <= 999 for x in v)
    return (last or v >= 0) and abs(v) < 10 ** 12


def nconsts(node):
    """The digit runs a node puts in the question (an ask node: its sub-question's)."""
    if node.skill == "ask":
        return sum(nconsts(m) for m in node.sub.nodes)
    return sum(len([x for x in a if not isinstance(x, tuple)]) if isinstance(a, list) else int(not isinstance(a, tuple))
               for a in node.args)


def random_graph(rng, length, skills=SKILLS, depth=0, nd=4, p_ref=0.7, p_lit=0.12, ask_depth=1, tries=300,
                 budget=None):
    """A random graph of `length` nodes whose every node evaluates: stated numbers (lit), tool calls on constants and
    on earlier results where the types allow (a number into an operand, the previous list into a list tool), and at
    depth < ask_depth, ask nodes with a tool-only sub-graph of 1..3 nodes (never the last node: the final restatement
    echoes the last result span, and a copied answer is quoted text). The question states at most `budget` numbers
    (default: the bind layout's slots, KU) and a reference reaches only the result spans the layout names (J), so the
    teacher can compile the graph. None if no attempt evaluates."""
    from . import bind as BD
    budget = BD.KU if budget is None else budget
    for _ in range(tries):
        nodes, values = [], {}
        ok = True
        used = 0
        for i in range(1, length + 1):
            last = i == length
            anyv = [j for j in range(1, i) if nodes[j - 1].skill == "lit" or span_index(nodes, j) <= BD.J]
            prev_list = i > 1 and isinstance(values[i - 1], list) and nodes[-1].skill != "lit"
            room = budget - used
            pool = [s for s in skills if s != "ask" or (depth < ask_depth and not last)]
            if room < 1:                                             # only calls on references fit
                pool = [s for s in pool if (s in ("calc", "big") and anyv) or (s == "sort" and prev_list)]
            if not pool:
                ok = False
                break
            if i == 1 and length > 1 and rng.random() < 2 * p_lit:
                skill = "lit"
            elif length == 1 and rng.random() < 0.06:
                skill = "lit"                                               # a no-tool question
            else:
                skill = pool[int(rng.integers(len(pool)))]

            def numref():
                """A reference to an earlier number: a scalar result, a stated number, or an element of a list."""
                j = anyv[int(rng.integers(len(anyv)))]
                v = values[j]
                return ("ref", j, int(rng.integers(1, min(len(v), 4) + 1))) if isinstance(v, list) else ("ref", j, 1)

            def operand(nd_):
                return numref() if anyv and (rng.random() < p_ref or room < 1) else const(rng, nd_)
            if skill == "lit":
                n = Node("lit", "lit", [const(rng, nd)])
            elif skill == "calc":
                op = ("add", "sub", "mul", "div")[int(rng.integers(4))]
                args = [operand(nd), operand(nd)]
                if op == "div" and not isinstance(args[1], tuple):
                    b = int(rng.integers(1, 10 ** int(rng.integers(1, 3))))      # an exact division, mostly
                    q = int(rng.integers(0, 10 ** int(rng.integers(1, nd))))
                    args = [args[0] if isinstance(args[0], tuple) else b * q, b]
                n = Node("calc", op, args)
            elif skill == "big":
                op = ("add", "sub", "mul")[int(rng.integers(3))]
                nb = BIG_MUL_ND - 1 if op == "mul" else BIG_ND - 1
                args = [operand(nb), operand(nb)]
                if all(isinstance(a, tuple) for a in args) and anyv and rng.random() < 0.5 and room >= 1:
                    args[int(rng.integers(2))] = const(rng, nb)
                n = Node("big", op, args)
            elif skill == "sort":
                op = SO.OPS[int(rng.integers(len(SO.OPS)))]
                if prev_list and (rng.random() < p_ref or room < 2):
                    items = ("refall", i - 1)
                else:
                    size = int(rng.integers(2, min(5, room) + 1)) if room >= 2 else 0
                    if size < 2:
                        ok = False
                        break
                    items = [int(x) for x in rng.integers(0, 1000, size)]
                    if anyv and rng.random() < p_ref:
                        items[int(rng.integers(len(items)))] = numref()
                args = [items]
                if op in SO.ARGOPS:
                    nn = len(values[i - 1]) if isinstance(items, tuple) else len(items)
                    k_room = room - (0 if isinstance(items, tuple) else nconsts(Node("sort", op, [items])))
                    if op == "kth":
                        args.append(int(rng.integers(1, nn + 1)))
                    else:
                        args.append(numref() if anyv and (rng.random() < 0.3 or k_room < 1) else int(rng.integers(0, 1000)))
                n = Node("sort", op, args)
            elif skill == "vm":
                op = ("sum", "fact", "fib", "gcd")[int(rng.integers(4 if room >= 2 else 3))]
                args = {"sum": [int(rng.integers(1, VM_SUM + 1))], "fact": [int(rng.integers(1, 10))],
                        "fib": [int(rng.integers(1, VM_FIB + 1))],
                        "gcd": [int(rng.integers(1, VM_MAX + 1)), int(rng.integers(1, VM_MAX + 1))]}[op]
                n = Node("vm", op, args)
            else:
                sub = random_graph(rng, int(rng.integers(1, 4)), [s for s in skills if s != "ask"], depth + 1, nd,
                                   p_ref, 0.0, ask_depth, tries=20, budget=room)
                if sub is None or sub.nodes[-1].skill == "lit":
                    ok = False
                    break
                n = Node("ask", "ask", [], sub=sub)
            if nconsts(n) > room:
                ok = False
                break
            v = oracle(n, values)
            if v is None or not _ok_value(v, last):
                ok = False
                break
            n.value = v
            values[i] = v
            nodes.append(n)
            used += nconsts(n)
        if ok and (nodes[-1].skill != "lit" or length == 1):
            return Graph(nodes, depth)
    return None


# ---- rendering -------------------------------------------------------------------------------------------------------

def bounded_actor_chain(rng, length, maximum=9):
    """Capability-constrained graph fuzzer for the recurrent actor toy.

    Same Graph/Node, independent oracles and shape splitting as the general
    fuzzer; explicit filesystem state witnesses accompany accepted nodes.
    Filesystem motifs and VM programs are mandatory for lengths >= 4.
    """
    if not 1 <= length <= 16 or not 1 <= maximum <= 30:
        raise ValueError('bounded actor profile: lengths 1..16, values 0..30')
    profile=(('calc','add'),('calc','sub'),('calc','mul'),('sort','min'),('sort','max'),
             ('fs','write'),('fs','read'),('fs','delete'),('vm','sum'),('vm','fib'))
    for attempt in range(2000):
        nodes=[];values={};start=int(rng.integers(maximum+1))
        forced={}
        if length>=4:
            at=int(rng.integers(length-1));forced[at]=('fs','write');forced[at+1]=('fs','read')
            slot=int(rng.choice([j for j in range(length) if j not in forced]))
            forced[slot]=('vm',str(rng.choice(['sum','fib'])))
        for i in range(1,length+1):
            accepted=False
            for trial in range(200):
                skill,op=forced.get(i-1,profile[int(rng.integers(len(profile)))])
                left=start if i==1 else ('ref',i-1,1)
                right=int(rng.integers(maximum+1))
                if skill=='fs':right=int(rng.integers(4)) if op=='write' else 0
                if skill=='vm':right=0
                args=[[left,right]] if skill=='sort' else ([left] if skill=='vm' else [left,right])
                node=Node(skill,op,args)
                before=dict(values.get('_fs',{}));trial_values={**values,'_fs':before.copy()}
                value=oracle(node,trial_values)
                scalar=value[0] if isinstance(value,list) and len(value)==1 else value
                if isinstance(scalar,int) and 0<=scalar<=maximum:
                    node.value=value;node.fs_before=before;nodes.append(node)
                    values[i]=value;values['_fs']=trial_values['_fs'];accepted=True;break
            if not accepted:break
        if len(nodes)==length:return Graph(nodes)
    raise RuntimeError('could not sample bounded actor graph')


def pick(rng, xs):
    return xs[int(rng.integers(len(xs)))]


def _split(acc, held, hold):
    """The training items (accepted minus the held-out ones) or, for the held-out phrasing, the held-out ones."""
    if hold:
        return [x for x in acc if x in held] or list(acc)
    return [x for x in acc if x not in held]


def phrases(op_key, hold):
    o = TABLE["ops"][op_key]
    return _split([tuple(p) for p in o["accepted"]], {tuple(p) for p in o["holdout"]}, hold)


def frames(kind, hold):
    f = TABLE["frames"][kind]
    return _split(f["accepted"], set(f["holdout"]), hold)


def items(section, hold):
    s = TABLE[section]
    return _split(s["accepted"], set(s["holdout"]), hold)


def refs(kind, hold):
    r = TABLE["refs"][kind]
    return _split(r["accepted"], set(r["holdout"]), hold)


def ordinal(k):
    """A position as an ordinal word (second); a step is named by a cardinal word (step two): no digit run."""
    return ORD[str(k)][0] if str(k) in ORD else CARD[k] + "th"


def fmt_list(rng, xs, hold):
    """A list of rendered elements in a list format of the table."""
    f = pick(rng, items("list_formats", hold))
    if f[0] in "[(":
        return f[0] + ", ".join(xs) + f[-1]
    if " and " in f:
        return (", ".join(xs[:-1]) + " and " + xs[-1]) if len(xs) > 1 else xs[0]
    if ";" in f:
        return "; ".join(xs)
    if f.startswith("the numbers"):
        return "the numbers " + ", ".join(xs)
    return ", ".join(xs)


def mark(x, i, ai, ei=None):
    """A constant as rendered: its key (node, argument, element) in a mark before the digits."""
    return f"{MARK}{i},{ai},{'' if ei is None else ei}{MEND}{x}"


def render_arg(rng, a, i, nodes, hold, ai=0):
    if isinstance(a, tuple):
        if a[0] == "refall":
            return pick(rng, ["that list", "the previous list", "the list you just got", "that result"])
        j, k = a[1], a[2]
        if nodes[j - 1].skill == "ask":
            return pick(rng, refs("ask", hold))
        if isinstance(nodes[j - 1].value, list) and not (len(nodes[j - 1].value) == 1 and k == 1):
            return pick(rng, refs("step_k", hold)).format(j=CARD[j], k=ordinal(k))
        if j == i - 1 and rng.random() < 0.6:
            return pick(rng, refs("prev", hold))
        return pick(rng, refs("step", hold)).format(j=CARD[j])
    if isinstance(a, list):
        return fmt_list(rng, [render_arg(rng, x, i, nodes, hold) if isinstance(x, tuple) else mark(x, i, ai, ei)
                              for ei, x in enumerate(a)], hold)
    return mark(a, i, ai)


def node_phrase(rng, node, i, nodes, hold):
    """(imperatives, noun phrases) of one node with its arguments filled in."""
    key = node.skill if node.skill in ("ask", "lit") else f"{node.skill}.{node.op}"
    ps = phrases(key, hold)
    if node.skill in ("calc", "big"):
        slots = dict(a=render_arg(rng, node.args[0], i, nodes, hold, 0), b=render_arg(rng, node.args[1], i, nodes, hold, 1))
    elif node.skill == "sort":
        slots = dict(xs=render_arg(rng, node.args[0], i, nodes, hold, 0))
        if len(node.args) > 1:
            slots["k"] = render_arg(rng, node.args[1], i, nodes, hold, 1)
    elif node.skill == "vm":
        slots = dict(n=mark(node.args[0], i, 0), a=mark(node.args[0], i, 0), b=mark(node.args[-1], i, len(node.args) - 1))
    elif node.skill == "lit":
        slots = dict(n=mark(node.args[0], i, 0))
    else:
        slots = dict(q=node.marked)
    imp = [p.format(**slots) for m, p in ps if m == "imp"]
    np_ = [p.format(**slots) for m, p in ps if m == "np"]
    return imp or np_, np_ or imp


def cap(s):
    return s[0].upper() + s[1:] if s else s


def render(rng, graph, hold=False):
    """(question text, runs): the question, and per constant its run index (1-based) among the question's digit
    runs, keyed (node index 1-based, argument index, element index or None), with runs["n"] the number of runs in
    all. An ask node's sub-question is rendered first (node.text; its constants are the sub-conversation's, but its
    runs count in the caller's question)."""
    return _runs_of(_marked(rng, graph, hold), graph.nodes)


def _marked(rng, graph, hold):
    """The question with every constant marked."""
    nodes = graph.nodes
    for n in nodes:
        if n.skill == "ask":
            n.marked = _marked(rng, n.sub, hold)
            n.text = unmark(n.marked)
    if len(nodes) == 1:
        n = nodes[0]
        if n.skill == "calc" and all(isinstance(a, int) for a in n.args) and rng.random() < 0.3:
            wp = TABLE["frames"]["word_problem"]
            cands = _split(wp[f"calc.{n.op}"], set(wp["holdout"]), hold)
            text = pick(rng, cands).format(a=mark(n.args[0], 1, 0), b=mark(n.args[1], 1, 1))
        else:
            imp, np_ = node_phrase(rng, n, 1, nodes, hold)
            kind = "notool" if n.skill == "lit" else "single"
            text = pick(rng, frames(kind, hold)).format(imp=pick(rng, imp), Imp=cap(pick(rng, imp)), np=pick(rng, np_))
    else:
        parts = []
        conns = items("connectives", hold)
        for i, n in enumerate(nodes, 1):
            imp, np_ = node_phrase(rng, n, i, nodes, hold)
            kind = "chain_first" if i == 1 else "chain_last" if i == len(nodes) else "chain_step"
            if n.skill == "lit":
                kind = "lit_first" if i == 1 else "lit_step"
            fr = pick(rng, [x for x in frames(kind, hold) if "{ger}" not in x])
            parts.append(fr.format(imp=pick(rng, imp), Imp=cap(pick(rng, imp)), np=pick(rng, np_),
                                   C=cap(pick(rng, conns)), c=pick(rng, conns), j=CARD[i]))
        text = " ".join(parts)
    return text


def _runs_of(text, nodes):
    """The marked text resolved: (plain text, {(node, arg, element): run index}) for the graph's own constants (node
    by node, argument by argument, list elements in order; the constants inside an ask node's sub-question text are
    the sub-graph's and are skipped, but their runs count)."""
    order = []
    for i, n in enumerate(nodes, 1):
        if n.skill == "ask":
            continue
        for ai, a in enumerate(n.args):
            if isinstance(a, list):
                order += [(i, ai, ei) for ei, x in enumerate(a) if not isinstance(x, tuple)]
            elif not isinstance(a, tuple):
                order.append((i, ai, None))
    sub_spans = []
    for n in nodes:
        if n.skill == "ask":
            s = text.find(n.marked)
            assert s >= 0
            sub_spans.append((s, s + len(n.marked)))
    runs = {}
    # every digit run, marked (a constant: its key) or not (a literal digit of a phrase): the k-th match is run k
    idx = 0
    for idx, r in enumerate(re.finditer(MARK + "([^" + MEND + "]*)" + MEND + r"(\d+)|(\d+)", text), 1):
        if r.group(1) is not None and not any(s <= r.start() < e for s, e in sub_spans):
            i, ai, ei = r.group(1).split(",")
            runs[(int(i), int(ai), int(ei) if ei else None)] = idx
    assert set(runs) == set(order), (text, runs, order)
    runs["n"] = idx                                        # the question's digit runs in all
    return unmark(text), runs


def unmark(text):
    return re.sub(MARK + "[^" + MEND + "]*" + MEND, "", text)


# ---- the teacher: the expected calls, and the skeletons from the data flow ----------------------------------------

def _val(a, nodes):
    if isinstance(a, tuple):
        if a[0] == "refall":
            return list(nodes[a[1] - 1].value)
        return value_of(nodes[a[1] - 1].value)[a[2] - 1]
    if isinstance(a, list):
        return [_val(x, nodes) for x in a]
    return a


def calls(ts, graph):
    """The expected calls [(kind, tokens)] of a graph's tool nodes, in order (an ask node: ("ask", None): its prompt
    is the model's own wording; the scorer compares the other calls and the answer)."""
    out = []
    for n in graph.nodes:
        if n.skill == "lit":
            continue
        if n.skill in ("calc", "big"):
            lay = ts.get(n.skill).lay
            out.append((n.skill, lay.call(_val(n.args[0], graph.nodes), n.op, _val(n.args[1], graph.nodes))))
        elif n.skill == "sort":
            lay = ts.get("sort").lay
            out.append(("sort", lay.call(n.op, _val(n.args[0], graph.nodes),
                                         _val(n.args[1], graph.nodes) if len(n.args) > 1 else None, own=True)))
        elif n.skill == "vm":
            out.append(("vm", ts.get("vm").lay.program(PROGRAMS[n.op](*n.args))))
        else:
            out.append(("ask", None))
    return out


def skeletons(ts, graph, runs, latest_result=False):
    """The teacher's skeleton per tool node (("bind", tokens) to write, ("vm", the literal program), or ("ask", None)),
    from the data flow and the question's runs; None if a reference is out of the layout (a question number past KU,
    a span past J, a list of more than M slots)."""
    bl = ts.get("bind").lay
    M = ts.get("bind").decl["M"]
    nodes = graph.nodes

    def uref(i, ai, ei):
        k = runs[(i, ai, ei)]
        return bl.U[k - 1] if k <= bl.KU else None

    def ref(a, i, ai, dst):
        if isinstance(a, tuple):
            if a[0] == "refall":
                return [bl.RALL]
            j, k = a[1], a[2]
            if nodes[j - 1].skill == "lit":
                u = uref(j, 0, None)
                return [u] if u is not None else None
            sj = span_index(nodes, j)
            if sj > bl.J or k > bl.KC:
                return None
            # An optional semantics-preserving lowering: let the compiled binder
            # address the immediately preceding result without making the policy
            # count absolute call ordinals. Older results still need C[j][k].
            # Keep ask/literal/error-recovery semantics out of this local rewrite.
            if (latest_result and j == i - 1 and k <= bl.K
                    and nodes[j - 1].skill in ("calc", "sort", "big", "vm")):
                return [bl.R[k - 1]]
            return [bl.C[sj - 1][k - 1]]
        if isinstance(a, list):
            out = []
            for ei, x in enumerate(a):
                if ei:
                    out.append(dst.SEP)
                if isinstance(x, tuple):
                    r = ref(x, i, ai, dst)
                else:
                    u = uref(i, ai, ei)
                    r = [u] if u is not None else None
                if r is None:
                    return None
                out += r
            return out
        u = uref(i, ai, None)
        return [u] if u is not None else None

    out = []
    for i, n in enumerate(nodes, 1):
        if n.skill == "lit":
            continue
        if n.skill in ("calc", "big"):
            lay = ts.get(n.skill).lay
            a, b = ref(n.args[0], i, 0, lay), ref(n.args[1], i, 1, lay)
            if a is None or b is None:
                return None
            opener = lay.CALC if n.skill == "calc" else lay.CALL
            out.append(("bind", [bl.BIND, opener, *a, {v: k for k, v in lay.ops.items()}[n.op], *b, lay.EQ]))
        elif n.skill == "sort":
            lay = ts.get("sort").lay
            # (M5b: element-wise only, one way to write a list; the all-forms <|arg_all|> / <|arg_init|> /
            # <|arg_tail|> stay in the layout but the teacher no longer chooses them: the choice was a second
            # rule to learn, and a list-span reference the net counts is the M5c item)
            it = ref(n.args[0], i, 0, lay)
            if it is None:
                return None
            sk = [bl.BIND, lay.opid[n.op], *it]
            if len(n.args) > 1:
                k = ref(n.args[1], i, 1, lay)
                if k is None:
                    return None
                sk += [lay.ARG, *k]
            sk.append(lay.GO)
            if len(sk) - 1 > M:
                return None
            out.append(("bind", sk))
        elif n.skill == "vm":
            out.append(("vm", ts.get("vm").lay.program(PROGRAMS[n.op](*n.args))))
        else:
            out.append(("ask", None))
    return out


# ---- documents ------------------------------------------------------------------------------------------------------

def answer_text(v):
    return "[" + ", ".join(str(x) for x in v) + "]" if isinstance(v, list) else str(v)


def _ask_tools(ts):
    return [t for t in ts.tools if t.kind in ("ask", "ask_copy")]


def wrong_skeletons(bl, sk, nruns, spans):
    """Skeletons the net refuses, distinct, up to three: one reference replaced by a slot past the question's
    numbers, by a result reference to a span that does not exist yet, or by the slot after that; [] if the skeleton
    has no reference to replace."""
    refs = [i for i, t in enumerate(sk) if t in bl.refs]
    if not refs or any(t in (bl.RALL, bl.LAST, bl.ALL, bl.INIT, bl.TAIL, *bl.R) for t in sk):
        # (a refused skeleton's closer opens a result span that never closes, so until the next closed span the
        # latest-span references <|arg_rall|> / <|arg_r{k}|> are dead: no error example on a call that needs them)
        return []
    bads = ([bl.U[nruns]] if nruns < bl.KU else []) + ([bl.C[spans][0]] if spans < bl.J else []) + \
        ([bl.U[nruns + 1]] if nruns + 1 < bl.KU else [])
    out = []
    for i, bad in enumerate(bads):
        w = list(sk)
        w[refs[(len(refs) // 2 + i) % len(refs)]] = bad
        if w not in out:
            out.append(w)
    return out


def wrong_skeleton(bl, sk, nruns, spans):
    w = wrong_skeletons(bl, sk, nruns, spans)
    return w[0] if w else None


def document(ts, graph, prompt_of, enc, tm, rng, hold=False, depth=0, text=None, p_err=0.0, p_double=0.0,
             p_giveup=0.0, latest_result=False):
    """(ids, mask, docs, info) of a graph's conversation: the token tape and the mask (1 on the model's tokens), the
    ask nodes' sub-conversations as separate (ids, mask) documents, and the case's info; None if the graph has no
    skeleton (a reference out of the layout). prompt_of(text, depth) -> the conversation's prompt ids; the ask
    call's prompt is the sub-question's user content (what the runtime puts in the sub-conversation). Every call's
    result span is checked against the oracle (`verify`). p_err: per bind call, the probability of an error-recovery
    example: a wrong skeleton first (mask 0: the context shows an error, the supervised continuation is the retry),
    the net's <|bind_err|>, then the right skeleton; p_double: of those, a second, different wrong skeleton before the
    right one; p_giveup: documents whose first bind call is refused three times (three distinct wrong skeletons,
    mask 0) and whose reply then says " The tool reports an error." (the loop's exit; info["gave_up"]). A graph
    whose value is None (`error_graph`): the tool refuses the call and the reply says so."""
    if latest_result and (p_err or p_double or p_giveup):
        raise ValueError("latest-result lowering requires clean teacher traces")
    if text is None:
        text, runs = render(rng, graph, hold)
    else:
        text, runs = _runs_of(text, graph.nodes)
    sks = skeletons(ts, graph, runs, latest_result=latest_result)
    if sks is None:
        return None
    prompt = prompt_of(text, depth)
    specs = TE.specs_of(ts)
    toks, out = [], []
    for x in prompt:
        TE.drain(specs, toks, x, out)
    reply, docs = [], []
    asks = _ask_tools(ts)
    tool_nodes = graph.calls()
    errors, gave_up, done = 0, False, 0                                 # done: the calls made (a give-up stops early)
    for (kind, sk), n in zip(sks, tool_nodes):
        if kind == "ask":
            if not asks or depth + 1 > asks[0].lay.D:
                return None
            d = document(ts, n.sub, prompt_of, enc, tm, rng, hold, depth + 1, text=n.marked)
            if d is None:
                return None
            sub_ids, sub_mask, sub_docs, sub_info = d
            docs += sub_docs + [(sub_ids, sub_mask)]
            lay = asks[0].lay
            sub_prompt = sub_ids[:sub_info["prompt"]]
            content = sub_prompt[len(lay.head(depth + 1)) + 1:-2]
            page = sub_ids[len(sub_prompt):-1]                           # the reply without its <|end|>
            for t in asks:
                t.pages = lambda p, d, a=list(page): a
            for x in [lay.OPEN[depth + 1], *content, lay.END]:
                TE.drain(specs, toks, x, reply)
            done += 1
            continue
        if kind == "bind" and (p_err > 0 or p_giveup > 0):
            bl = ts.get("bind").lay
            spans = len(results(ts, prompt + [t for t, _ in reply]))
            bads = wrong_skeletons(bl, sk, runs["n"], spans)
            if errors == 0 and not gave_up and len(bads) >= 3 and rng.random() < p_giveup:
                take = bads[:3]                                         # the loop's exit: three refusals, then stop
                gave_up = True
            elif bads and rng.random() < p_err:
                take = bads[:2] if len(bads) >= 2 and rng.random() < p_double else bads[:1]
            else:
                take = []
            for bad in take:
                n0 = len(reply)
                for x in bad:
                    TE.drain(specs, toks, x, reply)
                assert reply[-1] == (bl.ERR, False), "the wrong skeleton must be refused"
                reply[n0:] = [(t, False) for t, _ in reply[n0:]]        # mask 0 on the error
                errors += 1
            if gave_up:
                break
        for x in sk:
            TE.drain(specs, toks, x, reply)
        done += 1
    el = ts.get("echo")
    if graph.value is None or gave_up:                                  # the tool refused the call
        for x in enc(" The tool reports an error."):
            TE.drain(specs, toks, x, reply)
    elif tool_nodes:
        for x in enc(" The result is") + [el.lay.RES]:
            TE.drain(specs, toks, x, reply)
        for x in enc(" ."):
            TE.drain(specs, toks, x, reply)
    else:                                                               # a no-tool question: the literal number
        for x in enc(" The result is " + answer_text(graph.value) + " ."):
            TE.drain(specs, toks, x, reply)
    if depth > 0 and graph.value is not None and not gave_up:           # the literal answer the caller can read
        for x in enc(" Answer: " + answer_text(graph.value) + " ."):
            TE.drain(specs, toks, x, reply)
    TE.drain(specs, toks, tm["end"], reply)
    ids = prompt + [t for t, _ in reply]
    mask = [0] * len(prompt) + [int(w) for _, w in reply]
    verify(ts, ids, graph, upto=done if gave_up else None)
    info = dict(text=text, length=len(graph.nodes), calls=len(tool_nodes), shape=sha(shape(graph.nodes))[:16],
                value=graph.value, skills=sorted({n.skill for n in graph.nodes}), hold=hold, depth=depth,
                keys=sorted(keys_of(graph)), prompt=len(prompt), skeletons=sks, errors=errors, gave_up=gave_up)
    return ids, mask, docs, info


def results(ts, ids):
    """The values of the result spans of a conversation's tape, in order (the bind spec's reading: every close of a
    tool's group since the user turn, its digit runs)."""
    sp = ts.get("bind").spec()
    for t in ids:
        sp.feed(int(t))
    _, _, spans = sp._numbers(len(ids) - 1)
    return [[int("".join(map(str, sp._value(s, L)))) for s, L in span] for span in spans]


def verify(ts, ids, graph, upto=None):
    """The forced result spans equal the oracle's values, node by node (a negative last value: its digits); upto:
    only the first `upto` calls were made (a document that gave up)."""
    got = results(ts, ids)
    want = [[abs(x) for x in value_of(n.value)] for n in graph.calls() if n.value is not None]   # (a refused call: no span)
    if upto is not None:
        want = want[:upto]
    assert got == want, f"the tools' results differ from the oracle's: {got} != {want}"


def keys_of(graph):
    """The operand exclusion keys (tfs/tooleval.py pair / lst) of a graph's constant operands, the sub-graphs' too."""
    ks = set()
    for n in graph.nodes:
        if n.skill in ("calc", "big") and all(isinstance(a, int) for a in n.args):
            ks.add(TE.pair(*n.args))
        if n.skill == "sort" and isinstance(n.args[0], list) and all(isinstance(x, int) for x in n.args[0]):
            ks.add(TE.lst(n.args[0]))
        if n.skill == "ask":
            ks |= keys_of(n.sub)
    return ks


# ---- the data and the evaluation set --------------------------------------------------------------------------------

def prompt_fn(tok_path, ask_lay=None):
    """prompt_of(text, depth) on the real tokenizer: the chat template's prompt (ternary.tokens.build_prompt, as the
    evaluation renders it), with the ask depth's ctx token after BOS below the top."""
    from ternary.tokens import Tokenizer as CT, build_prompt
    ct = CT(str(tok_path))

    def prompt_of(text, depth):
        ids = list(build_prompt(ct, [dict(role="user", content=text)])[0])
        if depth > 0:
            assert ask_lay is not None
            ids = ids[:1] + [ask_lay.CTX[depth]] + ids[1:]
        return ids
    return prompt_of


def pick_length(rng, lengths=None):
    if lengths is not None:
        return int(pick(rng, list(lengths)))
    w = np.array(LENGTH_W, float)
    return int(rng.choice(np.arange(1, LMAX + 1), p=w / w.sum()))


def generate(ts, prompt_of, enc, tm, rng, split, skills=SKILLS, hold=False, lengths=None, exclude=frozenset(),
             ask_depth=1, tries=60, p_err=0.0, p_tool_err=0.0, p_double=0.0, p_giveup=0.0):
    """One case of a split ("train": training shapes; "heldout": held-out shapes) and phrasing set (hold: the
    held-out synonym sets, frames, connectives and list format), of a length drawn from `lengths` (default: the
    training weights), with no operand key in `exclude`: (ids, mask, docs, info, graph), or None."""
    for _ in range(tries):
        if p_tool_err > 0 and rng.random() < p_tool_err:
            g = error_graph(rng)
        else:
            L = pick_length(rng, lengths)
            g = random_graph(rng, L, skills, ask_depth=ask_depth)
            if g is None or split_of(g.nodes) != split:
                continue
        if exclude and any(k in exclude for k in keys_of(g)):
            continue
        d = document(ts, g, prompt_of, enc, tm, rng, hold, p_err=p_err, p_double=p_double, p_giveup=p_giveup)
        if d is None:
            continue
        return (*d, g)
    return None


def restrict(ts, kinds=("calc", "sort", "big", "vm", "ask", "ask_copy", "echo", "bind")):
    """The toolset's tools these documents use, with the full toolset's declarations (the echo's and bind's specs read
    their decl: they force what the full toolset forces here; the other tools' specs never fire and cost the time)."""
    from . import tools as TL
    keep = [t for t in ts.tools if t.kind in kinds]
    if len(keep) == len(ts.tools):
        return ts
    out = TL.Toolset(ts.v0, keep, V=ts.V, padding=ts.padding)
    for k in ("echo", "bind"):
        if out.get(k) is not None:
            out.get(k).decl = ts.get(k).decl
    return out


def _real(ts, tokenizer_path):
    from tokenizers import Tokenizer
    from . import sft
    tok = Tokenizer.from_file(str(tokenizer_path))
    tm = sft.template(tok)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    asks = _ask_tools(ts)
    return tok, tm, enc, prompt_fn(tokenizer_path, asks[0].lay if asks else None)


def write(ts, tokenizer_path, out, n_train, n_valid, seed=20261110, skills=SKILLS, log=print, codec=None,
          tokenizer_out=None, copies=2, p_err=P_ERR, p_tool_err=P_TOOL_ERR, p_double=P_DOUBLE, p_giveup=P_GIVEUP):
    """Training and validation files (uint32 tokens, uint8 masks, meta.json, the tokenizer, keys.json: the operand
    pairs and lists used) from training shapes with training phrasings; a sub-conversation precedes its caller.
    codec: (tok, tm, enc, prompt_of) in place of the tokenizer's (the tests' toy). tokenizer_out: the tokenizer.json
    to put beside the data in place of the step's (the trainer refuses sources whose tokenizer.json differ byte for
    byte: the base model's original, whose padding ids the step's tokenizer names as the bind tokens; the step's is
    kept as tokenizer.bind.json). copies: documents per graph (each its own phrasing: the same data flow in two
    wordings); p_err, p_tool_err: the error-recovery and tool-error examples (`document`, `error_graph`)."""
    from . import data as D
    tok, tm, enc, prompt_of = codec or _real(ts, tokenizer_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    keys, stats = set(), {}
    for split, n in (("train", n_train), ("valid", n_valid)):
        ids, mask = [], []
        lengths, docs_n, skills_n, with_ask, errors, tool_errors, doc_lens, gaveups = {}, 0, {}, 0, 0, 0, [], 0
        for i in range(n):
            d = generate(ts, prompt_of, enc, tm, rng, "train", skills, p_err=p_err, p_tool_err=p_tool_err,
                         p_double=p_double, p_giveup=p_giveup)
            if d is None:
                continue
            a, m, docs, info, g = d
            versions = [(a, m, docs, info)]
            for _ in range(copies - 1):                                 # the same graph in another phrasing
                d2 = document(ts, g, prompt_of, enc, tm, rng, p_err=p_err, p_double=p_double, p_giveup=p_giveup)
                if d2 is not None:
                    versions.append(d2)
            for a, m, docs, info in versions:
                for sid, sm in docs:
                    ids += sid
                    mask += sm
                ids += a
                mask += m
                docs_n += 1 + len(docs)
                doc_lens.append(len(a))
                errors += info["errors"]
                gaveups += int(info["gave_up"])
                tool_errors += int(info["value"] is None)
                with_ask += int("ask" in info["skills"])
                lengths[info["length"]] = lengths.get(info["length"], 0) + 1
                for s in info["skills"]:
                    skills_n[s] = skills_n.get(s, 0) + 1
            keys |= set(info["keys"])
            if (i + 1) % 1000 == 0:
                log(f"{split}: {i + 1} / {n} graphs, {len(ids)} tokens")
        D.write_tokens(out / f"{split}.bin", np.asarray(ids, np.int64))
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        dl = np.array(doc_lens)
        stats[split] = dict(graphs=n, documents=docs_n, with_ask=with_ask, tokens=len(ids), trained=int(np.sum(mask)),
                            error_recoveries=errors, tool_errors=tool_errors, gave_up=gaveups,
                            doc_tokens={k: int(np.percentile(dl, q)) for k, q in (("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))},
                            over_512=float(np.mean(dl > 512)), over_1024=float(np.mean(dl > 1024)),
                            lengths={str(k): v for k, v in sorted(lengths.items())}, skills=skills_n)
    import shutil
    if tokenizer_out is not None:
        shutil.copyfile(tokenizer_out, out / "tokenizer.json")
        shutil.copyfile(tokenizer_path, out / "tokenizer.bind.json")
    elif tokenizer_path is not None and Path(tokenizer_path).exists():
        shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "keys.json").write_text(json.dumps({"pairs": sorted(list(k[1]) for k in keys if k[0] == "pair"),
                                                "lists": sorted(list(k[1]) for k in keys if k[0] == "list")}))
    D.write_meta(out, {"kind": "graphs-sft", "seed": seed, "skills": list(skills), "table": "tfs/paraphrase_table.json",
                       "hold_shapes": HOLD_SHAPES, "holdout": TABLE["holdout"]["rule"], "copies": copies, "p_err": p_err,
                       "p_tool_err": p_tool_err, "p_double": p_double, "p_giveup": p_giveup, "length_weights": LENGTH_W,
                       **stats})
    return stats


FAMILIES = (("train_shape.train_phrasing", "train", False), ("heldout_shape.train_phrasing", "heldout", False),
            ("train_shape.heldout_phrasing", "train", True), ("heldout_shape.heldout_phrasing", "heldout", True))


def eval_cases(ts, tokenizer_path, n, seed, exclude=frozenset(), skills=SKILLS, per_length=None, codec=None):
    """The held-out evaluation: the four shape x phrasing families at every length 1..10 (fresh operands: no key of
    `exclude`, the training data's keys.json, nor of an earlier case), then the clearly out-of-distribution families:
    `ood_length` (lengths 11..12, training shapes and phrasings, never trained at that length) and `ood_ask_depth2`
    (an ask inside an ask; training has depth 1). Each case: the prompt ids, the expected calls, the final value, the
    teacher's reply (for reference), and its labels (family, length, calls, skills, shape)."""
    tok, tm, enc, prompt_of = codec or _real(ts, tokenizer_path)
    rng = np.random.default_rng(seed)
    used = set(exclude)
    per = per_length or max(1, n // (len(FAMILIES) * LMAX + (LOOD - LMAX) + 2))
    cases = []

    def add(family, split, hold, lengths, ask_depth=1):
        d = generate(ts, prompt_of, enc, tm, rng, split, skills, hold, lengths, used, ask_depth)
        if d is None:
            return
        ids, mask, docs, info, g = d
        used.update(info["keys"])
        cases.append(dict(id=f"{family}-{len(cases):04d}", family=family, prompt=ids[:info["prompt"]],
                          teacher=ids[info["prompt"]:], calls=[(k, c) for k, c in calls(ts, g) if k != "ask"],
                          value=info["value"], length=info["length"], ncalls=info["calls"], skills=info["skills"],
                          shape=info["shape"], text=info["text"], subdocs=len(docs)))
    for family, split, hold in FAMILIES:
        for L in range(1, LMAX + 1):
            for _ in range(per):
                add(family, split, hold, [L])
    for L in range(LMAX + 1, LOOD + 1):
        for _ in range(per):
            add("ood_length", "train", False, [L])
    if "ask" in skills:
        for _ in range(2 * per):
            add("ood_ask_depth2", "train", False, [3, 4, 5], ask_depth=2)
    return cases


def score(cases, run, ts, max_new=512, tok=None):
    """run(prompt_ids, max_new) -> (reply, written, stats) as tfs/tooleval.py's runners. A case is right when the
    final value read from the reply (the echoed span) is the graph's; the calls are exact when the reply's calls
    (the ask calls dropped: their prompt is the model's wording; a wrong sub-answer shows in the final value) are the
    expected ones in order. Rows carry the family, the length and the skills for `report`."""
    rows = []
    for c in cases:
        reply, written, st = run(list(c["prompt"]), max_new)
        got_calls = [(k, list(t)) for k, t in TE.calls_of(ts, reply, written) if k != "ask"]
        call_exact = got_calls == [(k, list(t)) for k, t in c["calls"]]
        want_list = isinstance(c["value"], list)
        got = TE.answer_of(ts, reply, written, want_list, tok)
        ok = got == c["value"]
        rows.append(dict(id=c["id"], family=c["family"], length=c["length"], ncalls=c["ncalls"], skills=c["skills"],
                         call_exact=call_exact, answer_ok=ok, got=got, want=c["value"],
                         why=None if ok else TE.why_wrong(ts, reply, call_exact), reply=list(reply), **st))
    return rows


def report(rows, title=""):
    """Markdown: accuracy (answer right; calls exact) with Wilson 95% intervals per family, per chain length (the
    OOD lengths marked), and for the graphs with an ask node."""
    def pct(k, n):
        p, lo, hi = TE.wilson(k, n)
        return f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"

    def row(name, rs):
        n = len(rs)
        return f"| {name} | {n} | {pct(sum(r['answer_ok'] for r in rs), n)} | {pct(sum(r['call_exact'] for r in rs), n)} |"
    lines = [f"| {title or 'family'} | n | answer right | calls exact |", "|---|---|---|---|", row("all", rows)]
    for f in sorted({r["family"] for r in rows}):
        lines.append(row(f, [r for r in rows if r["family"] == f]))
    lines += ["", "| chain length | n | answer right | calls exact |", "|---|---|---|---|"]
    for L in sorted({r["length"] for r in rows}):
        name = f"{L}" + (" (OOD)" if L > LMAX else "")
        lines.append(row(name, [r for r in rows if r["length"] == L]))
    ask = [r for r in rows if "ask" in r["skills"]]
    if ask:
        lines += ["", "| with an ask node | n | answer right | calls exact |", "|---|---|---|---|", row("ask", ask)]
    why = {}
    for r in rows:
        if r["why"]:
            why[r["why"]] = why.get(r["why"], 0) + 1
    lines.append(f"\nerrors: {why}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--step", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--train", type=int, default=16000)
    d.add_argument("--valid", type=int, default=400)
    d.add_argument("--seed", type=int, default=20261110)
    d.add_argument("--skills", default=",".join(SKILLS))
    d.add_argument("--tokenizer-out", help="the tokenizer.json to write beside the data (the base's original; the "
                                           "step's goes to tokenizer.bind.json)")
    d.add_argument("--copies", type=int, default=2, help="documents per graph, each its own phrasing")
    d.add_argument("--p-err", type=float, default=P_ERR)
    d.add_argument("--p-tool-err", type=float, default=P_TOOL_ERR)
    d.add_argument("--p-double", type=float, default=P_DOUBLE)
    d.add_argument("--p-giveup", type=float, default=P_GIVEUP)
    e = sub.add_parser("eval")
    e.add_argument("--step", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--n", type=int, default=1200)
    e.add_argument("--seed", type=int, default=31)
    e.add_argument("--exclude", action="append", default=[])
    e.add_argument("--skills", default=",".join(SKILLS))
    s = sub.add_parser("show")
    s.add_argument("--step", required=True)
    s.add_argument("--n", type=int, default=5)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--hold", action="store_true")
    a = ap.parse_args()
    from . import tooleval_native as TN
    ts = restrict(TN.layouts(a.step))
    step = Path(a.step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    if a.cmd == "data":
        print(json.dumps(write(ts, tj, a.out, a.train, a.valid, a.seed, tuple(a.skills.split(",")),
                               tokenizer_out=a.tokenizer_out, copies=a.copies, p_err=a.p_err, p_tool_err=a.p_tool_err,
                               p_double=a.p_double, p_giveup=a.p_giveup)))
    elif a.cmd == "eval":
        exclude = set()
        for p in a.exclude:
            exclude |= TE.keys_json(p)
        cases = eval_cases(ts, tj, a.n, a.seed, exclude, tuple(a.skills.split(",")))
        Path(a.out).write_text(json.dumps(cases))
        from collections import Counter
        print(len(cases), "cases", dict(Counter(c["family"] for c in cases)))
    else:
        tok, tm, enc, prompt_of = _real(ts, tj)
        rng = np.random.default_rng(a.seed)
        names = {}
        for t in ts.tools:
            if t.S:
                for i, nm in enumerate(t.tokens()):
                    names[t.lo + i] = nm
        for _ in range(a.n):
            d = generate(ts, prompt_of, enc, tm, rng, "train", hold=a.hold)
            if d is None:
                continue
            ids, mask, docs, info, g = d
            print(f"[{info['length']} nodes, {info['calls']} calls, {info['skills']}] {info['text']}")
            for k, sk in info["skeletons"]:
                print("   ", k, " ".join(names.get(t, str(t)) for t in sk) if sk else "(the model's sub-question)")
            print("    ->", answer_text(g.value), f"({len(ids)} tokens, {len(docs)} sub-conversations)")


if __name__ == "__main__":
    main()
