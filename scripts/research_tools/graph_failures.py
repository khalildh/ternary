"""Failure modes of a graph evaluation (docs/tools_unified.md "M5"): the model's calls as the nets ran them against the
teacher's, the first differing step and what the skeleton got wrong there (a wrong slot, a wrong result reference, a
list with the wrong element count, a wrong op or tool, a vm program's digits), what follows a <|bind_err|>, retyped
answers; per chain length and per skill of the failing call.

    uv run python scripts/research_tools/graph_failures.py STEP ROWS.json EVAL_CASES.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tfs import tooleval_native as TN  # noqa: E402
from tfs import graphs as G  # noqa: E402

STEP, ROWS, CASES = sys.argv[1:4]
ts = G.restrict(TN.layouts(STEP))
rows = json.load(open(ROWS))
cases = {c["id"]: c for c in json.load(open(CASES))}
bl, el, vm = ts.get("bind").lay, ts.get("echo").lay, ts.get("vm").lay
names, blocks = {}, {}
for t in ts.tools:
    if t.S:
        for i, nm in enumerate(t.tokens()):
            names[t.lo + i] = nm
            blocks[t.lo + i] = t.kind
U, CREF = set(bl.U), {x for row in bl.C for x in row}
FORMS = {bl.LAST, bl.ALL, bl.INIT, bl.TAIL, bl.RALL} | set(bl.R)
from tokenizers import Tokenizer  # noqa: E402
tok = Tokenizer.from_file(STEP + "/../tokenizer.json")


def show(toks):
    return " ".join(names.get(t, tok.decode([t]) if t < ts.v0 else str(t)) for t in toks)


def events(prompt, reply):
    """[(kind, written run, forced run after it)]: kind bind | vm | literal | result | text | end."""
    forced = ts.forced(list(prompt) + list(reply))
    n0 = len(prompt)
    written = [forced[n0 - 1 + i] is None for i in range(len(reply))]
    out, i = [], 0
    while i < len(reply):
        if not written[i]:
            i += 1
            continue
        j = i
        while j < len(reply) and written[j]:
            j += 1
        k = j
        while k < len(reply) and not written[k]:
            k += 1
        run, after = reply[i:j], reply[j:k]
        if run[0] == bl.BIND:
            kind = "bind"
        elif run[0] == vm.RUN:
            kind = "vm"
        elif run[0] in blocks and blocks[run[0]] != "echo":
            kind = "literal"
        elif el.RES in run:
            kind = "result"
        elif run == [4]:
            kind = "end"
        else:
            kind = "text"
        out.append((kind, run, after))
        i = j
    return out


def call_of(e):
    """The call the tools ran: a bind's expansion (after <|bind_go|>, up to the destination's answer) or an error,
    a vm program as written, a literal call as written."""
    kind, run, after = e
    if kind == "bind":
        if not after or after[0] != bl.GO:
            return ("bind_err", tuple(run))
        exp = []
        for t in after[1:]:
            exp.append(t)
            if blocks.get(t) in ("calc", "big", "sort", "vm") and t in CLOSERS:
                break
        return ("call", tuple(exp))
    if kind == "vm":
        return ("call", tuple(run))
    return ("literal", tuple(run))


CLOSERS = {ts.get("calc").lay.EQ, ts.get("big").lay.EQ, ts.get("sort").lay.GO, vm.GO}


def ref_kind(t):
    return "arg_k" if t in U else "arg_c" if t in CREF else "form" if t in FORMS else None


def skeleton_diff(w, g):
    """How the model's skeleton differs from the teacher's at the first differing call."""
    if w[0] != g[0]:
        return f"kind: {w[0]} expected, {g[0]} written"
    if w[0] == "vm":
        wt, gt = w[1], g[1]
        digs = set(vm.digits)
        if len(wt) == len(gt) and all(a == b or (a in digs and b in digs) for a, b in zip(wt, gt)):
            return "vm: wrong operand digits"
        return "vm: wrong program"
    wt, gt = w[1], g[1]
    if wt[1] != gt[1] and blocks.get(wt[1]) != blocks.get(gt[1]):
        return "wrong tool"
    if wt[1] != gt[1]:
        return "wrong op (sort)"
    wops = [t for t in wt if blocks.get(t) in ("calc", "big") and t not in CLOSERS and ref_kind(t) is None and t != wt[1]]
    gops = [t for t in gt if blocks.get(t) in ("calc", "big") and t not in CLOSERS and ref_kind(t) is None and t != gt[1]]
    if wops != gops:
        return "wrong op (calc/big)"
    wr = [ref_kind(t) for t in wt if ref_kind(t)]
    gr = [ref_kind(t) for t in gt if ref_kind(t)]
    wrt = [t for t in wt if ref_kind(t)]
    grt = [t for t in gt if ref_kind(t)]
    if len(wrt) != len(grt):
        return "wrong reference: list form / element count"
    kinds = {f"{a}->{b}" for a, b, x, y in zip(wr, gr, wrt, grt) if x != y}
    if kinds:
        return "wrong reference: " + ", ".join(sorted(kinds))
    return "other difference"


modes, by_len, by_skill = Counter(), defaultdict(Counter), defaultdict(Counter)
first_step = defaultdict(list)
after_err, retyped, no_result, extra_after_right = Counter(), 0, 0, 0
examples = defaultdict(list)
for r in rows:
    c = cases[r["id"]]
    L = r["length"]
    tev, mev = events(c["prompt"], c["teacher"]), events(c["prompt"], r["reply"])
    tc = [e for e in tev if e[0] in ("bind", "vm")]
    mc = [e for e in mev if e[0] in ("bind", "vm", "literal")]
    for k, e in enumerate(mev):
        if e[0] == "bind" and (not e[2] or e[2][0] != bl.GO):
            nxt = mev[k + 1] if k + 1 < len(mev) else ("end", [], [])
            after_err[nxt[0] if nxt[0] != "literal" else f"literal {blocks.get(nxt[1][0])}"] += 1
    if not any(e[0] == "result" for e in mev):
        no_result += 1
    tail_text = [e for e in mev if e[0] == "text" and any(32 <= t <= 41 for t in e[1])]
    if tail_text and not any(e[0] == "result" for e in mev):
        retyped += 1
    if r["answer_ok"] and r["call_exact"]:
        modes["right"] += 1
        by_len[L]["right"] += 1
        continue
    mode = step = None
    for i, (w, g) in enumerate(zip(tc, mc)):
        if call_of(w) != call_of(g):
            if g[0] == "bind" and call_of(g)[0] == "bind_err":
                mode = "bind_err: " + skeleton_diff((w[0], w[1]), (g[0], g[1]))
            else:
                mode = "ran a wrong call: " + skeleton_diff((w[0], w[1]), (g[0], g[1]))
            step = i + 1
            break
    if mode is None:
        if len(mc) > len(tc):
            mode, step = "spurious extra call after the right calls", len(tc) + 1
            extra_after_right += 1
        elif len(mc) < len(tc):
            mode, step = "stopped early (fewer calls, no wrong one)", len(mc) + 1
        else:
            mode, step = "right calls, wrong restatement", len(tc) + 1
    modes[mode] += 1
    by_len[L][mode.split(":")[0]] += 1
    skill = blocks.get(tc[step - 1][1][1], "vm") if step - 1 < len(tc) else "(after last)"
    if step - 1 < len(tc) and tc[step - 1][0] == "vm":
        skill = "vm"
    by_skill[skill][mode] += 1
    first_step[L].append(step)
    if len(examples[mode]) < 1:
        examples[mode].append((r["id"], show(r["reply"])[:300]))

print("ROWS", len(rows), "right", modes["right"], "| no <|result|> written:", no_result, "| retyped digits in text, no result:", retyped)
print("\nMODES (first differing call vs the teacher; a bind_err = the net refused the skeleton, 'ran' = a valid but wrong call)")
for m, n in modes.most_common():
    print(f"  {n:4d}  {m}")
print("\nAFTER A <|bind_err|> THE MODEL WRITES:", dict(after_err.most_common()))
print("\nBY LENGTH: n, right, first-error step (median / mean), top modes")
for L in sorted(by_len):
    st = first_step[L]
    med = sorted(st)[len(st) // 2] if st else "-"
    mean = f"{sum(st) / len(st):.1f}" if st else "-"
    print(f"  L{L:2d} n {sum(by_len[L].values()):3d} right {by_len[L]['right']:3d}  first error at step {med} / {mean}  ",
          dict(by_len[L].most_common(3)))
print("\nBY SKILL OF THE FAILING CALL")
for s in sorted(by_skill):
    print(f"  {s:10s} n {sum(by_skill[s].values()):3d}", dict(by_skill[s].most_common(4)))
print("\nEXAMPLES")
for m, ex in examples.items():
    for i, e in ex:
        print(f"  [{m}] {i}: {e}")

# the sort "list form / element count" errors in detail: the teacher's form vs the model's
detail = Counter()
for r in rows:
    c = cases[r["id"]]
    tev, mev = events(c["prompt"], c["teacher"]), events(c["prompt"], r["reply"])
    tc = [e for e in tev if e[0] in ("bind", "vm")]
    mc = [e for e in mev if e[0] in ("bind", "vm", "literal")]
    for w, g in zip(tc, mc):
        if call_of(w) == call_of(g):
            continue
        if w[0] == "bind" and g[0] == "bind" and blocks.get(w[1][1]) == "sort" and w[1][1] == g[1][1]:
            wf = [names[t] for t in w[1] if t in FORMS]
            gf = [names[t] for t in g[1] if t in FORMS]
            wn = sum(1 for t in w[1] if t in U or t in CREF)
            gn = sum(1 for t in g[1] if t in U or t in CREF)
            detail[(f"teacher {wf or wn} ", f"model {gf or gn}")] += 1
        break
print("\nSORT LIST ERRORS: (teacher form or element count, model form or element count)")
for k, n in detail.most_common(12):
    print(f"  {n:4d}  {k}")
# the teacher's use of the all-forms across the eval set (how often the rule applies)
forms = Counter()
for c in cases.values():
    for e in events(c["prompt"], c["teacher"]):
        if e[0] == "bind" and blocks.get(e[1][1]) == "sort":
            forms["form" if any(t in FORMS for t in e[1]) else "element-wise"] += 1
print("teacher's sort lists in the eval set:", dict(forms))

# error loops: a reply that keeps writing refused skeletons (the error-recovery habit without a right retry)
loops = Counter()
same = Counter()
errs_per_row = []
for r in rows:
    c = cases[r["id"]]
    mev = events(c["prompt"], r["reply"])
    errs = [tuple(e[1]) for e in mev if e[0] == "bind" and (not e[2] or e[2][0] != bl.GO)]
    errs_per_row.append(len(errs))
    if len(errs) >= 3:
        loops[r["length"]] += 1
        same[len(set(errs)) == 1] += 1
n_loop = sum(loops.values())
print(f"\nERROR LOOPS: {n_loop} replies with >= 3 refused skeletons (per length {dict(sorted(loops.items()))});",
      f"the same skeleton repeated: {same[True]}, varied: {same[False]};",
      f"refused skeletons per reply: 0: {errs_per_row.count(0)}, 1-2: {sum(1 for x in errs_per_row if 1 <= x <= 2)}, "
      f"3+: {n_loop}, max {max(errs_per_row)}")
recovered = sum(1 for r in rows for c in [cases[r['id']]]
                if any(e[0] == 'bind' and (not e[2] or e[2][0] != bl.GO) for e in events(c['prompt'], r['reply'])) and r['answer_ok'])
print(f"replies with a refused skeleton that still ended right: {recovered}")
