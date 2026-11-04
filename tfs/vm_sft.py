"""Teaching a merged model to use the interpreter in its weights (docs/tfs_vm.md "A toy run"): SFT data in the trainer's
format and a held-out evaluation, like tfs/calc_sft.py for the calculator.

A turn: the user asks for one of four functions of numbers written in the interpreter's digit tokens (the toy
word-level tokenizer has no digits; the four task words are base tokens: the toy's unused slots, renamed by `data`),
and the reply is the program, the forced run (mask 0), and the result restated from the context:

    <|user|> what is sum 1 2 ? <|end|>
    <|assistant|> <|run|> set b 1 dig b 2 add a b sub b 1 jnz b 2 <|go|> [0 =b @1 1 2 =b @2 ... halt 7 8 done] is 7 8 . <|end|>

    sum N       1 + .. + N                    fact N   N!  (10! and more: an error, "i do not know .")
    fib N       the N-th Fibonacci number     gcd X and Y    by Euclid

Python because it encodes with the run's Hugging Face tokenizer and runs the numpy decoders (as tfs/calc_sft.py).

    uv run python -m tfs.vm_sft data --tokenizer RUN/tokenizer.json --out DIR --sessions 8000
    uv run python -m tfs.vm_sft score RUN/step_N --n 100 [--no-tools]
    uv run python -m tfs.vm_sft data ... --direct; score RUN-direct/step_N --direct     # the no-tool baseline

The score: the program (the template's tokens, and semantically: `judge` runs the model's program and the reference
with tfs.vm.execute on the session's input and on 7 others), the answer (the restated result is the true one), the
whole reply; with the nets, every forced token the spec's and the logits where no tool fires the base's.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from tern import intref as R

from . import echo as EC
from . import sft
from . import tools as TL
from . import vm as M

TASKS = ["sum", "fact", "fib", "gcd"]
WORDS = {"sum": "sum", "fact": "factorial", "fib": "fib", "gcd": "gcd"}
LIMITS = {"sum": 12, "fact": 11, "fib": 10, "gcd": 99}


def problem(rng, limits=LIMITS):
    k = TASKS[int(rng.integers(len(TASKS)))]
    if k == "gcd":
        g = int(rng.integers(1, 10))
        return k, (g * int(rng.integers(1, limits[k] // g + 1)), g * int(rng.integers(1, limits[k] // g + 1)))
    return k, (int(rng.integers(1 if k != "fib" else 0, limits[k] + 1)),)


UNSEEN = {"sum": (13, 60), "fib": (11, 25)}
WIDE = {"sum": 60, "fact": 11, "fib": 25, "gcd": 99}       # `data --wide` (the unseen inputs are then not unseen)      # inputs past the training range (results up to 1830, 75025)


def unseen(rng):
    """A question whose input is outside the SFT data's range (sum, fib): a direct answer cannot be memorized."""
    k = ["sum", "fib"][int(rng.integers(2))]
    return k, (int(rng.integers(UNSEEN[k][0], UNSEEN[k][1] + 1)),)


def answer(k, args):
    return {"sum": lambda n: n * (n + 1) // 2, "fact": math.factorial, "fib": lambda n: _fib(n),
            "gcd": math.gcd}[k](*args)


def _fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def turn(lay, enc, tm, k, args, direct=False, elay=None):
    """(user ids, reply ids, reply mask) of one interpreter turn (the forced run from the spec). direct: the baseline's
    reply, the result with no program (" is R ." / " i do not know ."). elay: the echo's layout (docs/tfs_echo.md):
    the result is restated as " is <|result|> [R <|result_end|>] ." (the echo forces the copy), not retyped."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    num = [lay.digits[int(ch)] for ch in str(args[0])]
    q = [*enc(" what is " + WORDS[k]), *num]
    if k == "gcd":
        q += [*enc(" and"), *[lay.digits[int(ch)] for ch in str(args[1])]]
    user = [U, *q, *enc(" ?"), E, A]
    call = lay.program(M.PROGRAMS[k](*args))
    trace = M.execute(lay, call[1:-1])
    tmask = None
    if trace[-1] == lay.DONE:
        h = len(trace) - 1 - trace[::-1].index(lay.HALT)
        tail = [*enc(" is"), *trace[h + 1:-1], *enc(" .")]
        if elay is not None and not direct:
            ei, em = EC.restate(elay, trace[h + 1:-1])
            tail = [*enc(" is"), *ei, *enc(" .")]
            tmask = [1] * len(enc(" is")) + em + [1] * len(enc(" ."))
    else:
        tail = enc(" i do not know .")
    if direct:
        return user, tail + [E], [1] * (len(tail) + 1)
    reply = call + trace + tail + [E]
    mask = [1] * len(call) + [0] * len(trace) + (tmask or [1] * len(tail)) + [1]
    return user, reply, mask


def session(rng, lay, enc, tm, direct=False, elay=None, limits=LIMITS):
    ids, mask = [0], [0]
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.8:
            u, r, m = turn(lay, enc, tm, *problem(rng, limits), direct=direct, elay=elay)
        else:
            q, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            u = [tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]
            r = enc(" " + a) + [tm["end"]]
            m = [1] * len(r)
        ids += u + r
        mask += [0] * len(u) + m
    return ids, mask


def name_words(tok_json, out):
    """A copy of a word-level tokenizer with the task words that it lacks given to its unused slots ([unusedN]: base
    tokens the base model never saw)."""
    t = json.loads(Path(tok_json).read_text())
    voc = t["model"]["vocab"]
    free = sorted((i, w) for w, i in voc.items() if w.startswith("[unused"))
    for w in WORDS.values():
        if w not in voc:
            i, old = free.pop(0)
            del voc[old]
            voc[w] = i
    Path(out).write_text(json.dumps(t, ensure_ascii=False))


def _tok(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    return tok, (lambda s: tok.encode(s, add_special_tokens=False).ids)


def layout_of(tok):
    lo = tok.token_to_id("<|run|>")
    assert lo is not None, "a tokenizer grown by tfs/merge.py --tools ...,vm"
    return M.Layout(lo)


def build(tokenizer_path, out, sessions, valid, seed=0, direct=False, echo=True, limits=LIMITS):
    """echo: restate through the echo tool when the tokenizer has it (docs/tfs_echo.md)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name_words(tokenizer_path, out / "tokenizer.json")
    tok, enc = _tok(out / "tokenizer.json")
    lay, tm = layout_of(tok), sft.template(tok)
    elay = EC.layout_of(tok) if echo else None
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m = session(rng, lay, enc, tm, direct, elay, limits)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    (out / "meta.json").write_text(json.dumps({"kind": "vm-sft-direct" if direct else "vm-sft", "lo": lay.lo,
                                               "echo": elay is not None, **stats}, indent=1))
    return stats


def _value(lay, body, cap=4000):
    """The result of a program's tokens (execute), "err", or "loops" (no halt within cap steps)."""
    tr = M.execute(lay, body, cap)
    if tr and tr[-1] == lay.DONE:
        h = len(tr) - 1 - tr[::-1].index(lay.HALT)
        return lay.show(tr[h + 1:-1])
    return "err" if tr and tr[-1] == lay.ERR else "loops"


def inputs(rng, k, args, n=8):
    """The session's input of task k, then n - 1 random others."""
    out = [tuple(args)]
    while len(out) < n:
        kk, a = problem(rng)
        if kk == k:
            out.append(a)
    return out


def judge(lay, k, args, got, rng):
    """The model's program (tokens of a reply, up to its <|go|>) against the reference on the session's input and on
    other inputs: "template" (the reference's tokens), "same function" (the same results on every input: its
    constant prefix, the template's set / dig of the input, replaced by each input's), "this input only" (the right
    result here, not on another input or not comparable), "wrong" (the wrong result, an error, a loop, or no program)."""
    ref = lay.program(M.PROGRAMS[k](*args))
    if got[:len(ref)] == ref:
        return "template"
    if lay.RUN not in got or lay.GO not in got:
        return "wrong"
    body = got[got.index(lay.RUN) + 1:got.index(lay.GO)]
    if _value(lay, body) != _value(lay, ref[1:-1]):
        return "wrong"
    npre = 6 * len(args)                      # two instructions per operand
    pre = lay.program(M.PROGRAMS[k](*args))[1:1 + npre]
    if body[:npre] != pre:
        return "this input only"
    for a in inputs(rng, k, args)[1:]:
        r = lay.program(M.PROGRAMS[k](*a))[1:-1]
        if _value(lay, r[:npre] + body[npre:]) != _value(lay, r):
            return "this input only"
    return "same function"


def evaluate(step, n=100, use_tools=True, seed=12345, tok_path=None, direct=False, held_out=False, echo=True):
    """Greedy replies to held-out questions. direct: the model was trained to answer with no program (the baseline):
    the reply is scored against the direct reply. held_out: every question is `unseen` (inputs past the training
    range)."""
    from .model import ToolModel
    step = Path(step)
    tj = tok_path or next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay = ts.get("vm").lay
    elay = ts.get("echo").lay if ts.get("echo") is not None and not direct and echo else None
    tm = sft.template(tok)
    E = tm["end"]
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    samples, fails = [], []
    tot = dict(turns=0, vm_turns=0, program=0, reply=0, answer=0, forced=0, forced_ok=0, silent=0, silent_exact=0)
    sem = {c: 0 for c in ("template", "same function", "this input only", "wrong")}
    jrng = np.random.default_rng(seed + 1)
    by_task = {k: [0, 0] for k in TASKS}
    why = {}                                       # the echo's error breakdown (EC.classify) of wrong answers
    for s in range(n):
        d = m.decoder(tmax=4096)
        specs = [t.spec() for t in ts.tools]
        lg = None

        def feed(x):
            nonlocal lg
            got = [sp.feed(x) for sp in specs]
            lg = d.step(x)
            if use_tools:
                if not any(f for _, f in d.outs.values()):
                    tot["silent"] += 1
                    base = d.last[0]
                    tot["silent_exact"] += int(np.array_equal(lg[~res], base[~res]) and
                                               np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32)))
            return next((g for g in got if g is not None), None)

        nxt = feed(0)
        for _ in range(int(rng.integers(1, 3))):
            if held_out or rng.random() < 0.85:
                k, args = unseen(rng) if held_out else problem(rng)
                u, want, _ = turn(lay, enc, tm, k, args, direct, elay)
            else:
                q, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                u = [tm["user"], *enc(" " + q), E, tm["assistant"]]
                want, k = enc(" " + ans) + [E], None
            for x in u:
                nxt = feed(x)
            got = []
            while len(got) < len(want) + 64:
                logits = lg if use_tools else d.last[0]
                t = int(np.argmax(logits))
                if nxt is not None and use_tools:
                    tot["forced"] += 1
                    tot["forced_ok"] += int(t == nxt)
                got.append(t)
                nxt = feed(t)
                if t == E:
                    break
            tot["turns"] += 1
            tot["reply"] += int(got == want)
            if k is not None:
                tot["vm_turns"] += 1
                ok = int(restated(enc, got) == restated(enc, want))
                cls = None
                if not direct:
                    j = want.index(lay.GO) + 1
                    tot["program"] += int(got[:j] == want[:j])
                    cls = judge(lay, k, args, got, jrng)
                    sem[cls] += 1
                if (cls not in (None, "template") or not ok) and len(fails) < 40:
                    g = got[:got.index(lay.GO) + 1] if lay.GO in got else got
                    fails.append({"task": k, "args": list(args), "program": cls, "answer_ok": bool(ok),
                                  "want": lay.show(want[:want.index(lay.GO) + 1] if lay.GO in want else want),
                                  "got": lay.show(g), "restated": lay.show(list(restated(enc, got) or []))})
                if elay is not None and not ok:
                    c = EC.classify(elay, got, _span(lay, want), _span(lay, got), cls == "template")
                    why[c] = why.get(c, 0) + 1
                tot["answer"] += ok
                by_task[k][0] += ok
                by_task[k][1] += 1
        if len(samples) < 3:
            samples.append(tok.decode(d.decs[0].tokens, skip_special_tokens=False))
    summ = {k: tot[k] / max(tot["vm_turns" if k in ("program", "answer") else "turns"], 1)
            for k in ("program", "reply", "answer")}
    summ.update(forced_exact=tot["forced_ok"] / max(tot["forced"], 1),
                silent_exact=tot["silent_exact"] / max(tot["silent"], 1) if use_tools else None,
                by_task={k: f"{a}/{b}" for k, (a, b) in by_task.items()}, sessions=n, tools=use_tools,
                direct=direct)
    if elay is not None:
        summ["echo_errors"] = why
    if not direct:
        summ["program_semantic"] = {c: f"{v}/{tot['vm_turns']}" for c, v in sem.items()}
    return {"summary": summ, "totals": tot, "fails": fails, "samples": samples}


def _span(lay, reply):
    """The run's result in a reply (the digits between <|vm_halt|> and <|vm_done|>), or None."""
    if lay.HALT not in reply:
        return None
    h = reply.index(lay.HALT)
    return reply[h + 1:reply.index(lay.DONE, h)] if lay.DONE in reply[h:] else None


def restated(enc, reply):
    """The restated result: the tokens between the last ' is' and ' .' (None if absent)."""
    is_, dot = enc(" is")[0], enc(" .")[0]
    try:
        j = len(reply) - 1 - reply[::-1].index(is_)
        return tuple(reply[j + 1:reply.index(dot, j)])
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=8000)
    a1.add_argument("--valid", type=int, default=300)
    a1.add_argument("--direct", action="store_true", help="the baseline: answers with no program")
    a1.add_argument("--no-echo", action="store_true", help="retype the result even if the tokenizer has <|result|>")
    a1.add_argument("--wide", action="store_true", help="inputs past the old training ranges too (sum 1..60, fib "
                    "0..25, factorial 1..11, gcd up to 99): results a direct answer cannot memorize")
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=100)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--direct", action="store_true", help="score a model trained on --direct data")
    a2.add_argument("--unseen", action="store_true", help="questions with inputs past the training range")
    a2.add_argument("--no-echo", action="store_true", help="score retyped restatements (a model trained without "
                    "the echo, merged with it)")
    a2.add_argument("--tokenizer", default=None, help="the data's tokenizer.json (the task words named)")
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        print(json.dumps(build(a.tokenizer, a.out, a.sessions, a.valid, direct=a.direct, echo=not a.no_echo,
                               limits=WIDE if a.wide else LIMITS)))
    else:
        r = evaluate(a.step, a.n, not a.no_tools, tok_path=a.tokenizer, direct=a.direct,
                     held_out=a.unseen, echo=not a.no_echo)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
