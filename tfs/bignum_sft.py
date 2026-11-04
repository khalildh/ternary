"""Teaching a merged model to call the digit-serial arithmetic tool (docs/tfs_bignum.md): SFT data in the trainer's
format and a held-out evaluation, like tfs/calc_sft.py for the calculator.

A turn: the user asks `what is A op B ?` (the tool's digit and operator tokens: the toy word-level tokenizer has no
digits), and the reply is the call, then the tool's response (rows, the answer, <|big_done|>), then <|end|>:

    <|user|> what is 5 1 <|big_mul|> 3 3 ? <|end|>
    <|assistant|> <|big|> 5 1 <|big_mul|> 3 3 <|big_eq|> [<|big_row|> c.. d.. <|big_row|> c.. d.. <|big_ans|> 1 6 8 3
        <|big_done|>] <|end|>

The forced part is long (the whole schoolbook computation), so the reply does not restate the result: the answer is
the tokens between <|big_ans|> and <|big_done|>. `--train-forced` (the default) gives the forced tokens mask 1, so the
same model, run without the nets (`score --no-tools`), has learned to write the rows and the answer itself: the
baseline is the model doing the same digit-serial computation on its own. Small-talk turns make no call.

Python because it encodes with the run's Hugging Face tokenizer and runs the numpy decoders (as tfs/calc_sft.py).

    uv run python -m tfs.bignum_sft data --tokenizer RUN/tokenizer.json --out DIR --sessions 20000
    uv run python -m tfs.bignum_sft score RUN/step_N --n 100 [--no-tools] [--digits 20]
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from tern import intref as R

from . import bignum as BG
from . import echo as EC
from . import sft
from . import tools as TL


def problem(rng, nd=24, nmul=6, lens=None, ops=BG.OPS[:4]):
    """(a, op, b): add / sub / cmp with 1..nd-digit operands (half of them 1..8), mul with a 1..nd and a 1..nmul-digit
    operand; lens = (la, lb) fixes the lengths."""
    op = ops[int(rng.integers(len(ops)))]
    if lens is not None:
        la, lb = lens
    else:
        top = nd if rng.random() < 0.5 else min(8, nd)
        la = int(rng.integers(1, top + 1))
        lb = int(rng.integers(1, (nmul if op == "mul" else top) + 1))
    if op == "mul" and lens is None and rng.random() < 0.5:
        la, lb = lb, la
    if op == "div":
        lb = min(lb, BG.DB)
    a, b = BG.operand(rng, la), BG.operand(rng, lb)
    if op == "div" and b == 0:
        b = 7
    if op in ("sub", "cmp") and rng.random() < 0.15:
        b = a
    return a, op, b


def turn(lay, enc, tm, a, op, b, elay=None):
    """(user ids, reply ids, forced flags) of one turn (the forced tokens from the spec). elay: the echo's layout
    (docs/tfs_echo.md): after the tool's response the answer is restated, " is <|result|> [ANSWER <|result_end|>] ."
    (the echo copies only the answer after <|big_ans|>, never the rows)."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    call = lay.call(a, op, b)
    user = [U, *enc(" what is"), *call[1:-1], *enc(" ?"), E, A]
    _, resp = BG.run(lay, [0, *call])
    tail, tf = [], []
    if elay is not None and resp[-1:] == [lay.DONE]:
        ei, em = EC.restate(elay, resp[resp.index(lay.ANS) + 1:-1])
        tail = [*enc(" is"), *ei, *enc(" .")]
        tf = [0] * len(enc(" is")) + [1 - x for x in em] + [0] * len(enc(" ."))
    reply = call + resp + tail + [E]
    forced = [0] * len(call) + [1] * len(resp) + tf + [0]
    return user, reply, forced


def session(rng, lay, enc, tm, nd=24, nmul=6, train_forced=True, elay=None):
    ids, mask = [0], [0]
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.85:
            u, r, f = turn(lay, enc, tm, *problem(rng, nd, nmul), elay=elay)
            m = [1 if (train_forced or not x) else 0 for x in f]
        else:
            q, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            u = [tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]
            r = enc(" " + a) + [tm["end"]]
            m = [1] * len(r)
        ids += u + r
        mask += [0] * len(u) + m
    return ids, mask


def _tok(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    return tok, (lambda s: tok.encode(s, add_special_tokens=False).ids)


def layout_of(tok):
    lo = tok.token_to_id("<|big|>")
    assert lo is not None, "a tokenizer grown by tfs/merge.py --tools ...,big"
    return BG.Layout(lo)


def build(tokenizer_path, out, sessions, valid, seed=0, nd=24, nmul=6, train_forced=True, echo=True):
    tok, enc = _tok(tokenizer_path)
    lay, tm = layout_of(tok), sft.template(tok)
    elay = EC.layout_of(tok) if echo else None          # restate through the echo when the tokenizer has it
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m = session(rng, lay, enc, tm, nd, nmul, train_forced, elay)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "big-sft", "lo": lay.lo, "nd": nd, "nmul": nmul,
                                               "train_forced": train_forced, "echo": elay is not None, **stats},
                                              indent=1))
    return stats


def evaluate(step, n=100, use_tools=True, seed=12345, nd=24, nmul=6, lens=None, check_silent=True, log=None,
             given_call=False, ops=BG.OPS[:4]):
    """Held-out turns, generated greedily (with the nets, or the same model alone). lens = (la, lb): every problem at
    those operand lengths (the long-number demo). given_call: the call is fed (teacher-forced), the rest generated:
    the tool's part, and the model's <|end|> after it, without the model's copying of the operands."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    m = ToolModel(step)
    ts = m.tools
    for t in ts.tools:                     # no mounted files here: every net decodes with preallocated caches
        t.net.decoder = (lambda net=t.net: BG.fast_decoder(net))
    lay = ts.get("big").lay
    elay = ts.get("echo").lay if ts.get("echo") is not None else None
    why = {}                               # the echo's breakdown (EC.classify) of the restatements
    tm = sft.template(tok)
    E = tm["end"]
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    samples = []
    tot = dict(turns=0, calls=0, call=0, answer=0, reply=0, end=0, forced=0, forced_ok=0, silent=0, silent_exact=0)
    by_op = {op: [0, 0] for op in BG.OPS}
    t0 = time.time()
    for s in range(n):
        a, op, b = problem(rng, nd, nmul, lens, ops)
        u, want, _ = turn(lay, enc, tm, a, op, b, elay)
        d = m.decoder(tmax=len(u) + len(want) + 64)
        specs = [t.spec() for t in ts.tools]
        lg = None

        def feed(x):
            nonlocal lg
            got = [sp.feed(x) for sp in specs] if use_tools else []    # alone: nothing is forced (the
            # filesystem's spec would refuse a transcript that leaves its forced tokens)
            lg = d.step(x)
            if use_tools and check_silent:
                if not any(f for _, f in d.outs.values()):
                    tot["silent"] += 1
                    base = d.last[0]
                    tot["silent_exact"] += int(np.array_equal(lg[~res], base[~res]) and
                                               np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32)))
            return next((g for g in got if g is not None), None)

        nxt = None
        for x in [0, *u]:
            nxt = feed(x)
        got = []
        k = want.index(lay.EQ) + 1
        while len(got) < len(want) + 16:
            logits = lg if use_tools else d.last[0]
            t = want[len(got)] if given_call and len(got) < k else int(np.argmax(logits))
            if nxt is not None and use_tools:
                tot["forced"] += 1
                tot["forced_ok"] += int(t == nxt)
            got.append(t)
            nxt = feed(t)
            if t == E:
                break
        ok_ans = BG.answer_of(lay, got) == BG.answer_of(lay, want)
        tot["turns"] += 1
        tot["calls"] += 1
        tot["call"] += int(got[:k] == want[:k])
        tot["answer"] += int(ok_ans)
        tot["reply"] += int(got == want)
        tot["end"] += int(got[-1:] == [E])
        if elay is not None:                         # the restatement: the echoed answer is the true one
            true = want[want.index(lay.ANS) + 1:want.index(lay.DONE)] if lay.DONE in want else None
            span = got[got.index(lay.ANS) + 1:got.index(lay.DONE, got.index(lay.ANS))] \
                if lay.ANS in got and lay.DONE in got[got.index(lay.ANS):] else None
            c = EC.classify(elay, got, true, span, got[:k] == want[:k]) if true is not None else "no_answer_wanted"
            why[c] = why.get(c, 0) + 1
            tot["restated"] = tot.get("restated", 0) + int(c == "ok")
        by_op[op][0] += 1
        by_op[op][1] += int(ok_ans)
        if len(samples) < 3:
            samples.append({"a": a, "op": op, "b": b, "true": BG.true_result(a, op, b),
                            "got": lay.text(BG.answer_of(lay, got) or []), "tokens": len(got),
                            "reply": tok.decode(got[:48], skip_special_tokens=False)})
        if log:
            log(f"{s + 1}/{n} {op} {len(str(a))}x{len(str(b))} answer {ok_ans} ({time.time() - t0:.0f}s)")
    summ = {k: tot[k] / max(tot["calls"], 1) for k in ("call", "answer", "reply", "end")}
    summ.update(forced_exact=tot["forced_ok"] / max(tot["forced"], 1) if use_tools else None,
                silent_exact=tot["silent_exact"] / max(tot["silent"], 1) if use_tools and check_silent else None,
                by_op={k: v[1] / max(v[0], 1) for k, v in by_op.items() if v[0]}, sessions=n, tools=use_tools,
                given_call=given_call, lens=lens)
    if elay is not None:
        summ.update(restated=tot.get("restated", 0) / max(tot["calls"], 1), echo=why)
    return {"summary": summ, "totals": tot, "samples": samples}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=20000)
    a1.add_argument("--valid", type=int, default=300)
    a1.add_argument("--digits", type=int, default=24, help="add / sub / cmp operand digits at most")
    a1.add_argument("--mul-digits", type=int, default=6, help="the shorter multiplication operand's digits at most")
    a1.add_argument("--mask-forced", action="store_true", help="mask 0 on the forced tokens (as tfs/calc_sft.py)")
    a1.add_argument("--no-echo", action="store_true", help="no restatement even if the tokenizer has <|result|>")
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=100)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--digits", type=int, default=24)
    a2.add_argument("--mul-digits", type=int, default=6)
    a2.add_argument("--lens", default=None, help="LA,LB: every problem at these operand lengths")
    a2.add_argument("--no-silent-check", action="store_true")
    a2.add_argument("--given-call", action="store_true", help="feed the call; generate the rest")
    a2.add_argument("--ops", default="add,sub,mul,cmp")
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        print(json.dumps(build(a.tokenizer, a.out, a.sessions, a.valid, nd=a.digits, nmul=a.mul_digits,
                               train_forced=not a.mask_forced, echo=not a.no_echo)))
    else:
        lens = tuple(int(x) for x in a.lens.split(",")) if a.lens else None
        r = evaluate(a.step, a.n, not a.no_tools, nd=a.digits, nmul=a.mul_digits, lens=lens,
                     check_silent=not a.no_silent_check, log=lambda s: print(s, flush=True),
                     given_call=a.given_call, ops=tuple(a.ops.split(",")))
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
