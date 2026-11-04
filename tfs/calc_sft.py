"""Teaching a merged model to call the in-weights calculator (docs/tfs_tools.md "A toy run"): SFT data in the trainer's
format and a held-out evaluation, like tfs/sft.py and tfs/evaluate.py for the filesystem.

A turn: the user asks for `A op B` (the tool's digit tokens; the operator as the tool's operator token, since the toy
word-level tokenizer has no "+"), and the reply is

    <|calc|> A op B <|calc_eq|> [R <|calc_done|>] A op B is R . <|end|>          [..]: forced by the net, mask 0
    <|calc|> A <|calc_div|> B <|calc_eq|> [<|calc_err|>] i do not know . <|end|>   (an inexact division)

so the model writes the call and then restates the result it reads from the forced tokens; small-talk turns make no
call. The evaluation generates every reply greedily with the tools beside the model and scores the call, the whole
reply and the answer (the restated R is the true result); --no-tools runs the same model without the nets. At every
position where no tool fires it also checks the merged logits against the base decoder's: equal on every token a
model writes, B nb lower on the reserved ones.

Python because it encodes with the run's Hugging Face tokenizer and runs the numpy decoders (as tfs/sft.py).

    uv run python -m tfs.calc_sft data --tokenizer RUN/tokenizer.json --out DIR --sessions 20000
    uv run python -m tfs.calc_sft score RUN/step_N --n 200 [--no-tools]
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from tern import intref as R

from . import calc as C
from . import echo as EC
from . import sft
from . import tools as TL

OPS = ["add", "sub", "mul", "div"]


def problem(rng, nd=4):
    op = OPS[int(rng.integers(4))]
    a = C.operand(rng, int(rng.integers(1, nd + 1)))
    b = C.operand(rng, int(rng.integers(1, nd + 1)))
    if op == "div":
        b = max(b % 1000, 1)
        if rng.random() < 0.8:
            a = b * int(rng.integers(0, 10 ** int(rng.integers(1, 4))))
    return a, op, b


def turn(lay, enc, tm, a, op, b, elay=None):
    """(user ids, reply ids, reply mask) of one calculator turn (the forced tokens from the spec). elay: the echo's
    layout (docs/tfs_echo.md): the result is restated as "A op B is <|result|> [R <|result_end|>] ." (forced)."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    opt = {v: k for k, v in lay.ops.items()}[op]
    na, nb = lay.number(a), lay.number(b)
    user = [U, *enc(" what is"), *na, opt, *nb, *enc(" ?"), E, A]
    call = [lay.CALC, *na, opt, *nb, lay.EQ]
    resp = C.respond(lay, [0, *call], len(call))
    tail = (enc(" i do not know .") if resp == [lay.ERR] else [*na, opt, *nb, *enc(" is"), *resp[:-1], *enc(" .")])
    tmask = [1] * len(tail)
    if elay is not None and resp != [lay.ERR]:
        ei, em = EC.restate(elay, resp[:-1])
        head = [*na, opt, *nb, *enc(" is")]
        tail = [*head, *ei, *enc(" .")]
        tmask = [1] * len(head) + em + [1] * len(enc(" ."))
    reply = call + resp + tail + [E]
    mask = [1] * len(call) + [0] * len(resp) + tmask + [1]
    return user, reply, mask


def session(rng, lay, enc, tm, nd=4, elay=None):
    ids, mask = [0], [0]
    for _ in range(int(rng.integers(1, 5))):
        if rng.random() < 0.8:
            u, r, m = turn(lay, enc, tm, *problem(rng, nd), elay=elay)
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
    lo = tok.token_to_id("<|calc|>")
    assert lo is not None, "a tokenizer grown by tfs/merge.py --tools ...,calc"
    return C.Layout(lo)


def build(tokenizer_path, out, sessions, valid, seed=0, nd=4, echo=True):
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
            a, m = session(rng, lay, enc, tm, nd, elay)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "calc-sft", "lo": lay.lo, "echo": elay is not None, **stats},
                                              indent=1))
    return stats


def evaluate(step, n=200, use_tools=True, seed=12345, nd=4, echo=None):
    """echo: whether the replies restate through the echo (None: if the step has it; False: retyped, for a model
    trained without the echo and merged with it)."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay = ts.get("calc").lay
    elay = ts.get("echo").lay if ts.get("echo") is not None and echo is not False else None
    why = {}                                       # the echo's error breakdown (EC.classify) of wrong answers
    tm = sft.template(tok)
    E = tm["end"]
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    samples = []
    tot = dict(turns=0, calc_turns=0, call=0, reply=0, answer=0, forced=0, forced_ok=0, silent=0, silent_exact=0)
    for s in range(n):
        d = m.decoder(tmax=2048)
        specs = [t.spec() for t in ts.tools]
        lg = None

        def feed(x):
            nonlocal lg
            got = [sp.feed(x) for sp in specs]
            lg = d.step(x)
            if use_tools:
                fired = any(f for _, f in d.outs.values())
                if not fired:
                    tot["silent"] += 1
                    base = d.last[0]
                    tot["silent_exact"] += int(np.array_equal(lg[~res], base[~res]) and
                                               np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32)))
            return next((g for g in got if g is not None), None)

        nxt = feed(0)
        for _ in range(int(rng.integers(1, 4))):
            if rng.random() < 0.85:
                a, op, b = problem(rng, nd)
                u, want, _ = turn(lay, enc, tm, a, op, b, elay)
            else:
                q, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                u = [tm["user"], *enc(" " + q), E, tm["assistant"]]
                want, op = enc(" " + ans) + [E], None
            for x in u:
                nxt = feed(x)
            got = []
            while len(got) < 64:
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
            if op is not None:
                tot["calc_turns"] += 1
                k = want.index(lay.EQ) + 1
                tot["call"] += int(got[:k] == want[:k])
                ok = answer_of(lay, enc, got) == answer_of(lay, enc, want)
                tot["answer"] += int(ok)
                if elay is not None and not ok:
                    c = "no_answer_wanted"
                    if lay.DONE in want:
                        c = EC.classify(elay, got, _span(lay, want), _span(lay, got), got[:k] == want[:k])
                    why[c] = why.get(c, 0) + 1
        if len(samples) < 3:
            samples.append(tok.decode(d.decs[0].tokens, skip_special_tokens=False))
    summ = {k: tot[k] / max(tot["calc_turns" if k in ("call", "answer") else "turns"], 1)
            for k in ("call", "reply", "answer")}
    summ.update(forced_exact=tot["forced_ok"] / max(tot["forced"], 1),
                silent_exact=tot["silent_exact"] / max(tot["silent"], 1) if use_tools else None,
                sessions=n, tools=use_tools)
    if elay is not None:
        summ["echo_errors"] = why
    return {"summary": summ, "totals": tot, "samples": samples}


def _span(lay, reply):
    """The calculator's answer in a reply (between <|calc_eq|> and <|calc_done|>), or None."""
    if lay.EQ not in reply:
        return None
    e = reply.index(lay.EQ)
    return reply[e + 1:reply.index(lay.DONE, e)] if lay.DONE in reply[e:] else None


def answer_of(lay, enc, reply):
    """The restated result: the tokens between ' is' and ' .' after the forced response (None if absent)."""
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
    a1.add_argument("--sessions", type=int, default=20000)
    a1.add_argument("--valid", type=int, default=500)
    a1.add_argument("--digits", type=int, default=4, help="operand digits at most")
    a1.add_argument("--no-echo", action="store_true", help="retype the result even if the tokenizer has <|result|>")
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=200)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--digits", type=int, default=4)
    a2.add_argument("--no-echo", action="store_true", help="score retyped restatements (a model trained without "
                    "the echo, merged with it)")
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        print(json.dumps(build(a.tokenizer, a.out, a.sessions, a.valid, nd=a.digits, echo=not a.no_echo)))
    else:
        r = evaluate(a.step, a.n, not a.no_tools, nd=a.digits, echo=False if a.no_echo else None)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
