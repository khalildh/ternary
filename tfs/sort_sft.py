"""Teaching a merged model to call the in-weights list tool (docs/tfs_sort.md "A toy run"): SFT data in the trainer's
format and a held-out evaluation, like tfs/calc_sft.py for the calculator.

A turn: the user asks for a list operation on a short list (the numbers in the tool's digit tokens, <|sort_sep|>
between, since the toy word-level tokenizer has no digits), and the reply is

    <|sort|> 3 1 <|sort_sep|> 7 <|sort_sep|> 3 1 <|sort_go|> [7 <|sort_sep|> 3 1 <|sort_sep|> 3 1 <|sort_done|>]
        the list is 7 <|sort_sep|> 3 1 <|sort_sep|> 3 1 . <|end|>                          [..]: forced, mask 0

so the model writes the call and then restates the answer it reads from the forced tokens; small-talk turns make no
call. The prompts: "sort L .", "sort L down .", "unique L .", "reverse L .", "smallest of L ?", "largest of L ?",
"K th largest of L ?", "how many X in L ?". The toy tokenizer lacks some of these words: `--add-words` renames unused
word ids of the run's tokenizer to them (an untrained row each, as tfs/sft.py's "forget").

The evaluation generates every reply greedily with the tools beside the model and scores the call, the whole reply
and the answer (the restated result is the true one); --no-tools runs the same model without the nets. At every
position where no tool fires it also checks the merged logits against the base decoder's.

Python because it encodes with the run's Hugging Face tokenizer and runs the numpy decoders (as tfs/calc_sft.py).

    uv run python -m tfs.sort_sft data --tokenizer RUN/tokenizer.json --out DIR --sessions 12000 [--add-words]
    uv run python -m tfs.sort_sft score RUN/step_N --n 200 [--no-tools]
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from tern import intref as R

from . import echo as EC
from . import sft
from . import sort as SO
from . import tools as TL

WORDS = ["sort", "down", "unique", "reverse", "smallest", "of", "largest", "th", "answer", "many", "in"]
PROMPT = {"sort": "sort {L} .", "desc": "sort {L} down .", "uniq": "unique {L} .", "rev": "reverse {L} .",
          "min": "smallest of {L} ?", "max": "largest of {L} ?", "kth": "{A} th largest of {L} ?",
          "count": "how many {A} in {L} ?"}
SAY = {"sort": "the list is", "desc": "the list is", "uniq": "the list is", "rev": "the list is",
       "min": "the smallest is", "max": "the largest is", "kth": "the answer is", "count": "the answer is"}
WEIGHT = {"sort": 3, "desc": 2, "uniq": 2, "rev": 2, "min": 1, "max": 1, "kth": 2, "count": 2}


def add_words(path, words=WORDS):
    """Rename unused word ids of a word-level tokenizer to `words` (those it lacks), in place."""
    d = json.loads(Path(path).read_text())
    vocab = d["model"]["vocab"]
    free = sorted((i, w) for w, i in vocab.items() if w.startswith("[unused"))
    new = [w for w in words if w not in vocab]
    assert len(new) <= len(free), "not enough unused ids"
    for w, (i, old) in zip(new, free):
        del vocab[old]
        vocab[w] = i
    Path(path).write_text(json.dumps(d, ensure_ascii=False))
    return new


def number(rng):
    r = rng.random()
    return int(rng.integers(0, 10)) if r < 0.4 else int(rng.integers(10, 100)) if r < 0.8 else int(rng.integers(100, 1000))


def problem(rng, nmax=6):
    ops = list(WEIGHT)
    op = ops[int(rng.choice(len(ops), p=np.array([WEIGHT[o] for o in ops]) / sum(WEIGHT.values())))]
    n = int(rng.integers(2, nmax + 1))
    items = []
    for _ in range(n):
        items.append(int(rng.choice(items)) if items and rng.random() < 0.25 else number(rng))
    arg = None
    if op == "kth":
        arg = int(rng.integers(1, n + 1)) if rng.random() < 0.93 else n + 1        # out of range: an error
    elif op == "count":
        arg = int(rng.choice(items)) if rng.random() < 0.75 else number(rng)
    return op, items, arg


def listed(lay, xs):
    out = []
    for i, x in enumerate(xs):
        if i:
            out.append(lay.SEP)
        out += lay.number(x)
    return out


def turn(lay, enc, tm, op, items, arg, elay=None):
    """(user ids, reply ids, reply mask) of one list turn (the forced tokens from the spec). elay: the echo's layout
    (docs/tfs_echo.md): the answer is restated as "SAY <|result|> [answer <|result_end|>] ." (forced), not retyped."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    user = [U]
    pre, post = PROMPT[op].split("{L}")
    for part in pre.split():
        user += lay.number(arg) if part == "{A}" else enc(" " + part)
    user += listed(lay, items) + enc(post) + [E, A]
    call = lay.call(op, items, arg)
    sp = SO.Spec(lay)
    nxt = None
    for t in [0, *call]:
        nxt = sp.feed(t)
    resp = []
    while nxt is not None:
        resp.append(nxt)
        nxt = sp.feed(nxt)
    tmask = None
    if resp == [lay.ERR]:
        tail = enc(" i do not know .")
    elif elay is not None:
        ei, em = EC.restate(elay, resp[:-1])
        tail = enc(" " + SAY[op]) + ei + enc(" .")
        tmask = [1] * len(enc(" " + SAY[op])) + em + [1] * len(enc(" ."))
    else:
        tail = enc(" " + SAY[op]) + resp[:-1] + enc(" .")
    reply = call + resp + tail + [E]
    mask = [1] * len(call) + [0] * len(resp) + (tmask or [1] * len(tail)) + [1]
    return user, reply, mask


def session(rng, lay, enc, tm, nmax=6, elay=None):
    ids, mask = [0], [0]
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.8:
            u, r, m = turn(lay, enc, tm, *problem(rng, nmax), elay=elay)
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
    lo = tok.token_to_id("<|sort|>")
    assert lo is not None, "a tokenizer grown by tfs/merge.py --tools ...,sort"
    return SO.Layout(lo)


def build(tokenizer_path, out, sessions, valid, seed=0, nmax=6, echo=True):
    tok, enc = _tok(tokenizer_path)
    for w in WORDS:
        assert tok.token_to_id(w) is not None, f"the tokenizer has no {w!r} (--add-words)"
    lay, tm = layout_of(tok), sft.template(tok)
    elay = EC.layout_of(tok) if echo else None          # restate through the echo when the tokenizer has it
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m = session(rng, lay, enc, tm, nmax, elay)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "sort-sft", "lo": lay.lo, "echo": elay is not None, **stats},
                                              indent=1))
    return stats


def answer_of(enc, reply):
    """The restated result: the tokens between ' is' and ' .' after the forced response (None if absent)."""
    is_, dot = enc(" is")[0], enc(" .")[0]
    try:
        j = len(reply) - 1 - reply[::-1].index(is_)
        return tuple(reply[j + 1:reply.index(dot, j)])
    except ValueError:
        return None


def _span(lay, reply):
    """The tool's answer in a reply (between <|sort_go|> and <|sort_done|>), or None."""
    if lay.GO not in reply:
        return None
    g = reply.index(lay.GO)
    return reply[g + 1:reply.index(lay.DONE, g)] if lay.DONE in reply[g:] else None


def evaluate(step, n=200, use_tools=True, seed=12345, nmax=6):
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay = ts.get("sort").lay
    elay = ts.get("echo").lay if ts.get("echo") is not None else None
    tm = sft.template(tok)
    E = tm["end"]
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    samples = []
    tot = dict(turns=0, list_turns=0, called=0, copied=0, call=0, reply=0, answer=0, forced=0, forced_ok=0, silent=0,
               silent_exact=0)
    by_op = {o: [0, 0] for o in SO.OPS}
    why = {}                                       # the echo's error breakdown (EC.classify) of wrong answers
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
        for _ in range(int(rng.integers(1, 3))):
            if rng.random() < 0.85:
                op, items, arg = problem(rng, nmax)
                u, want, _ = turn(lay, enc, tm, op, items, arg, elay)
            else:
                q, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                u = [tm["user"], *enc(" " + q), E, tm["assistant"]]
                want, op = enc(" " + ans) + [E], None
            for x in u:
                nxt = feed(x)
            got = []
            while len(got) < 160:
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
                tot["list_turns"] += 1
                k = want.index(lay.GO) + 1
                tot["call"] += int(got[:k] == want[:k])
                if lay.GO in got:            # the restatement copies the answer the tool forced (right or not)
                    g = got.index(lay.GO)
                    end = next((i for i in range(g + 1, len(got)) if got[i] in (lay.DONE, lay.ERR)), None)
                    if end is not None and got[end] == lay.DONE:
                        tot["called"] += 1
                        said = answer_of(enc, got)
                        if elay is not None and said is not None:
                            said = tuple(EC.strip(elay, said))
                        tot["copied"] += int(said == tuple(got[g + 1:end]))
                a = int(answer_of(enc, got) == answer_of(enc, want))
                if elay is not None and not a and lay.DONE in want:
                    c = EC.classify(elay, got, _span(lay, want), _span(lay, got), got[:k] == want[:k])
                    why[c] = why.get(c, 0) + 1
                elif elay is not None and not a:
                    why["no_answer_wanted"] = why.get("no_answer_wanted", 0) + 1
                tot["answer"] += a
                by_op[op][0] += a
                by_op[op][1] += 1
        if len(samples) < 3:
            samples.append(tok.decode(d.decs[0].tokens, skip_special_tokens=False))
    summ = {k: tot[k] / max(tot["list_turns" if k in ("call", "answer") else "turns"], 1)
            for k in ("call", "reply", "answer")}
    summ.update(copied=tot["copied"] / max(tot["called"], 1),
                forced_exact=tot["forced_ok"] / max(tot["forced"], 1),
                silent_exact=tot["silent_exact"] / max(tot["silent"], 1) if use_tools else None,
                sessions=n, tools=use_tools, answer_by_op={o: f"{a}/{b}" for o, (a, b) in by_op.items()})
    if elay is not None:
        summ["echo_errors"] = why
    return {"summary": summ, "totals": tot, "samples": samples}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=12000)
    a1.add_argument("--valid", type=int, default=300)
    a1.add_argument("--items", type=int, default=6, help="items per list at most")
    a1.add_argument("--add-words", action="store_true", help="rename unused ids of the tokenizer to the prompt words")
    a1.add_argument("--no-echo", action="store_true", help="retype the answer even if the tokenizer has <|result|>")
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=200)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--items", type=int, default=6)
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        if a.add_words:
            print("added", add_words(a.tokenizer))
        print(json.dumps(build(a.tokenizer, a.out, a.sessions, a.valid, nmax=a.items, echo=not a.no_echo)))
    else:
        r = evaluate(a.step, a.n, not a.no_tools, nmax=a.items)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
