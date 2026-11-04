"""Teaching a merged model to call the in-weights speller (docs/tfs_spell.md "A toy run"): SFT data in the trainer's
format and a held-out evaluation, like tfs/calc_sft.py for the calculator.

A turn: the user asks about a word (one to three of the vocabulary's word tokens: "rose river" is the word
roseriver), with the speller's call token in the question since the toy word-level tokenizer has no "spell" or
"letter"; the reply is the call, the forced answer, and a restatement copied out of it:

    <|user|> what is <|spell_count|> <|spell_r|> <|spell_in|> rose river ? <|end|>
    <|assistant|> <|spell_count|> <|spell_r|> <|spell_in|> rose river <|spell_eq|> [2 <|spell_done|>] is 2 . <|end|>
    <|assistant|> <|spell|> rose <|spell_eq|> [r o s e <|spell_done|>] is r o s e . <|end|>
    <|assistant|> <|spell_at|> 9 <|spell_in|> rose <|spell_eq|> [<|spell_err|>] i do not know . <|end|>

([..]: forced by the net, mask 0; letters and digits are the tool's own tokens, or "a" / "i", the toy's single-letter
words.) Small-talk turns make no call. The evaluation generates every reply greedily with the tools beside the model
and scores the call, the whole reply and the answer (the restated one is the true one); --no-tools runs the same model
without the nets. At every position where no tool fires it also checks the merged logits against the base decoder's.

Python because it encodes with the run's Hugging Face tokenizer and runs the numpy decoders (as tfs/calc_sft.py).

    uv run python -m tfs.spell_sft data --tokenizer RUN/tokenizer.json --out DIR --sessions 12000
    uv run python -m tfs.spell_sft score RUN/step_N --n 200 [--no-tools]
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from tern import intref as R

from . import echo as EC
from . import sft
from . import spell as SP
from . import tools as TL

KINDS = ["count", "count", "spell", "rev", "at", "len"]       # count twice: the question this tool is for


def problem(rng, lay, words, nw=3):
    """(kind, word tokens, arg): arg is the letter token (count) or the index (at)."""
    kind = KINDS[int(rng.integers(len(KINDS)))]
    w = [int(rng.choice(words)) for _ in range(int(rng.integers(1, nw + 1)))]
    ls = [x for t in w for x in lay.lets[t]]
    arg = None
    if kind == "count":
        v = ls[int(rng.integers(len(ls)))] if rng.random() < 0.7 else int(rng.integers(1, 27))
        arg = lay.letters[v - 1] if rng.random() < 0.5 and lay.letters[v - 1] < lay.lo else lay.own_letters[v - 1]
    elif kind == "at":
        arg = int(rng.integers(1, len(ls) + 1)) if rng.random() < 0.85 else len(ls) + int(rng.integers(1, 4))
    return kind, w, arg


def turn(lay, enc, tm, kind, w, arg, direct=False, elay=None):
    """(user ids, reply ids, reply mask) of one speller turn (the forced tokens from the spec). direct: the baseline
    without the tool, the reply is the answer itself (` is ANSWER .`), every token trained. elay: the echo's layout
    (docs/tfs_echo.md): the answer is restated as ` is <|result|> [ANSWER <|result_end|>] .` (forced), not retyped."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    call = lay.call(kind, w, arg)
    user = [U, *enc(" what is"), *call[:-1], *enc(" ?"), E, A]
    resp = SP.respond(lay, [0, *call], len(call))
    tail = enc(" i do not know .") if resp == [lay.ERR] else [*enc(" is"), *resp[:-1], *enc(" .")]
    tmask = [1] * len(tail)
    if elay is not None and resp != [lay.ERR] and not direct:
        ei, em = EC.restate(elay, resp[:-1])
        tail = [*enc(" is"), *ei, *enc(" .")]
        tmask = [1] * len(enc(" is")) + em + [1] * len(enc(" ."))
    if direct:
        return user, tail + [E], [1] * (len(tail) + 1)
    reply = call + resp + tail + [E]
    mask = [1] * len(call) + [0] * len(resp) + tmask + [1]
    return user, reply, mask


def word_tokens(lay):
    return sorted(t for t in lay.lets if t < lay.lo and lay.texts[t] is not None)


def session(rng, lay, enc, tm, words, direct=False, elay=None):
    ids, mask = [0], [0]
    for _ in range(int(rng.integers(1, 5))):
        if rng.random() < 0.8:
            u, r, m = turn(lay, enc, tm, *problem(rng, lay, words), direct=direct, elay=elay)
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


def layout_of(step_or_tokenizer):
    """The speller's layout of a merged step (its spell/spell.json)."""
    p = Path(step_or_tokenizer)
    for d in (p, p.parent):
        if (d / "tools.json").exists():
            return TL.Toolset.load(d).get("spell").lay
    raise FileNotFoundError(f"{p}: no merged step with the speller")


def build(step, tokenizer_path, out, sessions, valid, seed=0, direct=False, echo=True):
    tok, enc = _tok(tokenizer_path)
    lay, tm = layout_of(step), sft.template(tok)
    elay = EC.layout_of(tok) if echo and not direct else None       # restate through the echo when merged with it
    assert tok.token_to_id("<|spell|>") == lay.lo
    words = word_tokens(lay)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m = session(rng, lay, enc, tm, words, direct, elay)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "spell-direct" if direct else "spell-sft", "lo": lay.lo,
                                               "echo": elay is not None, **stats}, indent=1))
    return stats


def evaluate(step, n=200, use_tools=True, seed=12345, direct=False):
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay = ts.get("spell").lay
    elay = ts.get("echo").lay if ts.get("echo") is not None and not direct else None
    words = word_tokens(lay)
    tm = sft.template(tok)
    E = tm["end"]
    why = {}                                       # the echo's error breakdown (EC.classify) of wrong answers
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    samples = []
    tot = dict(turns=0, tool_turns=0, call=0, reply=0, answer=0, forced=0, forced_ok=0, silent=0, silent_exact=0)
    by_kind = {}
    for s in range(n):
        d = m.decoder(tmax=2048)
        specs = [t.spec() for t in ts.tools]
        for sp in specs:
            if hasattr(sp, "strict") and not use_tools:
                sp.strict = False       # alone, the model may leave a filesystem response it started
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
            kind = None
            if rng.random() < 0.85:
                kind, w, arg = problem(rng, lay, words)
                u, want, _ = turn(lay, enc, tm, kind, w, arg, direct, elay)
            else:
                q, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                u = [tm["user"], *enc(" " + q), E, tm["assistant"]]
                want = enc(" " + ans) + [E]
            for x in u:
                nxt = feed(x)
            got = []
            while len(got) < 96:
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
            if kind is not None:
                tot["tool_turns"] += 1
                k = want.index(lay.EQ) + 1 if lay.EQ in want else 0
                ok = answer_of(enc, got) == answer_of(enc, want)
                tot["call"] += int(got[:k] == want[:k])
                tot["answer"] += int(ok)
                if elay is not None and not ok:
                    c = "no_answer_wanted"
                    if lay.DONE in want:
                        c = EC.classify(elay, got, _span(lay, want), _span(lay, got), got[:k] == want[:k])
                    why[c] = why.get(c, 0) + 1
                bk = by_kind.setdefault(kind, [0, 0])
                bk[0] += int(ok)
                bk[1] += 1
        if len(samples) < 3:
            samples.append(tok.decode(d.decs[0].tokens, skip_special_tokens=False))
    summ = {k: tot[k] / max(tot["tool_turns" if k in ("call", "answer") else "turns"], 1)
            for k in ("call", "reply", "answer")}
    summ.update(forced_exact=tot["forced_ok"] / max(tot["forced"], 1),
                silent_exact=tot["silent_exact"] / max(tot["silent"], 1) if use_tools else None,
                sessions=n, tools=use_tools, answer_by_kind={k: f"{a}/{b}" for k, (a, b) in sorted(by_kind.items())})
    if elay is not None:
        summ["echo_errors"] = why
    return {"summary": summ, "totals": tot, "samples": samples}


def _span(lay, reply):
    """The speller's answer in a reply (between <|spell_eq|> and <|spell_done|>), or None."""
    if lay.EQ not in reply:
        return None
    e = reply.index(lay.EQ)
    return reply[e + 1:reply.index(lay.DONE, e)] if lay.DONE in reply[e:] else None


def demo(step, questions):
    """Each question (kind, words, arg: a letter for count, an index for at) asked of the merged model with the nets
    and of the same model alone: the decoded replies."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    m = ToolModel(step)
    lay = m.tools.get("spell").lay
    tm = sft.template(tok)
    out = []
    for kind, words, arg in questions:
        w = enc(" " + words)
        a = lay.own_letters[SP.ABC.index(arg)] if kind == "count" else arg
        u, want, _ = turn(lay, enc, tm, kind, w, a)
        row = {"question": tok.decode(u, skip_special_tokens=False), "true": tok.decode(want, skip_special_tokens=False)}
        for use in (True, False):
            d = m.decoder(tmax=512)
            lg = d.feed([0, *u])
            got = []
            while len(got) < 64:
                t = int(np.argmax(lg if use else d.last[0]))
                got.append(t)
                lg = d.step(t)
                if t == tm["end"]:
                    break
            row["with the net" if use else "model alone"] = tok.decode(got, skip_special_tokens=False)
        out.append(row)
    return out


def answer_of(enc, reply):
    """The restated answer: the tokens between the last ' is' and the ' .' after it (None if absent; the error
    reply ' i do not know .' is its own answer)."""
    is_, dot = enc(" is")[0], enc(" .")[0]
    dk = enc(" i do not know .")
    if any(reply[j:j + len(dk)] == dk for j in range(len(reply))):
        return "err"
    try:
        j = len(reply) - 1 - reply[::-1].index(is_)
        return tuple(reply[j + 1:reply.index(dot, j)])
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("step", help="the merged step (its speller's layout)")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=12000)
    a1.add_argument("--valid", type=int, default=300)
    a1.add_argument("--direct", action="store_true", help="the baseline: answers trained directly, no calls")
    a1.add_argument("--no-echo", action="store_true", help="retype the answer even if the tokenizer has <|result|>")
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=200)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--direct", action="store_true", help="score a --direct baseline (no calls expected)")
    a2.add_argument("--out", default=None)
    a3 = sub.add_parser("demo")
    a3.add_argument("step")
    a3.add_argument("question", nargs="+", help="KIND:WORDS[:ARG], e.g. count:rose river:r  spell:filesystem  at:pine:3")
    a = ap.parse_args()
    if a.cmd == "demo":
        qs = []
        for q in a.question:
            p = q.split(":")
            qs.append((p[0], p[1], (int(p[2]) if p[0] == "at" else p[2]) if len(p) > 2 else None))
        for row in demo(a.step, qs):
            print("\n".join(f"{k:>13}: {v}" for k, v in row.items()) + "\n")
    elif a.cmd == "data":
        print(json.dumps(build(a.step, a.tokenizer, a.out, a.sessions, a.valid, direct=a.direct, echo=not a.no_echo)))
    else:
        r = evaluate(a.step, a.n, not a.no_tools, direct=a.direct)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
