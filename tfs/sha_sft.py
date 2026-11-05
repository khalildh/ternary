"""Teaching a merged model to call the in-weights SHA-256 tool (docs/wire_sha256.md "Calling it from a model"): SFT
data in the trainer's format and a held-out evaluation, like tfs/sort_sft.py for the list tool.

A turn: the user asks for the SHA-256 of a short ASCII message, written as the tool's byte tokens (the toy's
word-level tokenizer has no characters, so the message is bytes in the prompt, as the list tool's numbers are its digit
tokens), and the reply is

    <|sha|> 70 61 72 69 73 <|sha_go|> [816 row bytes <|sha_ans|> 32 digest bytes <|sha_done|>]
        the sha-256 is <|result|> [the 32 digest bytes <|result_end|>] . <|end|>                [..]: forced, mask 0

so the model copies the message into the call and then restates the digest through the echo (docs/tfs_echo.md: the
digest is the tool's declared answer span); small-talk turns make no call. `--add-words` renames unused word ids of the
run's tokenizer to the prompt's missing words ("sha-256", "of"), untrained rows as in tfs/sort_sft.py.

The evaluation generates every reply greedily with the tools beside the model and scores the call (the message copied
byte for byte), the digest (the echoed bytes against hashlib) and the whole reply; at every forced position the
composite spec's token, at every position where no tool fires the base decoder's logits (reserved tokens B nb lower).
--no-tools runs the same model without the nets (it must write the 850 response tokens itself: the digest is then a
guess). Replies are shown with tfs/sha_tool.py `render` (the message as "ascii", the rows folded, the digest in hex).

Python because it encodes with the run's Hugging Face tokenizer, checks against hashlib and runs the numpy decoders
(as tfs/sort_sft.py).

    uv run python -m tfs.sha_sft data --tokenizer RUN/tokenizer.json --out DIR --sessions 2500 [--add-words] [--call-only P]
    uv run python -m tfs.sha_sft score RUN/step_N --n 40 [--no-tools]
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from tern import intref as R

from . import echo as EC
from . import sft
from . import sha_tool as SH
from . import sort_sft as SS
from . import tools as TL

WORDS = ["sha-256", "of"]
ASK = " what is the sha-256 of"
SAY = " the sha-256 is"
MAXLEN = 16                     # message bytes at most (one block is up to 55; the toy trained on 256-token windows)
LETTERS = "abcdefghijklmnopqrstuvwxyz"
PRINTABLE = LETTERS + LETTERS.upper() + "0123456789 .,!?-_:;'()/"


def message(rng, words=(), maxlen=MAXLEN):
    """A short ASCII message: one or two of the tokenizer's words (60%), a random lowercase string (25%), random
    printable characters (15%); 1..maxlen bytes."""
    r = rng.random()
    words = [w for w in words if w.isascii() and w.isalpha() and len(w) <= maxlen]
    if r < 0.6 and words:
        s = " ".join(words[int(rng.integers(len(words)))] for _ in range(int(rng.integers(1, 3))))
        if len(s) > maxlen:
            s = s.split()[0]
    else:
        alpha = LETTERS if r < 0.85 else PRINTABLE
        s = "".join(alpha[int(rng.integers(len(alpha)))] for _ in range(int(rng.integers(1, min(maxlen, 12) + 1))))
    return s.encode()


def response(lay, msg):
    """The forced response to <|sha|> msg <|sha_go|> (rows, <|sha_ans|>, digest, <|sha_done|>), from the spec."""
    _, out = SH.run(lay, [0, *lay.call(msg)])
    return out


def digest_span(lay, resp):
    """The digest bytes of a response (between <|sha_ans|> and <|sha_done|>), or None."""
    if lay.ANS not in resp:
        return None
    i = resp.index(lay.ANS)
    return resp[i + 1:resp.index(lay.DONE, i)] if lay.DONE in resp[i:] else None


def turn(lay, enc, tm, msg, elay):
    """(user ids, reply ids, reply mask) of one SHA-256 turn (the forced tokens from the spec)."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    user = [U, *enc(ASK), *(lay.lo + b for b in msg), *enc(" ?"), E, A]
    call = lay.call(msg)
    resp = response(lay, msg)
    ei, em = EC.restate(elay, digest_span(lay, resp))
    say, dot = enc(SAY), enc(" .")
    reply = call + resp + say + ei + dot + [E]
    mask = [1] * len(call) + [0] * len(resp) + [1] * len(say) + em + [1] * len(dot) + [1]
    return user, reply, mask


def session(rng, lay, enc, tm, elay, words, maxlen=MAXLEN, p_sha=0.75):
    ids, mask = [0], [0]
    for _ in range(int(rng.integers(1, 3))):
        if rng.random() < p_sha:
            u, r, m = turn(lay, enc, tm, message(rng, words, maxlen), elay)
        else:
            q, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            u = [tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]
            r = enc(" " + a) + [tm["end"]]
            m = [1] * len(r)
        ids += u + r
        mask += [0] * len(u) + m
    return ids, mask


def vocab_words(tok, v0):
    """The base vocabulary's plain words (the messages' words)."""
    out = []
    for i in range(v0):
        w = tok.id_to_token(i)
        if w and w.isascii() and w.isalpha() and w.islower():
            out.append(w)
    return out


def call_session(rng, lay, enc, tm, elay, words, maxlen=MAXLEN, keep=12):
    """A short session for the call alone: one SHA-256 question and the reply cut `keep` forced tokens after the go
    (the session ends there; every kept token is the spec's, mask 0). The full turn is ~900 positions of which ~20 are
    trained (the call, the restatement), so a 256-token window is mostly rows; these put the copy of the message into
    the call in most windows."""
    u, r, m = turn(lay, enc, tm, message(rng, words, maxlen), elay)
    k = r.index(lay.GO) + 1 + keep
    return [0, *u, *r[:k]], [0] * (1 + len(u)) + m[:k]


def build(tokenizer_path, out, sessions, valid, seed=0, maxlen=MAXLEN, call_only=0.0):
    """call_only: the share of sessions written as call_session (the rest: whole sessions)."""
    tok, enc = SS._tok(tokenizer_path)
    for w in WORDS:
        assert tok.token_to_id(w) is not None, f"the tokenizer has no {w!r} (--add-words)"
    lay, tm, elay = SH.layout_of(tok), sft.template(tok), EC.layout_of(tok)
    assert lay is not None, "a tokenizer grown by tfs/merge.py --tools ...,sha"
    assert elay is not None, "the restatement goes through the echo: a tokenizer with <|result|> (--tools echo)"
    words = vocab_words(tok, lay.lo)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m = call_session(rng, lay, enc, tm, elay, words, maxlen) if rng.random() < call_only else \
                session(rng, lay, enc, tm, elay, words, maxlen)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "sha-sft", "lo": lay.lo, "maxlen": maxlen, "call_only": call_only,
                                              **stats}, indent=1))
    return stats


def answer_of(enc, elay, reply):
    """The restated digest: the tokens between ' is' and ' .' after the response, echo markers removed (or None)."""
    is_, dot = enc(" is")[0], enc(" .")[0]
    try:
        j = len(reply) - 1 - reply[::-1].index(is_)
        return tuple(EC.strip(elay, reply[j + 1:reply.index(dot, j)]))
    except ValueError:
        return None


def evaluate(step, n=40, use_tools=True, seed=12345, maxlen=MAXLEN, budget=1200, log=None):
    """Greedy replies on n held-out sessions (1..2 turns, 85% SHA-256 questions). budget: tokens per reply at most."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = SS._tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay, elay = ts.get("sha").lay, ts.get("echo").lay
    words = vocab_words(tok, ts.v0)
    tm = sft.template(tok)
    E = tm["end"]
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    show = lambda ids: SH.render(lay, ids, lambda x: tok.decode(x, skip_special_tokens=False))
    samples, wrong = [], []
    tot = dict(turns=0, sha_turns=0, call=0, called=0, digest=0, tool_digest=0, reply=0, forced=0, forced_ok=0,
               silent=0, silent_exact=0, positions=0, max_pos=0,
               restated_forced=0, tail_pos=[])
    why = {}
    t0 = time.time()
    for s in range(n):
        d = m.decoder(tmax=4096)
        specs = [t.spec() for t in ts.tools] if use_tools else []      # (alone: nothing is forced)
        lg, seq = None, []

        def feed(x):
            nonlocal lg
            seq.append(int(x))
            got = [sp.feed(x) for sp in specs]
            lg = d.step(x)
            tot["positions"] += 1
            if use_tools and not any(f for _, f in d.outs.values()):
                tot["silent"] += 1
                base = d.last[0]
                tot["silent_exact"] += int(np.array_equal(lg[~res], base[~res]) and
                                           np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32)))
            return next((g for g in got if g is not None), None)

        nxt = feed(0)
        for _ in range(int(rng.integers(1, 3))):
            msg = None
            if rng.random() < 0.85:
                msg = message(rng, words, maxlen)
                u, want, _ = turn(lay, enc, tm, msg, elay)
            else:
                q, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                u = [tm["user"], *enc(" " + q), E, tm["assistant"]]
                want = enc(" " + ans) + [E]
            for x in u:
                nxt = feed(x)
            got = []
            while len(got) < budget:
                logits = lg if use_tools else d.last[0]
                t = int(np.argmax(logits))
                if nxt is not None and use_tools:
                    tot["forced"] += 1
                    tot["forced_ok"] += int(t == nxt)
                got.append(t)
                nxt = feed(t)
                if t == E:
                    break
            tot["max_pos"] = max(tot["max_pos"], d.pos)
            tot["turns"] += 1
            ok = got == want
            tot["reply"] += int(ok)
            if msg is not None:
                tot["sha_turns"] += 1
                k = want.index(lay.GO) + 1
                call_ok = got[:k] == want[:k]
                tot["call"] += int(call_ok)
                true = tuple(lay.lo + b for b in hashlib.sha256(msg).digest())
                fspan = digest_span(lay, got[got.index(lay.GO):]) if lay.GO in got else None
                tot["called"] += int(fspan is not None)
                tot["tool_digest"] += int(fspan is not None and tuple(fspan) == true)
                said = answer_of(enc, elay, got)
                tot["restated_forced"] += int(fspan is not None and said == tuple(fspan))     # the echo after a call
                if fspan is not None:
                    tot["tail_pos"].append(d.pos)
                a = said == true
                tot["digest"] += int(a)
                if not a:
                    c = EC.classify(elay, got, list(true), fspan, call_ok)
                    why[c] = why.get(c, 0) + 1
                if not ok and len(wrong) < 4:
                    wrong.append({"msg": msg.decode(), "got": show(got), "want": show(want)})
        if len(samples) < 3:
            samples.append(show(seq))
        if log:
            log(f"session {s + 1}/{n}: {time.time() - t0:.0f} s, digest {tot['digest']}/{tot['sha_turns']}")
    summ = {k: tot[k] / max(tot["sha_turns"], 1) for k in ("call", "digest", "tool_digest")}
    summ["restated_forced"] = tot["restated_forced"] / max(tot["called"], 1)
    tp = tot.pop("tail_pos")
    tot["reply_end_pos"] = [min(tp), max(tp)] if tp else None
    summ.update(reply=tot["reply"] / max(tot["turns"], 1),
                forced_exact=tot["forced_ok"] / max(tot["forced"], 1) if use_tools else None,
                silent_exact=tot["silent_exact"] / max(tot["silent"], 1) if use_tools else None,
                sessions=n, tools=use_tools, echo_errors=why, seconds=round(time.time() - t0),
                ms_per_position=round(1000 * (time.time() - t0) / max(tot["positions"], 1), 1))
    return {"summary": summ, "totals": tot, "wrong": wrong, "samples": samples}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=2500)
    a1.add_argument("--valid", type=int, default=60)
    a1.add_argument("--maxlen", type=int, default=MAXLEN, help="message bytes at most")
    a1.add_argument("--seed", type=int, default=0)
    a1.add_argument("--call-only", type=float, default=0.0, help="share of sessions that are one call, cut after the go")
    a1.add_argument("--add-words", action="store_true", help="rename unused ids of the tokenizer to the prompt words")
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=40)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--maxlen", type=int, default=MAXLEN)
    a2.add_argument("--budget", type=int, default=1200, help="tokens per reply at most")
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        if a.add_words:
            print("added", SS.add_words(a.tokenizer, WORDS))
        print(json.dumps(build(a.tokenizer, a.out, a.sessions, a.valid, a.seed, a.maxlen, a.call_only)))
    else:
        r = evaluate(a.step, a.n, not a.no_tools, maxlen=a.maxlen, budget=a.budget, log=print)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
