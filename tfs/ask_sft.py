"""Teaching the toy model to ask itself (docs/tfs_ask.md "A toy run"): SFT data in which the assistant answers a
multi-hop question over a fixed world of facts by splitting it into sub-questions that it answers with self-calls,
and the evaluation through the real runtime (tfs/ask_rt.py: fresh conversations of the same model, the paging, the
budget), with and without the nets; then the depth limit and the budget, demonstrated.

    <|user|> what is the color of the pet of sam ? <|end|>
    <|assistant|> <|ask1|> what is the pet of sam ? <|ask_end|> [<|ask_ans1|> buddy . <|ask_done1|>]
                  <|ask1|> what is the color of buddy ? <|ask_end|> [<|ask_ans1|> white . <|ask_done1|>] white . <|end|>

and every sub-question is itself a training conversation, at its depth (`<|ask_ctx{d}|>` after BOS):

    <|ask_ctx1|> <|user|> what is the pet of sam ? <|end|> <|assistant|> buddy . <|end|>

A question of n > 1 hops: ask its inner (n - 1)-hop question, then the last hop on that answer; one hop: the fact.
So a 3-hop question nests to depth 2, and a 4-hop one would need depth 3: the depth-2 conversation's call is answered
<|ask_deep|> by the net (D = 2), and "i can not tell ." goes back up. A failed call (<|ask_fail|>: the budget) is
answered the same way. The bracketed tokens are forced (mask 0). The facts are fixed (FACTS: memorised in the SFT);
the multi-hop questions of the evaluation are held out (the (chain, person) pairs of `split`).

    uv run python -m tfs.ask_sft tokenizer --src RUN/tokenizer.json --out RUN2/tokenizer.json
    uv run python -m tfs.ask_sft data --tokenizer RUN2/tokenizer.json --out DATA --sessions 6000
    uv run python -m tfs.ask_sft score STEP [--no-tools] [--n N]
    uv run python -m tfs.ask_sft demo STEP          # the depth limit, the budget, quoted calls

Python: Hugging Face tokenizers and the reference decoder (tfs/model.py), as the other tools' SFT drivers.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from tern import intref as R

from . import ask as A
from . import ask_rt as AR
from . import sft
from . import tools as TL

PEOPLE = ["mom", "dad", "sam", "alex", "kim"]
PETS = ["max", "bella", "luna", "rocky", "buddy"]
COLORS = ["red", "blue", "green", "black", "white"]
FOODS = ["pizza", "rice", "soup", "bread", "cake"]
NEW_WORDS = ["of", "tell", "buddy"]
FAIL_TEXT = "i can not tell ."


def world(seed=7):
    """The facts: friend (a person -> another person: a derangement), pet (person -> pet), color and food (pet ->)."""
    r = np.random.default_rng(seed)
    while True:
        p = r.permutation(len(PEOPLE))
        if all(p[i] != i for i in range(len(p))):
            break
    f = {"friend": {a: PEOPLE[p[i]] for i, a in enumerate(PEOPLE)},
         "pet": dict(zip(PEOPLE, [PETS[i] for i in r.permutation(len(PETS))])),
         "color": dict(zip(PETS, [COLORS[i] for i in r.integers(0, len(COLORS), len(PETS))])),
         "food": dict(zip(PETS, [FOODS[i] for i in r.integers(0, len(FOODS), len(PETS))]))}
    return f


FACTS = world()


def chains(n):
    """Relation chains of n hops applied to a person, innermost first: friend^a [pet [color | food]]."""
    out = []
    for a in range(n + 1):
        rest = n - a
        tail = {0: [[]], 1: [["pet"]], 2: [["pet", "color"], ["pet", "food"]]}.get(rest, [])
        for t in tail:
            out.append(tuple(["friend"] * a + t))
    return out


def value(chain, x):
    for r in chain:
        x = FACTS[r][x]
    return x


def question(chain, x):
    """'what is the R_n of the ... of the R_1 of X ?' (chain innermost first)."""
    return "what is " + " of ".join(f"the {r}" for r in reversed(chain)) + f" of {x} ?"


def split(seed=3, test=0.3):
    """(train, test) multi-hop (chain, person) pairs of 2..4 hops (test: held out of the top-level questions)."""
    r = np.random.default_rng(seed)
    tr, te = [], []
    for n in (2, 3, 4):
        qs = [(c, p) for c in chains(n) for p in PEOPLE]
        idx = r.permutation(len(qs))
        k = round(test * len(qs))
        te += [qs[i] for i in idx[:k]]
        tr += [qs[i] for i in idx[k:]]
    return tr, te


def grow_tokenizer(src, out):
    """A word-level tokenizer.json with the words it lacks put into its [unusedN] slots (ids unchanged)."""
    tj = json.loads(Path(src).read_text())
    vocab = tj["model"]["vocab"]
    free = sorted((i, w) for w, i in vocab.items() if w.startswith("[unused"))
    need = [w for w in NEW_WORDS if w not in vocab]
    assert len(need) <= len(free), f"{len(need)} words, {len(free)} unused slots"
    for (i, old), w in zip(free, need):
        del vocab[old]
        vocab[w] = i
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(tj, ensure_ascii=False))
    return need


def _tok(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    return tok, (lambda s: tok.encode(s, add_special_tokens=False).ids)


def layout_of(tok):
    lo = tok.token_to_id("<|ask1|>")
    assert lo is not None, "a tokenizer grown by tfs/merge.py --tools ask"
    D = 1
    while tok.token_to_id(f"<|ask_ans{D + 1}|>") is not None:
        D += 1
    return A.Layout(lo, D)


class Tree:
    """The reply of a conversation at depth d to a question (chain, person), with the replies of its calls: the
    model's decomposition, as the SFT data writes it and the evaluation expects it. fail(): whether a call's answer
    is <|ask_fail|> (the runtime refused: the budget)."""

    def __init__(self, lay, enc, fail=lambda: False):
        self.lay, self.enc, self.fail = lay, enc, fail

    def failed(self, answer):
        f = self.enc(" " + FAIL_TEXT)
        return not answer or self.lay.FAIL in answer or self.lay.CUT in answer or answer[-len(f):] == f

    def reply(self, chain, x, d, docs):
        """(reply ids without <|end|>, mask); docs collects (depth, question, reply, mask) of every conversation run
        under it."""
        lay, enc = self.lay, self.enc
        if len(chain) == 1:
            r = enc(f" {value(chain, x)} .")
            return r, [1] * len(r)
        out, mask = [], []
        y = None
        for q in (question(chain[:-1], x), None):
            if q is None:
                q = question(chain[-1:], y)
            call = lay.call(enc(" " + q), d + 1)
            out += call
            mask += [1] * len(call)
            if d + 1 > lay.D:
                out.append(lay.DEEP)
                mask.append(0)
                break
            if self.fail():
                ans = [lay.FAIL]
            else:
                sub = chain[:-1] if y is None else chain[-1:]
                ans, m = self.reply(sub, x if y is None else y, d + 1, docs)
                docs.append((d + 1, q, ans, m))
            out += [lay.ANS[d + 1], *ans, lay.DONE[d + 1]]
            mask += [0] * (len(ans) + 2)
            if self.failed(ans):
                break
            y = self.answer_word(ans)
        else:
            t = enc(f" {value(chain, x)} .")
            return out + t, mask + [1] * len(t)
        t = enc(" " + FAIL_TEXT)
        return out + t, mask + [1] * len(t)

    def answer_word(self, ans):
        """The answer of a reply: its last word before the final '.'."""
        return self.enc_inv(ans[-2])


def conv(lay, tm, depth, user_ids, reply, mask):
    """A conversation's (ids, mask): BOS [ctx], the turn, the reply, <|end|>."""
    head = lay.head(depth)
    u = [tm["user"], *user_ids, tm["end"], tm["assistant"]]
    return head + u + reply + [tm["end"]], [0] * (len(head) + len(u)) + mask + [1]


def check_forced(lay, ids, mask):
    """The SFT data's forced tokens are the spec's (the answers as written in it)."""
    sp = A.Spec(lay, lambda prompt, depth: [])
    nxt = None
    answers = []
    for i, t in enumerate(ids):
        if nxt is not None and lay.block(nxt) and nxt in lay.ANS.values():
            j = i + 1
            while ids[j] != lay.DONE[lay.tag[nxt]]:
                j += 1
            answers.append(ids[i + 1:j])
            sp.pages = lambda prompt, depth, a=list(ids[i + 1:j]): a
        if nxt is not None:
            assert t == nxt and mask[i] == 0, (i, t, nxt)
        nxt = sp.feed(t)
    return answers


def build(tokenizer_path, out, sessions, valid, seed=0, fail=0.06):
    tok, enc = _tok(tokenizer_path)
    lay, tm = layout_of(tok), sft.template(tok)
    for w in NEW_WORDS:
        assert tok.token_to_id(w) is not None, f"the tokenizer has no {w!r} (ask_sft tokenizer)"
    inv = {i: w for w, i in tok.get_vocab().items()}
    rng = np.random.default_rng(seed)
    tree = Tree(lay, enc, fail=lambda: rng.random() < fail)
    tree.enc_inv = lambda i: inv[i]
    train_q, _ = split()
    one = [((r,), x) for r in ("friend", "pet") for x in PEOPLE] + [((r,), x) for r in ("color", "food") for x in PETS]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split_name, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        kinds = {"top": 0, "sub": 0}
        for _ in range(n):
            docs = []
            s_ids, s_mask = [0], [0]
            for _ in range(int(rng.integers(1, 3))):
                r = rng.random()
                if r < 0.15:
                    q, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                    u = [tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]
                    rep = enc(" " + a) + [tm["end"]]
                    s_ids += u + rep
                    s_mask += [0] * len(u) + [1] * len(rep)
                    continue
                c, x = one[int(rng.integers(len(one)))] if r < 0.4 else train_q[int(rng.integers(len(train_q)))]
                rep, m = tree.reply(c, x, 0, docs)
                u = [tm["user"], *enc(" " + question(c, x)), tm["end"], tm["assistant"]]
                s_ids += u + rep + [tm["end"]]
                s_mask += [0] * len(u) + m + [1]
            check_forced(lay, s_ids, s_mask)
            ids += s_ids
            mask += s_mask
            kinds["top"] += 1
            # the sub-conversations (each at its depth), and now and then a one-hop question at depth 1 or 2 alone
            for dd, q, rep, m in docs:
                a, mm = conv(lay, tm, dd, enc(" " + q), rep, m)
                check_forced(lay, a, mm)
                ids += a
                mask += mm
                kinds["sub"] += 1
            if rng.random() < 0.2:
                c, x = one[int(rng.integers(len(one)))]
                dd = int(rng.integers(1, lay.D + 1))
                rep, m = tree.reply(c, x, dd, [])
                a, mm = conv(lay, tm, dd, enc(" " + question(c, x)), rep, m)
                ids += a
                mask += mm
                kinds["sub"] += 1
        np.asarray(ids, np.uint16).tofile(out / f"{split_name}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split_name}.mask.bin")
        stats[split_name] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask)), **kinds}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "ask-sft", "lo": lay.lo, "D": lay.D, "facts": FACTS,
                                               **stats}, indent=1))
    return stats


# ---- evaluation -------------------------------------------------------------------------------------------------

def load(step):
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    return ToolModel(step), tok, enc


def run_turn(m, tok, enc, q, asker=None, maxlen=200, check=None, sample=None):
    """One top-level turn, greedy: (reply ids, the decoder). With asker: the merged logits and the runtime; without:
    the base logits alone (no tool). check: a dict of counts, the forced tokens against the composite spec and the
    silent positions' logits against the base's (with the tools)."""
    tm = sft.template(tok)
    ts = m.tools
    d = m.decoder(tmax=maxlen + 64)
    if asker is not None:
        d.ask = asker.pager()
    specs = [t.spec() for t in ts.tools]
    for t, sp in zip(ts.tools, specs):        # the spec's answers: the runtime's, as it paged them
        if t.kind in ("ask", "ask_copy"):
            sp.pages = lambda prompt, depth: d.asked[-1]["answer"]
    res = ts.M == -1
    state = {"nxt": None, "lg": None}
    lay = ts.get("ask").lay
    ms = A.MaskSpec(lay)

    def feed(x):
        got = [sp.feed(x) for sp in specs]
        ok = ms.feed(x)
        state["lg"] = d.step(x)
        if check is not None and asker is not None and not any(f for _, f in d.outs.values()):
            # where no tool fires: the base's logits, but B nb lower on the reserved tokens and (the mask) on the
            # openers of other depths than this conversation's
            low = res.copy()
            for tg, i in lay.OPEN.items():
                low[i] |= tg not in ok
            base = d.last[0]
            check["silent"] = check.get("silent", 0) + 1
            check["silent_exact"] = check.get("silent_exact", 0) + int(
                np.array_equal(state["lg"][~low], base[~low]) and
                np.array_equal(state["lg"][low], R.sat(base[low] - TL.B * ts.nb, 32)))
        state["nxt"] = next((g for g in got if g is not None), None)

    for x in [0, tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]:
        feed(x)
    got = []
    while len(got) < maxlen:
        lg = state["lg"] if asker is not None else d.last[0]
        t = int(np.argmax(lg)) if sample is None else int(sample(lg, d.pos, 0))
        if check is not None and asker is not None and state["nxt"] is not None:
            check["forced"] = check.get("forced", 0) + 1
            check["forced_ok"] = check.get("forced_ok", 0) + int(t == state["nxt"])
        got.append(t)
        if t == tm["end"]:
            break
        feed(t)
    return got, d


def final(lay, tm, reply):
    """The reply's final answer: its tokens after the last <|ask_done|> / <|ask_deep|> (the whole reply if none),
    without <|end|>."""
    last = max([i for i, t in enumerate(reply) if t in lay.DONE.values() or t == lay.DEEP] + [-1])
    return tuple(t for t in reply[last + 1:] if t != tm["end"])


def evaluate(step, use_tools=True, n=None, calls=16, tokens=1024, which="test", temp=0.0, seed=1):
    """Every one-hop fact and the held-out multi-hop questions (which="train": the trained ones) at the top level,
    through the runtime: greedy, or sampled at temp (the same sampler and parameters for the calls)."""
    from tern import intref_hybrid_decode as HD
    m, tok, enc = load(step)
    lay = m.tools.get("ask").lay
    tm = sft.template(tok)
    inv = {i: w for w, i in tok.get_vocab().items()}
    train_q, test_q = split()
    one = [((r,), x) for r in ("friend", "pet") for x in PEOPLE] + [((r,), x) for r in ("color", "food") for x in PETS]
    qs = one + (test_q if which == "test" else train_q)
    if n:
        qs = qs[:n]
    tot = {}
    rows = []
    chk = {}
    tq = HD.q16(f"{float(temp):.6f}") if temp > 0 else 0
    for qi, (c, x) in enumerate(qs):
        smp = None if tq <= 0 else (lambda lg, ctr, row, s=seed + qi: HD.sample(lg, tq, 0, s, ctr, row))
        asker = AR.Asker(m, AR.Budget(calls, tokens), tmpl=AR.chat_ids(tok), sample=smp) if use_tools else None
        got, _ = run_turn(m, tok, enc, question(c, x), asker, check=chk, sample=smp)
        tree = Tree(lay, enc)
        tree.enc_inv = lambda i: inv[i]
        want, _ = tree.reply(c, x, 0, [])
        n_h = len(c)
        truth = value(c, x)
        exp = tuple(enc(" " + FAIL_TEXT)) if n_h - 1 > lay.D else tuple(enc(f" {truth} ."))
        fin = final(lay, tm, got)
        k = f"{n_h}hop"
        t = tot.setdefault(k, {"n": 0, "answer": 0, "reply": 0, "calls": 0, "max_depth": 0, "deep": 0})
        t["n"] += 1
        t["answer"] += int(fin == exp)
        t["reply"] += int(got[:-1] == want and got[-1] == tm["end"])
        if asker is not None:
            t["calls"] += len(asker.records)
            t["max_depth"] = max([t["max_depth"]] + [r["depth"] for r in asker.records])
            # the calls answered <|ask_deep|>: written in a depth-D conversation (or at the top, D = 0)
            t["deep"] += sum(1 for r in asker.records if r["depth"] == lay.D and lay.DEEP in r.get("reply", [])) + \
                int(lay.D == 0 and lay.DEEP in got)
        if len(rows) < 400:
            rows.append({"q": question(c, x), "truth": truth, "got": tok.decode(got, skip_special_tokens=False),
                         "ok": fin == exp})
    summ = {k: {"n": v["n"], "answer": v["answer"] / v["n"], "reply": v["reply"] / v["n"],
                **({"calls_per_q": v["calls"] / v["n"], "max_depth_run": v["max_depth"], "deep": v["deep"]}
                   if use_tools else {})} for k, v in sorted(tot.items())}
    if use_tools:
        summ["forced_exact"] = chk.get("forced_ok", 0) / max(chk.get("forced", 0), 1)
        summ["forced"] = chk.get("forced", 0)
        summ["silent_exact"] = chk.get("silent_exact", 0) / max(chk.get("silent", 0), 1)
        summ["silent"] = chk.get("silent", 0)
    return {"summary": summ, "tools": use_tools, "which": which, "temp": temp, "rows": rows}


def demo(step):
    """The depth limit and the budget, on the trained model and teacher-forced; and quoted calls."""
    m, tok, enc = load(step)
    lay = m.tools.get("ask").lay
    tm = sft.template(tok)
    out = {}
    show = lambda ids: tok.decode(list(ids), skip_special_tokens=False)

    # 1. a 4-hop question: it needs depth 3; the depth-2 conversation's call is answered <|ask_deep|> by the net
    c, x = chains(4)[0], PEOPLE[0]
    asker = AR.Asker(m, AR.Budget(32, 4096), tmpl=AR.chat_ids(tok))
    got, d = run_turn(m, tok, enc, question(c, x), asker)
    out["deep"] = {"q": question(c, x), "reply": show(got), "depths_run": [r["depth"] for r in asker.records],
                   "deep_in_replies": [show(r["reply"]) for r in asker.records if lay.DEEP in r.get("reply", [])]}
    # 2. teacher-forced, whatever the model would write: in a depth-D conversation a call to D + 1 is <|ask_deep|>,
    # a call with a wrong tag is <|ask_err|>; the runtime is never asked
    forced = {}
    for depth, tag in ((lay.D, lay.D + 1), (0, 2), (1, 1), (0, lay.D + 1)):
        dec = m.decoder(tmax=128)
        a2 = AR.Asker(m, AR.Budget(32, 4096), tmpl=AR.chat_ids(tok))
        dec.ask = a2.pager(depth)
        ids = lay.head(depth) + [tm["user"], *enc(" " + question(("pet",), "sam")), tm["end"], tm["assistant"]]
        lg = dec.feed(ids + lay.call(enc(" what is the pet of sam ?"), tag))
        forced[f"depth {depth}, tag {tag}"] = {"forced": lay.name(int(lg.argmax())), "runs": len(a2.records)}
    out["teacher_forced"] = forced
    # 3. the budget: a 3-hop question needs 4 calls; with 2 the last ones fail, the model says it can't tell
    for calls, tokens in ((16, 1024), (2, 1024), (16, 3), (0, 0)):
        c, x = ("friend", "pet", "color"), "kim"
        asker = AR.Asker(m, AR.Budget(calls, tokens), tmpl=AR.chat_ids(tok))
        got, d = run_turn(m, tok, enc, question(c, x), asker)
        out[f"budget calls={calls} tokens={tokens}"] = {
            "reply": show(got), "runs": sum(1 for r in asker.records if "error" not in r),
            "refused": [r["error"] for r in asker.records if "error" in r], **asker.budget.state(),
            "truth": value(c, x)}
    # 4. quoted calls: every <|ask_end|> copied inside an answer, and the runs made (one per call the model wrote)
    asker = AR.Asker(m, AR.Budget(16, 1024), tmpl=AR.chat_ids(tok))
    got, d = run_turn(m, tok, enc, question(("friend", "pet", "color"), "kim"), asker)
    toks = d.decs[0].tokens + [got[-1]]
    ends = [i for i, t in enumerate(toks) if t == lay.END]
    out["quoted"] = {"ends_in_context": len(ends), "calls_answered_here": len(d.asked),
                     "runs_in_the_tree": len(asker.records),
                     "nested_calls_inside_answers": sum(r["calls"] for r in asker.records)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a0 = sub.add_parser("tokenizer")
    a0.add_argument("--src", required=True)
    a0.add_argument("--out", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=6000)
    a1.add_argument("--valid", type=int, default=200)
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--n", type=int, default=None)
    a2.add_argument("--which", default="test", choices=["test", "train"])
    a2.add_argument("--temp", type=float, default=0.0)
    a2.add_argument("--out", default=None)
    a3 = sub.add_parser("demo")
    a3.add_argument("step")
    a3.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "tokenizer":
        print("added:", " ".join(grow_tokenizer(a.src, a.out)))
    elif a.cmd == "data":
        print(json.dumps(build(a.tokenizer, a.out, a.sessions, a.valid)))
    else:
        r = evaluate(a.step, not a.no_tools, a.n, which=a.which, temp=a.temp) if a.cmd == "score" else demo(a.step)
        print(json.dumps(r if a.cmd == "demo" else r["summary"], indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
