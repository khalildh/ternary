"""Chain-of-thought SFT data: synthetic arithmetic and word problems with step-by-step traces, plus text replay.

Each problem is a conversation in the chat template with its working inside the think markers (tokens 5 / 6 of the
mix tokenizer) and the answer after them:

    <|user|>What is 347 + 589?<|end|><|assistant|><|think|> 7 + 9 = 16 , write 6 carry 1 . 4 + 8 + 1 = 13 ,
    write 3 carry 1 . 3 + 5 + 1 = 9 , write 9 . digits 9 3 6 <|/think|> 347 + 589 = 936.<|end|><|endoftext|>

Traces write numbers one digit per token (" 3 4 7": the mix BPE merges digits unevenly, "936" -> "9" "36") and every
step is a single-digit (or table) fact. Kinds: add, sub, mul (by one digit and by two digits: partial products),
cmp, word (templated two-step word problems over add / sub / mul). The spelled variant (problems(spell=True),
`sample --spell`; phase0/pile_v5.py) first spells each operand's digits ("spell 347 -> 3 4 7"), and ends with a
check step (the inverse operation) and the result's digits re-spelled before the answer. The loss covers the assistant's reply (the trace
and the answer; phase0/sft_data.py chat_mask). `build` mixes the problems with replay documents of data/sft-mix
(chat + pretraining text, their masks) and fresh pretraining documents, shuffled.

    uv run python -m phase0.cot_data sample --n 5
    uv run python -m phase0.cot_data build --out data/cot-mix --problems 300000 --replay 0.3
    uv run python -m phase0.cot_data eval CKPT [--n 200] [--notrace]       # exact match of held-out answers
"""

import argparse
import json
import random
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
THINK, UNTHINK = "<|think|>", "<|/think|>"
KINDS = ("add", "sub", "mul1", "mul2", "cmp", "word")
WEIGHTS = (0.25, 0.15, 0.2, 0.15, 0.05, 0.2)


def digits(n):
    return " ".join(str(n))


def add_trace(a, b):
    """Column addition, least significant digit first."""
    da, db = str(a)[::-1], str(b)[::-1]
    steps, carry, out = [], 0, []
    for i in range(max(len(da), len(db))):
        x, y = int(da[i]) if i < len(da) else 0, int(db[i]) if i < len(db) else 0
        s = x + y + carry
        terms = f"{x} + {y}" + (f" + {carry}" if carry else "")
        out.append(s % 10)
        steps.append(f"{terms} = {s} , write {s % 10}" + (" carry 1" if s >= 10 else ""))
        carry = s // 10
    if carry:
        out.append(1)
        steps.append("write the carry 1")
    res = int("".join(map(str, out[::-1])))
    return " . ".join(steps) + f" . digits {digits(res)}", res


def sub_trace(a, b):
    """Column subtraction a - b (a >= b), with borrows."""
    da, db = str(a)[::-1], str(b)[::-1]
    steps, borrow, out = [], 0, []
    for i in range(len(da)):
        x, y = int(da[i]) - borrow, int(db[i]) if i < len(db) else 0
        if x < y:
            steps.append(f"{x} < {y} , borrow : {x + 10} - {y} = {x + 10 - y} , write {x + 10 - y}")
            out.append(x + 10 - y)
            borrow = 1
        else:
            steps.append(f"{x} - {y} = {x - y} , write {x - y}")
            out.append(x - y)
            borrow = 0
    res = int("".join(map(str, out[::-1])))
    return " . ".join(steps) + f" . digits {digits(res)}", res


def mul1_trace(a, d):
    """a times one digit d, least significant digit first."""
    da = str(a)[::-1]
    steps, carry, out = [], 0, []
    for c in da:
        p = int(c) * d + carry
        steps.append(f"{c} * {d}" + (f" + {carry}" if carry else "") + f" = {p} , write {p % 10}"
                     + (f" carry {p // 10}" if p >= 10 else ""))
        out.append(p % 10)
        carry = p // 10
    if carry:
        steps.append(f"write the carry {carry}")
        out.append(carry)
    res = int("".join(map(str, out[::-1])))
    return " . ".join(steps) + f" . digits {digits(res)}", res


def mul2_trace(a, b):
    """a times a two-digit b: the two partial products, then their column sum."""
    b1, b0 = divmod(b, 10)
    t0, p0 = mul1_trace(a, b0)
    t1, p1 = mul1_trace(a, b1)
    ts, s = add_trace(p0, p1 * 10)
    return (f"{a} * {b0} : {t0} . so {a} * {b0} = {p0} . {a} * {b1} : {t1} . so {a} * {b1}0 = {p1 * 10} . "
            f"add {p0} + {p1 * 10} : {ts}"), s


NAMES = ("Ana", "Ben", "Chen", "Dara", "Eli", "Fatima", "Gus", "Hana", "Ivan", "Jade", "Kofi", "Lena", "Mateo", "Nia")
THINGS = ("apples", "books", "marbles", "stickers", "coins", "pencils", "cards", "shells", "cookies", "stamps")


def word_problem(r):
    """A templated two-step problem: start, change, then per-box multiply or a second change. Returns (question,
    trace, answer, the numbers of the question, the check of the last step)."""
    n, t = r.choice(NAMES), r.choice(THINGS)
    a, b = r.randint(10, 99), r.randint(2, 60)
    form = r.randrange(3)
    if form == 0:
        k = r.randint(2, 9)
        q = f"{n} has {a} {t} and gets {b} more. How many {t} would {k} people have if each had that many?"
        t1, s1 = add_trace(a, b)
        t2, s2 = mul1_trace(s1, k)
        trace = f"first {a} + {b} : {t1} . so {n} has {s1} . then {s1} * {k} : {t2}"
        return q, trace, s2, (a, b, k), f"{s2} / {k} = {s1}"
    if form == 1:
        a, b = max(a, b), min(a, b)
        c = r.randint(1, 40)
        q = f"{n} had {a} {t}, gave away {b}, and then found {c} more. How many {t} does {n} have now?"
        t1, s1 = sub_trace(a, b)
        t2, s2 = add_trace(s1, c)
        trace = f"first {a} - {b} : {t1} . so {s1} left . then {s1} + {c} : {t2}"
        return q, trace, s2, (a, b, c), f"{s2} - {c} = {s1}"
    k, m = r.randint(2, 9), r.randint(2, 9)
    per = r.randint(3, 30)
    q = f"There are {k} bags with {per} {t} in each, and {n} adds {m} more {t}. How many {t} are there in total?"
    t1, s1 = mul1_trace(per, k)
    t2, s2 = add_trace(s1, m)
    trace = f"first {per} * {k} : {t1} . so {s1} in the bags . then {s1} + {m} : {t2}"
    return q, trace, s2, (k, per, m), f"{s2} - {m} = {s1}"


def spelled(trace, operands, check, result):
    """The spelled variant of a trace: each operand's digits first ("spell 347 -> 3 4 7"), then the trace, a check
    step (the inverse operation) and the result's digits re-spelled before the answer."""
    head = " . ".join(f"spell {x} -> {digits(x)}" for x in operands)
    return f"{head} . {trace} . check : {check} . answer digits {digits(result)}"


def problem(r, kind, spell=False):
    """(question, trace, answer text) for one problem of the kind; spell=True: the spelled trace (spelled())."""
    if kind == "add":
        a, b = r.randint(10, 10 ** r.randint(2, 4) - 1), r.randint(10, 10 ** r.randint(2, 4) - 1)
        t, s = add_trace(a, b)
        q, ans, ops, chk = (r.choice(("What is {} + {}?", "Compute {} + {}.", "{} + {} = ?")).format(a, b),
                            f"{a} + {b} = {s}.", (a, b), f"{s} - {b} = {a}")
    elif kind == "sub":
        a, b = sorted((r.randint(10, 9999), r.randint(10, 9999)), reverse=True)
        t, s = sub_trace(a, b)
        q, ans, ops, chk = (r.choice(("What is {} - {}?", "Compute {} - {}.")).format(a, b), f"{a} - {b} = {s}.",
                            (a, b), f"{s} + {b} = {a}")
    elif kind == "mul1":
        a, d = r.randint(10, 9999), r.randint(2, 9)
        t, s = mul1_trace(a, d)
        q, ans, ops, chk = (r.choice(("What is {} * {}?", "Compute {} times {}.")).format(a, d), f"{a} * {d} = {s}.",
                            (a, d), f"{s} / {d} = {a}")
    elif kind == "mul2":
        a, b = r.randint(10, 999), r.randint(11, 99)
        t, s = mul2_trace(a, b)
        q, ans, ops, chk = (r.choice(("What is {} * {}?", "Compute {} times {}.")).format(a, b), f"{a} * {b} = {s}.",
                            (a, b), f"{s} / {b} = {a}")
    elif kind == "cmp":
        a, b = r.randint(10, 99999), r.randint(10, 99999)
        if a == b:
            b += 1
        da, db = str(a), str(b)
        if len(da) != len(db):
            t = f"{a} has {len(da)} digits , {b} has {len(db)} digits"
        else:
            i = next(i for i in range(len(da)) if da[i] != db[i])
            t = f"same length . first different digit : {da[i]} vs {db[i]}"
        s = max(a, b)
        q, ans, ops, chk = f"Which is larger, {a} or {b}?", f"{s} is larger.", (a, b), f"{s} > {min(a, b)}"
    else:
        q, t, s, ops, chk = word_problem(r)
        ans = f"The answer is {s}."
    return q, (spelled(t, ops, chk, s) if spell else t), ans


def answer_number(text):
    """The final number of a reply (the answer after the trace)."""
    after = text.split(UNTHINK)[-1]
    nums = re.findall(r"-?\d+", after.replace(",", ""))
    return int(nums[-1]) if nums else None


def gold_number(answer):
    return int(re.findall(r"-?\d+", answer)[-1])


def conversation(q, trace, answer, think=True):
    reply = f"{THINK} {trace} {UNTHINK} {answer}" if think else answer
    return [("user", q), ("assistant", reply)]


def problems(n, seed, kinds=KINDS, weights=WEIGHTS, spell=False):
    r = random.Random(seed)
    for _ in range(n):
        kind = r.choices(kinds, weights)[0]
        yield (kind,) + problem(r, kind, spell)


def encode_conv(tok, turns):
    from .sft_data import ASSISTANT, END, EOT_ID, USER
    ids = []
    for role, text in turns:
        ids += [USER if role == "user" else ASSISTANT] + tok.encode(text, add_special_tokens=False).ids + [END]
    return np.array(ids + [EOT_ID], np.uint16)


def build(a):
    from tokenizers import Tokenizer

    from .sft_data import chat_mask, pretrain_docs
    tok = Tokenizer.from_file(str(DATA / "mix" / "tokenizer.json"))
    rng = np.random.default_rng(a.seed)
    docs, n_prob = [], 0
    for kind, q, t, ans in problems(a.problems, a.seed):
        ids = encode_conv(tok, conversation(q, t, ans))
        docs.append((ids, chat_mask(ids)))
        n_prob += len(ids)
    n_rep = int(n_prob * a.replay / (1 - a.replay)) if a.replay > 0 else 0
    sft = DATA / "sft-mix"
    sids = np.fromfile(sft / "train.bin", np.uint16)
    sm = np.fromfile(sft / "train.mask.bin", np.uint8)
    ends = np.flatnonzero(sids == 0) + 1
    starts = np.r_[0, ends[:-1]]
    n = 0
    for i in rng.permutation(len(ends)):
        if n >= n_rep // 2:
            break
        s, e = starts[i], ends[i]
        docs.append((sids[s:e], sm[s:e]))
        n += e - s
    n_chat = n
    n = 0
    for d in pretrain_docs(DATA / "mix" / "train.bin", n_rep - n_chat, rng):
        docs.append((d, np.ones(len(d), np.uint8)))
        n += len(d)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(docs))
    ids = np.concatenate([docs[i][0] for i in order]).astype(np.uint16)
    m = np.concatenate([docs[i][1] for i in order]).astype(np.uint8)
    ids.tofile(out / "train.bin")
    m.tofile(out / "train.mask.bin")
    vd = [encode_conv(tok, conversation(q, t, ans)) for _, q, t, ans in problems(a.valid, a.seed + 10 ** 6)]
    vi = np.concatenate(vd).astype(np.uint16)
    vi.tofile(out / "valid.bin")
    np.concatenate([chat_mask(d) for d in vd]).astype(np.uint8).tofile(out / "valid.mask.bin")
    (out / "tokenizer.json").write_bytes((DATA / "mix" / "tokenizer.json").read_bytes())
    meta = dict(problems=a.problems, problem_tokens=int(n_prob), replay=a.replay, replay_chat_tokens=int(n_chat),
                replay_pretrain_tokens=int(n), train_tokens=len(ids), trained=int(m.sum()), valid_tokens=len(vi),
                seed=a.seed, kinds=dict(zip(KINDS, WEIGHTS)), eval_seed="seed + 2 10^6 (cot_data eval)",
                format=__doc__.split("\n\n")[1].strip())
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "format"}))


def evaluate(a):
    """Greedy replies of the compiled decoder to held-out problems; exact match of the final number."""
    from tokenizers import Tokenizer

    from .sft_data import ASSISTANT, END, USER
    tok = Tokenizer.from_file(str(DATA / "mix" / "tokenizer.json"))
    gen = ROOT / "build" / "hybrid_int_gen"
    per = {}
    rows = []
    for kind, q, t, ans in problems(a.n, a.seed + 2 * 10 ** 6):
        ids = [USER] + tok.encode(q, add_special_tokens=False).ids + [END, ASSISTANT]
        if a.notrace:                       # an empty think block: the answer without working
            ids += [tok.token_to_id(THINK), tok.token_to_id(UNTHINK)]
        out = subprocess.run([str(gen), a.ckpt, f"tokenizer={DATA / 'mix' / 'tokenizer.json'}",
                              "ids=" + ",".join(map(str, ids)), f"n={a.max_new}", "temp=0", "topk=0",
                              f"stop={END}"], capture_output=True, text=True, check=True).stdout
        reply = out.split("\n")[0]
        reply = reply[reply.index("]") + 1:] if reply.startswith("[") else reply
        got, want = answer_number(reply), gold_number(ans)
        per.setdefault(kind, []).append(got == want)
        rows.append(dict(kind=kind, q=q, reply=reply[:400], got=got, want=want))
    res = {k: round(100 * float(np.mean(v)), 1) for k, v in per.items()}
    res["all"] = round(100 * float(np.mean([r["got"] == r["want"] for r in rows])), 1)
    print(json.dumps(res))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(ckpt=a.ckpt, acc=res, rows=rows), indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--spell", action="store_true", help="the spelled variant (operand digits, check step)")
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(DATA / "cot-mix"))
    b.add_argument("--problems", type=int, default=300000)
    b.add_argument("--valid", type=int, default=2000)
    b.add_argument("--replay", type=float, default=0.3)
    b.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("ckpt")
    e.add_argument("--n", type=int, default=200)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--max-new", dest="max_new", type=int, default=320)
    e.add_argument("--notrace", action="store_true")
    e.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "sample":
        for kind, q, t, ans in problems(a.n, a.seed, spell=a.spell):
            print(f"[{kind}] {q}\n  {THINK} {t} {UNTHINK} {ans}\n")
    elif a.cmd == "build":
        build(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
