"""Chat checks of an integer hybrid checkpoint: 50 fixed held-out questions in the chat template (ternary/tokens.py
render_template), answered greedily by the compiled decoder (chat/engine.py HybridBackend: examples/hybrid_int_gen.tern),
each reply checked against its answer.

    uv run python -m bench.chat_checks runs/RUN/step_NNNNN [--device cpu|gpu] [--max-new 96] [--json out.json]

Metrics (docs/modelbench.md "Chat checks"):
    chat.acc         share of replies with the right answer (string match on the normalized reply, below)
    chat.acc.<kind>  per kind: capital, arith, yesno, repeat, instruct
    chat.stop_rate   share of replies that end on <|end|> before --max-new tokens (the turn is closed properly)
    chat.rep4        mean share of repeated 4-grams of reply tokens (1 - distinct / total; 0 below 4 tokens): loops
    chat.mean_len    mean reply length in tokens
    chat.items, chat.hash (of the question set: compare runs only on the same set), series chat.err (1 - correct)

Matching (case-insensitive, punctuation dropped, on the reply up to its first chat marker): `word` answers must appear as
a whole-word phrase among the first 12 words; `number` answers are the first number of the reply in digits that is not
a number of the question (else the first number word up to twenty); `yesno` answers are the first "yes" / "no". Greedy decoding (temp 0): the replies are reproducible
bit for bit (the decoder is integer-only).

The questions are held out: none of them occurs in the SFT conversations (data/mix/text/chat.train.txt) or the task
files; tests/test_bench.py checks the set's hash so it is not changed by accident (a changed set is a new benchmark).
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (kind, question, accepted answers, match)
QUESTIONS = [
    ("capital", "Name the capital city of Portugal, please.", ["lisbon"], "word"),
    ("capital", "Name the capital city of Japan, please.", ["tokyo"], "word"),
    ("capital", "Name the capital city of Italy, please.", ["rome"], "word"),
    ("capital", "Name the capital city of Egypt, please.", ["cairo"], "word"),
    ("capital", "Name the capital city of Canada, please.", ["ottawa"], "word"),
    ("capital", "Name the capital city of Spain, please.", ["madrid"], "word"),
    ("capital", "Name the capital city of Germany, please.", ["berlin"], "word"),
    ("capital", "Name the capital city of Russia, please.", ["moscow"], "word"),
    ("capital", "Name the capital city of Australia, please.", ["canberra"], "word"),
    ("capital", "Name the capital city of Kenya, please.", ["nairobi"], "word"),
    ("arith", "Please compute 2 + 3.", ["5"], "number"),
    ("arith", "Please compute 7 + 8.", ["15"], "number"),
    ("arith", "Please compute 12 + 9.", ["21"], "number"),
    ("arith", "Please compute 10 - 4.", ["6"], "number"),
    ("arith", "Please compute 3 * 4.", ["12"], "number"),
    ("arith", "Please compute 6 * 7.", ["42"], "number"),
    ("arith", "Please compute 9 - 5.", ["4"], "number"),
    ("arith", "Please compute 5 + 5.", ["10"], "number"),
    ("arith", "Please compute 8 * 2.", ["16"], "number"),
    ("arith", "Please compute 20 + 22.", ["42"], "number"),
    ("yesno", "Is the Sun a star? Answer yes or no.", ["yes"], "yesno"),
    ("yesno", "Is the Earth flat? Answer yes or no.", ["no"], "yesno"),
    ("yesno", "Can fish breathe underwater? Answer yes or no.", ["yes"], "yesno"),
    ("yesno", "Is ice hot? Answer yes or no.", ["no"], "yesno"),
    ("yesno", "Is Paris in France? Answer yes or no.", ["yes"], "yesno"),
    ("yesno", "Is 7 an even number? Answer yes or no.", ["no"], "yesno"),
    ("yesno", "Do cats have four legs? Answer yes or no.", ["yes"], "yesno"),
    ("yesno", "Can a person fly by flapping their arms? Answer yes or no.", ["no"], "yesno"),
    ("yesno", "Do plants need sunlight to grow? Answer yes or no.", ["yes"], "yesno"),
    ("yesno", "Is the Moon bigger than the Earth? Answer yes or no.", ["no"], "yesno"),
    ("repeat", "Repeat this word: apple", ["apple"], "word"),
    ("repeat", "Repeat this word exactly: banana", ["banana"], "word"),
    ("repeat", "Say the word river and nothing else.", ["river"], "word"),
    ("repeat", "Repeat after me: hello world", ["hello world"], "word"),
    ("repeat", "Repeat this word: elephant", ["elephant"], "word"),
    ("repeat", "Repeat this word: purple", ["purple"], "word"),
    ("repeat", "Repeat the number 42.", ["42"], "number"),
    ("repeat", "Repeat this word: guitar", ["guitar"], "word"),
    ("instruct", "Answer with one word: what color is grass?", ["green"], "word"),
    ("instruct", "What color is the sky on a clear day? Answer in one word.", ["blue"], "word"),
    ("instruct", "Name the animal that barks.", ["dog", "dogs"], "word"),
    ("instruct", "What is the opposite of cold?", ["hot", "warm"], "word"),
    ("instruct", "Tell me how many days a week has.", ["7"], "number"),
    ("instruct", "What day comes after Monday?", ["tuesday"], "word"),
    ("instruct", "Write the number five as a digit.", ["5"], "number"),
    ("instruct", "Translate the word hello into French.", ["bonjour"], "word"),
    ("instruct", "What do bees make?", ["honey"], "word"),
    ("instruct", "Tell me how many legs a spider has.", ["8"], "number"),
    ("instruct", "What is frozen water called?", ["ice"], "word"),
    ("instruct", "What is the plural of mouse?", ["mice"], "word"),
]
KINDS = ["capital", "arith", "yesno", "repeat", "instruct"]
MARKERS = ("<|end|>", "<|user|>", "<|assistant|>", "<|system|>", "<|endoftext|>")
NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
FIRST_WORDS = 12


def questions_hash():
    return int(hashlib.sha256(json.dumps(QUESTIONS).encode()).hexdigest()[:7], 16)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def check(reply, answers, match, question=""):
    """Whether reply (text up to its first chat marker) gives one of the answers. Numbers of the question (the
    operands a reply restates: "2 + 3 = 5") are skipped unless they are the answer."""
    for m in MARKERS:
        reply = reply.split(m, 1)[0]
    w = words(reply)
    if match == "yesno":
        first = next((x for x in w if x in ("yes", "no")), None)
        return first in answers
    if match == "number":
        ans = [a.lstrip("0") for a in answers]
        skip = {x.lstrip("0") for x in words(question) if x.isdigit()} - set(ans)
        digits = [x.lstrip("0") for x in w if x.isdigit()]
        nums = [x for x in digits if x not in skip]
        if not digits:                                           # numbers in digits first, else number words
            nums = [NUMBER_WORDS[x] for x in w if x in NUMBER_WORDS]
        return bool(nums) and nums[0] in ans
    head = w[:FIRST_WORDS]
    for a in answers:
        aw = words(a)
        if any(head[i:i + len(aw)] == aw for i in range(len(head) - len(aw) + 1)):
            return True
    return False


def rep4(ids):
    """Share of repeated 4-grams: 1 - distinct / total (0 for fewer than 4 tokens)."""
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)


def run_checks(ckpt, device="cpu", max_new=96, backend=None, progress=False, sparse=None):
    """The replies and metrics of a checkpoint: {"metrics": {...}, "series": {"chat.err": [...]}, "replies": [...]};
    sparse: the cube's pair thresholds .npy (docs/integer_hybrid.md "Sparse pairs")."""
    from chat.engine import HybridBackend, run_tokenizer
    from ternary.tokens import Tokenizer, render_template
    from chat.sampling import Params
    os.environ["TERN_DEVICE"] = device
    tok_path = Path(ckpt).parent / "tokenizer.json"
    tok = Tokenizer(tok_path if tok_path.exists() else run_tokenizer(Path(ckpt)))
    if not tok.template:
        raise SystemExit(f"{tok.path}: no chat template tokens (<|user|>, ...): not a mixed-corpus model")
    end = tok.tok.token_to_id("<|end|>")
    be = backend or HybridBackend(str(ckpt), sparse=sparse)
    params = Params(max_new=max_new, temp=0.0, top_k=0, seed=1, stop=(end,))
    replies = []
    for kind, q, answers, match in QUESTIONS:
        ids, _ = render_template(tok, [{"role": "user", "content": q}])
        out, reason = [], "max"
        for ev in be.generate(ids, params):
            if ev["type"] == "token":
                out.append(ev["id"])
            elif ev["type"] == "end":
                reason = ev["reason"]
        text = tok.decode(out)
        ok = check(text, answers, match, q)
        replies.append({"kind": kind, "question": q, "reply": text, "ok": ok, "stop": reason == "stop",
                        "tokens": len(out), "rep4": rep4(out)})
        if progress:
            print(f"  [{'ok' if ok else '--'}] {q!r} -> {text[:80]!r}", file=sys.stderr)
    n = len(replies)
    m = {"chat.acc": sum(r["ok"] for r in replies) / n}
    for k in KINDS:
        rs = [r for r in replies if r["kind"] == k]
        m[f"chat.acc.{k}"] = sum(r["ok"] for r in rs) / len(rs)
    m["chat.stop_rate"] = sum(r["stop"] for r in replies) / n
    m["chat.rep4"] = sum(r["rep4"] for r in replies) / n
    m["chat.mean_len"] = sum(r["tokens"] for r in replies) / n
    m["chat.items"] = float(n)
    m["chat.max_new"] = float(max_new)
    m["chat.hash"] = float(questions_hash())
    return {"metrics": m, "series": {"chat.err": [0.0 if r["ok"] else 1.0 for r in replies]}, "replies": replies}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt")
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu", "auto"])
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--json", help="write the result here")
    ap.add_argument("--sparse", help="sparse pairs: the cube's pair thresholds (NL, F^2) int64 .npy")
    a = ap.parse_args(argv)
    res = run_checks(a.ckpt, a.device, a.max_new, progress=True, sparse=a.sparse)
    for k, v in res["metrics"].items():
        print(f"{k} {v:.4f}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
