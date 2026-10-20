"""Step-by-step chat data: small word problems whose replies show their work, in TinyStories words.

Each problem is a question and a list of steps ending with "So <answer sentence>". The steps write out what a model
would otherwise have to compute silently, as `triadic/reason.py --cot` writes the bridge of a two-hop question:

- add / sub / two-step: "Lily has 3 apples. Tom gives her 4 more. ..." -> "Lily starts with 3 apples. ... 3 + 4 = 7."
- times: "There are 3 boxes. Each box has 4 toys. ..." -> "3 boxes with 4 toys each. 3 x 4 = 12."
- hop: two-hop facts next to a parallel distractor chain: "Ben is Mia's brother. Ben has a cat named Tom. Sam is
  Zoe's brother. Sam has a cat named Pip. ... What is the name of Mia's brother's cat?" -> "Mia's brother is Ben.
  Ben's cat is Tom." (the bridge, then the answer)
- compare: "Sam is taller than Ann. Ann is taller than Joe. Who is the tallest?" -> the order, then the answer.
- time: "Lily woke up at 7 o'clock. She played for 2 hours. ..." -> "7 + 2 = 9."

--direct writes the answer sentence alone (the ablation: same questions, no steps). `answer` is the word or number the
reply must end with; `check` reads it back from a reply (the last number or name before the end).

    uv run python -m phase0.stepwise gen --n 20000 --out data/chat/stepwise.jsonl     # + --direct for the ablation
    uv run python -m phase0.stepwise eval RUN [--n 40]    # greedy final-answer accuracy of a train_memory run
"""

import argparse
import json
import random
import re
from pathlib import Path

NAMES = ["Lily", "Tom", "Ben", "Mia", "Sam", "Anna", "Max", "Lucy", "Jack", "Sue", "Tim", "Emma", "Joe", "Zoe",
         "Leo", "Amy", "Bob", "Kate", "Dan", "Ella"]
PRONOUN = {n: ("her" if n in {"Lily", "Mia", "Anna", "Lucy", "Sue", "Emma", "Zoe", "Amy", "Kate", "Ella"} else "him")
           for n in NAMES}
SUBJ = {n: ("She" if PRONOUN[n] == "her" else "He") for n in NAMES}
THINGS = ["apples", "toys", "balls", "cookies", "flowers", "rocks", "books", "candies", "stickers", "shells"]
BOXES = [("boxes", "box"), ("bags", "bag"), ("baskets", "basket"), ("jars", "jar"), ("cups", "cup")]
PETS = ["cat", "dog", "bird", "fish", "bunny"]
PET_NAMES = ["Spot", "Fluffy", "Buddy", "Coco", "Rex", "Daisy", "Pip", "Milo", "Bella", "Sunny"]
KIN = [("brother", "sister"), ("friend", "friend"), ("cousin", "cousin")]
COLORS = ["red", "blue", "green", "yellow", "pink", "purple", "brown", "white"]
ADJ = [("taller", "tallest"), ("faster", "fastest"), ("older", "oldest"), ("bigger", "biggest")]
ASK = ["", "Think step by step. ", "Can you help me? ", "Please explain. "]


def _n(rng, a, b):
    return rng.randint(a, b)


def add(rng):
    a, b = rng.sample(NAMES, 2)
    t, x, y = rng.choice(THINGS), _n(rng, 1, 9), _n(rng, 1, 9)
    q = f"{a} has {x} {t}. {b} gives {PRONOUN[a]} {y} more. How many {t} does {a} have now?"
    steps = [f"{a} starts with {x} {t}.", f"{b} gives {PRONOUN[a]} {y} more.", f"{x} + {y} = {x + y}."]
    return q, steps, f"{a} has {x + y} {t}.", str(x + y)


def sub(rng):
    a = rng.choice(NAMES)
    t, x = rng.choice(THINGS), _n(rng, 3, 15)
    y = _n(rng, 1, x - 1)
    verb = rng.choice(["loses", "gives away", "drops"])
    q = f"{a} has {x} {t}. {SUBJ[a]} {verb} {y} of them. How many {t} does {a} have left?"
    steps = [f"{a} starts with {x} {t}.", f"{SUBJ[a]} {verb} {y}.", f"{x} - {y} = {x - y}."]
    return q, steps, f"{a} has {x - y} {t} left.", str(x - y)


def two_step(rng):
    a, b = rng.sample(NAMES, 2)
    t, x, y = rng.choice(THINGS), _n(rng, 1, 9), _n(rng, 1, 9)
    z = _n(rng, 1, x + y - 1)
    q = (f"{a} has {x} {t}. {b} gives {PRONOUN[a]} {y} more. Then {a} gives {z} to {b}. "
         f"How many {t} does {a} have now?")
    steps = [f"{a} starts with {x} {t}.", f"After {b} gives {PRONOUN[a]} {y}, {x} + {y} = {x + y}.",
             f"Then {a} gives away {z}, so {x + y} - {z} = {x + y - z}."]
    return q, steps, f"{a} has {x + y - z} {t}.", str(x + y - z)


def times(rng):
    (bs, b1), t = rng.choice(BOXES), rng.choice(THINGS)
    x, y = _n(rng, 2, 5), _n(rng, 2, 5)
    q = f"There are {x} {bs}. Each {b1} has {y} {t}. How many {t} are there in all?"
    steps = [f"There are {x} {bs} with {y} {t} in each.", f"{x} x {y} = {x * y}."]
    return q, steps, f"there are {x * y} {t}.", str(x * y)


def hop(rng):
    """Two-hop: a person's kin, then that kin's pet (its name, or its ball's color). A parallel distractor chain (the
    same relation of another person, whose kin has a pet of the same kind with its own ball) makes the bridge needed:
    without it both answers are equally likely."""
    a, b, c, d = rng.sample(NAMES, 4)
    kin = rng.choice(KIN)
    rel, rel2 = (kin[0 if PRONOUN[x] == "him" else 1] for x in (b, d))
    pet, pn, pn2 = rng.choice(PETS), *rng.sample(PET_NAMES, 2)
    color, color2 = rng.sample(COLORS, 2)
    facts = [f"{b} is {a}'s {rel}.", f"{d} is {c}'s {rel2}.", f"{b} has a {pet} named {pn}.",
             f"{d} has a {pet} named {pn2}."]
    steps = [f"{a}'s {rel} is {b}.", f"{b}'s {pet} is {pn}."]
    if rng.random() < 0.5:
        facts += [f"{pn} has a {color} ball.", f"{pn2} has a {color2} ball."]
        rng.shuffle(facts)
        q = " ".join(facts) + f" What color is the ball of {a}'s {rel}'s {pet}?"
        return q, steps + [f"{pn} has a {color} ball."], f"the ball is {color}.", color
    rng.shuffle(facts)
    q = " ".join(facts) + f" What is the name of {a}'s {rel}'s {pet}?"
    return q, steps, f"the {pet} is named {pn}.", pn


def compare(rng):
    a, b, c = rng.sample(NAMES, 3)
    adj, sup = rng.choice(ADJ)
    facts = [f"{a} is {adj} than {b}.", f"{b} is {adj} than {c}."]
    rng.shuffle(facts)
    if rng.random() < 0.5:
        q = " ".join(facts) + f" Who is the {sup}?"
        return q, [f"{a} is {adj} than {b}, and {b} is {adj} than {c}.", f"The order is {a}, {b}, {c}."], \
            f"{a} is the {sup}.", a
    steps = [f"{a} is {adj} than {b}.", f"{b} is {adj} than {c}."]
    if rng.random() < 0.5:
        return " ".join(facts) + f" Is {a} {adj} than {c}?", steps, f"yes, {a} is {adj} than {c}.", "yes"
    return " ".join(facts) + f" Is {c} {adj} than {a}?", steps + [f"{a} is {adj} than {c}."], \
        f"no, {c} is not {adj} than {a}.", "no"


def time_(rng):
    a = rng.choice(NAMES)
    x, y = _n(rng, 6, 9), _n(rng, 1, 3)
    act = rng.choice(["played", "read a book", "went to the park", "helped mom", "drew pictures"])
    h = "hour" if y == 1 else "hours"
    q = f"{a} woke up at {x} o'clock. {SUBJ[a]} {act} for {y} {h}. What time was it then?"
    steps = [f"{a} woke up at {x}.", f"{SUBJ[a]} {act} for {y} {h}.", f"{x} + {y} = {x + y}."]
    return q, steps, f"it was {x + y} o'clock.", str(x + y)


FAMILIES = {"add": add, "sub": sub, "two_step": two_step, "times": times, "hop": hop, "compare": compare,
            "time": time_}


def problem(rng, family=None):
    fam = family or rng.choice(list(FAMILIES))
    q, steps, ans, key = FAMILIES[fam](rng)
    return {"family": fam, "question": rng.choice(ASK) + q, "steps": steps, "answer_text": ans, "answer": key}


def reply(p, direct=False):
    a = p["answer_text"]
    a = a[0].upper() + a[1:]
    return a if direct else " ".join(p["steps"]) + " So " + p["answer_text"]


def conversation(p, direct=False):
    return {"messages": [{"role": "user", "content": p["question"]},
                         {"role": "assistant", "content": reply(p, direct)}], "family": p["family"]}


def check(p, text):
    """Whether a reply's final answer (the last number / word of its last sentence) is p's answer."""
    text = text.strip()
    last = re.split(r"(?<=[.!?])\s+", text)[-1] if text else ""
    words = re.findall(r"[A-Za-z]+|\d+", last)
    if not words:
        return False
    key = p["answer"]
    if key.isdigit():
        nums = [w for w in words if w.isdigit()]
        return bool(nums) and nums[-1] == key
    if key in ("yes", "no"):
        return key in [w.lower() for w in words]
    return key in words


def evaluate(run, n=40, seed=12345, show=2):
    """Greedy final-answer accuracy per family of a train_memory run (chat MLX backend), on fresh problems; recorded
    in RUN/evals.jsonl (suite stepwise, chat/evals.py)."""
    from chat.engine import MLXRunBackend
    from ternary.tokens import CHAT_STOPS, Tokenizer, render
    from chat.sampling import Params
    from ternary.corpus import DATA_DIR
    tok = Tokenizer(DATA_DIR / "tokenizer.json")
    b = MLXRunBackend(run)
    rng = random.Random(seed)
    res = {}
    for fam in FAMILIES:
        ok = 0
        for i in range(n):
            p = problem(rng, fam)
            ids, _ = render(tok, [{"role": "user", "content": p["question"]}])
            out = [e["id"] for e in b.generate(ids, Params(max_new=90, temp=0.0, stop=(0,))) if e["type"] == "token"]
            text = tok.decode(out)
            for s in CHAT_STOPS:
                text = text.split(s)[0]
            good = check(p, text)
            ok += good
            if i < show:
                print(f"  [{fam}] {'OK ' if good else 'BAD'} Q: {p['question']}\n        A: {text.strip()}")
        res[fam] = ok / n
    res["mean"] = sum(res.values()) / len(FAMILIES)
    print(json.dumps({"run": str(run), "n": n, **{k: round(v, 3) for k, v in res.items()}}))
    from chat import evals
    evals.record(run, "stepwise", res, n=n)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["gen", "eval"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--direct", action="store_true", help="answers without steps")
    ap.add_argument("--out", default="data/chat/stepwise.jsonl")
    a = ap.parse_args()
    if a.mode == "eval":
        evaluate(a.run, n=a.n if a.n != 20000 else 40)
        return
    rng = random.Random(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for _ in range(a.n):
            f.write(json.dumps(conversation(problem(rng), a.direct)) + "\n")
    print(f"wrote {a.n} conversations to {a.out}")


if __name__ == "__main__":
    main()
