"""bAbI (Weston et al. 2015, the 20 QA tasks) as step-by-step chat data, with its names replaced from a large pool.

bAbI's stories use 24 names (Mary, John, Sandra, Daniel, ...), so a model fine-tuned on them learns to write those
names, not to copy the one in the question. Here every story gets its own names (consistently within the story,
the same gender where tasks 11 / 13 refer back with he / she), drawn from a pool of common names and made-up ones.
A fixed part of the pool is held out: `eval --names heldout` asks about names never seen in training.

The reply writes the supporting facts bAbI marks for the question, in its order, then "So the answer is X."
(--direct: the answer alone). Contexts longer than --max-tokens keep the statements from the first supporting fact
on, and are dropped when even those don't fit.

    curl -o data/babi/babi.tar.gz https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz
    tar xzf data/babi/babi.tar.gz -C data/babi
    uv run python -m phase0.babi gen --out data/chat/babi.jsonl                    # --names orig: bAbI's own
    uv run python -m phase0.babi eval RUN --n 50 --names heldout                   # per-task accuracy on the test set
"""

import argparse
import json
import random
import re
import zlib
from pathlib import Path

from ternary.corpus import DATA_DIR

BABI = DATA_DIR / "babi" / "tasks_1-20_v1-2" / "en-10k"
FEMALE = {"Mary", "Sandra", "Julie", "Lily", "Jessica", "Emily", "Winona", "Gertrude"}
MALE = {"John", "Daniel", "Fred", "Bill", "Jeff", "Julius", "Greg", "Brian", "Bernhard", "Jason", "Antoine", "Yann",
        "Sumit"}
BABI_NAMES = FEMALE | MALE
DIRS = {"n": "north", "s": "south", "e": "east", "w": "west"}

F_POOL = """Aaliyah Abigail Ada Adaeze Adele Agnes Aiko Aisha Alba Alejandra Alice Alicia Alina Amara Amelia Amina Amy
Ana Anastasia Andrea Angela Anika Anita Anna Annabel Aria Ariana Astrid Aurora Ava Ayesha Beatrice Bella Bianca
Brenda Bridget Brooke Camila Carmen Caroline Cassandra Catalina Celeste Charlotte Chiara Chloe Clara Claudia Daisy
Dalia Daniela Deborah Delia Diana Dolores Eleanor Elena Eliza Ella Eloise Elsa Emilia Emma Esme Esther Eva Evelyn
Fatima Faith Fiona Freya Gabriela Gemma Georgia Gianna Gloria Greta Hana Hannah Harper Hazel Helena Hilda Ida Imani
Ines Ingrid Irene Isabel Isla Ivy Jade Jana Jasmine Joanna Josephine Joy Julia June Kaia Karen Katarina Kate Keiko
Kiara Laila Lana Laura Layla Leah Leila Lena Lila Linda Lucia Lucy Luna Lydia Mabel Madison Maeve Maria Marina
Martha Maya Mei Melissa Mia Michelle Mila Mina Miriam Nadia Naomi Natalia Nia Nina Nora Olga Olivia Paloma Paula
Penelope Phoebe Priya Rachel Rania Rebecca Rina Rosa Ruby Ruth Sabrina Sadie Sakura Salma Samira Sara Sasha Selena
Sienna Sofia Sophie Stella Susan Tamara Tara Tessa Thea Uma Valentina Vanessa Vera Victoria Violet Wanda Ximena
Yara Yasmin Yuki Zara Zoe Zuri""".split()
M_POOL = """Aarav Abdul Adam Adrian Ahmed Aidan Akira Alan Albert Alejandro Alex Ali Amir Anders Andre Andrew Angelo
Anton Arjun Arthur Asher Axel Barry Benjamin Bjorn Boris Brandon Bruno Caleb Calvin Carlos Carter Cedric Chen
Christian Colin Connor Cyrus Dante Darius David Dean Declan Diego Dmitri Dominic Duncan Dylan Eduardo Elias Elijah
Emil Emmanuel Enzo Eric Ethan Evan Ezra Felix Fernando Finn Francis Frank Gabriel Gavin George Gideon Hamza Hans
Harold Harvey Hassan Hector Henry Hiro Hugo Ian Ibrahim Igor Isaac Ivan Jack Jacob Jamal Javier Jayden Jonah Jorge
Joseph Joshua Juan Julian Kai Kamal Karim Karl Kenji Kevin Kofi Kwame Lars Leo Leon Liam Logan Lorenzo Louis Luca
Lucas Luis Malik Marco Marcus Mario Mason Mateo Matthew Max Miguel Milan Mohammed Musa Nathan Nikolai Noah Nolan
Olaf Oliver Omar Oscar Otto Owen Pablo Patrick Paul Pedro Peter Quentin Rafael Rahul Rami Raul Ravi Rayan Reza
Ricardo Robert Roman Ryan Samuel Santiago Sebastian Sergei Simon Stefan Tariq Theo Thomas Tobias Tomas Trevor
Tyler Victor Vikram Vincent Walter Wesley William Xavier Yusuf Zane Zayn""".split()
SYL = "ba be bi bo bu da de di do ka ke ki ko ku la le li lo lu ma me mi mo mu na ne ni no nu ra re ri ro ru sa se " \
      "si so ta te ti to tu va ve vi zo zu".split()
CODA = ["", "", "n", "l", "r", "s", "th", "x"]


def made_up(rng):
    """A pronounceable made-up name: 2-3 syllables and maybe a final consonant (Kobira, Zuvelan)."""
    return "".join(rng.choice(SYL) for _ in range(rng.choice((2, 2, 3)))).capitalize() + rng.choice(CODA)


def heldout(name):
    """A fixed ~15% of the pool, chosen by a hash of the name; Brandon is always held out."""
    return name == "Brandon" or zlib.crc32(name.encode()) % 100 < 15


class Names:
    """Replacement names: kind "orig" (bAbI's own), "train" (pool minus held out), "heldout"."""

    def __init__(self, kind, words=()):
        self.kind = kind
        bad = set(words) | BABI_NAMES
        keep = (lambda n: not heldout(n)) if kind == "train" else heldout
        self.pool = {g: [n for n in p if n not in bad and n.lower() not in bad and keep(n)]
                     for g, p in (("f", F_POOL), ("m", M_POOL))}
        self.bad, self.keep = bad, keep

    def draw(self, rng, gender, used):
        while True:
            n = rng.choice(self.pool[gender]) if rng.random() < 0.7 else made_up(rng)
            if n not in used and n not in self.bad and n.lower() not in self.bad and self.keep(n):
                return n

    def mapping(self, rng):
        if self.kind == "orig":
            return {}
        used, m = set(), {}
        for old in sorted(BABI_NAMES):
            m[old] = self.draw(rng, "f" if old in FEMALE else "m", used)
            used.add(m[old])
        return m


def rename(text, m):
    if not m:
        return text
    return re.sub(r"\b(" + "|".join(BABI_NAMES) + r"|" + "|".join(n.lower() for n in BABI_NAMES) + r")\b",
                  lambda g: m[g.group(1).capitalize()], text)


def read_task(path):
    """[(statements so far, question, answer, supporting statement ids)] of a bAbI file."""
    out, story = [], {}
    for line in Path(path).read_text().splitlines():
        num, rest = line.split(" ", 1)
        if num == "1":
            story = {}
        if "\t" in rest:
            q, a, sup = rest.split("\t")
            out.append((dict(story), q.strip(), a.strip(), [int(s) for s in sup.split()]))
        else:
            story[int(num)] = rest.strip()
    return out


def answer_text(task, a):
    if task == 19:
        return ", ".join(DIRS[d] for d in a.split(","))
    return a.replace(",", ", ")


def example(task, item, rng, names, tok=None, max_tokens=240, direct=False):
    story, q, a, sup = item
    m = names.mapping(rng)
    ids = sorted(story)
    ans = rename(answer_text(task, a), m)            # task 5's "Who gave ...?" answers are names
    facts = [rename(story[i], m) for i in sup]
    steps = " ".join(facts)
    reply = f"The answer is {ans}." if direct else f"{steps} So the answer is {ans}."
    question = rename(q, m)
    for start in (ids[0], min(sup)):
        user = " ".join(rename(story[i], m) for i in ids if i >= start) + " " + question
        if tok is None or len(tok.encode(user + " " + reply)) + 8 <= max_tokens:
            return {"task": task, "question": user, "reply": reply, "answer": ans, "facts": facts,
                    "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]}
    return None


def check(answer, text):
    """The reply's last sentence holds every word of the answer."""
    last = re.split(r"(?<=[.!?])\s+", text.strip())[-1].lower() if text.strip() else ""
    return all(w in re.findall(r"[a-z]+", last) for w in re.findall(r"[a-z]+", answer.lower()))


def check_strict(answer, text):
    """The reply ends with exactly "So the answer is <answer>." (whitespace and case normalized): the RL reward
    (examples/grpo.tern computes the same on bytes), which listing several candidates cannot pass."""
    norm = " ".join(text.split()).lower()
    target = "so the answer is " + " ".join(answer.split()).lower() + "."
    return norm == target or norm.endswith(" " + target)


STEP_WS = " \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f"
STEP_SPLIT = re.compile(r"(?<=[.!?])[ \t\n\r\x0b\x0c\x1c-\x1f]+")


def step_score(text, facts):
    """(matched, steps): the reply's step sentences (its text before the first "So the answer is", ASCII whitespace
    trimmed, split after . ! ? followed by whitespace) and how many are one of `facts` (the question's supporting
    facts), word for word. examples/grpo.tern computes the same on bytes."""
    steps = [x for x in STEP_SPLIT.split(text.split("So the answer is")[0].strip(STEP_WS)) if x]
    return sum(x in facts for x in steps), len(steps)


def step_reward(answer, text, facts, lam):
    """grpo.tern's reward with step=lam: correct + lam * the share of the steps that are supporting facts, given only
    when the answer is correct (check_strict)."""
    if not check_strict(answer, text):
        return 0.0
    m, n = step_score(text, facts)
    return 1.0 + (lam * (m / n) if n else 0.0)


def task_files(split):
    return {int(re.match(r"qa(\d+)_", p.name).group(1)): p for p in sorted(BABI.glob(f"qa*_{split}.txt"))}


def vocabulary():
    words = set()
    for p in task_files("train").values():
        words |= set(re.findall(r"[a-z]+", p.read_text()))
    return words - {n.lower() for n in BABI_NAMES}


def generate(out, names="train", direct=False, seed=0, max_tokens=240):
    from ternary.tokens import Tokenizer
    tok = Tokenizer(DATA_DIR / "tokenizer.json")
    rng, nm = random.Random(seed), Names(names, vocabulary())
    n = dropped = 0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for task, path in task_files("train").items():
            for item in read_task(path):
                ex = example(task, item, rng, nm, tok, max_tokens, direct)
                if ex is None:
                    dropped += 1
                    continue
                f.write(json.dumps({"messages": ex["messages"], "task": task}) + "\n")
                n += 1
    print(f"wrote {n} conversations to {out} ({dropped} too long), names {names}, direct {direct}")


def evaluate(run, n=50, names="heldout", seed=7, show=1, dump=None):
    """Greedy accuracy per task on n test questions of each task, renamed with `names`: qaN with check (the answer's
    words in the last sentence), sqaN with check_strict (and their means), and the faithfulness of the steps; recorded
    in RUN/evals.jsonl (suite babi.<names>, chat/evals.py). dump: a JSONL file of every reply (task, question,
    answer, reply), for `faith`."""
    from chat import evals
    from chat.engine import MLXRunBackend
    from ternary.tokens import CHAT_STOPS, Tokenizer, render
    from chat.sampling import Params
    tok = Tokenizer(DATA_DIR / "tokenizer.json")
    b = MLXRunBackend(run)
    rng, nm = random.Random(seed), Names(names, vocabulary())
    res, strict = {}, {}
    out_f = open(dump, "w") if dump else None
    rows = []
    for task, path in task_files("test").items():
        items = read_task(path)
        random.Random(task).shuffle(items)
        ok = sok = tot = 0
        for item in items:
            if tot == n:
                break
            ex = example(task, item, rng, nm, tok, 240)
            if ex is None:
                continue
            ids, _ = render(tok, [{"role": "user", "content": ex["question"]}])
            out = [e["id"] for e in b.generate(ids, Params(max_new=80, temp=0.0, stop=(0,))) if e["type"] == "token"]
            text = tok.decode(out)
            for s in CHAT_STOPS:
                text = text.split(s)[0]
            good, sgood = check(ex["answer"], text), check_strict(ex["answer"], text)
            ok, sok, tot = ok + good, sok + sgood, tot + 1
            row = {"task": task, "question": ex["question"], "answer": ex["answer"], "facts": ex["facts"],
                   "reply": text.strip()}
            rows.append(row)
            if out_f:
                out_f.write(json.dumps(row) + "\n")
            if tot <= show:
                print(f"  [qa{task}] {'OK ' if good else 'BAD'} Q: {ex['question'][-160:]}\n          A: {text.strip()}")
        res[task], strict[task] = ok / max(tot, 1), sok / max(tot, 1)
    mean, smean = sum(res.values()) / len(res), sum(strict.values()) / len(strict)
    print(json.dumps({"run": str(run), "names": names, "n": n, "mean": round(mean, 3), "strict_mean": round(smean, 3),
                      **{f"qa{k}": round(v, 3) for k, v in res.items()},
                      **{f"sqa{k}": round(v, 3) for k, v in strict.items()}}), flush=True)
    faith = faithfulness(rows)
    evals.record(run, f"babi.{names}", {"strict_mean": smean, "mean": mean, "unknown_name": faith["unknown_name"],
                                        "exact_steps": faith["exact_steps"], "fact_share": faith["fact_share"],
                                        "fact_steps": faith["fact_steps"],
                                        **{f"strict.qa{k}": v for k, v in strict.items()},
                                        **{f"qa{k}": v for k, v in res.items()}},
                 n=n, headline=("strict_mean", "mean", "unknown_name", "exact_steps"))
    return res


SENT = re.compile(r"(?<=[.!?])\s+")


def faithfulness(rows):
    """Of replies (dicts with question and reply, from evaluate's dump): the share whose steps (the sentences before
    "So the answer is") name someone not in the story (a capitalized word that occurs in the story in no case), and
    the share whose steps are all sentences of the story, word for word (and there is at least one step). With the
    supporting facts in the rows (dumps since grpo v2): fact_share, the mean share of a reply's steps that are supporting
    facts (step_score, what grpo.tern's step=λ rewards; 0 without steps), and fact_steps, the share whose steps are all
    supporting facts."""
    unknown = exact = 0
    share = all_facts = 0.0
    for r in rows:
        story = r["question"]
        words = set(re.findall(r"[A-Za-z]+", story.lower()))
        sents = set(SENT.split(story.strip()))
        steps = [x for x in SENT.split(r["reply"].split("So the answer is")[0].strip()) if x]
        unknown += any(w.lower() not in words for x in steps for w in re.findall(r"\b[A-Z][a-z]+", x))
        exact += bool(steps) and all(x in sents for x in steps)
        if "facts" in r:
            m, n = step_score(r["reply"], r["facts"])
            share += m / n if n else 0.0
            all_facts += bool(n) and m == n
    out = {"replies": len(rows), "unknown_name": round(unknown / max(len(rows), 1), 3),
           "exact_steps": round(exact / max(len(rows), 1), 3)}
    if rows and all("facts" in r for r in rows):
        out.update(fact_share=round(share / len(rows), 3), fact_steps=round(all_facts / len(rows), 3))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["gen", "eval", "faith"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--names", choices=["train", "heldout", "orig"], default=None,
                    help="gen: train (default) or orig; eval: heldout (default), train or orig")
    ap.add_argument("--direct", action="store_true", help="gen: the answer alone, no supporting facts")
    ap.add_argument("--out", default="data/chat/babi.jsonl")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", help="eval: every reply to this JSONL file; faith: read such a file (the run argument)")
    a = ap.parse_args()
    if a.mode == "faith":
        print(json.dumps(faithfulness([json.loads(x) for x in open(a.run)])))
    elif a.mode == "gen":
        generate(a.out, a.names or "train", a.direct, a.seed)
    else:
        evaluate(a.run, a.n, a.names or "heldout", dump=a.dump)


if __name__ == "__main__":
    main()
