"""Task files for the model benchmarks (tern/std/modelbench.tern `tasks`, docs/modelbench.md): downloads the standard
zero-shot benchmarks and writes them as JSONL in the suite's formats, prompts as lm-evaluation-harness builds them, plus
small custom probes (capitals, facts, arithmetic) and a larger factual-recall set (facts_big: bench/facts_big.py, ~870
items in 15 categories). Evaluation splits go to data/tasks/, training splits (for later task fine-tuning, never for
evaluation) to data/tasks/train/, decontaminated against every evaluation file.

    uv run --with pyarrow python -m bench.tasks            # all (downloads ~40 MB once into data/tasks/raw/)
    uv run python -m bench.tasks --custom                  # only the custom probes (no download, no pyarrow)

data/ is git-ignored; data/tasks/MANIFEST.json records every file's source, license, item count and sha256.

The rules for training on tasks (docs/modelbench.md "Contamination"): never train on a file of data/tasks/ (only on
data/tasks/train/); keep the NEVER_TRAIN tasks out of every fine-tuning run as a check that gains generalize; the
training files here already have every item removed that shares a 13-word sequence (or its whole context) with any
evaluation item.
"""

import argparse
import hashlib
import io
import json
import random
import re
import urllib.request
from pathlib import Path

from ternary.paths import ROOT

from .facts_big import facts_big_items

OUT = ROOT / "data" / "tasks"
HF = "https://huggingface.co/datasets"
GH = "https://raw." + "githubusercontent.com"

# source, license, and the URLs of each split's raw file
SOURCES = {
    "hellaswag": dict(repo="Rowan/hellaswag", license="MIT (github.com/rowanz/hellaswag)",
                      paper="Zellers et al. 2019, HellaSwag: Can a Machine Really Finish Your Sentence?",
                      val=f"{HF}/Rowan/hellaswag/resolve/main/data/validation-00000-of-00001.parquet",
                      train=f"{HF}/Rowan/hellaswag/resolve/main/data/train-00000-of-00001.parquet"),
    "arc_easy": dict(repo="allenai/ai2_arc", license="CC BY-SA 4.0",
                     paper="Clark et al. 2018, Think you have Solved Question Answering? Try ARC",
                     test=f"{HF}/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet",
                     train=f"{HF}/allenai/ai2_arc/resolve/main/ARC-Easy/train-00000-of-00001.parquet"),
    "arc_challenge": dict(repo="allenai/ai2_arc", license="CC BY-SA 4.0",
                          paper="Clark et al. 2018, Think you have Solved Question Answering? Try ARC",
                          test=f"{HF}/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet",
                          train=f"{HF}/allenai/ai2_arc/resolve/main/ARC-Challenge/train-00000-of-00001.parquet"),
    "piqa": dict(repo="ybisk/piqa (yonatanbisk.com/piqa)", license="not stated by the authors (HF card: unknown); "
                 "research use", paper="Bisk et al. 2020, PIQA: Reasoning about Physical Commonsense in Natural Language",
                 val="https://yonatanbisk.com/piqa/data/valid.jsonl",
                 val_labels="https://yonatanbisk.com/piqa/data/valid-labels.lst",
                 train="https://yonatanbisk.com/piqa/data/train.jsonl",
                 train_labels="https://yonatanbisk.com/piqa/data/train-labels.lst"),
    "lambada_openai": dict(repo="EleutherAI/lambada_openai", license="MIT (HF card; the original LAMBADA: CC BY 4.0)",
                           paper="Paperno et al. 2016, The LAMBADA dataset (OpenAI's detokenized test set, GPT-2)",
                           test=f"{HF}/EleutherAI/lambada_openai/resolve/main/data/lambada_test_en.jsonl"),
    "winogrande": dict(repo="allenai/winogrande (winogrande_xl)", license="CC BY (github.com/allenai/winogrande)",
                       paper="Sakaguchi et al. 2019, WinoGrande: An Adversarial Winograd Schema Challenge at Scale",
                       val=f"{HF}/allenai/winogrande/resolve/main/winogrande_xl/validation-00000-of-00001.parquet",
                       train=f"{HF}/allenai/winogrande/resolve/main/winogrande_xl/train-00000-of-00001.parquet"),
    "blimp": dict(repo="alexwarstadt/blimp (github)", license="CC BY 4.0",
                  paper="Warstadt et al. 2020, BLiMP: The Benchmark of Linguistic Minimal Pairs for English",
                  base=f"{GH}/alexwarstadt/blimp/master/data/"),
}

# tasks never to fine-tune on, not even on their training splits: the generalization check (docs/modelbench.md)
NEVER_TRAIN = ["lambada_openai", "blimp", "capitals", "facts", "facts_big", "arith_add", "arith_mul"]
# the fixed-length recall evaluations of examples/next_synth/recall_tasks.tern (data/tasks/next_recall_<kind>_<L>.jsonl;
# docs/long_context_phase.md): built from held-out filler and books, never in a training mix or a fine-tuning run
NEVER_TRAIN += [f"next_recall_{k}_{n}" for k in ("passkey", "locks", "mqar", "bookqa") for n in (1024, 2048, 4096, 8192)]

# BLiMP's 67 paradigms (1000 pairs each); BLIMP_PER of each, a fixed random sample
BLIMP = """adjunct_island anaphor_gender_agreement anaphor_number_agreement animate_subject_passive animate_subject_trans
causative complex_NP_island coordinate_structure_constraint_complex_left_branch
coordinate_structure_constraint_object_extraction determiner_noun_agreement_1 determiner_noun_agreement_2
determiner_noun_agreement_irregular_1 determiner_noun_agreement_irregular_2 determiner_noun_agreement_with_adj_2
determiner_noun_agreement_with_adj_irregular_1 determiner_noun_agreement_with_adj_irregular_2
determiner_noun_agreement_with_adjective_1 distractor_agreement_relational_noun distractor_agreement_relative_clause
drop_argument ellipsis_n_bar_1 ellipsis_n_bar_2 existential_there_object_raising existential_there_quantifiers_1
existential_there_quantifiers_2 existential_there_subject_raising expletive_it_object_raising inchoative intransitive
irregular_past_participle_adjectives irregular_past_participle_verbs irregular_plural_subject_verb_agreement_1
irregular_plural_subject_verb_agreement_2 left_branch_island_echo_question left_branch_island_simple_question
matrix_question_npi_licensor_present npi_present_1 npi_present_2 only_npi_licensor_present only_npi_scope passive_1
passive_2 principle_A_c_command principle_A_case_1 principle_A_case_2 principle_A_domain_1 principle_A_domain_2
principle_A_domain_3 principle_A_reconstruction regular_plural_subject_verb_agreement_1
regular_plural_subject_verb_agreement_2 sentential_negation_npi_licensor_present sentential_negation_npi_scope
sentential_subject_island superlative_quantifiers_1 superlative_quantifiers_2 tough_vs_raising_1 tough_vs_raising_2
transitive wh_island wh_questions_object_gap wh_questions_subject_gap wh_questions_subject_gap_long_distance
wh_vs_that_no_gap wh_vs_that_no_gap_long_distance wh_vs_that_with_gap wh_vs_that_with_gap_long_distance""".split()
BLIMP_PER = 100

# ---------------------------------------------------------------- custom probes (multiple choice, 4 options)

CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Portugal", "Lisbon"),
    ("the United Kingdom", "London"), ("Ireland", "Dublin"), ("the Netherlands", "Amsterdam"), ("Belgium", "Brussels"),
    ("Austria", "Vienna"), ("Switzerland", "Bern"), ("Poland", "Warsaw"), ("Greece", "Athens"), ("Sweden", "Stockholm"),
    ("Norway", "Oslo"), ("Denmark", "Copenhagen"), ("Finland", "Helsinki"), ("Russia", "Moscow"), ("Ukraine", "Kyiv"),
    ("Hungary", "Budapest"), ("the Czech Republic", "Prague"), ("Romania", "Bucharest"), ("Turkey", "Ankara"),
    ("Egypt", "Cairo"), ("Kenya", "Nairobi"), ("Nigeria", "Abuja"), ("South Africa", "Pretoria"),
    ("Morocco", "Rabat"), ("Ethiopia", "Addis Ababa"), ("Japan", "Tokyo"), ("China", "Beijing"),
    ("South Korea", "Seoul"), ("India", "New Delhi"), ("Pakistan", "Islamabad"), ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"), ("the Philippines", "Manila"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Saudi Arabia", "Riyadh"), ("Jordan", "Amman"), ("Australia", "Canberra"),
    ("New Zealand", "Wellington"), ("Canada", "Ottawa"), ("the United States", "Washington, D.C."),
    ("Mexico", "Mexico City"), ("Brazil", "Brasília"), ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
    ("Peru", "Lima"), ("Colombia", "Bogotá"), ("Cuba", "Havana"),
]

# (context, right answer, wrong answers): continuations with their leading space
FACTS = [
    ("The sun rises in the", " east", [" west", " north", " south"]),
    ("A week has", " seven days", [" five days", " ten days", " three days"]),
    ("At sea level, water freezes at", " 0 degrees Celsius", [" 50 degrees Celsius", " 100 degrees Celsius",
                                                             " 30 degrees Celsius"]),
    ("At sea level, water boils at", " 100 degrees Celsius", [" 0 degrees Celsius", " 10 degrees Celsius",
                                                             " 40 degrees Celsius"]),
    ("The largest planet in the solar system is", " Jupiter", [" Mercury", " Mars", " Venus"]),
    ("The planet closest to the Sun is", " Mercury", [" Jupiter", " Saturn", " Neptune"]),
    ("The Moon orbits the", " Earth", [" Sun", " Mars", " Jupiter"]),
    ("Bees make", " honey", [" milk", " cheese", " wool"]),
    ("Hens lay", " eggs", [" milk", " honey", " wool"]),
    ("A baby cat is called a", " kitten", [" puppy", " calf", " foal"]),
    ("A baby dog is called a", " puppy", [" kitten", " lamb", " chick"]),
    ("On a clear day, the sky is", " blue", [" green", " red", " purple"]),
    ("Fresh snow is", " white", [" black", " green", " orange"]),
    ("There are twelve months in a", " year", [" week", " day", " minute"]),
    ("An hour has", " sixty minutes", [" ten minutes", " a hundred minutes", " thirty minutes"]),
    ("A triangle has", " three sides", [" four sides", " five sides", " six sides"]),
    ("A square has", " four sides", [" three sides", " five sides", " eight sides"]),
    ("The opposite of hot is", " cold", [" tall", " fast", " green"]),
    ("The opposite of up is", " down", [" left", " open", " loud"]),
    ("The opposite of big is", " small", [" red", " happy", " early"]),
    ("The first letter of the English alphabet is", " A", [" Z", " M", " Q"]),
    ("Fish live in", " water", [" trees", " sand", " fire"]),
    ("Birds are covered in", " feathers", [" scales", " fur", " shells"]),
    ("Humans breathe in", " oxygen", [" iron", " salt", " gold"]),
    ("The chemical formula of water is", " H2O", [" CO2", " NaCl", " O3"]),
    ("Plants make their food from sunlight by", " photosynthesis", [" digestion", " erosion", " evaporation"]),
    ("The heart pumps", " blood", [" air", " sand", " oil"]),
    ("The tallest animal in the world is the", " giraffe", [" mouse", " cat", " rabbit"]),
    ("The largest ocean on Earth is the", " Pacific Ocean", [" Arctic Ocean", " Indian Ocean", " Atlantic Ocean"]),
    ("The longest river in Africa is the", " Nile", [" Thames", " Danube", " Seine"]),
    ("Hamlet was written by", " William Shakespeare", [" Charles Dickens", " Mark Twain", " Jane Austen"]),
    ("Pride and Prejudice was written by", " Jane Austen", [" Charles Dickens", " Mark Twain", " Leo Tolstoy"]),
    ("The theory of relativity was developed by", " Albert Einstein", [" Isaac Newton", " Charles Darwin",
                                                                      " Louis Pasteur"]),
    ("The theory of evolution by natural selection was proposed by", " Charles Darwin",
     [" Albert Einstein", " Isaac Newton", " Galileo Galilei"]),
    ("Penguins are birds that cannot", " fly", [" swim", " walk", " eat"]),
    ("Ice is frozen", " water", [" milk", " sand", " air"]),
    ("A spider has", " eight legs", [" six legs", " four legs", " ten legs"]),
    ("An insect has", " six legs", [" eight legs", " four legs", " ten legs"]),
    ("The currency of Japan is the", " yen", [" euro", " dollar", " peso"]),
    ("A thermometer measures", " temperature", [" weight", " distance", " speed"]),
    ("The highest mountain on Earth is", " Mount Everest", [" Mont Blanc", " Mount Fuji", " Kilimanjaro"]),
    ("The Earth goes around the Sun once a", " year", [" day", " week", " month"]),
    ("Light travels faster than", " sound", [" light", " nothing", " itself"]),
    ("The gas that plants take in from the air is", " carbon dioxide", [" helium", " neon", " hydrogen"]),
]


def mc_item(rng, context, right, wrong):
    choices = [right] + list(wrong)
    order = list(range(len(choices)))
    rng.shuffle(order)
    return {"context": context, "choices": [choices[i] for i in order], "gold": order.index(0)}


def capitals_items(seed=0):
    rng = random.Random(seed)
    caps = [c for _, c in CAPITALS]
    out = []
    for country, cap in CAPITALS:
        wrong = rng.sample([c for c in caps if c != cap], 3)
        out.append(mc_item(rng, f"The capital of {country} is", " " + cap, [" " + w for w in wrong]))
    return out


def facts_items(seed=1):
    rng = random.Random(seed)
    return [mc_item(rng, c, r, w) for c, r, w in FACTS]


def arith_items(op, n=100, seed=2):
    """a + b (0..20) or a * b (1..12) = ? among the answer and three near misses."""
    rng = random.Random(seed + (op == "*"))
    lo, hi = (0, 20) if op == "+" else (1, 12)
    pairs = [(a, b) for a in range(lo, hi + 1) for b in range(lo, hi + 1)]
    out = []
    for a, b in rng.sample(pairs, n):
        v = a + b if op == "+" else a * b
        near = [v + d for d in ((-2, -1, 1, 2, 10, -10) if op == "+" else (-a, a, -b, b, -1, 1, 10))]
        wrong = rng.sample(sorted({x for x in near if x >= 0 and x != v}), 3)
        out.append(mc_item(rng, f"{a} {op} {b} =", f" {v}", [f" {w}" for w in wrong]))
    return out


# ---------------------------------------------------------------- lm-evaluation-harness prompts

def hellaswag_pre(text):
    """lm-evaluation-harness tasks/hellaswag/utils.py preprocess."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def hellaswag_item(d):
    ctx = d["ctx_a"] + " " + d["ctx_b"].capitalize()
    return {"context": hellaswag_pre(d["activity_label"] + ": " + ctx),
            "choices": [" " + hellaswag_pre(e) for e in d["endings"]], "gold": int(d["label"])}


def arc_item(d):
    labels = list(d["choices"]["label"])
    return {"context": f"Question: {d['question']}\nAnswer:", "choices": [" " + t for t in d["choices"]["text"]],
            "gold": labels.index(d["answerKey"])}


def piqa_item(d, label):
    return {"context": f"Question: {d['goal']}\nAnswer:", "choices": [" " + d["sol1"], " " + d["sol2"]], "gold": label}


def lambada_item(d):
    words = d["text"].split(" ")
    return {"context": " ".join(words[:-1]), "target": " " + words[-1]}


def winogrande_item(d):
    """Partial scoring (lm-evaluation-harness winogrande): each option fills the blank, the rest of the sentence is
    scored after it."""
    s = d["sentence"]
    i = s.index("_")
    return {"contexts": [s[:i] + d["option1"], s[:i] + d["option2"]], "continuation": " " + s[i + 1:].strip(),
            "gold": int(d["answer"]) - 1}


def blimp_item(d):
    return {"sentence_good": d["sentence_good"], "sentence_bad": d["sentence_bad"]}


# ---------------------------------------------------------------- download, decontaminate, write

def fetch(url, raw):
    """The bytes of url, cached in raw/."""
    raw.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "_", url.split("://", 1)[1])
    path = raw / name
    if not path.exists():
        print(f"  download {url}")
        data = urllib.request.urlopen(url, timeout=120).read()
        path.write_bytes(data)
    return path.read_bytes()


def parquet_rows(data):
    import pyarrow.parquet as pq
    return pq.read_table(io.BytesIO(data)).to_pylist()


def jsonl_rows(data):
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def write(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    path.write_text(text)
    return {"items": len(items), "sha256": hashlib.sha256(text.encode()).hexdigest()}


def item_texts(it):
    """The texts of an item (every context and every continuation)."""
    out = []
    for k in ("context", "ctx", "continuation", "target", "sentence_good", "sentence_bad"):
        if isinstance(it.get(k), str):
            out.append(it[k])
    for k in ("contexts", "choices", "endings"):
        out.extend(it.get(k) or [])
    return out


def norm_words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(words, n=13):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def contexts_of(it):
    return [" ".join(norm_words(c)) for c in ([it["context"]] if "context" in it else it.get("contexts", []))]


class Decontaminator:
    """Every evaluation item's 13-word sequences (lm-evaluation-harness / GPT-3 decontamination) and its normalized
    contexts; a training item that shares any of them is dropped."""

    def __init__(self):
        self.grams, self.ctxs = set(), set()

    def add(self, items):
        for it in items:
            for t in item_texts(it):
                self.grams |= ngrams(norm_words(t))
            for c in contexts_of(it):
                if len(c.split()) >= 4:
                    self.ctxs.add(c)

    def clean(self, items):
        keep = []
        for it in items:
            words = [ngrams(norm_words(" ".join(item_texts(it))))]
            if any(g & self.grams for g in words) or any(c in self.ctxs for c in contexts_of(it)):
                continue
            keep.append(it)
        return keep, len(items) - len(keep)


def build(out=OUT, custom_only=False, blimp_per=BLIMP_PER):
    raw = out / "raw"
    manifest = {"rules": __doc__.split("The rules")[1].strip(), "never_train": NEVER_TRAIN, "files": {}}
    mpath = out / "MANIFEST.json"
    if mpath.exists():
        manifest["files"] = json.loads(mpath.read_text()).get("files", {})
    evals, trains = {}, {}

    def put(name, items, role, src, split, **extra):
        path = out / (f"train/{name}.jsonl" if role == "train" else f"{name}.jsonl")
        info = write(path, items)
        manifest["files"][str(path.relative_to(out))] = {"role": role, "split": split, **src, **info, **extra}
        print(f"  {path.relative_to(ROOT)}: {info['items']} items")

    custom = dict(repo="bench/tasks.py (written for this repo)", license="same as the repository")
    evals["capitals"] = capitals_items()
    evals["facts"] = facts_items()
    evals["facts_big"] = facts_big_items()
    evals["arith_add"] = arith_items("+")
    evals["arith_mul"] = arith_items("*")
    for k in ("capitals", "facts", "facts_big", "arith_add", "arith_mul"):
        put(k, evals[k], "eval", custom, "custom")
    if not custom_only:
        S = SOURCES
        src = lambda k: {kk: v for kk, v in S[k].items() if kk in ("repo", "license", "paper")}  # noqa: E731
        hs = parquet_rows(fetch(S["hellaswag"]["val"], raw))
        evals["hellaswag"] = [hellaswag_item(d) for d in hs]
        put("hellaswag", evals["hellaswag"], "eval", src("hellaswag"), "validation")
        for k in ("arc_easy", "arc_challenge"):
            evals[k] = [arc_item(d) for d in parquet_rows(fetch(S[k]["test"], raw))]
            put(k, evals[k], "eval", src(k), "test")
        pv = jsonl_rows(fetch(S["piqa"]["val"], raw))
        pl = [int(x) for x in fetch(S["piqa"]["val_labels"], raw).decode().split()]
        evals["piqa"] = [piqa_item(d, lab) for d, lab in zip(pv, pl)]
        put("piqa", evals["piqa"], "eval", src("piqa"), "validation")
        evals["lambada_openai"] = [lambada_item(d) for d in jsonl_rows(fetch(S["lambada_openai"]["test"], raw))]
        put("lambada_openai", evals["lambada_openai"], "eval", src("lambada_openai"), "test")
        wg = parquet_rows(fetch(S["winogrande"]["val"], raw))
        evals["winogrande"] = [winogrande_item(d) for d in wg]
        put("winogrande", evals["winogrande"], "eval", src("winogrande"), "validation (winogrande_xl dev)")
        rng = random.Random(3)
        bl = []
        for p in BLIMP:
            rows = jsonl_rows(fetch(S["blimp"]["base"] + p + ".jsonl", raw))
            bl.extend(blimp_item(d) for d in rng.sample(rows, min(blimp_per, len(rows))))
        evals["blimp"] = bl
        put("blimp", bl, "eval", src("blimp"), f"{blimp_per} random pairs of each of the 67 paradigms (seed 3)")

        # training splits, decontaminated against every evaluation file
        dec = Decontaminator()
        for items in evals.values():
            dec.add(items)
        trains["hellaswag"] = [hellaswag_item(d) for d in parquet_rows(fetch(S["hellaswag"]["train"], raw))]
        for k in ("arc_easy", "arc_challenge"):
            trains[k] = [arc_item(d) for d in parquet_rows(fetch(S[k]["train"], raw))]
        pt = jsonl_rows(fetch(S["piqa"]["train"], raw))
        ptl = [int(x) for x in fetch(S["piqa"]["train_labels"], raw).decode().split()]
        trains["piqa"] = [piqa_item(d, lab) for d, lab in zip(pt, ptl)]
        trains["winogrande"] = [winogrande_item(d) for d in parquet_rows(fetch(S["winogrande"]["train"], raw))]
        for k, items in trains.items():
            keep, dropped = dec.clean(items)
            put(k, keep, "train", src(k), "train", dropped_overlap=dropped)
    mpath.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(f"  {mpath.relative_to(ROOT)}")


# the evaluation files of the standard configuration, in table order (bench/run.py)
EVAL_TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "lambada_openai", "blimp", "capitals",
              "facts", "arith_add", "arith_mul", "facts_big"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--custom", action="store_true", help="only the custom probes (no download)")
    ap.add_argument("--blimp-per", type=int, default=BLIMP_PER)
    a = ap.parse_args(argv)
    build(Path(a.out), a.custom, a.blimp_per)


if __name__ == "__main__":
    main()
