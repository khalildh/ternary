"""pile-v5: the data of the next fine-tune of the integer hybrid (reasoning, chat, dictionaries, tern code,
multilingual, replay) as one VLM data dir in the format of data/post-v4 (phase0/post_mix.py): train / valid .bin
(uint16 tokens) + .mask.bin (uint8, 1 = trained target) + .img.bin (int32 feature row per token, -1 none), the
feature store's links, tokenizer.json, meta.json (per-source token counts and licenses); and per-source valid dirs
data/pile-v5-val/<source>/ (as data/post-v4-val: valid.* with train.* linked to them) for per-source evaluation.

Every document ends with <|endoftext|>. Chat, instruction and reasoning items are in the chat template
(<|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|>; phase0/sft_data.py) with the loss on the assistant
turns only (chat_mask); rationales go inside <|think|> ... <|/think|> before the answer (phase0/cot_data.py).
Text sources (books, dictionaries, tern code, Wikipedia, ...) are fully trained. Token 8 (<|reserved_1|>, the
diffusion mask) never occurs; token 7 (<|reserved_0|>) only as the image placeholder of the image source.

Stages:

    fetch    download the raw data under data/raw-pile/ (Hugging Face parquet / json files, Webster's 1913 from
             Project Gutenberg, a streamed sample of kaikki.org's English Wiktionary, OPUS Tatoeba pairs)
    build    tokenize each source (a function with a token budget; its output cached in data/raw-pile/cache/, so
             reruns are cheap), shuffle all documents together, write data/pile-v5 and data/pile-v5-val, then
             data/pile-v5/READY (the total train tokens)

    uv run --with pyarrow --with huggingface_hub python -m phase0.pile_v5 fetch
    uv run --with pyarrow --with huggingface_hub python -m phase0.pile_v5 build [--only tinygsm,webster] [--force]

Python, not tern: Hugging Face downloads, parquet (pyarrow) and the tokenizers library.
"""

import argparse
import gzip
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw-pile"
HF = RAW / "hf"
CACHE = RAW / "cache"
TOKENIZER = DATA / "mix" / "tokenizer.json"
TB = Path.home() / ".cache/huggingface/hub/datasets--nampdn-ai--tiny-textbooks/snapshots/" \
    "1f88d0fe47109c17de0671cd8b8f2659f0a1c1ef/tiny-textbooks"
LANGS = dict(es="Spanish", fr="French", de="German", pt="Portuguese", it="Italian")
OPUS_TATOEBA = "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/{}.txt.zip"   # (HF tatoeba_mt is gated)

# (repo, file) pairs fetched from the Hugging Face hub into data/raw-pile/hf/<repo>/<file>
HF_FILES = [
    ("TinyGSM/TinyGSM", "data/train-00000-of-00017.parquet"),
    ("AI-MO/NuminaMath-CoT", "data/train-00000-of-00005.parquet"),
    ("AI-MO/NuminaMath-CoT", "data/test-00000-of-00001.parquet"),
    ("kaist-ai/CoT-Collection", "en/train/0000.parquet", "refs/convert/parquet"),
    ("Salesforce/cos_e", "v1.11/train-00000-of-00001.parquet"),
    ("Salesforce/cos_e", "v1.11/validation-00000-of-00001.parquet"),
    ("derek-thomas/ScienceQA", "data/train-00000-of-00001-1028f23e353fbe3e.parquet"),
    ("derek-thomas/ScienceQA", "data/validation-00000-of-00001-6c7328ff6c84284c.parquet"),
    ("tasksource/proofwriter", "data/train-00000-of-00002-6176cf3d78f48858.parquet"),
    ("tasksource/proofwriter", "data/validation-00000-of-00001-8f79b25dd5b0f2c3.parquet"),
    ("HuggingFaceTB/smol-smoltalk", "data/train-00000-of-00004.parquet"),
    ("HuggingFaceTB/smol-smoltalk", "data/test-00000-of-00001.parquet"),
    ("HuggingFaceTB/smoltalk", "data/everyday-conversations/train-00000-of-00001.parquet"),
    ("HuggingFaceTB/smoltalk", "data/everyday-conversations/test-00000-of-00001.parquet"),
    ("HuggingFaceTB/smoltalk", "data/smol-constraints/train-00000-of-00001.parquet"),
    ("HuggingFaceTB/smoltalk", "data/smol-constraints/test-00000-of-00001.parquet"),
    ("OpenAssistant/oasst1", "2023-04-12_oasst_ready.trees.jsonl.gz"),
    ("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.trees.jsonl.gz"),
    ("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl"),
    ("HuggingFaceH4/ultrachat_200k", "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"),
    ("HuggingFaceH4/ultrachat_200k", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"),
    *(("Helsinki-NLP/europarl", f"{'-'.join(sorted(['en', l]))}/train-00001-of-00002.parquet") for l in LANGS),
]
WIKI_SHARDS = dict(es="20231101.es/train-00010-of-00013.parquet", fr="20231101.fr/train-00016-of-00017.parquet",
                   de="20231101.de/train-00019-of-00020.parquet", pt="20231101.pt/train-00002-of-00006.parquet",
                   it="20231101.it/train-00009-of-00010.parquet")
HF_FILES += [("wikimedia/wikipedia", f) for f in WIKI_SHARDS.values()]
WEBSTER_URL = "https://www.gutenberg.org/cache/epub/29765/pg29765.txt"
KAIKKI_URL = "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl"
KAIKKI_KEEP = 0.12      # fraction of the streamed Wiktionary entries kept in data/raw-pile/kaikki-sample.jsonl


def hf(repo, fname):
    return HF / repo / fname


def fetch_hf():
    from huggingface_hub import hf_hub_download
    for repo, f, *rev in HF_FILES:
        if hf(repo, f).exists():
            continue
        t0 = time.time()
        print(f"  {repo}/{f} ...", end="", flush=True)
        try:
            hf_hub_download(repo, f, repo_type="dataset", local_dir=HF / repo, revision=(rev or [None])[0])
            print(f" {hf(repo, f).stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001 (a missing file: the source is substituted or skipped at build)
            print(f" FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)


def fetch_url(url, path):
    if path.exists():
        return
    print(f"  {url} ...", end="", flush=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    print(f" {path.stat().st_size / 1e6:.0f} MB", flush=True)


def fetch_kaikki():
    """Stream the English Wiktionary extract (3.3 GB of JSON lines) and keep a seeded random KAIKKI_KEEP of its
    English entries that have glosses, as compact lines {word, pos, senses: [[gloss, example?], ...]}."""
    out = RAW / "kaikki-sample.jsonl"
    if out.exists():
        return
    print(f"  {KAIKKI_URL} (streamed, sampled) ...", flush=True)
    r = random.Random(5)
    tmp, n, kept = out.with_suffix(".part"), 0, 0
    with urllib.request.urlopen(KAIKKI_URL) as f, open(tmp, "w") as w:
        for line in f:
            n += 1
            if n % 200000 == 0:
                print(f"    {n} entries read, {kept} kept", flush=True)
            if r.random() >= KAIKKI_KEEP:
                continue
            e = json.loads(line)
            if e.get("lang_code") != "en":
                continue
            senses = []
            for s in e.get("senses") or []:
                g = (s.get("glosses") or [None])[0]
                if not g or "form-of" in (s.get("tags") or []) or "alt-of" in s:
                    continue
                ex = next((x.get("text") for x in s.get("examples") or [] if x.get("text")), None)
                senses.append([g, ex])
            if senses:
                w.write(json.dumps(dict(word=e["word"], pos=e.get("pos"), senses=senses[:4])) + "\n")
                kept += 1
    os.replace(tmp, out)
    print(f"  kaikki: {n} entries read, {kept} kept", flush=True)


def fetch(a):
    RAW.mkdir(parents=True, exist_ok=True)
    fetch_url(WEBSTER_URL, RAW / "webster-29765.txt")
    for lang in LANGS:
        pair = "-".join(sorted(["en", lang]))
        fetch_url(OPUS_TATOEBA.format(pair), RAW / f"tatoeba-{pair}.zip")
    fetch_hf()
    fetch_kaikki()


# ---------------------------------------------------------------- tokenizing


THINK, UNTHINK = "<|think|>", "<|/think|>"
EOT_ID, SYSTEM, USER, ASSISTANT, END, MASK_ID, IMAGE_ID = 0, 1, 2, 3, 4, 8, 7
ROLE = dict(system=SYSTEM, user=USER, assistant=ASSISTANT)
SPECIAL_RE = re.compile(r"<\|(?:endoftext|system|user|assistant|end|think|/think|reserved_\d+)\|>")


def clean(t):
    """Text with any special-token spelling removed and Windows newlines normalized."""
    return SPECIAL_RE.sub(" ", t or "").replace("\r\n", "\n").strip()


def think(rationale, answer):
    """An assistant reply with its working in the think markers, in the format of phase0/cot_data.py."""
    return f"{THINK} {clean(rationale)} {UNTHINK} {clean(answer)}"


class Tok:
    def __init__(self, path=TOKENIZER):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(path))
        assert [self.t.token_to_id(s) for s in ("<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>",
                                                "<|end|>", "<|think|>", "<|/think|>", "<|reserved_0|>",
                                                "<|reserved_1|>")] == list(range(9))

    def batch(self, texts):
        return [e.ids for e in self.t.encode_batch(list(texts), add_special_tokens=False)]

    def docs(self, texts, chunk=1024):
        """Plain text documents: ids + <|endoftext|>, all trained."""
        out, texts = [], list(texts)
        for i in range(0, len(texts), chunk):
            for ids in self.batch(clean(t) for t in texts[i:i + chunk]):
                d = np.array(ids + [EOT_ID], np.uint16)
                out.append((d, np.ones(len(d), np.uint8)))
        return out

    def convs(self, convs):
        """Conversations [(role, text), ...] in the chat template; mask: the assistant turns (chat_mask). The text of
        an assistant turn may hold the think markers (think()); other turns are cleaned of special tokens."""
        from .sft_data import chat_mask
        flat = [t if r == "assistant" else clean(t) for c in convs for r, t in c]
        enc = iter(self.batch(flat))
        out = []
        for c in convs:
            ids = []
            for role, _ in c:
                ids += [ROLE[role]] + next(enc) + [END]
            d = np.array(ids + [EOT_ID], np.uint16)
            out.append((d, chat_mask(d)))
        return out


def fill(items, encode, n_train, n_valid, max_len=None, chunk=512):
    """Encode items (texts or conversations, in random order) in chunks: the first ~n_valid tokens of documents to
    valid, the next ~n_train to train. Documents longer than max_len tokens are dropped."""
    tr, va, nt, nv, buf = [], [], 0, 0, []

    def flush():
        nonlocal nt, nv
        for d in encode(buf):
            if max_len and len(d[0]) > max_len:
                continue
            if nv < n_valid:
                va.append(d)
                nv += len(d[0])
            elif nt < n_train:
                tr.append(d)
                nt += len(d[0])
        buf.clear()

    for it in items:
        if it is None:
            continue
        buf.append(it)
        if len(buf) >= chunk:
            flush()
            if nt >= n_train and nv >= n_valid:
                break
    if buf:
        flush()
    return tr, va


def parquet_rows(path, columns, p=1.0, seed=0, batch=1024):
    """The rows of a parquet file as dicts (streamed by batches), each kept with probability p."""
    import pyarrow.parquet as pq
    r = random.Random(seed)
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch, columns=columns):
        for row in b.to_pylist():
            if p >= 1 or r.random() < p:
                yield row


def shuffled(items, seed):
    items = list(items)
    random.Random(seed).shuffle(items)
    return items


# ---------------------------------------------------------------- sources

SOURCES = {}


def source(name, group, budget, license, note=""):
    """Register a source: fn(tok, n_train, n_valid) -> (train docs, valid docs), docs (ids, mask[, rows])."""
    def reg(fn):
        SOURCES[name] = dict(fn=fn, group=group, budget=budget, license=license, note=note)
        return fn
    return reg


# ---- reasoning

def _run_one(code):
    """Run a TinyGSM solution (a generated `def simple_math_problem()`) with a 2 s alarm; its result or None."""
    import signal

    def stop(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(2)
    import io
    import sys
    sys.stdout = io.StringIO()          # (some solutions print)
    try:
        env = {}
        exec(code, env)  # noqa: S102 (generated arithmetic; run in a separate worker process)
        f = next(v for k, v in env.items() if callable(v) and k.startswith("simple_math"))
        return f()
    except BaseException:  # noqa: BLE001
        return None
    finally:
        signal.alarm(0)
        sys.stdout = sys.__stdout__


def number_text(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    if isinstance(x, float):
        if x != x or abs(x) > 1e15:
            return None
        if x.is_integer():
            return str(int(x))
        return f"{round(x, 2):.2f}".rstrip("0").rstrip(".")
    return str(x)


DOCSTRING = re.compile(r'\n\s*("""|\'\'\')(.*?)\1', re.S)


@source("tinygsm", "reasoning", 4_000_000, "MIT (TinyGSM/TinyGSM)",
        "grade-school math word problems with Python solutions (GPT-3.5 generated): the program (docstring removed) "
        "inside think, the answer after it from running the program")
def src_tinygsm(tok, n, nv):
    from multiprocessing import get_context
    rows = parquet_rows(hf("TinyGSM/TinyGSM", "data/train-00000-of-00017.parquet"), ["question", "code"], 0.06, 1)

    def items():
        with get_context("spawn").Pool(1, maxtasksperchild=2000) as pool:
            while True:
                chunk = [r for _, r in zip(range(512), rows)]
                if not chunk:
                    return
                codes = [DOCSTRING.sub("", r["code"], count=1).strip() for r in chunk]
                for r, c, res in zip(chunk, codes, pool.map(_run_one, codes, chunksize=32)):
                    a = number_text(res)
                    if a is not None:
                        yield [("user", r["question"]), ("assistant", think(c, f"The answer is {a}."))]
    return fill(items(), tok.convs, n, nv, max_len=1500)


BOXED = re.compile(r"\\boxed\{")


def boxed(s):
    """The content of the last \\boxed{...} of a solution (balanced braces), or None."""
    m = list(BOXED.finditer(s))
    if not m:
        return None
    i, depth = m[-1].end(), 1
    for j in range(i, len(s)):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i:j]
    return None


@source("numina", "reasoning", 1_500_000, "Apache-2.0 (AI-MO/NuminaMath-CoT)",
        "competition / textbook math with chain-of-thought solutions, the easier subsets (gsm8k, orca_math, math, "
        "synthetic_math) and solutions under 1600 characters: the solution inside think, the boxed answer after")
def src_numina(tok, n, nv):
    keep = {"gsm8k", "orca_math", "math", "synthetic_math"}

    def items(path, p):
        for r in parquet_rows(path, ["source", "problem", "solution"], p, 2):
            b = boxed(r["solution"]) if r["source"] in keep and len(r["solution"]) < 1600 else None
            if b:
                yield [("user", r["problem"]), ("assistant", think(r["solution"], f"The answer is ${b}$."))]
    va, _ = fill(items(hf("AI-MO/NuminaMath-CoT", "data/test-00000-of-00001.parquet"), 1.0), tok.convs, nv, 0)
    tr, _ = fill(items(hf("AI-MO/NuminaMath-CoT", "data/train-00000-of-00005.parquet"), 0.5), tok.convs, n, 0,
                 max_len=1500)
    return tr, va


@source("cot_collection", "reasoning", 3_000_000, "CC-BY-4.0 (kaist-ai/CoT-Collection)",
        "1.84M rationales over 1060 FLAN tasks: the rationale inside think, the target after")
def src_cot_collection(tok, n, nv):
    def items():
        for r in parquet_rows(hf("kaist-ai/CoT-Collection", "en/train/0000.parquet"), ["source", "target", "rationale"],
                              0.08, 3):
            if r["rationale"] and r["target"]:
                yield [("user", r["source"]), ("assistant", think(r["rationale"], r["target"]))]
    return fill(items(), tok.convs, n, nv, max_len=1500)


def choices_text(choices):
    return "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))


def as_list(x):
    if isinstance(x, str):
        import ast
        return list(ast.literal_eval(x))
    return list(x)


@source("cos_e", "reasoning", 500_000, "BSD-3-Clause (Salesforce/cos_e, CommonsenseQA explanations)",
        "CommonsenseQA questions with human explanations (v1.11): the explanation inside think, the choice after")
def src_cos_e(tok, n, nv):
    def items(path):
        for r in parquet_rows(path, ["question", "choices", "answer", "abstractive_explanation"]):
            ch = as_list(r["choices"])
            if r["answer"] not in ch or not r["abstractive_explanation"]:
                continue
            q = f"{r['question']}\n{choices_text(ch)}"
            a = f"The answer is {chr(65 + ch.index(r['answer']))}. {r['answer']}."
            yield [("user", q), ("assistant", think(r["abstractive_explanation"], a))]
    va, _ = fill(items(hf("Salesforce/cos_e", "v1.11/validation-00000-of-00001.parquet")), tok.convs, nv, 0)
    tr, _ = fill(shuffled(items(hf("Salesforce/cos_e", "v1.11/train-00000-of-00001.parquet")), 4), tok.convs, n, 0)
    return tr, va


@source("scienceqa", "reasoning", 500_000,
        "CC-BY-NC-SA-4.0 (ScienceQA upstream; the HF copy derek-thomas/ScienceQA says CC-BY-SA-4.0): non-commercial",
        "grade-school science multiple choice, text-only items (no image): context, lecture (sometimes) and solution "
        "inside think, the choice after")
def src_scienceqa(tok, n, nv):
    def items(path, seed):
        r0 = random.Random(seed)
        for r in parquet_rows(path, ["image", "question", "choices", "answer", "hint", "lecture", "solution"],
                              batch=128):
            if r["image"] is not None or not r["solution"]:
                continue
            ch, k = as_list(r["choices"]), int(r["answer"])
            q = (f"Context: {r['hint']}\n" if r["hint"] else "") + f"{r['question']}\n{choices_text(ch)}"
            why = (r["lecture"] + "\n" if r["lecture"] and r0.random() < 0.3 else "") + r["solution"]
            yield [("user", q), ("assistant", think(why, f"The answer is {chr(65 + k)}. {ch[k]}."))]
    va, _ = fill(items(hf("derek-thomas/ScienceQA", "data/validation-00000-of-00001-6c7328ff6c84284c.parquet"), 5),
                 tok.convs, nv, 0)
    tr, _ = fill(shuffled(items(hf("derek-thomas/ScienceQA", "data/train-00000-of-00001-1028f23e353fbe3e.parquet"),
                                6), 7), tok.convs, n, 0, max_len=1500)
    return tr, va


PW_TOK = re.compile(r"\(|\)|->|OR|triple\d+|rule\d+|\S+")


def pw_parse(s):
    """The alternatives of a ProofWriter proof string '[(alt OR alt ...)]': alt = ('fact', N) |
    ('rule', N, [premise alts]). None if the string has anything else (negation as failure, ...)."""
    toks = PW_TOK.findall(s.strip()[1:-1])
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else ""

    def eat(t=None):
        nonlocal pos
        x = toks[pos]
        if t is not None and x != t:
            raise ValueError(x)
        pos += 1
        return x

    def alt():
        if peek().startswith("triple"):
            return ("fact", int(eat()[6:]))
        eat("(")
        eat("(")
        prem = []
        while peek() != ")":
            prem.append(alt())
        eat(")")
        eat("->")
        r = eat()
        if not r.startswith("rule"):
            raise ValueError(r)
        eat(")")
        return ("rule", int(r[4:]), prem)

    try:
        eat("(")
        alts = [alt()]
        while peek() == "OR":
            eat()
            alts.append(alt())
        eat(")")
        return alts if pos == len(toks) else None
    except (ValueError, IndexError):
        return None


def pw_key(a):
    return ("f", a[1]) if a[0] == "fact" else ("r", a[1], tuple(pw_key(p) for p in a[2]))


def pw_size(a):
    return 1 if a[0] == "fact" else 1 + sum(pw_size(p) for p in a[2])


def pw_steps(fact, alt, facts, rules, concl, out, seen):
    """Proof steps (text lines) deriving `fact` by `alt`, premises first."""
    if alt[0] == "fact":
        if fact not in seen:
            out.append(f"Fact: {facts[alt[1] - 1]}")
            seen.add(fact)
        return
    for p in alt[2]:
        pf = facts[p[1] - 1] if p[0] == "fact" else concl[pw_key(p)]
        pw_steps(pf, p, facts, rules, concl, out, seen)
    if fact not in seen:
        out.append(f"Rule: {rules[alt[1] - 1]} So {fact[0].lower() + fact[1:]}")
        seen.add(fact)


def pw_negate(q):
    """('Bob is red.', True) for 'Bob is not red.' (ProofWriter's negated question forms); (q, False) otherwise."""
    for a, b in ((" is not ", " is "), (" does not ", " "), (" are not ", " are ")):
        if a in q:
            pos = q.replace(a, b, 1)
            if b == " ":                                    # 'The cat does not like X.' -> 'The cat likes X.'
                w = pos.split(" ")
                i = len(q.split(" does not ")[0].split(" "))
                w[i] = w[i] + ("es" if w[i].endswith(("s", "sh", "ch")) else "s")
                pos = " ".join(w)
            return pos, True
    return q, False


def proofwriter_item(r):
    if "NatLang" in r["config"] or not r["NFact"]:
        return None
    sents = [s.strip() + "." for s in r["theory"].split(".") if s.strip()]
    nf, nr = int(r["NFact"]), int(r["NRule"])
    if len(sents) != nf + nr:
        return None
    facts, rules = sents[:nf], sents[nf:]
    proved, concl = {}, {}
    for m in re.finditer(r"([^\]\[@]+?)\[(\(.*?\))\]", re.sub(r"@\d+:", "", r["allProofs"])):
        f, alts = m.group(1).strip(), pw_parse("[" + m.group(2) + "]")
        if alts is None:
            return None
        proved[f] = alts
        for a in alts:
            concl[pw_key(a)] = f
    q, ans = r["question"], r["answer"]
    target, neg = pw_negate(q)
    lines = []
    if ans in ("True", "False") and target in proved and (ans == "True") != neg:
        try:
            pw_steps(target, min(proved[target], key=pw_size), facts, rules, concl, lines, set())
        except (KeyError, IndexError):
            return None
        lines.append(f"So \"{target}\" is true" + (f", and \"{q}\" is false." if neg else "."))
    elif ans == "Unknown":
        lines.append(f"Neither \"{target}\" nor its negation follows from the facts and rules.")
    else:
        return None
    user = f"{r['theory']}\n\nBased only on the statements above, is the following true, false, or unknown? {q}"
    return [("user", user), ("assistant", think("\n".join(lines), f"{ans}."))]


@source("proofwriter", "reasoning", 1_500_000, "CC-BY-4.0 (AllenAI ProofWriter; the HF copy tasksource/proofwriter)",
        "deductive reasoning over facts and rules (open-world, no negation, depths 0-5 mixed, depth 0 downsampled): "
        "the proof steps inside think, True / False / Unknown after")
def src_proofwriter(tok, n, nv):
    def items(path, seed):
        r0 = random.Random(seed)
        for r in parquet_rows(path, ["id", "config", "NFact", "NRule", "theory", "question", "answer", "QDep",
                                     "allProofs"]):
            if "OWA" not in r["id"] or (int(r["QDep"] or 0) == 0 and r0.random() > 0.25):
                continue
            yield proofwriter_item(r)
    va, _ = fill(shuffled(items(hf("tasksource/proofwriter", "data/validation-00000-of-00001-8f79b25dd5b0f2c3.parquet"),
                                8), 9), tok.convs, nv, 0)
    tr, _ = fill(shuffled(items(hf("tasksource/proofwriter", "data/train-00000-of-00002-6176cf3d78f48858.parquet"),
                                10), 11), tok.convs, n, 0, max_len=1500)
    return tr, va


# ---- chat

def msgs_conv(msgs):
    """[{role, content}, ...] as [(role, text), ...]; None without a user and an assistant turn."""
    c = [(m["role"], m["content"]) for m in msgs or [] if m.get("role") in ROLE and clean(m.get("content"))]
    return c if {"user", "assistant"} <= {r for r, _ in c} else None


def parquet_convs(path, p=1.0, seed=0):
    for r in parquet_rows(path, ["messages"], p, seed):
        yield msgs_conv(r["messages"])


@source("smol_smoltalk", "chat", 6_000_000, "Apache-2.0 (HuggingFaceTB/smol-smoltalk)",
        "SmolTalk filtered for small models (multi-turn chat, rewriting, summarizing, math, code); "
        "conversations up to 1500 tokens")
def src_smol_smoltalk(tok, n, nv):
    va, _ = fill(parquet_convs(hf("HuggingFaceTB/smol-smoltalk", "data/test-00000-of-00001.parquet")), tok.convs,
                 nv, 0, max_len=1500)
    tr, _ = fill(parquet_convs(hf("HuggingFaceTB/smol-smoltalk", "data/train-00000-of-00004.parquet"), 0.5, 12),
                 tok.convs, n, 0, max_len=1500)
    return tr, va


@source("smoltalk_everyday", "chat", 2_000_000, "Apache-2.0 (HuggingFaceTB/smoltalk)",
        "SmolTalk everyday-conversations (all of it) and smol-constraints (instruction following with format "
        "constraints), system prompts kept; conversations up to 1500 tokens")
def src_smoltalk_everyday(tok, n, nv):
    base = "HuggingFaceTB/smoltalk"

    def both(split, seed):
        a = list(parquet_convs(hf(base, f"data/everyday-conversations/{split}-00000-of-00001.parquet")))
        b = list(parquet_convs(hf(base, f"data/smol-constraints/{split}-00000-of-00001.parquet"),
                               1.0 if split == "test" else 0.6, seed))
        return a + shuffled(b, seed)          # every everyday conversation first, then constraints to the budget
    va, _ = fill(shuffled(both("test", 13), 14), tok.convs, nv, 0, max_len=1500)
    tr, _ = fill(both("train", 15), tok.convs, n, 0, max_len=1500)
    return tr, va


def oasst_paths(tree, langs):
    """The best-ranked conversation path of an OpenAssistant message tree: from the prompt, the rank-0 (else the
    first) reply at each level, ending with an assistant turn."""
    node, turns = tree["prompt"], []
    if node.get("lang") not in langs:
        return None
    while node is not None:
        turns.append(("user" if node["role"] == "prompter" else "assistant", node["text"]))
        reps = [r for r in node.get("replies") or [] if not r.get("deleted")]
        if not reps:
            break
        node = min(reps, key=lambda r: (r.get("rank") is None, r.get("rank") or 0))
    while turns and turns[-1][0] != "assistant":
        turns.pop()
    return turns if len(turns) >= 2 else None


@source("oasst", "chat", 1_500_000, "Apache-2.0 (OpenAssistant/oasst2, which contains oasst1)",
        "OpenAssistant conversation trees (oasst2 ready trees: it includes all of oasst1), the best-ranked reply "
        "path of each, English and es / fr / de / pt / it; up to 1500 tokens")
def src_oasst(tok, n, nv):
    langs = {"en", *LANGS}
    with gzip.open(hf("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.trees.jsonl.gz"), "rt") as f:
        convs = [c for c in (oasst_paths(json.loads(line), langs) for line in f) if c]
    return fill(shuffled(convs, 16), tok.convs, n, nv, max_len=1500)


@source("dolly", "chat", 500_000, "CC-BY-SA-3.0 (databricks/databricks-dolly-15k)",
        "human-written instructions (brainstorming, QA, summarization, extraction, ...) with their context")
def src_dolly(tok, n, nv):
    def items():
        with open(hf("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                q = r["instruction"] + (f"\n\n{r['context']}" if r.get("context") else "")
                yield [("user", q), ("assistant", r["response"])]
    return fill(shuffled(items(), 17), tok.convs, n, nv, max_len=1500)


@source("ultrachat", "chat", 2_500_000, "MIT (HuggingFaceH4/ultrachat_200k)",
        "UltraChat 200k (multi-turn ChatGPT dialogues), filtered to conversations up to 1500 tokens")
def src_ultrachat(tok, n, nv):
    base = "HuggingFaceH4/ultrachat_200k"
    va, _ = fill(parquet_convs(hf(base, "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"), 0.2, 18),
                 tok.convs, nv, 0, max_len=1500)
    tr, _ = fill(parquet_convs(hf(base, "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"), 0.5, 19),
                 tok.convs, n, 0, max_len=1500)
    return tr, va


# ---- dictionaries

def norm_word(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def webster_entries():
    """The entries of Webster's Unabridged Dictionary (1913; Project Gutenberg #29765) in their original wording:
    the Gutenberg header / footer stripped, the text split before each headword line (an upper-case line naming the
    word the next line spells out)."""
    lines = (RAW / "webster-29765.txt").read_text(encoding="utf-8-sig").replace("\r\n", "\n").split("\n")
    a = next(i for i, l in enumerate(lines) if l.startswith("*** START OF")) + 1
    b = next(i for i, l in enumerate(lines) if l.startswith("*** END OF"))
    lines = lines[a:b]
    starts = []
    for i in range(len(lines) - 1):
        h = lines[i].strip()
        if h and h == h.upper() and re.search(r"[A-Z]", h) and lines[i + 1].strip():
            w = norm_word(h.split(";")[0].split(",")[0])
            if w and norm_word(lines[i + 1].split(",")[0].split(" ")[0])[:3] == w[:3] and (i == 0 or not lines[i - 1].strip()):
                starts.append(i)
    starts.append(len(lines))
    head = "\n".join(lines[:starts[0]]).strip()          # (the front matter before the first entry, if any)
    out = [head] if head else []
    for s, e in zip(starts[:-1], starts[1:]):
        out.append("\n".join(lines[s:e]).strip())
    return out


def pack(texts, target_chars, sep="\n\n"):
    """Texts joined (sep) into documents of about target_chars characters (a text is never split)."""
    out, cur, n = [], [], 0
    for t in texts:
        cur.append(t)
        n += len(t) + len(sep)
        if n >= target_chars:
            out.append(sep.join(cur))
            cur, n = [], 0
    if cur:
        out.append(sep.join(cur))
    return out


@source("webster", "dictionaries", 12_000_000, "Public domain (Project Gutenberg #29765; Gutenberg header/footer "
        "removed)", "Webster's Revised Unabridged Dictionary (1913), the whole book: every entry in its original "
        "wording, entries shuffled and packed into ~6000-character documents (an entry is never split). Valid: "
        "a random sample of the same entries (the whole book is in train)")
def src_webster(tok, n, nv):
    ents = shuffled(webster_entries(), 20)
    docs = tok.docs(pack(ents, 6000))
    va = tok.docs(pack(shuffled(ents, 21)[:400], 6000))
    while sum(len(d[0]) for d in va) > nv and len(va) > 1:
        va.pop()
    return docs, va                                        # (every entry: the budget is not applied)


def kaikki_entries():
    with open(RAW / "kaikki-sample.jsonl") as f:
        for line in f:
            yield json.loads(line)


NOT_A_DEFINITION = re.compile(r"(Alternative|Obsolete|Archaic|Dated|Nonstandard|Eye dialect|Rare) (spelling|form|"
                              r"letter-case form|typography)|Misspelling|Pronunciation spelling", re.I)


def wiktionary_text(e):
    """'word (pos): definition. Example: ...' with the senses numbered."""
    pos = e.get("pos") or "word"
    senses = [(g, ex if ex and len(ex) <= 300 else None) for g, ex in e["senses"] if not NOT_A_DEFINITION.match(g)]
    if not senses:
        return None
    parts = []
    for i, (g, ex) in enumerate(senses):
        g = g.strip().rstrip(".") + "."
        s = (f"{i + 1}. " if len(senses) > 1 else "") + g + (f" Example: {ex.strip()}" if ex else "")
        parts.append(s)
    return f"{e['word']} ({pos}): " + " ".join(parts)


@source("wiktionary", "dictionaries", 2_000_000, "CC-BY-SA-4.0 / GFDL (English Wiktionary via kaikki.org)",
        "English Wiktionary definitions (a random sample of kaikki.org's extract; no form-of senses), as "
        "'word (pos): definition. Example: ...', ~30 random entries per document")
def src_wiktionary(tok, n, nv):
    ents = shuffled((t for e in kaikki_entries() if (t := wiktionary_text(e))), 22)
    return fill(pack(ents, 3000, "\n"), tok.docs, n, nv)


def webster_definition(entry):
    """(word, the first definition) of a Webster entry, or None."""
    lines = entry.split("\n")
    m = re.search(r"Defn: (.*?)(?:\n\n|$)", entry, re.S)
    if len(lines) < 2 or not m:
        return None
    word = re.sub(r"[\"`*]", "", lines[1].split(",")[0].split(" Etym")[0]).strip()
    d = " ".join(m.group(1).split())
    return (word, d) if word and 20 <= len(d) <= 600 else None


ASK = ("What does \"{}\" mean?", "What is the meaning of the word \"{}\"?", "Define \"{}\".", "What does {} mean?",
       "Can you tell me what \"{}\" means?", "Give the definition of \"{}\".")


@source("define_chat", "dictionaries", 500_000, "Public domain (Webster's 1913) and CC-BY-SA-4.0 (Wiktionary)",
        "'What does X mean?' -> the definition, half from Webster's 1913 (the first Defn, original wording), half "
        "from the Wiktionary sample")
def src_define_chat(tok, n, nv):
    r = random.Random(23)
    web = [d for d in map(webster_definition, shuffled(webster_entries(), 24)[:20000]) if d]
    wik = [(e["word"], t) for _, e in zip(range(20000), kaikki_entries()) if (t := wiktionary_text(e))]
    items = []
    for i in range(max(len(web), len(wik))):
        for lst, src in ((web, "w"), (wik, "k")):
            if i < len(lst):
                w, d = lst[i]
                a = d if src == "k" else f"{w}: {d}"
                items.append([("user", r.choice(ASK).format(w)), ("assistant", a)])
    return fill(items, tok.convs, n, nv)


# ---- code execution traces

def _vars_print(lang, names):
    args = ", ".join(f'"{"" if i == 0 else ", "}{v} =", {v}' for i, v in enumerate(names))
    return f'print("@@", {args})'


def program(r, lang):
    """A small random program in Python or tern, with `#TRACE v w` lines where the traced version prints the named
    variables. Returns the source with the markers (instrument() makes the shown and the traced versions)."""
    py = lang == "python"
    A, B, C, D, K, M = (r.randint(0, 9), r.randint(1, 5), r.randint(2, 7), r.randint(1, 9), r.randint(2, 5),
                        r.randint(7, 31))
    N = r.randint(4, 9)
    v = r.choice(("total", "acc", "s", "result", "count", "value"))
    kind = r.randrange(9 if py else 8)
    if kind == 0:
        if py:
            return (f"def f(n):\n    {v} = {A}\n    for i in range({B}, n):\n        if i % {K} == 0:\n"
                    f"            {v} = {v} + i * {C}\n        else:\n            {v} = {v} - {D}\n"
                    f"        #TRACE i {v}\n    return {v}\n\nprint(f({B + N}))\n")
        return (f"fn f(n) {{\n    let {v} = {A}\n    for i in {B}..n {{\n        if i % {K} == 0 {{\n"
                f"            {v} = {v} + i * {C}\n        }} else {{\n            {v} = {v} - {D}\n        }}\n"
                f"        #TRACE i {v}\n    }}\n    return {v}\n}}\n\nprint(f({B + N}))\n")
    if kind == 1:
        n0 = r.randint(100, 99999)
        if py:
            return (f"n = {n0}\n{v} = 0\nwhile n > 0:\n    {v} = {v} + n % 10\n    n = n // 10\n    #TRACE n {v}\n"
                    f"print({v})\n")
        return f"let n = {n0}\nlet {v} = 0\nwhile n > 0 {{\n    {v} = {v} + n % 10\n    n = n / 10\n    #TRACE n {v}\n}}\nprint({v})\n"
    if kind == 2:
        op = r.choice(("a + b", "a + 2 * b", "b - a", "a * 2 + b"))
        if py:
            return (f"a = {A}\nb = {B}\nfor i in range({N}):\n    t = {op}\n    a = b\n    b = t\n    #TRACE i a b\n"
                    f"print(a, b)\n")
        return (f"let a = {A}\nlet b = {B}\nfor i in 0..{N} {{\n    let t = {op}\n    a = b\n    b = t\n    #TRACE i a b\n}}\n"
                f"print(a, b)\n")
    if kind == 3:
        if py:
            return (f"xs = []\nfor i in range({N}):\n    xs.append((i * {C} + {A}) % {M})\n    #TRACE i xs\n"
                    f"print(xs, sum(xs))\n")
        return (f"let xs = []\nfor i in 0..{N} {{\n    push(xs, (i * {C} + {A}) % {M})\n    #TRACE i xs\n}}\n"
                f"print(xs, sum(xs))\n")
    if kind == 4:
        a, b = r.randint(10, 400), r.randint(5, 200)
        if py:
            return f"a = {a}\nb = {b}\nwhile b != 0:\n    t = a % b\n    a = b\n    b = t\n    #TRACE a b\nprint(a)\n"
        return f"let a = {a}\nlet b = {b}\nwhile b != 0 {{\n    let t = a % b\n    a = b\n    b = t\n    #TRACE a b\n}}\nprint(a)\n"
    if kind == 5:
        xs = [r.randint(-20, 60) for _ in range(N)]
        cmp = r.choice((">", "<"))
        if py:
            return (f"xs = {xs}\nbest = xs[0]\nn = 0\nfor x in xs:\n    if x {cmp} best:\n        best = x\n"
                    f"        n = n + 1\n    #TRACE x best n\nprint(best, n)\n")
        return (f"let xs = {xs}\nlet best = xs[0]\nlet n = 0\nfor x in xs {{\n    if x {cmp} best {{\n        best = x\n"
                f"        n = n + 1\n    }}\n    #TRACE x best n\n}}\nprint(best, n)\n")
    if kind == 6:
        if py:
            return (f"def g(x):\n    return x * {C} + {D}\n\n{v} = {A}\nfor i in range({N}):\n    {v} = g({v}) % {M}\n"
                    f"    #TRACE i {v}\nprint({v})\n")
        return (f"fn g(x) {{\n    return x * {C} + {D}\n}}\n\nlet {v} = {A}\nfor i in 0..{N} {{\n    {v} = g({v}) % {M}\n"
                f"    #TRACE i {v}\n}}\nprint({v})\n")
    if kind == 7:
        n0 = r.choice([k for k in range(3, 60) if collatz_len(k) <= 20])
        if py:
            return (f"n = {n0}\nsteps = 0\nwhile n != 1:\n    if n % 2 == 0:\n        n = n // 2\n    else:\n"
                    f"        n = 3 * n + 1\n    steps = steps + 1\n    #TRACE n steps\nprint(steps)\n")
        return (f"let n = {n0}\nlet steps = 0\nwhile n != 1 {{\n    if n % 2 == 0 {{\n        n = n / 2\n    }} else {{\n"
                f"        n = 3 * n + 1\n    }}\n    steps = steps + 1\n    #TRACE n steps\n}}\nprint(steps)\n")
    word = r.choice(("banana", "ternary", "balanced", "program", "education", "sequence", "algorithm", "notebook"))
    return (f"word = \"{word}\"\nout = \"\"\nvowels = 0\nfor ch in word:\n    if ch in \"aeiou\":\n        vowels += 1\n"
            f"        out = out + ch.upper()\n    else:\n        out = ch + out\n    #TRACE ch out vowels\n"
            f"print(out, vowels)\n")


def collatz_len(n):
    k = 0
    while n != 1:
        n, k = (n // 2 if n % 2 == 0 else 3 * n + 1), k + 1
    return k


TRACE_RE = re.compile(r"^([ \t]*)#TRACE (.*)$", re.M)


def instrument(src, lang):
    """(the shown program, the traced program printing '@@ v = ..' lines)."""
    shown = re.sub(r"^[ \t]*#TRACE .*\n", "", src, flags=re.M)
    traced = TRACE_RE.sub(lambda m: m.group(1) + _vars_print(lang, m.group(2).split()), src)
    return shown, traced


def run_python(src):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, {})  # noqa: S102 (programs generated above)
    return buf.getvalue()


def run_tern(src):
    """Run a program with the tern interpreter (the reference semantics), its output."""
    import contextlib
    import io

    from tern.interp import Interpreter
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        Interpreter().run(src)
    return buf.getvalue()


ASK_TRACE = ("What does this {} program print? Trace it step by step.", "Run this {} code in your head and give its output.",
             "Trace the execution of this {} program and tell me what it prints.", "What is the output of this {} program?")


def trace_items(lang, n_items, seed):
    r = random.Random(seed)
    name = "Python" if lang == "python" else "tern"
    k = 0
    while k < n_items:
        shown, traced = instrument(program(r, lang), lang)
        try:
            out = (run_python if lang == "python" else run_tern)(traced)
        except Exception:  # noqa: BLE001 (a program that fails is skipped)
            continue
        lines = out.rstrip("\n").split("\n")
        trace = [l[3:] for l in lines if l.startswith("@@ ")]
        res = [l for l in lines if not l.startswith("@@ ")]
        if not trace or len(trace) > 24 or not res:
            continue
        steps = "\n".join(f"step {i + 1}: {t}" for i, t in enumerate(trace))
        q = r.choice(ASK_TRACE).format(name) + f"\n\n```{lang}\n{shown}```"
        a = "It prints:\n" + "\n".join(res)
        k += 1
        yield [("user", q), ("assistant", think(steps, a))]


@source("trace_python", "reasoning", 500_000, "generated (this repository)",
        "synthetic Python programs (loops, digit sums, recurrences, lists, gcd, max, function iteration, Collatz, "
        "strings): the step-by-step variable trace (from running an instrumented copy) inside think, the output after")
def src_trace_python(tok, n, nv):
    return fill(trace_items("python", 10 ** 7, 25), tok.convs, n, nv)


@source("trace_tern", "reasoning", 500_000, "generated (this repository)",
        "the same kinds of programs in tern (balanced % and rounding /: tern's semantics), traced by running an "
        "instrumented copy with the tern interpreter (exact by construction): the trace inside think, the output after")
def src_trace_tern(tok, n, nv):
    return fill(trace_items("tern", 10 ** 7, 26), tok.convs, n, nv)


@source("arith_spell", "reasoning", 1_000_000, "generated (phase0/cot_data.py)",
        "phase0/cot_data.py arithmetic and word problems, the spelled variant: the trace first spells each operand's "
        "digits, ends with a check step and the result's digits re-spelled before the answer")
def src_arith_spell(tok, n, nv):
    from . import cot_data as CD

    def items(seed):
        for _, q, t, ans in CD.problems(10 ** 7, seed, spell=True):
            yield CD.conversation(q, t, ans)
    va, _ = fill(items(27 + 10 ** 6), tok.convs, nv, 0)
    tr, _ = fill(items(27), tok.convs, n, 0)
    return tr, va


# ---- tern code

def repo_tern_files():
    import subprocess
    out = subprocess.run(["git", "ls-files", "*.tern"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return sorted(out.split()) + ["docs/LANGUAGE.md"]


def held_out(path, frac=0.1):
    """A stable ~frac of the repository's files (by a hash of the path) held out for valid."""
    import hashlib
    return int(hashlib.sha1(path.encode()).hexdigest()[:8], 16) < frac * 2 ** 32


def file_text(path):
    t = (ROOT / path).read_text(encoding="utf-8", errors="replace")
    return t if path.endswith(".md") else f"# {path}\n{t}"


@source("tern_code", "tern", 2_600_000, "this repository's own code and docs",
        "the repository's *.tern files (git ls-files) and docs/LANGUAGE.md, each a document headed by its path, "
        "twice (two shuffled passes); ~10 % of the files (a hash of the path) held out for valid")
def src_tern_code(tok, n, nv):
    files = repo_tern_files()
    tr_files = [f for f in files if not held_out(f) or f == "docs/LANGUAGE.md"]
    va = tok.docs(file_text(f) for f in files if held_out(f) and f != "docs/LANGUAGE.md")
    r = random.Random(28)
    while sum(len(d[0]) for d in va) > nv and len(va) > 1:
        va.pop(r.randrange(len(va)))
    once = tok.docs(file_text(f) for f in tr_files)
    tr = shuffled(once, 29)
    for d in shuffled(once, 30):                          # the second pass, to the budget
        if sum(len(x[0]) for x in tr) >= n:
            break
        tr.append(d)
    return tr, va


# (Python spec, its tern counterparts) of the repository: function pairs with the same name
PAIRS = [
    ("tern/intref.py", ["examples/forward_int_tensor.tern", "examples/int_gpu.tern"]),
    ("tern/intref_hybrid.py", ["examples/hybrid_int_model.tern", "examples/int_tensor.tern"]),
    ("tern/intref_bwd.py", ["examples/hybrid_int_model.tern", "examples/int_tensor.tern", "examples/int_gpu.tern"]),
    ("tern/intref_train.py", ["examples/hybrid_int_model.tern", "examples/int_tensor.tern"]),
    ("tern/intref_trainstep.py", ["examples/hybrid_int_model.tern", "examples/int_tensor_trainer.tern"]),
    ("tern/intref_update.py", ["examples/trit_update.tern", "examples/int_gpu.tern"]),
    ("tern/intref_params.py", ["examples/int_params.tern", "examples/int_gpu.tern"]),
    ("tern/intref_signsgd.py", ["examples/int_tensor.tern"]),
    ("tern/intref_hybrid_decode.py", ["examples/hybrid_int_decode.tern", "examples/hybrid_int_model.tern"]),
    ("evo/boost.py", ["examples/evo_boost.tern"]),
    ("evo/boost_deep.py", ["examples/evo_boost_deep.tern"]),
    ("evo/int_rl.py", ["examples/evo_rl_hybrid.tern"]),
    ("evo/int_es.py", ["examples/evo_trit_es.tern"]),
    ("sam/intref.py", ["examples/sam_int.tern"]),
    ("sam/ref.py", ["examples/sam.tern"]),
    ("ebm/ref.py", ["tern/std/energy.tern"]),
]
SKIP_NAMES = {"main", "save", "load", "load_params", "init_model"}


def tern_functions(src):
    """{name: source} of the functions of a tern file (a `fn` line through the `}` at its indentation)."""
    lines, out = src.split("\n"), {}
    for i, l in enumerate(lines):
        m = re.match(r"^(\s*)fn (\w+)\(", l)
        if not m:
            continue
        ind = m.group(1)
        for j in range(i, min(len(lines), i + 80)):
            if lines[j].startswith(ind + "}") and not lines[j].startswith(ind + "} else"):
                out.setdefault(m.group(2), "\n".join(x[len(ind):] for x in lines[i:j + 1]))
                break
    return out


def py_functions(src):
    import ast
    tree, lines, out = ast.parse(src), src.split("\n"), {}
    for nd in tree.body:
        if isinstance(nd, ast.FunctionDef) and nd.end_lineno - nd.lineno < 45:
            a = nd.lineno - 1 - len(nd.decorator_list)
            out[nd.name] = "\n".join(lines[a:nd.end_lineno])
    return out


def code_pairs():
    pairs = []
    for py, terns in PAIRS:
        if not (ROOT / py).exists():
            continue
        pf = py_functions((ROOT / py).read_text())
        tf = {}
        for t in terns:
            if (ROOT / t).exists():
                for k, v in tern_functions((ROOT / t).read_text()).items():
                    tf.setdefault(k, (t, v))
        for name in sorted(set(pf) & set(tf) - SKIP_NAMES):
            if len(tf[name][1].split("\n")) <= 60:
                pairs.append((py, name, pf[name], tf[name][0], tf[name][1]))
    return pairs


@source("tern_pairs", "tern", 150_000, "this repository's own code",
        "translate items between the repository's Python specs (tern/intref*.py, evo/, sam/, ebm/) and their tern "
        "counterparts (examples/*.tern, tern/std): same-named functions, both directions; 10 % of the pairs for valid")
def src_tern_pairs(tok, n, nv):
    tr, va = [], []
    for py, name, ps, tf, ts in code_pairs():
        held = held_out(f"{py}:{name}")
        for q, a in ((f"Translate this Python function ({py}) to tern:\n\n```python\n{ps}\n```",
                      f"In tern ({tf}):\n\n```tern\n{ts}\n```"),
                     (f"Translate this tern function ({tf}) to Python:\n\n```tern\n{ts}\n```",
                      f"In Python ({py}):\n\n```python\n{ps}\n```")):
            (va if held else tr).append([("user", q), ("assistant", a)])
    tr = tok.convs(shuffled(tr, 31))
    va = tok.convs(va)
    return [d for d in tr if len(d[0]) <= 3000], [d for d in va if len(d[0]) <= 3000]


# ---- multilingual

ASK_TR = ("Translate to {}: {}", "How do you say this in {}? \"{}\"", "Translate the following into {}:\n\n{}",
          "What is this in {}? {}")


def tatoeba_pairs(lang):
    """(english, other) sentence pairs of OPUS Tatoeba (v2023-04-12, Moses format: two aligned line files)."""
    import zipfile
    pair = "-".join(sorted(["en", lang]))
    with zipfile.ZipFile(RAW / f"tatoeba-{pair}.zip") as z:
        en = z.read(f"Tatoeba.{pair}.en").decode("utf-8").split("\n")
        other = z.read(f"Tatoeba.{pair}.{lang}").decode("utf-8").split("\n")
    return [(a.strip(), b.strip()) for a, b in zip(en, other) if a.strip() and b.strip()]


def translation_conv(r, en, other, lang):
    if r.random() < 0.5:
        return [("user", r.choice(ASK_TR).format(LANGS[lang], en)), ("assistant", other)]
    return [("user", r.choice(ASK_TR).format("English", other)), ("assistant", en)]


@source("tatoeba", "multilingual", 1_200_000, "CC-BY-2.0-FR (Tatoeba, via OPUS)",
        "Tatoeba sentence pairs en <-> es / fr / de / pt / it as translation chat items (both directions)")
def src_tatoeba(tok, n, nv):
    r = random.Random(32)
    items = []
    for lang in LANGS:
        ps = shuffled(sorted(set(tatoeba_pairs(lang))), 33)[:60000]
        items += [translation_conv(r, en, o, lang) for en, o in ps]
    return fill(shuffled(items, 34), tok.convs, n, nv)


@source("europarl", "multilingual", 600_000, "Europarl: no copyright restrictions (European Parliament; OPUS)",
        "Europarl v7/v8 aligned sentences en <-> es / fr / de / pt / it (3 consecutive sentences per item), "
        "translation chat items")
def src_europarl(tok, n, nv):
    r = random.Random(35)
    items = []
    for lang in LANGS:
        pair = "-".join(sorted(["en", lang]))
        import itertools
        rows = list(itertools.islice(parquet_rows(hf("Helsinki-NLP/europarl", f"{pair}/train-00001-of-00002.parquet"),
                                                  ["translation"]), 30000))
        for k in range(0, min(len(rows), 30000) - 3, 3):
            tr3 = [rows[k + i]["translation"] for i in range(3)]
            en, o = " ".join(t["en"] for t in tr3), " ".join(t[lang] for t in tr3)
            if 40 < len(en) < 900:
                items.append(translation_conv(r, en, o, lang))
    return fill(shuffled(items, 37), tok.convs, n, nv)


@source("wiki_multi", "multilingual", 1_200_000, "CC-BY-SA-3.0 / GFDL (wikimedia/wikipedia 20231101)",
        "Wikipedia articles in es / fr / de / pt / it (one shard each; articles of 500-8000 characters), equal shares")
def src_wiki_multi(tok, n, nv):
    tr, va = [], []
    for i, (lang, f) in enumerate(WIKI_SHARDS.items()):
        texts = (r["text"] for r in parquet_rows(hf("wikimedia/wikipedia", f), ["text"], 0.05, 38 + i)
                 if 500 <= len(r["text"]) <= 8000)
        t, v = fill(texts, tok.docs, n // len(LANGS), nv // len(LANGS))
        tr += t
        va += v
    return tr, va


# ---- replay (as phase0/post_mix.py)

MIXTOK = DATA / "mix" / "tokens"


def np_seed(k):
    return np.random.default_rng(1000 + k)


@source("books", "replay", 4_000_000, "Public domain (Project Gutenberg books in data/mix)",
        "random 16384-token spans of the Gutenberg books (data/mix/tokens; post_mix.spans)")
def src_books(tok, n, nv):
    from .post_mix import spans
    return spans(MIXTOK / "train.gutenberg.bin", n, np_seed(1)), spans(MIXTOK / "valid.gutenberg.bin", nv, np_seed(2))


@source("textbooks", "replay", 3_000_000, "Apache-2.0 (nampdn-ai/tiny-textbooks)",
        "synthetic textbooks (the `textbook` field; valid: the test split)")
def src_textbooks(tok, n, nv):
    from .post_mix import textbook_docs
    return (textbook_docs(tok.t, TB / "train-00000-of-00001.parquet", n, np_seed(3)),
            textbook_docs(tok.t, TB / "test-00000-of-00001.parquet", nv, np_seed(4)))


@source("pretrain", "replay", 4_000_000, "ODC-BY (FineWeb-Edu), CC-BY-SA (Wikipedia), Apache-2.0 (Cosmopedia)",
        "whole documents of data/mix/tokens: fineweb-edu 50 %, wikipedia 25 %, cosmopedia 25 %")
def src_pretrain(tok, n, nv):
    from .post_mix import token_docs
    tr, va = [], []
    for i, (name, frac) in enumerate((("fineweb-edu", 0.5), ("wikipedia", 0.25), ("cosmopedia", 0.25))):
        tr += token_docs(MIXTOK / f"train.{name}.bin", int(n * frac), np_seed(5 + i))
        va += token_docs(MIXTOK / f"valid.{name}.bin", int(nv * frac), np_seed(8 + i))
    return tr, va


@source("python", "replay", 2_000_000, "ODC-BY (python-edu); file contents under their repositories' licenses",
        "whole Python files of data/mix/tokens (python-edu-cleaned)")
def src_python(tok, n, nv):
    from .post_mix import token_docs
    return (token_docs(MIXTOK / "train.python.bin", n, np_seed(11)),
            token_docs(MIXTOK / "valid.python.bin", nv, np_seed(12)))


@source("image", "replay", 4_000_000, "CC-BY-4.0 (LLaVA-Instruct-150K; COCO images CC-BY / Flickr terms)",
        "data/vlm/stage2 LLaVA image conversations with their feature rows (<|reserved_0|> placeholder tokens)")
def src_image(tok, n, nv):
    from .post_mix import split_docs, take
    s2 = DATA / "vlm" / "stage2"

    def docs(split):
        return split_docs(np.fromfile(s2 / f"{split}.bin", np.uint16), np.fromfile(s2 / f"{split}.mask.bin", np.uint8),
                          np.fromfile(s2 / f"{split}.img.bin", "<i4"))
    return take(docs("train"), n, np_seed(13)), take(docs("valid"), nv, np_seed(14))


# ---------------------------------------------------------------- build

def with_rows(d):
    return d if len(d) == 3 else (d[0], d[1], np.full(len(d[0]), -1, np.int32))


def save_docs(stem, docs):
    ids = np.concatenate([d[0] for d in docs]).astype(np.uint16) if docs else np.zeros(0, np.uint16)
    m = np.concatenate([d[1] for d in docs]).astype(np.uint8) if docs else np.zeros(0, np.uint8)
    ids.tofile(f"{stem}.bin")
    m.tofile(f"{stem}.mask.bin")
    if any(len(d) == 3 for d in docs):
        np.concatenate([with_rows(d)[2] for d in docs]).astype("<i4").tofile(f"{stem}.img.bin")


def load_docs(stem):
    from .post_mix import split_docs
    ids, m = np.fromfile(f"{stem}.bin", np.uint16), np.fromfile(f"{stem}.mask.bin", np.uint8)
    if os.path.exists(f"{stem}.img.bin"):
        return split_docs(ids, m, np.fromfile(f"{stem}.img.bin", "<i4"))
    return split_docs(ids, m)


def check_docs(name, docs):
    for d in docs:
        ids = d[0]
        assert len(ids) and ids[-1] == EOT_ID, f"{name}: a document without its <|endoftext|>"
        assert not (ids == MASK_ID).any(), f"{name}: the diffusion mask token in the data"
        assert len(d) == 3 or not (ids == IMAGE_ID).any(), f"{name}: an image token without a feature row"
        assert len(d[1]) == len(ids)


def free_gb():
    """Free + inactive memory (vm_stat), GB; None off macOS."""
    import subprocess
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    except OSError:
        return None
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pages = sum(int(re.search(rf"{k}:\s+(\d+)", out).group(1)) for k in ("Pages free", "Pages inactive"))
    return pages * page / 1e9


def wait_memory(min_gb=4.0):
    while (g := free_gb()) is not None and g < min_gb:
        print(f"  waiting: {g:.1f} GB free + inactive < {min_gb} GB", flush=True)
        time.sleep(30)


def build_source(name, tok, scale, n_valid, force=False):
    """A source's (train, valid) documents, from its cache in data/raw-pile/cache/ when the budget matches."""
    s = SOURCES[name]
    n = int(s["budget"] * scale)
    stem = CACHE / name
    meta_p = CACHE / f"{name}.json"
    if not force and meta_p.exists():
        m = json.loads(meta_p.read_text())
        if m["budget"] == n and m["n_valid"] == n_valid:
            return load_docs(f"{stem}.train"), load_docs(f"{stem}.valid")
    wait_memory()
    t0 = time.time()
    print(f"  {name}: building (budget {n}) ...", flush=True)
    tr, va = s["fn"](tok, n, n_valid)
    check_docs(name, tr + va)
    CACHE.mkdir(parents=True, exist_ok=True)
    save_docs(f"{stem}.train", tr)
    save_docs(f"{stem}.valid", va)
    meta_p.write_text(json.dumps(dict(budget=n, n_valid=n_valid, train=sum(len(d[0]) for d in tr),
                                      valid=sum(len(d[0]) for d in va), seconds=round(time.time() - t0))) + "\n")
    print(f"  {name}: {sum(len(d[0]) for d in tr)} train tokens ({len(tr)} docs), {sum(len(d[0]) for d in va)} "
          f"valid, {time.time() - t0:.0f}s", flush=True)
    return tr, va


def write_split(out, split, src, rng):
    """Shuffle all sources' documents together and write <split>.bin / .mask.bin / .img.bin."""
    docs = [with_rows(d) for v in src.values() for d in v]
    order = rng.permutation(len(docs))
    for k, dt in ((0, np.uint16), (1, np.uint8), (2, "<i4")):
        suffix = {0: "bin", 1: "mask.bin", 2: "img.bin"}[k]
        with open(out / f"{split}.{suffix}", "wb") as f:
            for i in order:
                f.write(np.ascontiguousarray(docs[i][k], dtype=dt).tobytes())
    n = sum(len(d[0]) for d in docs)
    return dict(tokens=int(n), trained=int(sum(int(d[1].sum()) for d in docs)),
                image_tokens=int(sum(int((d[2] >= 0).sum()) for d in docs)), docs=len(docs),
                sources={k: dict(docs=len(v), tokens=int(sum(len(d[0]) for d in v)),
                                 trained=int(sum(int(d[1].sum()) for d in v))) for k, v in src.items()})


def link_store(out):
    s2 = DATA / "vlm" / "stage2"
    for f in ("feats.i8", "feats.unit", "feats.npy"):
        if not (out / f).is_symlink() and not (out / f).exists():
            os.symlink(os.path.relpath(os.path.realpath(s2 / f), os.path.realpath(out)), out / f)
    (out / "tokenizer.json").write_bytes(TOKENIZER.read_bytes())


def build(a):
    tok = Tok()
    names = list(SOURCES) if not a.only else a.only.split(",")
    train, valid = {}, {}
    for name in names:
        train[name], valid[name] = build_source(name, tok, a.scale, a.valid, a.force)
    if a.only and not a.write:
        return
    wait_memory()
    out, vout = Path(a.out), Path(a.val_out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "READY").unlink(missing_ok=True)
    rng = np.random.default_rng(a.seed)
    meta = dict(seed=a.seed, scale=a.scale, doc=__doc__.split("\n\n")[1], tokenizer=str(TOKENIZER),
                mask="1 = trained target: assistant turns (chat_mask) of chat / instruction / reasoning items, every "
                     "token of text documents; 0 = system / user turns, the <|assistant|> marker, the closing "
                     "<|endoftext|> of a conversation",
                sources={k: dict(group=v["group"], budget=int(v["budget"] * a.scale), license=v["license"],
                                 note=v["note"]) for k, v in SOURCES.items() if k in names})
    meta["train"] = write_split(out, "train", train, rng)
    meta["valid"] = write_split(out, "valid", valid, rng)
    groups = {}
    for k, v in meta["train"]["sources"].items():
        g = groups.setdefault(SOURCES[k]["group"], dict(tokens=0, docs=0))
        g["tokens"] += v["tokens"]
        g["docs"] += v["docs"]
    meta["train"]["groups"] = groups
    link_store(out)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    for k, docs in valid.items():                      # per-source valid dirs, as data/post-v4-val
        d = vout / k
        d.mkdir(parents=True, exist_ok=True)
        write_split(d, "valid", {k: docs}, np.random.default_rng(a.seed))
        for f in ("bin", "mask.bin", "img.bin"):
            if not (d / f"train.{f}").is_symlink():
                os.symlink(f"valid.{f}", d / f"train.{f}")
        link_store(d)
        (d / "meta.json").write_text(json.dumps(dict(source=k, **meta["sources"][k],
                                                     valid=meta["valid"]["sources"][k]), indent=1) + "\n")
    (out / "READY").write_text(f"{meta['train']['tokens']}\n")
    print(json.dumps(dict(train={k: v["tokens"] for k, v in meta["train"]["sources"].items()},
                          total=meta["train"]["tokens"], valid=meta["valid"]["tokens"]), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(DATA / "pile-v5"))
    b.add_argument("--val-out", default=str(DATA / "pile-v5-val"))
    b.add_argument("--scale", type=float, default=1.0, help="multiplies every source's token budget")
    b.add_argument("--valid", type=int, default=30_000, help="valid tokens per source")
    b.add_argument("--only", help="build (cache) just these sources, comma-separated")
    b.add_argument("--write", action="store_true", help="with --only: also write the data dir from those sources")
    b.add_argument("--force", action="store_true", help="rebuild the sources' caches")
    b.add_argument("--seed", type=int, default=5)
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(a)
    elif a.cmd == "list":
        for k, v in SOURCES.items():
            print(f"{k:18s} {v['group']:13s} {v['budget']:>10d}  {v['license']}")
        print(f"{'total':32s} {sum(v['budget'] for v in SOURCES.values()):>10d}")
    else:
        build(a)


if __name__ == "__main__":
    main()
