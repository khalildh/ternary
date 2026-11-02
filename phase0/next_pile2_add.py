"""data/next-pile2b: data/next-pile2 plus ~120M tokens of multi-turn chat whose follow-ups depend on earlier turns
(docs/next_pretraining.md "Data for the next run", "next-pile2b"; docs/web_data.md "next-pile2b"). next-pile2 is
read only, never changed.

New sources (kind "chat": the loss mask is the assistant turns, phase0/next_pile.py doc_mask):

  ultrachat_mt  UltraChat 200k train_sft (HuggingFaceH4/ultrachat_200k, MIT), conversations of >= 2 user turns, none
                whose first user message (normalized: lower case, letters and digits) starts a chat document of
                next-pile2 (sources chat, chatraw, replay:chat, replay:pile and the valid files: decoded)
  oasst2_mt     OpenAssistant oasst2 message trees (Apache-2.0): every root-to-leaf path (assistant replies in rank
                order, at most 8 paths per tree), cut after its last assistant turn, of >= 2 user turns; en / es / fr
                / de / pt / it; deleted messages and failed reviews dropped; a thread identical (normalized) to a
                next-pile2 chat document dropped
  refer         examples/next_synth/refer.tern: synthetic dialogues whose later questions need an earlier turn

Stages (each resumable; --force redoes one):

  seen      work/seen.npz: the hashes of next-pile2's chat documents (first user message, whole text)
  text      work/text/<name>.{train,valid}.txt (UltraChat / OASST2 converted, the generator run)
  tokenize  work/tok/{train,valid}.<name>.bin (examples/tokenize.tern)
  splice    data/next-pile2b: next-pile2's train documents in their order with the new ones interleaved at seeded
            random positions (mix_data.interleave: every prefix holds about the same share of each); train.bin,
            train.mask.bin, train.docsrc.bin, docsrc.txt (next-pile2's names, then the new ones), long_docs.npy,
            next-pile2's valid files and valid_<new>.bin, meta.json, README.md, READY
  starts    s8_starts.npy / s32_starts.npy by examples/long_starts.tern with next-pile2's parameters, s8's window
            count grown by new tokens / 8192; rebuild.sh

    uv run python -m phase0.next_pile2_add seen
    uv run --with pyarrow python -m phase0.next_pile2_add text
    uv run python -m phase0.next_pile2_add tokenize --workers 2
    uv run python -m phase0.next_pile2_add splice
    uv run python -m phase0.next_pile2_add starts

--pile c builds data/next-pile2c the same way on top of data/next-pile2b (read only, never changed): ~60M more tokens
of multi-turn chat whose later turns lean on the earlier ones (docs/web_data.md "next-pile2c"):

  coqa_mt       CoQA train (stanfordnlp/coqa): the passages of the permissive domains only (Wikipedia and literature,
                CC BY-SA 4.0; CNN news, Apache-2.0; MCTest and RACE dropped): a user turn with the passage and the first
                question, then question / answer turns ("unknown" answers as a short "The text doesn't say." reply)
  quac_mt       QuAC train v0.2 (quac.ai, CC BY-SA 4.0): the article's title, background and section as the passage,
                the teacher's excerpts as answers (yes / no ones prefixed), CANNOTANSWER as the varied honest reply
  codefb_mt     m-a-p/Code-Feedback (Apache-2.0; partly GPT-4 / GPT-3.5 generated): conversations of >= 2 user turns
                in a seeded shuffle, none whose follow-ups all look like a new task (packed single-turn rows)
  smoltalk2_if  HuggingFaceTB/smoltalk2 SFT multi_turn_reasoning_if_think (Apache-2.0; Qwen3-235B-A22B turns, Qwen3-32B
                replies): 3-turn instruction following, the <think> traces stripped (the pile's chat holds none)

each deduplicated (first user message, normalized) against next-pile2b's chat documents (next-pile2's and the three
sources above) and within itself. `tasks` writes data/tasks/coqa_mt.jsonl from the dev splits (CoQA validation's
permissive passages, QuAC val): one question per dialogue at its third turn or later, the dialogue so far as context.

    uv run python -m phase0.next_pile2_add --pile c tasks      (before text: the evaluation filter reads data/tasks)
    uv run python -m phase0.next_pile2_add --pile c seen       (and text, tokenize, splice, starts as above)

Python, not tern: Hugging Face parquet / json.gz reading, the tokenizer's decoder for the dedupe, driving the tern
programs (the generator, the encoder, long_starts; tern has no process builtin), as phase0/next_pile2.py.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ternary.corpus import DATA_DIR
from ternary.paths import ROOT

BASE = DATA_DIR / "next-pile2"
OUT = DATA_DIR / "next-pile2b"
HF = DATA_DIR / "raw-pile" / "hf"
UC_FILES = [f"data/train_sft-0000{i}-of-00003-{h}.parquet" for i, h in
            ((1, "0a1804bcb6ae68c6"), (2, "ee46ed25cfae92c6"), (0, "a3ecf92756993583"))]
OASST = HF / "OpenAssistant" / "oasst2" / "2023-11-05_oasst2_ready.trees.jsonl.gz"
OASST_LANGS = {"en", "es", "fr", "de", "pt", "pt-BR", "it"}
SEEN_LABELS = {"chat", "chatraw", "replay:chat", "replay:pile"}
SEEN_VALID = ["valid.bin", "valid_chat.bin", "valid_chatraw.bin"]
USER, END, ASSISTANT = 2, 4, 3
S8 = dict(T=8192, steps=219727, seed=71, args=["long=0.30", "recall=0.03", "cap=books:0.35"])
S32 = dict(T=32768, steps=6104, seed=72, args=["long=0.60", "recall=0.10", "cap=books:0.50", "recall_min=8193"])

S = dict
NEW = {
    "ultrachat_mt": S(tokens=80e6, bpt=5.1, group="chat", license="MIT (HuggingFaceH4/ultrachat_200k)",
                      note="UltraChat 200k train_sft conversations of >= 2 user turns, not in next-pile2 (first user "
                           "message, normalized)"),
    "oasst2_mt": S(tokens=None, bpt=4.8, group="chat", license="Apache-2.0 (OpenAssistant/oasst2)",
                   note="OpenAssistant oasst2 threads of >= 2 user turns: every root-to-leaf path (replies in rank "
                        "order, <= 8 per tree), en/es/fr/de/pt/it, no deleted or review-failed messages"),
    "refer": S(tokens=20e6, bpt=4.45, group="chat", license="generated (this repository)",
               note="examples/next_synth/refer.tern: dialogues whose follow-ups need an earlier turn (facts, "
                    "lists, code and sentence edits, numbers, schedules, 'another one'), 2-5 user turns"),
}
VALID_BYTES = 1_000_000
SPECIAL = re.compile(r"<\|[a-z_/0-9]+\|>")
REFER_SEED = 110
for _k, _v in NEW.items():
    _v["reader"] = None if _k == "refer" else _k

COQA = HF / "stanfordnlp" / "coqa" / "data"
COQA_SOURCES = {"wikipedia", "gutenberg", "cnn"}       # CC BY-SA 4.0 (Wikipedia, literature), Apache-2.0 (CNN news)
QUAC = HF / "allenai" / "quac"
CODEFB = HF / "m-a-p" / "Code-Feedback" / "Code-Feedback.jsonl"
SMOLTALK2 = HF / "HuggingFaceTB" / "smoltalk2" / "SFT" / "multi_turn_reasoning_if_think-00000-of-00001.parquet"
NEW_C = {
    "coqa_mt": S(tokens=None, bpt=4.4, group="chat", reader="coqa_mt",
                 license="CC BY-SA 4.0 (Wikipedia, literature) / Apache-2.0 (CNN) passages of stanfordnlp/coqa",
                 note="CoQA train, Wikipedia / Gutenberg / CNN passages only: the passage and the first question, then "
                      "question / answer turns that refer back (\"what did he do next?\")"),
    "quac_mt": S(tokens=None, bpt=4.6, group="chat", reader="quac_mt", license="CC BY-SA 4.0 (QuAC, quac.ai)",
                 note="QuAC train v0.2: the article title, background and section text, then the student's questions "
                      "and the teacher's excerpts; CANNOTANSWER as a short honest reply in varied wording"),
    "codefb_mt": S(tokens=35e6, bpt=3.6, group="chat", reader="codefb_mt",
                   license="Apache-2.0 (m-a-p/Code-Feedback; partly generated by GPT-4-0613 / GPT-3.5-turbo-0613)",
                   note="Code-Feedback conversations of >= 2 user turns (execution results, reviews, refinements), "
                        "seeded shuffle; packed rows whose follow-ups are all new tasks dropped"),
    "smoltalk2_if": S(tokens=12e6, bpt=4.6, group="chat", reader="smoltalk2_if",
                      license="Apache-2.0 (HuggingFaceTB/smoltalk2 Multi-Turn IF: turns by Qwen3-235B-A22B, replies "
                              "by Qwen3-32B; first prompts from allenai Tulu 3 Personas IF, ODC-BY)",
                      note="SmolTalk2 SFT multi_turn_reasoning_if_think: 3 user turns of verifiable instructions "
                           "(\"now capitalize every word\"), the <think> traces stripped"),
}
PILES = {
    "b": dict(base="next-pile2", out="next-pile2b", new=NEW, s8_base=219727,
              seen_labels=SEEN_LABELS, seen_valid=SEEN_VALID,
              title="next-pile2 plus multi-turn chat",
              why="follow-up turns that depend on earlier ones (the demo model repeated its first answer)"),
    "c": dict(base="next-pile2b", out="next-pile2c", new=NEW_C, s8_base=233509,
              seen_labels=SEEN_LABELS | set(NEW), seen_valid=SEEN_VALID + [f"valid_{k}.bin" for k in NEW],
              title="next-pile2b plus conversational QA, code feedback and multi-turn instruction following",
              why="more multi-turn chat whose later turns lean on earlier ones: questions about one passage that "
                  "refer back, code refined over execution results and reviews, instructions that stack"),
}
PILE = "b"


def use(pile):
    """Select the pile the stages build: b (next-pile2 -> next-pile2b) or c (next-pile2b -> next-pile2c)."""
    global PILE, BASE, OUT, NEW, SEEN_LABELS, SEEN_VALID
    cfg = PILES[pile]
    PILE, BASE, OUT, NEW = pile, DATA_DIR / cfg["base"], DATA_DIR / cfg["out"], cfg["new"]
    SEEN_LABELS, SEEN_VALID = cfg["seen_labels"], cfg["seen_valid"]
    S8["steps"] = cfg["s8_base"]


def work(a=None):
    return OUT / "work"


def text_path(name, split):
    return OUT / "work" / "text" / f"{name}.{split}.txt"


def tok_path(name, split):
    return OUT / "work" / "tok" / f"{split}.{name}.bin"


def free_pct():
    """memory_pressure's free percentage (None off macOS)."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"free percentage: (\d+)%", out)
    return int(m.group(1)) if m else None


def check_memory(min_pct=20):
    p = free_pct()
    if p is not None and p < min_pct:
        raise SystemExit(f"only {p}% memory free (< {min_pct}%): stopping")


def norm_key(text):
    """A 64-bit hash of a text's letters and digits, lower case: special-token spellings, whitespace and punctuation
    ignored (so a decoded document, special tokens skipped, matches its text)."""
    t = "".join(re.findall(r"[a-z0-9]+", SPECIAL.sub("", text).lower()))
    return int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little")


def load(path):
    return np.memmap(path, dtype=np.uint32, mode="r") if Path(path).stat().st_size else np.zeros(0, np.uint32)


def doc_ends(arr, chunk=1 << 26):
    """The end (exclusive, after its <|endoftext|>) of every document of a token array, read in chunks."""
    out = []
    for i in range(0, len(arr), chunk):
        out.append(np.flatnonzero(np.asarray(arr[i:i + chunk]) == 0) + i + 1)
    e = np.concatenate(out).astype(np.int64) if out else np.zeros(0, np.int64)
    if not len(e) or e[-1] != len(arr):
        e = np.append(e, len(arr))
    return e


def base_bounds():
    """(starts, ends) of next-pile2's train documents, cached in work/base_ends.npy."""
    p = work() / "base_ends.npy"
    if p.exists():
        e = np.load(p)
    else:
        e = doc_ends(load(BASE / "train.bin"))
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, e)
    return np.concatenate([[0], e[:-1]]).astype(np.int64), e


def first_user(ids):
    """The tokens of the first user message of a chat document (None without one)."""
    u = np.flatnonzero(ids == USER)
    if not len(u):
        return None
    e = np.flatnonzero(ids[u[0] + 1:] == END)
    return ids[u[0] + 1:u[0] + 1 + (e[0] if len(e) else len(ids))]


def chat_hashes(arr, starts, ends, tok, full, batch=4096):
    """norm_key of each chat document's first user message (and, full, of its whole decoded text)."""
    firsts, whole = [], []
    for i in range(0, len(starts), batch):
        docs = [np.asarray(arr[s:e]) for s, e in zip(starts[i:i + batch], ends[i:i + batch])]
        docs = [d for d in docs if (d == USER).any()]
        fu = [first_user(d) for d in docs]
        firsts += [norm_key(t) for t in tok.decode_batch([f.tolist() for f in fu if f is not None])]
        if full:
            whole += [norm_key(t) for t in tok.decode_batch([d.tolist() for d in docs], skip_special_tokens=True)]
    return firsts, whole


def seen(a):
    from tokenizers import Tokenizer
    out = work() / "seen.npz"
    if out.exists() and not a.force:
        return
    check_memory()
    t0 = time.time()
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    labels = (BASE / "docsrc.txt").read_text().split()
    src = np.fromfile(BASE / "train.docsrc.bin", dtype=np.uint32)
    s, e = base_bounds()
    assert len(src) == len(s), (len(src), len(s))
    tr = load(BASE / "train.bin")
    firsts, whole, by = [], [], {}
    for li, lab in enumerate(labels):
        if lab not in SEEN_LABELS:
            continue
        m = src == li
        f, w = chat_hashes(tr, s[m], e[m], tok, full=True)
        firsts += f
        whole += w
        by[lab] = int(m.sum())
        print(f"  {lab}: {m.sum()} documents ({time.time() - t0:.0f}s)", flush=True)
    for v in SEEN_VALID:
        arr = load(BASE / v)
        ve = doc_ends(arr)
        f, w = chat_hashes(arr, np.concatenate([[0], ve[:-1]]), ve, tok, full=True)
        firsts += f
        whole += w
        by[v] = len(f)
    np.savez(out, first=np.unique(np.array(firsts, np.uint64)), full=np.unique(np.array(whole, np.uint64)),
             docs=json.dumps(by))
    print(f"seen: {len(firsts)} first messages, {len(whole)} documents of {by}, {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- text

def conv(turns):
    """[(role, text)] in the chat template, every turn cleaned of special-token spellings (pile_v5.clean)."""
    from .pile_v5 import clean
    parts = [f"<|{r}|>{clean(t)}<|end|>" for r, t in turns if clean(t)]
    return "".join(parts)


def n_user(turns):
    return sum(r == "user" for r, _ in turns)


def ultrachat(seen_first, stats, max_chars=24000):
    """UltraChat train_sft conversations of >= 2 user turns ending with an assistant turn, in the files' order (shard
    1, 2, then 0, which pile-v5 sampled), none whose first user message is in seen_first or earlier."""
    import pyarrow.parquet as pq
    from .pile_v5 import msgs_conv
    keys = set()
    for f in UC_FILES:
        for b in pq.ParquetFile(HF / "HuggingFaceH4" / "ultrachat_200k" / f).iter_batches(batch_size=512,
                                                                                         columns=["messages"]):
            for msgs in b.column(0).to_pylist():
                c = msgs_conv(msgs)
                stats["rows"] += 1
                if not c:
                    continue
                while c and c[-1][0] != "assistant":
                    c = c[:-1]
                if n_user(c) < 2:
                    stats["single_turn"] += 1
                    continue
                k = norm_key(next(t for r, t in c if r == "user"))
                if k in seen_first or k in keys:
                    stats["seen"] += 1
                    continue
                keys.add(k)
                d = conv(c)
                if len(d) > max_chars:
                    stats["too_long"] += 1
                    continue
                yield d


def oasst_threads(tree, max_paths=8):
    """A message tree's root-to-leaf paths (assistant replies in rank order, deleted / review-failed messages left
    out), each cut after its last assistant turn: [(role, text)] lists, at most max_paths."""
    def ok(n):
        return not n.get("deleted") and n.get("review_result") is not False and (n.get("text") or "").strip()

    out = []

    def walk(node, pre):
        if len(out) >= max_paths:
            return
        pre = pre + [("user" if node["role"] == "prompter" else "assistant", node["text"])]
        reps = [r for r in node.get("replies") or [] if ok(r)]
        reps.sort(key=lambda r: (r.get("rank") is None, r.get("rank") or 0))
        if not reps:
            out.append(pre)
            return
        for r in reps:
            walk(r, pre)

    if tree["prompt"].get("lang") in OASST_LANGS and ok(tree["prompt"]):
        walk(tree["prompt"], [])
    res = []
    for th in out:
        while th and th[-1][0] != "assistant":
            th = th[:-1]
        if n_user(th) >= 2:
            res.append(th)
    return res


def oasst(seen_full, stats):
    with gzip.open(OASST, "rt") as f:
        for line in f:
            for th in oasst_threads(json.loads(line)):
                d = conv(th)
                stats["threads"] += 1
                if norm_key(d) in seen_full:
                    stats["seen"] += 1
                    continue
                yield d


# ---------------------------------------------------------------- next-pile2c's sources

NO_ANSWER = ["The text doesn't say.", "The passage doesn't say.", "That isn't mentioned in the text.",
             "The text doesn't tell us that.", "I can't tell from the passage.", "The passage doesn't mention that.",
             "There's nothing about that in the text.", "The text gives no answer to that."]
INTROS = ["{p}\n\n{q}", "Read this passage and answer my questions.\n\n{p}\n\n{q}", "Here is a text:\n\n{p}\n\nQuestion: {q}",
          "{p}\n\nBased on the text above: {q}", "I'll ask you some questions about this.\n\n{p}\n\nFirst question: {q}"]
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def choose(options, key):
    """One of options, fixed by a hash of key (the same row renders the same way in every build)."""
    return options[int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "little") % len(options)]


def sentence(a):
    """A short answer as a reply: commas / semicolons / colons at the ends and leading full stops cut, the first
    letter capitalized, a full stop added."""
    a = a.strip().strip(",;:").lstrip(".").strip()
    if not a:
        return a
    a = a[0].upper() + a[1:]
    return a if a[-1] in ".!?\"')]" else a + "."


def qa_turns(passage, qas, key):
    """[(question, answer or None)] about a passage as chat turns: the passage and the first question in one user
    turn (one of INTROS), None answers as one of NO_ANSWER."""
    turns = []
    for i, (q, a) in enumerate(qas):
        q = q.strip()
        turns.append(("user", choose(INTROS, key).format(p=passage.strip(), q=q) if i == 0 else q))
        turns.append(("assistant", sentence(a) if a and a.strip() else choose(NO_ANSWER, f"{key}/{i}")))
    return turns


def coqa_turns(row):
    """A CoQA row as chat turns (None for a passage outside COQA_SOURCES)."""
    if row["source"] not in COQA_SOURCES:
        return None
    ans = row["answers"]["input_text"]
    qas = [(q, None if a.strip().lower().strip(".") in ("unknown", "unknow") else a)
           for q, a in zip(row["questions"], ans)]
    return qa_turns(row["story"], qas, row["story"][:300])


def quac_answer(qa):
    a = qa["orig_answer"]["text"]
    if a.strip() == "CANNOTANSWER":
        return None
    a = sentence(a)
    pre = {"y": "Yes", "n": "No"}.get(qa.get("yesno"))
    return f"{pre}. {a}" if pre and not re.match(rf"(?i){pre}\b", a) else a


def quac_passage(d, para):
    ctx = re.sub(r"\s*CANNOTANSWER\s*$", "", para["context"]).strip()
    bg = (d.get("background") or "").strip()
    return "\n\n".join(x for x in (d["title"].strip(), bg, d["section_title"].strip(), ctx) if x)


def quac_turns(d, para):
    """A QuAC dialogue (one paragraph of an article) as chat turns."""
    qas = [(qa["question"], quac_answer(qa)) for qa in para["qas"]]
    return qa_turns(quac_passage(d, para), qas, para["id"])


def new_task(u):
    """A follow-up user turn that reads as a separate task (Code-Feedback's packed single-turn rows): long, and not
    an execution result."""
    return len(u) > 600 and not u.lstrip().startswith("Execution result")


def codefb_turns(msgs, stats=None):
    """A Code-Feedback conversation as chat turns, cut after its last assistant turn; None with < 2 user turns or
    when every follow-up looks like a new task."""
    from .pile_v5 import msgs_conv
    c = msgs_conv(msgs)
    while c and c[-1][0] != "assistant":
        c = c[:-1]
    us = [t for r, t in c or [] if r == "user"]
    if len(us) < 2:
        return None
    if all(new_task(u) for u in us[1:]):
        if stats is not None:
            stats["new_task_followups"] += 1
        return None
    return c


def smoltalk2_turns(msgs):
    """A SmolTalk2 conversation as chat turns, each reply's <think> trace removed (None if one is unclosed)."""
    from .pile_v5 import msgs_conv
    out = []
    for m in msgs or []:
        t = m.get("content") or ""
        if m.get("role") == "assistant":
            if "<think>" in t and "</think>" not in t:
                return None
            t = THINK_RE.sub("", t).strip()
        out.append(dict(role=m.get("role"), content=t))
    c = msgs_conv(out)
    while c and c[-1][0] != "assistant":
        c = c[:-1]
    return c if c and n_user(c) >= 2 else None


def fresh(convs, seen_first, stats, max_chars=24000):
    """Conversations (turn lists; None skipped) as chat documents, none whose first user message (norm_key) is in
    seen_first or came earlier."""
    keys = set()
    for c in convs:
        stats["rows"] += 1
        if not c:
            stats["skipped"] += 1
            continue
        k = norm_key(next(t for r, t in c if r == "user"))
        if k in seen_first:
            stats["seen"] += 1
            continue
        if k in keys:
            stats["duplicate"] += 1
            continue
        keys.add(k)
        d = conv(c)
        if len(d) > max_chars:
            stats["too_long"] += 1
            continue
        yield d


def coqa_rows(split):
    import pyarrow.parquet as pq
    return pq.read_table(COQA / f"{split}-00000-of-00001.parquet").to_pylist()


def quac_dialogues(split):
    for d in json.loads((QUAC / f"{split}_v0.2.json").read_text())["data"]:
        for para in d["paragraphs"]:
            yield d, para


def shuffled_lines(path, seed):
    """The lines of a text file in a seeded shuffle (offsets in memory, not the lines)."""
    offs, n = [], 0
    with open(path, "rb") as f:
        for line in f:
            offs.append((n, len(line)))
            n += len(line)
        for i in np.random.default_rng(seed).permutation(len(offs)):
            f.seek(offs[i][0])
            yield f.read(offs[i][1])


def read_coqa(seen_first, seen_full, stats):
    return fresh((coqa_turns(r) for r in coqa_rows("train")), seen_first, stats)


def read_quac(seen_first, seen_full, stats):
    return fresh((quac_turns(d, p) for d, p in quac_dialogues("train")), seen_first, stats)


def read_codefb(seen_first, seen_full, stats):
    return fresh((codefb_turns(json.loads(l)["messages"], stats) for l in shuffled_lines(CODEFB, 120)), seen_first,
                 stats)


def read_smoltalk2(seen_first, seen_full, stats):
    import pyarrow.parquet as pq
    convs = [smoltalk2_turns(m) for m in pq.read_table(SMOLTALK2, columns=["messages"]).column(0).to_pylist()]
    p = np.random.default_rng(121).permutation(len(convs))
    return fresh((convs[i] for i in p), seen_first, stats)


READERS = dict(ultrachat_mt=lambda f, F, st: ultrachat(f, st), oasst2_mt=lambda f, F, st: oasst(F, st),
               coqa_mt=read_coqa, quac_mt=read_quac, codefb_mt=read_codefb, smoltalk2_if=read_smoltalk2)


def eval_items(rng_seed=130):
    """data/tasks/coqa_mt.jsonl's items from the dev splits: per dialogue one answerable question at its third turn
    or later, chosen by a seeded draw; context = the dialogue so far (gold answers) through <|assistant|>."""
    rng = np.random.default_rng(rng_seed)
    items = []
    dev = [("coqa", r["story"][:40], coqa_turns(r), r["answers"]["input_text"]) for r in coqa_rows("validation")]
    dev += [("quac", p["id"], quac_turns(d, p), [[a["text"] for a in qa["answers"]] for qa in p["qas"]])
            for d, p in quac_dialogues("val")]
    for src, did, turns, golds in dev:
        if not turns:
            continue
        ok = [i for i in range(2, len(turns) // 2) if turns[2 * i + 1][1] not in NO_ANSWER]
        if not ok:
            continue
        i = int(rng.choice(ok))
        g = golds[i] if isinstance(golds[i], list) else [golds[i]]
        alts = sorted({sentence(x) for x in g if x.strip() and x.strip() != "CANNOTANSWER"})
        items.append(dict(id=f"{src}:{did}:{i}", source=src, turn=i + 1, context=conv(turns[:2 * i + 1]) + "<|assistant|>",
                          continuation=turns[2 * i + 1][1], answers=alts or [turns[2 * i + 1][1]]))
    return items


def tasks(a):
    """data/tasks/coqa_mt.jsonl (the held-out multi-turn evaluation) and its MANIFEST.json entry."""
    from .next_pile2_io import TASKS
    items = eval_items()
    p = TASKS / "coqa_mt.jsonl"
    body = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    p.write_text(body)
    mp = TASKS / "MANIFEST.json"
    m = json.loads(mp.read_text())
    m["files"]["coqa_mt.jsonl"] = dict(
        role="eval", split="validation", repo="stanfordnlp/coqa validation (Wikipedia / Gutenberg / CNN passages) + "
        "allenai/quac val_v0.2 (quac.ai), rendered by phase0/next_pile2_add.py tasks",
        license="CC BY-SA 4.0 / Apache-2.0 (CoQA passages), CC BY-SA 4.0 (QuAC)", items=len(items),
        sha256=hashlib.sha256(body.encode()).hexdigest(),
        note="multi-turn QA: answer the last question from the dialogue so far; answers = every gold answer")
    mp.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
    print(f"tasks: {p}: {len(items)} items ({Counter(it['source'] for it in items)})", flush=True)


def eval_grams_cached():
    from .next_pile2_io import eval_grams
    p = work() / "eval_grams.npz"
    if p.exists():
        z = np.load(p)
        return z["grams"], z["items"], z["sizes"]
    g, it, sz = eval_grams()
    np.savez(p, grams=g, items=it, sizes=sz)
    return g, it, sz


def text(a):
    from .next_pile2_io import Filter, write_split
    (work() / "text").mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else set(NEW)
    z = np.load(work() / "seen.npz")
    first, full = set(z["first"].tolist()), set(z["full"].tolist())
    for name, cfg in NEW.items():
        done = Path(f"{text_path(name, 'train')}.done")
        if not cfg["reader"] or name not in only or (done.exists() and not a.force):
            continue
        check_memory()
        t0 = time.time()
        stats = Counter()
        docs = READERS[cfg["reader"]](first, full, stats)
        nb = int(NEW[name]["tokens"] * NEW[name]["bpt"] * 1.3) if NEW[name]["tokens"] else 1 << 40
        f = Filter(grams=eval_grams_cached())
        st = write_split(docs, text_path(name, "train"), text_path(name, "valid"), nb, VALID_BYTES, f)
        st.update(source=stats, filter=f.stats, seconds=round(time.time() - t0))
        done.write_text(json.dumps(st) + "\n")
        print(f"  {name}: {st}", flush=True)
    if "refer" in only and "refer" in NEW:
        generate(a)


def synth_binary():
    """build/next_synth (examples/next_synth/main.tern compiled; next_pile.synth_binary)."""
    from .next_pile import synth_binary as sb
    return sb()


def generate(a):
    exe = synth_binary()
    for k, split in enumerate(("train", "valid")):
        p = text_path("refer", split)
        done = Path(f"{p}.done")
        if done.exists() and not a.force:
            continue
        nb = int(NEW["refer"]["tokens"] * NEW["refer"]["bpt"] * 1.08) if split == "train" else VALID_BYTES
        t0 = time.time()
        r = subprocess.run([str(exe), "refer", str(p), str(nb), str(REFER_SEED + 1000 * k)], capture_output=True,
                           text=True, check=True)
        st = dict(json.loads(r.stdout.strip().splitlines()[-1]), seconds=round(time.time() - t0, 1))
        done.write_text(json.dumps(st) + "\n")
        print(f"  refer {split}: {st}", flush=True)


def tokenize(a):
    from . import mix_data as M
    from .next_pile import TOK
    M.PIECE_BYTES = a.piece_mb << 20
    (work() / "tok").mkdir(parents=True, exist_ok=True)
    (work() / "tok" / "meta.json").write_text(json.dumps(dict(dtype="uint32")))
    only = set(a.only.split(",")) if a.only else set(NEW)
    for name in NEW:
        if name not in only:
            continue
        for split in ("train", "valid"):
            src, out = text_path(name, split), tok_path(name, split)
            stamp = Path(f"{out}.src")
            sig = f"{src} {src.stat().st_size} {int(src.stat().st_mtime)}"
            if out.exists() and stamp.exists() and stamp.read_text() == sig and not a.force:
                continue
            check_memory()
            t0 = time.time()
            ids = M.tokenize(TOK, src, out, a.workers)
            stamp.write_text(sig)
            print(f"  {split}.{name}: {len(ids) / 1e6:.1f}M tokens from {src.stat().st_size / 1e6:.0f} MB in "
                  f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- splice

def pick(starts, ends, n_tokens, rng):
    """Whole documents in a seeded shuffle holding about n_tokens (all of them when n_tokens is None)."""
    p = rng.permutation(len(starts))
    if n_tokens is not None:
        c = np.cumsum((ends - starts)[p])
        if len(c) and c[-1] > n_tokens:
            p = p[:int(np.searchsorted(c, n_tokens)) + 1]
    return starts[p], ends[p]


def splice_files(base, out, new, seed=0, buf_tokens=1 << 24, long_min=4096):
    """base's train documents in their order and the new sources' documents (new: [(label, tokens array, starts,
    ends)], each in its order) interleaved at seeded random positions into out's train.bin / train.mask.bin /
    train.docsrc.bin / docsrc.txt / long_docs.npy. Returns per-label stats and the order."""
    from . import mix_data as M
    from .next_pile import doc_mask
    base, out = Path(base), Path(out)
    labels = (base / "docsrc.txt").read_text().split()
    nl = [x[0] for x in new]
    assert not set(nl) & set(labels), nl
    labels_out = labels + nl
    bsrc = np.fromfile(base / "train.docsrc.bin", dtype=np.uint32)
    tr, mk = load(base / "train.bin"), np.memmap(base / "train.mask.bin", dtype=np.uint8, mode="r")
    ends = doc_ends(tr) if base != BASE else base_bounds()[1]
    starts = np.concatenate([[0], ends[:-1]]).astype(np.int64)
    assert len(bsrc) == len(starts) and len(mk) == len(tr), (len(bsrc), len(starts), len(mk), len(tr))
    rng = np.random.default_rng(seed)
    srcs, st, en = M.interleave([(starts, ends)] + [(s, e) for _, _, s, e in new], rng)
    arrays = [tr] + [x[1] for x in new]
    stats = {l: dict(tokens=0, trained=0, docs=0) for l in nl}
    docsrc = np.empty(len(srcs), np.uint32)
    longs, n = [], 0
    bk = srcs == 0
    # the base's documents keep their order: their entries' source labels, in order
    docsrc[bk] = bsrc
    for k, l in enumerate(nl):
        docsrc[srcs == k + 1] = len(labels) + k
    tmp = [Path(f"{out}/train.bin.part"), Path(f"{out}/train.mask.bin.part")]
    # base ranges are copied with plain reads (not the memory map: its pages would count in the process's memory)
    with open(tmp[0], "wb") as ft, open(tmp[1], "wb") as fm, open(base / "train.bin", "rb") as bt, \
            open(base / "train.mask.bin", "rb") as bm:
        i, N = 0, len(srcs)
        tb, mb, nb = [], [], 0
        while i < N:
            if srcs[i] == 0:                         # a run of consecutive base documents: one contiguous range
                j = i
                while j + 1 < N and srcs[j + 1] == 0 and st[j + 1] == en[j]:
                    j += 1
                a0, a1 = int(st[i]), int(en[j])
                if tb:
                    np.concatenate(tb).tofile(ft)
                    np.concatenate(mb).tofile(fm)
                    tb, mb, nb = [], [], 0
                bt.seek(4 * a0)
                bm.seek(a0)
                for q in range(a0, a1, buf_tokens):
                    q1 = min(a1, q + buf_tokens)
                    ft.write(bt.read(4 * (q1 - q)))
                    fm.write(bm.read(q1 - q))
                ln = en[i:j + 1] - st[i:j + 1]
                big = np.flatnonzero(ln >= long_min)
                if len(big):
                    pos = n + np.concatenate([[0], np.cumsum(ln)[:-1]])
                    longs += list(zip(pos[big].tolist(), ln[big].tolist()))
                n += a1 - a0
                i = j + 1
                continue
            k = int(srcs[i])
            d = np.asarray(arrays[k][st[i]:en[i]], dtype=np.uint32)
            m = doc_mask(d, "chat")
            if len(d) >= long_min:
                longs.append((n, len(d)))
            s_ = stats[nl[k - 1]]
            s_["tokens"] += len(d)
            s_["trained"] += int(m.sum())
            s_["docs"] += 1
            tb.append(d)
            mb.append(m)
            nb += len(d)
            n += len(d)
            i += 1
        if tb:
            np.concatenate(tb).tofile(ft)
            np.concatenate(mb).tofile(fm)
    os.replace(tmp[0], out / "train.bin")
    os.replace(tmp[1], out / "train.mask.bin")
    docsrc.tofile(out / "train.docsrc.bin")
    (out / "docsrc.txt").write_text("\n".join(labels_out) + "\n")
    np.save(out / "long_docs.npy", np.array(longs, np.int64).reshape(-1, 2))
    return stats, (srcs, st, en), n


def splice(a):
    from . import mix_data as M
    check_memory()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "READY").unlink(missing_ok=True)
    rng = np.random.default_rng(a.seed + 1)
    new, avail = [], {}
    for name, cfg in NEW.items():
        arr = load(tok_path(name, "train"))
        s, e = M.doc_bounds(arr)
        avail[name] = int(len(arr))
        s, e = pick(s, e, cfg["tokens"], rng)
        new.append((name, arr, s, e))
    stats, order, n = splice_files(BASE, OUT, new, a.seed)
    print(f"train: {n / 1e6:.1f}M tokens, {time.time() - t0:.0f}s", flush=True)
    check_memory()
    for p in sorted(BASE.glob("valid*.bin")):
        shutil.copyfile(p, OUT / p.name)
    from .next_pile import write_docs_masks
    for name in NEW:
        arr = load(tok_path(name, "valid"))
        s, e = M.doc_bounds(arr)
        write_docs_masks(OUT / f"valid_{name}", [arr], ["chat"], (np.zeros(len(s), np.int8), s, e))
    shutil.copyfile(BASE / "tokenizer.json", OUT / "tokenizer.json")
    write_meta(a, stats, order, n, avail, time.time() - t0)
    (OUT / "READY").write_text(f"{n}\n")


def done_info(name, split):
    p = Path(f"{text_path(name, split)}.done")
    return json.loads(p.read_text().strip().splitlines()[-1]) if p.exists() else None


def rebuild_cmds(seed=0):
    p = "" if PILE == "b" else f" --pile {PILE}"
    m = "uv run python -m phase0.next_pile2_add" + p
    return ([f"uv run --with pyarrow python -m phase0.next_pile2_add{p} tasks"] if PILE == "c" else []) + [
        f"{m} seen", f"uv run --with pyarrow python -m phase0.next_pile2_add{p} text", f"{m} tokenize --workers 2",
        f"{m} splice" + (f" --seed {seed}" if seed else ""), f"{m} starts"]


def write_meta(a, stats, order, n, avail, seconds):
    meta = json.loads((BASE / "meta.json").read_text())
    srcs, st, en = order
    ln = (en - st).astype(np.int64)
    old_n = meta["train_tokens"]
    added = sum(v["tokens"] for v in stats.values())
    assert n == old_n + added, (n, old_n, added)
    bn, on = BASE.name, OUT.name
    meta["source"] = on
    meta["base"] = dict(dir=f"data/{bn}", train_tokens=old_n, train_docs=meta["train_docs"],
                        note=f"{bn}'s train documents, unchanged and in their order, with the new sources "
                             "interleaved at seeded random positions (phase0/next_pile2_add.py)",
                        **({"base": meta["base"]} if "base" in meta else {}))
    meta["train_tokens"] = n
    meta["train_trained"] = meta["train_trained"] + sum(v["trained"] for v in stats.values())
    meta["train_docs"] = int(len(ln))
    longs = np.load(OUT / "long_docs.npy")
    meta["long_docs"] = int(len(longs))
    meta["long_doc_tokens"] = int(longs[:, 1].sum()) if len(longs) else 0
    lt = dict(ge_8k=int(ln[ln >= 8192].sum()), ge_32k=int(ln[ln >= 32768].sum()))
    meta["long_tokens"] = lt
    meta["long_shares"] = {k: round(v / n, 4) for k, v in lt.items()}
    for v in meta["sources"].values():
        v["share"] = round(v["train_tokens"] / n, 4)
    for k, (name, cfg) in enumerate(NEW.items()):
        m = srcs == k + 1
        s_ = stats[name]
        meta["sources"][name] = dict(
            group=cfg["group"], kind="chat", train_tokens=s_["tokens"], trained_tokens=s_["trained"],
            train_docs=s_["docs"], share=round(s_["tokens"] / n, 4), injected_docs=0, back_tokens=0,
            tokens_in_docs_ge_8k=int(ln[m & (ln >= 8192)].sum()), tokens_in_docs_ge_32k=int(ln[m & (ln >= 32768)].sum()),
            median_doc=int(np.median(ln[m])) if m.any() else 0,
            planned_tokens=int(cfg["tokens"]) if cfg["tokens"] else avail[name], fresh_tokens_available=avail[name],
            note=cfg["note"], license=cfg["license"], text=done_info(name, "train"), valid_text=done_info(name, "valid"),
            added_in=on)
    groups = {}
    for v in meta["sources"].values():
        g = groups.setdefault(v["group"], dict(train_tokens=0, share=0.0))
        g["train_tokens"] += v["train_tokens"]
        g["share"] = round(g["share"] + v["share"], 4)
    meta["groups"] = groups
    meta["valid_files"].update({nm: f"valid_{nm}.bin" for nm in NEW})
    if "added" in meta:
        meta["added_before"] = meta.get("added_before", []) + [dict(meta["added"], pile=bn)]
    meta["added"] = dict(sources=list(NEW), tokens=added, seed=a.seed, seconds=round(seconds), why=PILES[PILE]["why"])
    meta["rebuild"] = meta["rebuild"] + rebuild_cmds(a.seed)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    rows = "\n".join(f"| {k} | {v['group']} | {v['train_tokens'] / 1e6:.1f}M | {100 * v['share']:.2f} % | "
                     f"{v.get('planned_tokens', 0) / 1e6:.1f}M | {v['tokens_in_docs_ge_8k'] / 1e6:.1f}M | "
                     f"{v['tokens_in_docs_ge_32k'] / 1e6:.1f}M |" for k, v in meta["sources"].items())
    lic = "\n".join(f"- `{k}`: {v['license']}. {v['note']}." for k, v in NEW.items())
    (OUT / "README.md").write_text(f"""# data/{on}: {PILES[PILE]['title']}

{n / 1e6:.0f}M train tokens ({meta['train_trained'] / 1e6:.0f}M trained targets): data/{bn}'s {old_n / 1e6:.0f}M
(unchanged, in its order) and {added / 1e6:.1f}M of new multi-turn chat ({', '.join(NEW)}) interleaved at seeded random
positions. Built by phase0/next_pile2_add.py (docs/web_data.md "{on}"); {bn}'s layout (train.docsrc.bin /
docsrc.txt: {bn}'s names, then the new ones). Valid: {bn}'s files, plus valid_<new source>.bin. Tokens in
documents of >= 8k: {100 * lt['ge_8k'] / n:.1f} %, >= 32k: {100 * lt['ge_32k'] / n:.1f} %.

New sources ({PILES[PILE]['why']}):

{lic}

| source | group | train tokens | share | planned | in docs >= 8k | in docs >= 32k |
|---|---|---:|---:|---:|---:|---:|
{rows}

Rebuild ({bn} first, then):

```sh
{chr(10).join(rebuild_cmds(a.seed))}
```

Window starts: rebuild.sh.
""")
    print(json.dumps(dict(train=n, added={k: v["tokens"] for k, v in stats.items()}, groups=groups), indent=1))


# ---------------------------------------------------------------- starts

def long_starts_binary():
    from tern.compiler import build
    src = ROOT / "examples" / "long_starts.tern"
    out = ROOT / "build" / "long_starts"
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"long_starts.{os.getpid()}")
        build(src.read_text(), str(tmp), str(src))
        tmp.replace(out)
    return out


def s8_steps(added):
    return S8["steps"] + round(added / S8["T"])


def starts_cmds(exe, d, added):
    s8 = [str(exe), str(d), str(S8["T"]), "1", str(s8_steps(added)), str(S8["seed"]), *S8["args"],
          f"out={d}/s8_starts.npy"]
    s32 = [str(exe), str(d), str(S32["T"]), "1", str(S32["steps"]), str(S32["seed"]), *S32["args"],
           f"out={d}/s32_starts.npy"]
    return s8, s32


def starts(a):
    meta = json.loads((OUT / "meta.json").read_text())
    added = meta["added"]["tokens"]
    exe = long_starts_binary()
    rel = Path("data") / OUT.name
    s8, s32 = starts_cmds("./build/long_starts", rel, added)
    pre = "" if PILE == "b" else f"# data/{BASE.name} first: its rebuild.sh\n"
    body = "".join(f"nice {c}\n" for c in rebuild_cmds(a.seed)[:-1])
    (OUT / "rebuild.sh").write_text("#!/bin/zsh\nset -e\nexport TERN_THREADS=2\n" + pre + body +
                                    "nice uv run python -m tern.compiler examples/long_starts.tern -o build/long_starts\n"
                                    f"nice {' '.join(s8)}\nnice {' '.join(s32)}\necho DONE\n")
    os.chmod(OUT / "rebuild.sh", 0o755)
    for name, cmd in (("s8", starts_cmds(exe, OUT, added)[0]), ("s32", starts_cmds(exe, OUT, added)[1])):
        check_memory()
        t0 = time.time()
        r = subprocess.run(["nice", *cmd], capture_output=True, text=True, env=dict(os.environ, TERN_THREADS="2"))
        (OUT / f"{name}.log").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise SystemExit(f"long_starts {name} failed: {(r.stdout + r.stderr)[-800:]}")
        print(f"  {name}: {r.stdout.strip().splitlines()[-1][:400]} ({time.time() - t0:.0f}s)", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["tasks", "seen", "text", "tokenize", "splice", "starts"])
    p.add_argument("--pile", choices=sorted(PILES), default="b", help="b: next-pile2 -> next-pile2b; c: next-pile2b "
                   "-> next-pile2c")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--piece-mb", type=int, default=192)
    p.add_argument("--only", help="text / tokenize: comma-separated new sources")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    use(a.pile)
    work().mkdir(parents=True, exist_ok=True)
    dict(tasks=tasks, seen=seen, text=text, tokenize=tokenize, splice=splice, starts=starts)[a.stage](a)


if __name__ == "__main__":
    main()
