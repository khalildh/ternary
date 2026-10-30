"""data/next-pile2's converters (phase0/next_pile2.py text): each source's documents as text, streamed, in the order
they are written (the first ones held out as valid). The chat template is mix_data's (<|user|>...<|end|>...).
"""

import random
from pathlib import Path

from ternary.corpus import DATA_DIR
from . import mix_data as M
from .next_pile2 import MIXRAW, RAW, HFRAW, raw_path, FETCH, STREAM, stream_path
from .next_pile2_io import clean, jsonl_rows, parquet_texts

MIXTEXT = DATA_DIR / "mix" / "text"
NEXTTEXT = DATA_DIR / "next" / "text"


def raw_files(name):
    return [raw_path(name, f) for _, f in FETCH.get(name, [])]


def from_parquet(files, column="text", min_chars=50):
    for f in files:
        for t in parquet_texts(f, column):
            yield clean(t, min_chars)


# the documents next-pile could hold, by text (their exact copies are excluded by hash)
def mix_excluded(name):
    return [MIXTEXT / f"{name}.{s}.txt" for s in ("train", "valid")] + \
        ([MIXTEXT / "chat.sft_heldout.txt"] if name == "chat" else [])


def web(name):
    files = {"fineweb-edu": [DATA_DIR / "fineweb-edu" / "raw" / "shard_00005.parquet"] + raw_files("fineweb-edu"),
             "cosmopedia": sorted((MIXRAW / "cosmopedia").glob("*.parquet")),
             "wikipedia": sorted((MIXRAW / "wikipedia").glob("*.parquet")) + raw_files("wikipedia"),
             "python": sorted((MIXRAW / "python").glob("*.parquet")),
             "math": sorted((MIXRAW / "math").glob("*.parquet")) + raw_files("math")}[name]
    mc = dict(wikipedia=500, python=100).get(name, 50)
    return from_parquet(files, min_chars=mc)


def gutenberg():
    for f in sorted((MIXRAW / "gutenberg").glob("*.parquet")) + raw_files("gutenberg"):
        for t in parquet_texts(f, "text"):
            yield M.doc(t, M.SOURCES["gutenberg"])


def wiki_lang(lang):
    """The pile-v5 shard's articles after the first 61 MB that phase0/next_vocab.py took (its valid + train)."""
    from .next_vocab import WIKI
    nb = 0
    for t in parquet_texts(HFRAW / "wikimedia" / "wikipedia" / WIKI[lang], "text"):
        if len(t) < 500:
            continue
        if nb < 61 << 20:
            nb += len(t.encode())
            continue
        yield clean(t)


def chat(seed=7):
    """SmolTalk conversations: the subsets' local files (data/mix/raw/chat, magpie-ultra shard 1), a file drawn at
    random by its size for each conversation."""
    import pyarrow.parquet as pq
    files = sorted((MIXRAW / "chat").glob("*.parquet")) + raw_files("chat")
    its = [(b for bt in pq.ParquetFile(f).iter_batches(batch_size=512, columns=["messages"])
            for b in bt.column(0).to_pylist()) for f in files]
    w = [f.stat().st_size for f in files]
    rng = random.Random(seed)
    while its:
        k = rng.choices(range(len(its)), weights=w)[0]
        try:
            yield M.chat_doc(next(its[k]))
        except StopIteration:
            its.pop(k)
            w.pop(k)


def common_pile(name, min_chars=200, path=None):
    for r in jsonl_rows(path or raw_files(name)[0]):
        t = clean(r["text"], min_chars)
        if t is None:
            continue
        if name == "stack-edu":
            md = r["metadata"]
            t = f"File: {md.get('repo_name', '')}{md.get('path', '')} ({md.get('language', '')})\n\n{t}"
        yield t


def stack_files():
    """stack-edu's files: the streamed prefixes (one per language) and the downloaded TypeScript file."""
    return [stream_path("stack-edu", f) for _, f in STREAM["stack-edu"]] + raw_files("stack-edu")


def stack_edu(long_bytes, short_bytes, long_min=30_000):
    """stack-edu's files of >= long_min bytes (~8k tokens) and the others, each language's file giving an equal part of
    long_bytes and short_bytes, in the files' order (the languages interleaved by the build's shuffle)."""
    files = stack_files()
    lb, sb = long_bytes // len(files), short_bytes // len(files)
    for f in files:
        nl = ns = 0
        for t in common_pile("stack-edu", path=f):
            n = len(t.encode())
            if n >= long_min and nl < lb:
                nl += n
                yield t
            elif n < long_min and ns < sb:
                ns += n
                yield t
            if nl >= lb and ns >= sb:
                break


def commits():
    """CommitPackFT Python: the file before, the commit message, the file after."""
    for r in jsonl_rows(raw_files("commits")[0]):
        old, new, msg = r.get("old_contents") or "", r.get("new_contents") or "", (r.get("message") or "").strip()
        if not new.strip() or not msg or old == new:
            continue
        path = r.get("new_file") or r.get("old_file") or "file.py"
        before = f"```python\n{old.rstrip()}\n```" if old.strip() else "(a new file)"
        yield clean(f"File {path}, before:\n{before}\n\nCommit message: {msg}\n\nFile {path}, after:\n```python\n"
                    f"{new.rstrip()}\n```")


def math500():
    p = raw_path("math500", "test.jsonl")
    return {" ".join(r["problem"].split()) for r in jsonl_rows(p)} if p.exists() else set()


def _chosen(st):
    comps = st.get("completions") or []
    ch = st.get("chosen_completion")
    return st.get("human_completion") or (comps[ch] if ch is not None and ch < len(comps) else None)


def prm800k(per_problem=4):
    """PRM800K's rated solutions in the chat template. Phase 1 (alternatives per step): each step as written, a step
    rated -1 followed by `Check: this step is wrong. Redo.` and the chosen (or human) step. Phase 2 (rated until the
    first wrong step, finish_reason found_error): the steps, the wrong one, `Check: this step is wrong. Redo from the
    start.`, then a fully correct solution of the problem (a rated one, else MATH's reference solution). At most
    per_problem documents of a problem; MATH-500 problems left out."""
    held, used, sols = math500(), {}, {}
    for f in raw_files("prm800k"):                  # the correct solutions, for the redos of phase 2
        for r in jsonl_rows(f):
            lab, q = r.get("label") or {}, r.get("question") or {}
            key = " ".join((q.get("problem") or "").split())
            if lab.get("finish_reason") == "solution" and key not in sols:
                cs = [_chosen(st) for st in lab.get("steps") or []]
                if cs and all(c is not None and (c.get("rating") or 0) >= 0 for c in cs):
                    sols[key] = "\n".join((c.get("text") or "").strip() for c in cs)
            if key and key not in sols and q.get("ground_truth_solution"):
                sols.setdefault("gt:" + key, q["ground_truth_solution"].strip())
    for f in raw_files("prm800k"):
        for r in jsonl_rows(f):
            q = r.get("question") or {}
            prob = (q.get("problem") or "").strip()
            key = " ".join(prob.split())
            if not prob or key in held or used.get(key, 0) >= per_problem:
                continue
            lab = r.get("label") or {}
            out, wrong = [], 0
            if lab.get("finish_reason") == "solution":
                for st in lab.get("steps") or []:
                    bad = [c for c in st.get("completions") or [] if c.get("rating") == -1]
                    good = _chosen(st)
                    if good is None:
                        break
                    if bad and good.get("rating") != -1:
                        out.append(bad[0]["text"].strip() + "\nCheck: this step is wrong. Redo.")
                        wrong += 1
                    out.append((good.get("text") or "").strip())
            elif lab.get("finish_reason") == "found_error":
                steps = lab.get("steps") or []
                redo = sols.get(key) or sols.get("gt:" + key)
                if not steps or redo is None:
                    continue
                for st in steps[:-1]:
                    c = _chosen(st) or (st.get("completions") or [{}])[0]
                    out.append((c.get("text") or "").strip())
                bad = [c for c in steps[-1].get("completions") or [] if c.get("rating") == -1]
                if not bad:
                    continue
                out += [bad[0]["text"].strip() + "\nCheck: this step is wrong. Redo from the start.", redo]
                wrong = 1
            if not out or not wrong:
                continue
            used[key] = used.get(key, 0) + 1
            yield f"<|user|>{clean(prob, 1)}<|end|><|assistant|>{clean(chr(10).join(out), 1)}<|end|>"


# ---------------------------------------------------------------- pile-v5's raw sources, the rows it did not sample

def unsampled(path, columns, p, seed, batch=1024):
    """The rows of a parquet file that pile_v5.parquet_rows(path, columns, p, seed) leaves out (the same random draws,
    in the same order, the complement kept)."""
    import pyarrow.parquet as pq
    r = random.Random(seed)
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch, columns=columns):
        for row in b.to_pylist():
            if not r.random() < p:
                yield row


def conv(turns):
    """[(role, text)] in the chat template (assistant text may hold the think markers)."""
    from .pile_v5 import clean as pclean
    parts = [f"<|{r}|>{t if r == 'assistant' else pclean(t)}<|end|>" for r, t in turns if (t or "").strip()]
    return "".join(parts) if any(p.startswith("<|assistant|>") for p in parts) else None


def chatraw(seed=21, max_chars=6000):
    """pile-v5's UltraChat, smol-smoltalk, NuminaMath-CoT (GSM8K items left out) and CoT-Collection rows that its
    seeded samples did not take (p and seeds of phase0/pile_v5.py), interleaved at random."""
    from .pile_v5 import boxed, msgs_conv, think
    hf = lambda repo, f: HFRAW / repo / f  # noqa: E731

    def msgs(path, p, s):
        for r in unsampled(path, ["messages"], p, s):
            c = msgs_conv(r["messages"])
            yield conv(c) if c else None

    def numina():
        keep = {"orca_math", "math", "synthetic_math"}
        for r in unsampled(hf("AI-MO/NuminaMath-CoT", "data/train-00000-of-00005.parquet"),
                           ["source", "problem", "solution"], 0.5, 2):
            b = boxed(r["solution"]) if r["source"] in keep and len(r["solution"]) < 1600 else None
            yield conv([("user", r["problem"]), ("assistant", think(r["solution"], f"The answer is ${b}$."))]) if b \
                else None

    def cotc():
        for r in unsampled(hf("kaist-ai/CoT-Collection", "en/train/0000.parquet"), ["source", "target", "rationale"],
                           0.08, 3):
            if r["rationale"] and r["target"]:
                yield conv([("user", r["source"]), ("assistant", think(r["rationale"], r["target"]))])

    its = [msgs(hf("HuggingFaceH4/ultrachat_200k", "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"), 0.5, 19),
           msgs(hf("HuggingFaceTB/smol-smoltalk", "data/train-00000-of-00004.parquet"), 0.5, 12), numina(), cotc()]
    rng = random.Random(seed)
    while its:
        k = rng.randrange(len(its))
        try:
            d = next(its[k])
        except StopIteration:
            its.pop(k)
            continue
        if d is not None and len(d) <= max_chars:
            yield d
