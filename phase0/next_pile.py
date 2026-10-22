"""The next pretraining corpus ("the next pile", docs/next_pretraining.md "What was built: data/next-pile"): data/mix's
sources, pile-v5's specialized sources, Wikipedia es / fr / de / pt / it, Europarl, tern code, chat, chain-of-thought,
and the new synthetic sources (self-correcting arithmetic traces, backtracking search, long-context recall), with the
3^11 tokenizer (data/next/tokenizer.json) as uint32 ids, in data/next-pile:

    train.bin, train.mask.bin      documents ending with <|endoftext|> (0), stratified-shuffled (phase0/mix_data.py);
                                   one mask byte per token, 1 = trained target (chat documents: their assistant
                                   turns, phase0/sft_data.py chat_mask; text: every token), 0 = not, among them every
                                   token right before a <|back|> (9): the wrong token the backspace removes
    valid.bin, valid.mask.bin      the mixed held-out set (the same shares, no injected errors)
    valid_<source>.bin (+ .mask)   all of a source's held-out documents (masks for the sources with chat documents);
                                   valid_backspace.*: FineWeb-Edu's held-out documents with injected errors
    long_docs.npy                  int64 [start, length] of the train documents of >= 4096 tokens (a long-context
                                   phase draws its windows from them)
    meta.json, README.md           sources, shares, token counts, repeats, how it was built
    READY                          the train token count, written last

Backspace in text (SequenceMatch, Cundy & Ermon 2023): in a share (--inject, 6 %) of the documents of the text sources,
1-3 tokens get a plausible wrong token inserted before them, followed by <|back|>: `prev WRONG <|back|> right`, the
wrong token one of the most frequent followers of `prev` (tok/followers.npz, counted on a sample of the train text),
masked out. The model's own confident mistakes (its argmax where it differs from the data) need a model forward per
document and are a later step (docs/next_pretraining.md).

Stages (each resumable: it skips what is already there; --force redoes it):

  text       data/next-pile/text/<name>.{train,valid}.txt: pile (pile-v5's caches decoded with the 32k tokenizer,
             without its image, books, pretrain, python and tern_code sources, which other sources cover), cot
             (phase0/cot_data.py problems), and the tern generators of examples/next_synth/main.tern (selfcorrect,
             search, passkey, mqar, bookqa); filler text for the recall sources in data/next-pile/tmp/
  tokenize   every source's text -> data/next-pile/tok/{train,valid}.<name>.bin (examples/tokenize.tern, uint32)
  followers  tok/followers.npz: the top followers of every token in a sample of the text sources' train tokens
  build      the files above

    uv run python -m phase0.next_pile text
    uv run python -m phase0.next_pile tokenize --workers 6
    uv run python -m phase0.next_pile followers
    uv run python -m phase0.next_pile build --tokens 1.3B

Python, not tern: it drives the tern programs (the generators, the encoder; tern has no process builtin), decodes
pile-v5's 32k token caches with HF tokenizers and works on the token files with numpy memmaps, as phase0/next_vocab.py.
"""

import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np

from ternary.corpus import DATA_DIR, EOT
from ternary.paths import ROOT
from . import mix_data as M
from .pile_v5 import wait_memory
from .web_data import count

OUT = DATA_DIR / "next-pile"
NEXT = DATA_DIR / "next"
TOK = NEXT / "tokenizer.json"
OLD_TOK = DATA_DIR / "mix" / "tokenizer.json"
CACHE = DATA_DIR / "raw-pile" / "cache"
EOT_B = EOT.encode()
EOT_ID, BACK_ID, N_SPECIAL = 0, 9, 17
ASSISTANT = 3
SYNTH = ROOT / "examples" / "next_synth"
LANGS = ["es", "fr", "de", "pt", "it"]

# pile-v5's sources left out of `pile`: image (feature rows the text corpus has none of), books / pretrain / python
# (spans of data/mix's Gutenberg, FineWeb-Edu / Wikipedia / Cosmopedia and Python text, here whole), tern_code (the
# repository's tern files: the `tern` source)
PILE_SKIP = {"image", "books", "pretrain", "python", "tern_code"}

# kind: "text" (every token trained) or "chat" (documents in the chat template: chat_mask); where: mix (data/mix/text),
# next (data/next/text), own (data/next-pile/text); inject: text-backspace errors go into its documents
SOURCES = {
    "fineweb-edu": dict(share=0.2402, kind="text", where="mix", inject=True, group="web"),
    "python": dict(share=0.14, kind="text", where="mix", inject=True, group="code"),
    "math": dict(share=0.13, kind="text", where="mix", inject=True, group="math"),
    "cosmopedia": dict(share=0.09, kind="text", where="mix", inject=True, group="web"),
    "wikipedia": dict(share=0.065, kind="text", where="mix", inject=True, group="web"),
    "gutenberg": dict(share=0.065, kind="text", where="mix", inject=True, group="books"),
    "tinystories": dict(share=0.015, kind="text", where="mix", inject=True, group="web"),
    **{f"wiki_{l}": dict(share=0.012, kind="text", where="next", inject=True, group="multilingual") for l in LANGS},
    "europarl": dict(share=0.01, kind="text", where="next", inject=True, group="multilingual"),
    "tern": dict(share=0.0018, kind="text", where="next", inject=False, group="code"),
    "chat": dict(share=0.05, kind="chat", where="mix", inject=False, group="chat"),
    "pile": dict(share=0.06, kind="chat", where="own", inject=False, group="pile-v5"),
    "cot": dict(share=0.006, kind="chat", where="own", inject=False, group="reasoning"),
    "selfcorrect": dict(share=0.03, kind="chat", where="own", inject=False, group="self-correction"),
    "search": dict(share=0.01, kind="chat", where="own", inject=False, group="search"),
    "passkey": dict(share=0.009, kind="text", where="own", inject=False, group="recall"),
    "mqar": dict(share=0.008, kind="text", where="own", inject=False, group="recall"),
    "bookqa": dict(share=0.01, kind="text", where="own", inject=False, group="recall"),
}
assert abs(sum(s["share"] for s in SOURCES.values()) - 1) < 1e-9, sum(s["share"] for s in SOURCES.values())

# the generated sources' text, MB (train, valid): ~5 % more tokens than their share of 1.3B needs (bytes / token: traces
# ~1.85, recall ~4.3-4.6, cot ~1.8; measured), so they do not repeat
SYNTH_MB = {"selfcorrect": (76, 1), "search": (25, 0.5), "passkey": (56, 1.5), "mqar": (49, 1.5), "bookqa": (58, 1.5),
            "cot": (15, 0.5)}

NOTES = {
    "fineweb-edu": "FineWeb-Edu (data/mix/text)", "python": "SmolLM-Corpus python-edu (data/mix/text)",
    "math": "FineMath 4+ (data/mix/text)", "cosmopedia": "Cosmopedia v2 (data/mix/text)",
    "wikipedia": "English Wikipedia 2023-11-01 (data/mix/text)",
    "gutenberg": "Project Gutenberg books, whole (data/mix/text): the long documents of a 4-8k phase",
    "tinystories": "TinyStories (data/mix/text)",
    **{f"wiki_{l}": f"Wikipedia ({l}) 2023-11-01, one shard (data/next/text, phase0/next_vocab.py)" for l in LANGS},
    "europarl": "Europarl v7, the non-English side of 5 pairs, 40 sentences per document (data/next/text)",
    "tern": "this repository's *.tern files and docs/LANGUAGE.md (data/next/text; ~10 % of the files held out)",
    "chat": "SmolTalk conversations in the chat template (data/mix/text), loss on the assistant turns",
    "pile": "pile-v5's specialized sources (reasoning, chat, dictionaries, translation, tern pairs, textbooks; "
            "phase0/pile_v5.py) decoded from data/raw-pile/cache with the 32k tokenizer, without " +
            ", ".join(sorted(PILE_SKIP)),
    "cot": "phase0/cot_data.py problems (add / sub / mul / cmp / word with digit-by-digit traces), half spelled "
           "(with its always-passing check), in the chat template",
    "selfcorrect": "examples/next_synth/arith.tern: column arithmetic on numbers aligned with leading zeros, every "
                   "result checked by recomputing it another way; ~40 % of the traces with a slip (wrong digit, "
                   "dropped carry / borrow, misaligned column, forgotten shift) that the check catches, then a redo; "
                   "~12 % with a digit corrected by <|back|>",
    "search": "examples/next_synth/search.tern: countdown / 24, mazes, 4x4 sudoku with depth-first traces that back "
              "up from dead ends (Stream of Search), then a check of the solution",
    "passkey": "examples/next_synth/recall.tern: pass keys planted in 1k-8k tokens of filler text (FineWeb-Edu, "
               "Wikipedia, Cosmopedia), asked at the end",
    "mqar": "examples/next_synth/recall.tern: 8-120 key : value pairs, filler, then queries (multi-query associative "
            "recall), 1k-8k tokens",
    "bookqa": "examples/next_synth/recall.tern: a 1k-8k-token Gutenberg passage, then a question on a sentence of its "
              "first 30 % (how it goes on, the next sentence, which of two sentences appeared)",
}


def text_path(name, split):
    w = SOURCES[name]["where"]
    if w == "mix":
        return M.path_of(split, name)
    return (NEXT if w == "next" else OUT) / "text" / f"{name}.{split}.txt"


def tok_path(name, split):
    return OUT / "tok" / f"{split}.{name}.bin"


# ---------------------------------------------------------------- text

def write_docs(path, docs):
    n = 0
    tmp = Path(f"{path}.part")
    with open(tmp, "w", encoding="utf-8") as f:
        for d in docs:
            d = d.replace(EOT, " ").strip()
            if d:
                f.write(d + EOT)
                n += 1
    os.replace(tmp, path)
    return n


def text_pile():
    """pile-v5's cached sources (but PILE_SKIP) decoded: {split: docs}, shuffled; {source: train docs} counts."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(OLD_TOK))
    out, used = {}, {}
    for split in ("train", "valid"):
        docs = []
        for f in sorted(CACHE.glob(f"*.{split}.bin")):
            name = f.name.split(".")[0]
            if name in PILE_SKIP:
                continue
            ids = np.fromfile(f, dtype=np.uint16)
            s, e = M.doc_bounds(ids)
            pieces = [ids[a:b - 1].tolist() for a, b in zip(s, e) if b - 1 > a]
            dec = [d for d in tok.decode_batch(pieces, skip_special_tokens=False) if "<|reserved_0|>" not in d]
            docs += dec
            used.setdefault(name, {})[split] = len(dec)
        random.Random(3).shuffle(docs)
        out[split] = docs
    return out, used


def text_cot(mb, seed):
    """phase0/cot_data.py problems in the chat template, about mb MB: half plain, half spelled (operand digits and the
    check step, as pile-v5's arith_spell), shuffled together."""
    from . import cot_data as CD
    docs = []
    for k, spell in enumerate((False, True)):
        nb = 0
        for _, q, t, ans in CD.problems(10 ** 8, seed + 7 * k, spell=spell):
            docs.append(f"<|user|>{q}<|end|><|assistant|>{CD.THINK} {t} {CD.UNTHINK} {ans}<|end|>")
            nb += len(docs[-1]) + len(EOT)
            if nb >= mb * 1e6 / 2:
                break
    random.Random(seed).shuffle(docs)
    return docs


def synth_binary():
    """build/next_synth: examples/next_synth/main.tern compiled, unless it is newer than its sources."""
    from tern.compiler import build
    out = ROOT / "build" / "next_synth"
    srcs = sorted(SYNTH.glob("*.tern"))
    if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in srcs):
        out.parent.mkdir(parents=True, exist_ok=True)
        print("compiling examples/next_synth/main.tern ...", flush=True)
        tmp = out.with_name(f"next_synth.{os.getpid()}")
        build((SYNTH / "main.tern").read_text(), str(tmp), str(SYNTH / "main.tern"))
        tmp.replace(out)
    return out


def filler_files():
    """data/next-pile/tmp/filler.{train,valid}.txt: text for the recall sources (FineWeb-Edu, Wikipedia, Cosmopedia:
    20 MB of each source's train text from its middle, its whole valid text)."""
    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    paths = {s: tmp / f"filler.{s}.txt" for s in ("train", "valid")}
    if all(p.exists() for p in paths.values()):
        return paths
    for split, p in paths.items():
        with open(p, "wb") as f:
            for name in ("fineweb-edu", "wikipedia", "cosmopedia"):
                src = M.path_of(split, name)
                skip = src.stat().st_size // 2 if split == "train" else 0
                docs, _ = take_docs(src, 20 << 20 if split == "train" else 4 << 20, skip)
                for b in docs:
                    f.write(b + EOT_B)
    return paths


def take_docs(path, n_bytes, skip=0):
    out, nb, pos = [], 0, 0
    for d in M.text_docs(path):
        b = d.encode()
        pos += len(b) + len(EOT_B)
        if pos <= skip or not b.strip():
            continue
        out.append(b)
        nb += len(b)
        if nb >= n_bytes:
            break
    return out, pos


def synth_jobs():
    fill = filler_files()
    books = {"train": M.path_of("train", "gutenberg"), "valid": M.path_of("valid", "gutenberg")}
    jobs = []
    for name in ("selfcorrect", "search", "passkey", "mqar", "bookqa"):
        for k, split in enumerate(("train", "valid")):
            mb = SYNTH_MB[name][k]
            seed = {"selfcorrect": 1, "search": 2, "passkey": 3, "mqar": 4, "bookqa": 5}[name] + 1000 * k
            extra = [str(fill[split])] if name in ("passkey", "mqar") else [str(books[split])] if name == "bookqa" else []
            jobs.append((name, split, [name, str(text_path(name, split)), str(int(mb * 1e6)), str(seed), *extra]))
    return jobs


def text(a):
    (OUT / "text").mkdir(parents=True, exist_ok=True)
    info_p = OUT / "text" / "info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    if a.force or not text_path("pile", "train").exists():
        t0 = time.time()
        docs, used = text_pile()
        for split in ("train", "valid"):
            write_docs(text_path("pile", split), docs[split])
        info["pile"] = dict(sources=used, seconds=round(time.time() - t0))
        print(f"  pile: {len(docs['train'])} train / {len(docs['valid'])} valid docs from {sorted(used)}", flush=True)
    for k, split in enumerate(("train", "valid")):
        if a.force or not text_path("cot", split).exists():
            write_docs(text_path("cot", split), text_cot(SYNTH_MB["cot"][k], 11 + 10 ** 6 * k))
            print(f"  cot {split}: {text_path('cot', split).stat().st_size / 1e6:.1f} MB", flush=True)
    exe = synth_binary()
    todo = [j for j in synth_jobs() if a.force or not Path(f"{text_path(j[0], j[1])}.done").exists()]
    running = []
    while todo or running:
        while todo and len(running) < max(1, a.workers):
            name, split, argv = todo.pop(0)
            running.append((name, split, subprocess.Popen([str(exe), *argv], stdout=subprocess.PIPE, text=True),
                            time.time()))
        time.sleep(0.5)
        for r in list(running):
            name, split, p, t0 = r
            if p.poll() is None:
                continue
            running.remove(r)
            out = p.stdout.read().strip()
            if p.returncode:
                raise SystemExit(f"next_synth {name} {split} failed ({p.returncode}): {out[-500:]}")
            stats = json.loads(out.splitlines()[-1])
            info.setdefault(name, {})[split] = dict(stats, seconds=round(time.time() - t0, 1))
            Path(f"{text_path(name, split)}.done").write_text(out + "\n")
            print(f"  {name} {split}: {stats}", flush=True)
    info_p.write_text(json.dumps(info, indent=1) + "\n")


# ---------------------------------------------------------------- tokenize

def tokenize(a):
    M.PIECE_BYTES = a.piece_mb << 20          # tokenize.tern's peak memory grows with its piece (~2.5 GB at 256 MB)
    (OUT / "tok").mkdir(parents=True, exist_ok=True)
    (OUT / "tok" / "meta.json").write_text(json.dumps(dict(dtype="uint32")))     # (read_tokens: the width)
    for name in SOURCES:
        for split in ("train", "valid"):
            src, out = text_path(name, split), tok_path(name, split)
            stamp = Path(f"{out}.src")
            sig = f"{src} {src.stat().st_size} {int(src.stat().st_mtime)}"
            if out.exists() and stamp.exists() and stamp.read_text() == sig and not a.force:
                continue
            wait_memory()
            t0 = time.time()
            ids = M.tokenize(TOK, src, out, a.workers)
            stamp.write_text(sig)
            print(f"  {split}.{name}: {len(ids) / 1e6:.1f}M tokens from {src.stat().st_size / 1e6:.0f} MB in "
                  f"{time.time() - t0:.0f}s", flush=True)


def load(name, split):
    p = tok_path(name, split)
    return np.memmap(p, dtype=np.uint32, mode="r") if p.stat().st_size else np.zeros(0, np.uint32)


# ---------------------------------------------------------------- followers (plausible wrong tokens)

def followers(a, per_source=3_000_000, top=8):
    """tok/followers.npz: for every token the `top` most frequent next tokens (ids >= N_SPECIAL, counts >= 2) in the
    first per_source tokens of each injected source's train tokens, as CSR (offsets, nexts, counts)."""
    out = OUT / "tok" / "followers.npz"
    if out.exists() and not a.force:
        return
    wait_memory()
    t0 = time.time()
    keys = []
    V = 3 ** 11
    for name, s in SOURCES.items():
        if s["inject"]:
            ids = np.asarray(load(name, "train")[:per_source], dtype=np.int64)
            keys.append(ids[:-1] * V + ids[1:])
    k, c = np.unique(np.concatenate(keys), return_counts=True)
    prev, nxt = k // V, k % V
    keep = (c >= 2) & (prev >= N_SPECIAL) & (nxt >= N_SPECIAL)
    prev, nxt, c = prev[keep], nxt[keep], c[keep]
    order = np.lexsort((-c, prev))                      # by prev, then most frequent first
    prev, nxt, c = prev[order], nxt[order], c[order]
    first = np.r_[0, np.flatnonzero(np.diff(prev)) + 1]
    rank = np.arange(len(prev)) - np.repeat(first, np.diff(np.r_[first, len(prev)]))
    sel = rank < top
    prev, nxt, c = prev[sel], nxt[sel], c[sel]
    offsets = np.searchsorted(prev, np.arange(V + 1)).astype(np.int64)
    uni = np.bincount(np.concatenate([np.asarray(load(n, "train")[:per_source]) for n, s in SOURCES.items()
                                      if s["inject"]]), minlength=V)
    uni[:N_SPECIAL] = 0
    frequent = np.argsort(-uni)[:2000].astype(np.int64)
    np.savez(out, offsets=offsets, nexts=nxt.astype(np.int64), counts=c.astype(np.int64), frequent=frequent)
    print(f"followers: {len(nxt)} pairs over {int((np.diff(offsets) > 0).sum())} tokens in {time.time() - t0:.0f}s")


class Injector:
    """Plausible errors corrected with <|back|>: insert [wrong, 9] before a token, wrong a frequent follower of the
    token before it (not the token itself)."""

    def __init__(self, fl, rng):
        self.off, self.nx, self.ct, self.freq, self.rng = fl["offsets"], fl["nexts"], fl["counts"], fl["frequent"], rng

    def wrong(self, prev, right):
        a, b = self.off[prev], self.off[prev + 1]
        cand, w = self.nx[a:b], self.ct[a:b].astype(np.float64)
        ok = cand != right
        if ok.any():
            cand, w = cand[ok], w[ok]
            return int(cand[self.rng.choice(len(cand), p=w / w.sum())])
        while True:
            t = int(self.freq[self.rng.integers(len(self.freq))])
            if t != right:
                return t

    def __call__(self, d):
        """The document with 1-3 errors (more for longer documents) and their corrections; (ids, positions of the
        wrong tokens)."""
        n = len(d)
        k = 1 + (n > 2000) + (n > 8000)
        cand = np.flatnonzero((d[1:-1] >= N_SPECIAL) & (d[:-2] >= N_SPECIAL)) + 1
        if len(cand) == 0:
            return d, []
        pos = np.sort(self.rng.choice(cand, size=min(k, len(cand)), replace=False))
        parts, wrongs, last = [], [], 0
        for i in pos:
            parts += [d[last:i], np.array([self.wrong(int(d[i - 1]), int(d[i])), BACK_ID], np.uint32)]
            wrongs.append(i + 2 * len(wrongs))
            last = i
        parts.append(d[last:])
        return np.concatenate(parts).astype(np.uint32), wrongs


# ---------------------------------------------------------------- build

def doc_mask(d, kind):
    """The loss mask of one document: chat documents their assistant turns, text every token; 0 on every token
    right before a <|back|>."""
    from .sft_data import chat_mask
    m = chat_mask(d) if kind == "chat" and (d == ASSISTANT).any() else np.ones(len(d), np.uint8)
    b = np.flatnonzero(d == BACK_ID)
    m[b[b > 0] - 1] = 0
    return m


def pick_rep(starts, ends, n_tokens, rng):
    """Whole documents totalling about n_tokens: seeded shuffles of all of them, one after the other (the later
    passes repeat), cut where n_tokens is reached."""
    ss, es, tot = [], [], 0
    while tot < n_tokens and len(starts):
        p = rng.permutation(len(starts))
        s, e = starts[p], ends[p]
        c = np.cumsum(e - s)
        if c[-1] <= n_tokens - tot:
            ss.append(s)
            es.append(e)
            tot += int(c[-1])
            continue
        keep = int(np.searchsorted(c, n_tokens - tot)) + 1
        ss.append(s[:keep])
        es.append(e[:keep])
        tot += int(c[keep - 1])
    if not ss:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(ss), np.concatenate(es)


def write_docs_masks(stem, arrays, kinds, order, inject=None, rate=0.0, rng=None, long_min=None, buf_tokens=16 << 20):
    """Documents (source index, start, end) of arrays into stem.bin (uint32) and stem.mask.bin; with an injector, a
    share `rate` of the documents of the sources it names get errors. Returns (tokens, trained, per-source stats,
    long documents [start, length])."""
    srcs, st, en = order
    n = trained = 0
    stats = [dict(tokens=0, trained=0, docs=0, injected_docs=0, back=0) for _ in arrays]
    longs = []
    tb, mb, nb = [], [], 0
    with open(f"{stem}.bin.part", "wb") as f, open(f"{stem}.mask.bin.part", "wb") as fm:
        for k, s, e in zip(srcs.tolist(), st.tolist(), en.tolist()):
            d = np.asarray(arrays[k][s:e], dtype=np.uint32)
            if inject is not None and inject[k] and rng.random() < rate:
                d, _ = inject[k](d)
                stats[k]["injected_docs"] += 1
            m = doc_mask(d, kinds[k])
            if long_min and len(d) >= long_min:
                longs.append((n + nb, len(d)))
            tb.append(d)
            mb.append(m)
            nb += len(d)
            st_k = stats[k]
            st_k["tokens"] += len(d)
            st_k["trained"] += int(m.sum())
            st_k["docs"] += 1
            st_k["back"] += int((d == BACK_ID).sum())
            if nb >= buf_tokens:
                np.concatenate(tb).tofile(f)
                np.concatenate(mb).tofile(fm)
                n, tb, mb, nb = n + nb, [], [], 0
        if tb:
            np.concatenate(tb).tofile(f)
            np.concatenate(mb).tofile(fm)
            n += nb
    os.replace(f"{stem}.bin.part", f"{stem}.bin")
    os.replace(f"{stem}.mask.bin.part", f"{stem}.mask.bin")
    trained = sum(s["trained"] for s in stats)
    return n, trained, stats, np.array(longs, np.int64).reshape(-1, 2)


def lengths(arr):
    s, e = M.doc_bounds(arr)
    ln = e - s
    if not len(ln):
        return {}
    q = np.percentile(ln, [10, 50, 90, 99])
    return dict(docs=int(len(ln)), p10=int(q[0]), median=int(q[1]), p90=int(q[2]), p99=int(q[3]), max=int(ln.max()),
                ge_4096=int((ln >= 4096).sum()))


def build(a):
    (OUT / "READY").unlink(missing_ok=True)
    wait_memory()
    names = list(SOURCES)
    tr = {n: load(n, "train") for n in names}
    va = {n: load(n, "valid") for n in names}
    bounds = {n: M.doc_bounds(tr[n]) for n in names}
    have = {n: int(len(tr[n])) for n in names}
    share = {n: SOURCES[n]["share"] for n in names}
    total = min(count(a.tokens), *(have[n] * a.max_repeat / share[n] for n in names))
    if total < count(a.tokens):
        short = min(names, key=lambda n: have[n] / share[n])
        print(f"warning: {short} ({have[short] / 1e6:.1f}M tokens) limits the mix to {total / 1e6:.0f}M tokens at "
              f"<= {a.max_repeat}x")
    total = int(total)
    rng = np.random.default_rng(a.seed)
    parts = [pick_rep(*bounds[n], int(total * share[n]), rng) for n in names]
    order = M.interleave(parts, rng)
    fl = np.load(OUT / "tok" / "followers.npz")
    inj = Injector(fl, np.random.default_rng(a.seed + 1))
    kinds = [SOURCES[n]["kind"] for n in names]
    t0 = time.time()
    n_train, trained, st, longs = write_docs_masks(
        OUT / "train", [tr[n] for n in names], kinds, order, inject=[inj if SOURCES[n]["inject"] else None for n in names],
        rate=a.inject, rng=np.random.default_rng(a.seed + 2), long_min=4096)
    np.save(OUT / "long_docs.npy", longs)
    print(f"train: {n_train / 1e6:.1f}M tokens ({trained / 1e6:.1f}M trained) in {time.time() - t0:.0f}s", flush=True)
    vparts = [M.pick(*M.doc_bounds(va[n]), int(count(a.valid_tokens) * share[n]), rng) if len(va[n]) else
              (np.zeros(0, np.int64), np.zeros(0, np.int64)) for n in names]
    n_valid, v_trained, vst, _ = write_docs_masks(OUT / "valid", [va[n] for n in names], kinds,
                                                  M.interleave(vparts, rng))
    # per-source valid files (masks for the sources with chat documents), and valid_backspace
    for k, n in enumerate(names):
        d = np.asarray(va[n])
        d.tofile(OUT / f"valid_{n}.bin")
        if kinds[k] == "chat" or (d == BACK_ID).any():
            s, e = M.doc_bounds(d)
            np.concatenate([doc_mask(d[x:y], kinds[k]) for x, y in zip(s, e)] or [np.zeros(0, np.uint8)]).tofile(
                OUT / f"valid_{n}.mask.bin")
    fw = va["fineweb-edu"]
    s, e = M.doc_bounds(fw)
    order_bs = (np.zeros(len(s), np.int8), s, e)
    vinj = Injector(fl, np.random.default_rng(a.seed + 3))
    nb_valid, _, bst, _ = write_docs_masks(OUT / "valid_backspace", [fw], ["text"], order_bs, inject=[vinj], rate=1.0,
                                           rng=np.random.default_rng(a.seed + 4))
    (OUT / "tokenizer.json").write_bytes(TOK.read_bytes())
    info_p = OUT / "text" / "info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    for n in names:                                # the generators' statistics (examples/next_synth/main.tern)
        for split in ("train", "valid"):
            done = Path(f"{text_path(n, split)}.done")
            if done.exists():
                info.setdefault(n, {})[split] = json.loads(done.read_text().strip().splitlines()[-1])
    src = {}
    for k, n in enumerate(names):
        tx = text_path(n, "train")
        rep = st[k]["tokens"] / max(1, have[n])
        src[n] = dict(group=SOURCES[n]["group"], kind=SOURCES[n]["kind"], target_share=share[n],
                      share=round(st[k]["tokens"] / n_train, 4), train_tokens=st[k]["tokens"],
                      trained_tokens=st[k]["trained"], train_docs=st[k]["docs"], unique_tokens=have[n],
                      repeat=round(rep, 3), injected_docs=st[k]["injected_docs"], back_tokens=st[k]["back"],
                      valid_tokens=int(len(va[n])), text=str(tx),
                      text_bytes=tx.stat().st_size, lengths=lengths(tr[n]), note=NOTES[n],
                      generator=info.get(n))
    groups = {}
    for n, v in src.items():
        g = groups.setdefault(v["group"], dict(train_tokens=0, share=0.0))
        g["train_tokens"] += v["train_tokens"]
        g["share"] = round(g["share"] + v["share"], 4)
    docs_with_back = sum(v["injected_docs"] for v in src.values())
    meta = dict(
        source="next-pile", encoder="tern", dtype="uint32", vocab_size=M.vocab_size(TOK),
        tokenizer="data/next/tokenizer.json (3^11 = 177147 tokens; docs/next_pretraining.md)",
        special_tokens={t["content"]: t["id"] for t in json.loads(TOK.read_text())["added_tokens"]},
        train_tokens=n_train, train_trained=trained, valid_tokens=n_valid, valid_trained=v_trained,
        seed=a.seed, max_repeat=a.max_repeat, inject_rate=a.inject, docs_with_text_back=docs_with_back,
        train_docs=int(sum(v["train_docs"] for v in src.values())), long_docs=int(len(longs)),
        long_doc_tokens=int(longs[:, 1].sum()) if len(longs) else 0,
        groups=groups, sources=src, valid_files={n: f"valid_{n}.bin" for n in names},
        valid_backspace=dict(tokens=nb_valid, back=bst[0]["back"], note="FineWeb-Edu's held-out documents, each with "
                             "1-3 injected errors (the train set's rule), for measuring <|back|>"),
        layout=__doc__.split("\n\n")[1].strip(),
        rebuild=["uv run python -m phase0.next_vocab text   # data/next/text (wiki_*, europarl, tern), if missing",
                 "uv run python -m phase0.next_pile text", "uv run python -m phase0.next_pile tokenize",
                 "uv run python -m phase0.next_pile followers",
                 f"uv run python -m phase0.next_pile build --tokens {a.tokens} --seed {a.seed}"])
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    (OUT / "README.md").write_text(readme(meta))
    (OUT / "READY").write_text(f"{n_train}\n")
    print(json.dumps(dict(train=n_train, valid=n_valid, groups=groups), indent=1))


def readme(meta):
    rows = "\n".join(f"| {n} | {v['group']} | {v['train_tokens'] / 1e6:.1f}M | {100 * v['share']:.2f} % | "
                     f"{v['unique_tokens'] / 1e6:.1f}M | {v['repeat']:.2f} | {v['valid_tokens'] / 1e6:.2f}M | "
                     f"{v['note']} |" for n, v in meta["sources"].items())
    gb = sum(p.stat().st_size for p in OUT.glob("*.bin")) / 1e9
    return f"""# data/next-pile: the next pretraining corpus

{meta['train_tokens'] / 1e6:.0f}M train tokens ({meta['train_trained'] / 1e6:.0f}M trained targets), {meta['valid_tokens'] / 1e6:.2f}M mixed
valid tokens; uint32 ids of the 3^11 tokenizer (tokenizer.json = data/next/tokenizer.json); {gb:.1f} GB of token and
mask files. Built by phase0/next_pile.py (docs/next_pretraining.md "What was built: data/next-pile", docs/web_data.md).

{meta['layout']}

| source | group | train tokens | share | unique tokens | repeat | valid | what |
|---|---|---:|---:|---:|---:|---:|---|
{rows}

Documents with injected text errors (`wrong <|back|> right`): {meta['docs_with_text_back']} of {meta['train_docs']}
({100 * meta['docs_with_text_back'] / max(1, meta['train_docs']):.1f} %); documents of >= 4096 tokens: {meta['long_docs']}
({meta['long_doc_tokens'] / 1e6:.0f}M tokens, long_docs.npy).

Rebuild:

```sh
{chr(10).join(meta['rebuild'])}
```

Train on it: `hybrid_int_train train RUN data=data/next-pile vocab=177147 ...` (train.mask.bin / valid.mask.bin
are read as the loss masks).
"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["text", "tokenize", "followers", "build"])
    p.add_argument("--tokens", default="1.3B", help="build: train tokens (fewer if a source would repeat more)")
    p.add_argument("--valid-tokens", default="2M")
    p.add_argument("--max-repeat", type=float, default=2.0, help="build: at most this many passes over a source")
    p.add_argument("--inject", type=float, default=0.06, help="build: share of text documents with <|back|> errors")
    p.add_argument("--piece-mb", type=int, default=192, help="tokenize: text handed to tokenize.tern at a time")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    dict(text=text, tokenize=tokenize, followers=followers, build=build)[a.stage](a)


if __name__ == "__main__":
    main()
