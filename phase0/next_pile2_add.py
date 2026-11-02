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
    for name in ("ultrachat_mt", "oasst2_mt"):
        done = Path(f"{text_path(name, 'train')}.done")
        if name not in only or (done.exists() and not a.force):
            continue
        check_memory()
        t0 = time.time()
        stats = dict(rows=0, single_turn=0, seen=0, too_long=0) if name == "ultrachat_mt" else dict(threads=0, seen=0)
        docs = ultrachat(first, stats) if name == "ultrachat_mt" else oasst(full, stats)
        nb = int(NEW[name]["tokens"] * NEW[name]["bpt"] * 1.3) if NEW[name]["tokens"] else 1 << 40
        f = Filter(grams=eval_grams_cached())
        st = write_split(docs, text_path(name, "train"), text_path(name, "valid"), nb, VALID_BYTES, f)
        st.update(source=stats, filter=f.stats, seconds=round(time.time() - t0))
        done.write_text(json.dumps(st) + "\n")
        print(f"  {name}: {st}", flush=True)
    if "refer" in only:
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


def write_meta(a, stats, order, n, avail, seconds):
    meta = json.loads((BASE / "meta.json").read_text())
    srcs, st, en = order
    ln = (en - st).astype(np.int64)
    old_n = meta["train_tokens"]
    added = sum(v["tokens"] for v in stats.values())
    assert n == old_n + added, (n, old_n, added)
    meta["source"] = "next-pile2b"
    meta["base"] = dict(dir="data/next-pile2", train_tokens=old_n, train_docs=meta["train_docs"],
                        note="next-pile2's train documents, unchanged and in their order, with the new sources "
                             "interleaved at seeded random positions (phase0/next_pile2_add.py)")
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
            added_in="next-pile2b")
    groups = {}
    for v in meta["sources"].values():
        g = groups.setdefault(v["group"], dict(train_tokens=0, share=0.0))
        g["train_tokens"] += v["train_tokens"]
        g["share"] = round(g["share"] + v["share"], 4)
    meta["groups"] = groups
    meta["valid_files"].update({nm: f"valid_{nm}.bin" for nm in NEW})
    meta["added"] = dict(sources=list(NEW), tokens=added, seed=a.seed, seconds=round(seconds),
                         why="follow-up turns that depend on earlier ones (the demo model repeated its first answer)")
    meta["rebuild"] = meta["rebuild"] + ["uv run python -m phase0.next_pile2_add seen",
                                         "uv run --with pyarrow python -m phase0.next_pile2_add text",
                                         "uv run python -m phase0.next_pile2_add tokenize --workers 2",
                                         f"uv run python -m phase0.next_pile2_add splice --seed {a.seed}",
                                         "uv run python -m phase0.next_pile2_add starts"]
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    rows = "\n".join(f"| {k} | {v['group']} | {v['train_tokens'] / 1e6:.1f}M | {100 * v['share']:.2f} % | "
                     f"{v.get('planned_tokens', 0) / 1e6:.1f}M | {v['tokens_in_docs_ge_8k'] / 1e6:.1f}M | "
                     f"{v['tokens_in_docs_ge_32k'] / 1e6:.1f}M |" for k, v in meta["sources"].items())
    (OUT / "README.md").write_text(f"""# data/next-pile2b: next-pile2 plus multi-turn chat

{n / 1e6:.0f}M train tokens ({meta['train_trained'] / 1e6:.0f}M trained targets): data/next-pile2's {old_n / 1e6:.0f}M
(unchanged, in its order) and {added / 1e6:.1f}M of new multi-turn chat ({', '.join(NEW)}) interleaved at seeded random
positions. Built by phase0/next_pile2_add.py (docs/web_data.md "next-pile2b"); next-pile2's layout (train.docsrc.bin /
docsrc.txt: next-pile2's names, then the new ones). Valid: next-pile2's files, plus valid_<new source>.bin. Tokens in
documents of >= 8k: {100 * lt['ge_8k'] / n:.1f} %, >= 32k: {100 * lt['ge_32k'] / n:.1f} %.

New sources: follow-up turns that depend on earlier ones (the demo model repeated its first answer on follow-ups).

| source | group | train tokens | share | planned | in docs >= 8k | in docs >= 32k |
|---|---|---:|---:|---:|---:|---:|
{rows}

Rebuild (next-pile2 first, then):

```sh
{chr(10).join(meta['rebuild'][-5:])}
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
    rel = Path("data/next-pile2b")
    s8, s32 = starts_cmds("./build/long_starts", rel, added)
    (OUT / "rebuild.sh").write_text("#!/bin/zsh\nset -e\nexport TERN_THREADS=2\n"
                                    "nice uv run python -m phase0.next_pile2_add seen\n"
                                    "nice uv run --with pyarrow python -m phase0.next_pile2_add text\n"
                                    "nice uv run python -m phase0.next_pile2_add tokenize --workers 2\n"
                                    "nice uv run python -m phase0.next_pile2_add splice\n"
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
    p.add_argument("stage", choices=["seen", "text", "tokenize", "splice", "starts"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--piece-mb", type=int, default=192)
    p.add_argument("--only", help="text / tokenize: comma-separated new sources")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    work().mkdir(parents=True, exist_ok=True)
    dict(seen=seen, text=text, tokenize=tokenize, splice=splice, starts=starts)[a.stage](a)


if __name__ == "__main__":
    main()
