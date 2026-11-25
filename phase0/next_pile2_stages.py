"""data/next-pile2's text stage (phase0/next_pile2.py): the converters' jobs in worker processes, then the tern
generators (examples/next_synth/main.tern, new seeds) on fresh filler and books."""

import json
import subprocess
import time
from multiprocessing import get_context
from pathlib import Path

from . import next_pile2_text as T
from .next_pile2_src import OUT, SOURCES, text_bytes, text_path

VALID_MB = dict(text=4, books=8, gen=1)


def valid_bytes(name):
    s = SOURCES[name]
    return int((VALID_MB["gen"] if s.get("gen") else VALID_MB["books"] if s["group"] == "books" else
                VALID_MB["text"]) * 1e6)


def docs_of(name):
    """(documents, exclude-paths, extra keep) of a converted source."""
    if name in ("fineweb-edu", "cosmopedia", "wikipedia", "python", "math"):
        return T.web(name), T.mix_excluded(name), None
    if name == "gutenberg":
        return T.gutenberg(), T.mix_excluded(name), None
    if name.startswith("wiki_"):
        return T.wiki_lang(name[5:]), [T.NEXTTEXT / f"{name}.{s}.txt" for s in ("train", "valid")], None
    if name == "chat":
        return T.chat(), T.mix_excluded(name), None
    if name == "stack-edu":
        return T.stack_edu(int(60e6 * 3.7 * 1.25), int(20e6 * 3.7 * 1.25)), [], None
    if name == "books1929":
        from .next_pile2_books import BookDedup
        return T.common_pile(name, 20000), [], BookDedup()
    if name in ("arxiv", "doab"):
        return T.common_pile(name), [], None
    return dict(commits=T.commits, prm800k=T.prm800k, chatraw=T.chatraw)[name](), [], None


def convert(name):
    from .next_pile2_io import Filter, text_hashes, write_split
    t0 = time.time()
    docs, excl, extra = docs_of(name)
    f = Filter(exclude=text_hashes(excl))
    keep = f if extra is None else (lambda d: f(d) and extra(d))
    st = write_split(docs, text_path(name, "train"), text_path(name, "valid"), text_bytes(name), valid_bytes(name),
                     keep)
    st.update(filter=f.stats, seconds=round(time.time() - t0))
    if extra is not None:
        st.update(book_duplicates=extra.dups, dup_shares=extra.shares)
    Path(f"{text_path(name, 'train')}.done").write_text(json.dumps(st) + "\n")
    return name, {k: v for k, v in st.items() if k != "dup_shares"}


def text(a):
    (OUT / "text").mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    conv = [n for n, s in SOURCES.items() if not s.get("gen") and (only is None or n in only)
            and (a.force or not Path(f"{text_path(n, 'train')}.done").exists())]
    if conv:
        with get_context("spawn").Pool(max(1, a.workers), maxtasksperchild=1) as pool:
            for name, st in pool.imap_unordered(convert, conv):
                print(f"  {name}: {st}", flush=True)
    gen = [n for n, s in SOURCES.items() if s.get("gen") and (only is None or n in only)]
    if gen:
        generate(a, gen)


# ---------------------------------------------------------------- the generators

SEEDS = dict(selfcorrect=101, search=102, passkey=103, mqar=104, bookqa=105, passkey_long=106, mqar_long=107,
             bookqa_long=108, cot=109)


def take(src, f, n_bytes, skip=0):
    from .next_pile import take_docs
    docs, _ = take_docs(src, n_bytes, skip)
    for b in docs:
        f.write(b + b"<|endoftext|>")


def inputs():
    """tmp/filler.{train,valid}.txt (fresh FineWeb-Edu, Wikipedia, Cosmopedia text: 20 MB of each source's train text
    from its middle, 4 MB of its valid text) and tmp/books.{train,valid}.txt (fresh Gutenberg and pre-1929 books)."""
    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    paths = {k: {s: tmp / f"{k}.{s}.txt" for s in ("train", "valid")} for k in ("filler", "books")}
    for split in ("train", "valid"):
        if not paths["filler"][split].exists():
            with open(paths["filler"][split], "wb") as f:
                for n in ("fineweb-edu", "wikipedia", "cosmopedia"):
                    src = text_path(n, split)
                    take(src, f, 20 << 20 if split == "train" else 4 << 20,
                         src.stat().st_size // 2 if split == "train" else 0)
        if not paths["books"][split].exists():
            with open(paths["books"][split], "wb") as f:
                for n, mb in (("gutenberg", 100), ("books1929", 60)):
                    take(text_path(n, split), f, (mb if split == "train" else 8) << 20)
    return paths


def generate(a, names):
    from .next_pile import synth_binary, text_cot, write_docs
    for k, split in enumerate(("train", "valid")):
        p = text_path("cot", split)
        if "cot" in names and (a.force or not Path(f"{p}.done").exists()):
            nb = text_bytes("cot", 1.08) if split == "train" else valid_bytes("cot")
            n = write_docs(p, text_cot(nb / 1e6, SEEDS["cot"] + 10 ** 6 * k))
            Path(f"{p}.done").write_text(json.dumps(dict(docs=n, bytes=p.stat().st_size)) + "\n")
    exe, fill = synth_binary(), inputs()
    jobs = []
    for name in names:
        if name == "cot":
            continue
        mode = name.replace("_long", "")
        for k, split in enumerate(("train", "valid")):
            p = text_path(name, split)
            if not a.force and Path(f"{p}.done").exists():
                continue
            nb = text_bytes(name, 1.08) if split == "train" else valid_bytes(name)
            extra = [str(fill["books" if mode == "bookqa" else "filler"][split])] if mode in ("passkey", "mqar",
                                                                                               "bookqa") else []
            if name.endswith("_long"):
                extra += ["8000", "32000"]
            jobs.append((name, split, [str(exe), mode, str(p), str(nb), str(SEEDS[name] + 1000 * k), *extra]))
    running = []
    while jobs or running:
        while jobs and len(running) < max(1, a.workers):
            name, split, argv = jobs.pop(0)
            running.append((name, split, subprocess.Popen(argv, stdout=subprocess.PIPE, text=True), time.time()))
        time.sleep(0.5)
        for r in list(running):
            name, split, p, t0 = r
            if p.poll() is None:
                continue
            running.remove(r)
            out = p.stdout.read().strip()
            if p.returncode:
                raise SystemExit(f"next_synth {name} {split} failed ({p.returncode}): {out[-500:]}")
            stats = dict(json.loads(out.splitlines()[-1]), seconds=round(time.time() - t0, 1))
            Path(f"{text_path(name, split)}.done").write_text(json.dumps(stats) + "\n")
            print(f"  {name} {split}: {stats}", flush=True)
