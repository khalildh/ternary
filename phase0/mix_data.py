"""A mixed pretraining corpus (web text, Python, math, synthetic textbooks, Wikipedia, books, stories, chat) in
data/mix/: tokenizer.json, train.bin, valid.bin, valid_<source>.bin, meta.json (docs/web_data.md, "Mixed corpus").
The tokenizer reserves the chat template's special tokens at ids 1..16 (SPECIALS); chat documents use them.

Stages (each reuses the output of the previous ones; run them in order, or `all`):

  fetch       download a few parquet shards per source (data/mix/raw/<source>/) and write each source's documents as
              <|endoftext|>-separated text: data/mix/text/<source>.{valid,train}.txt. The validation documents are
              never in train (first documents of the stream, or a separate shard / file).
  vocab       train candidate tokenizers in tern (examples/train_tokenizer.tern) on a balanced sample of the training
              text (same token shares as the mix), at several vocabulary sizes; for each, bytes/token per source on
              the validation text and the number of tokens rarer than --rare-count in a ~110M-token mixed sample
              (a different part of the training text). Writes data/mix/vocab/<V>/tokenizer.json and report.json.
  build       with the chosen tokenizer (--vocab): tokenize every source in tern (examples/tokenize.tern), then
              interleave documents in the target shares into train.bin (stratified: each source's documents are
              shuffled with a fixed seed and placed at evenly spread random positions, so every prefix of train.bin
              has the target mix), valid.bin (mixed, --valid-tokens) and valid_<source>.bin (all of a source's
              validation documents).

    uv run --with pyarrow python -m phase0.mix_data fetch
    uv run --with pyarrow python -m phase0.mix_data vocab --sizes 16384,32768,49152,65535
    uv run --with pyarrow python -m phase0.mix_data build --vocab 32768
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from ternary.corpus import DATA_DIR, EOT, read_tokens, write_tokens
from .web_data import count, run_tern, tern_binary

OUT = DATA_DIR / "mix"
EOT_B = EOT.encode()

# share: of train.bin tokens. bpt: bytes/token guess (sizes the text to fetch; overshoot via --slack).
# files: parquet files of the repo in reading order; valid_file: a separate file for validation (else the first
# documents of the stream are held out).
SOURCES = {
    "fineweb-edu": dict(
        share=0.25, bpt=4.6, repo="karpathy/fineweb-edu-100b-shuffle", column="text", license="odc-by",
        files=[f"shard_{i:05d}.parquet" for i in range(12)], valid_file="shard_01822.parquet",
        raw=DATA_DIR / "fineweb-edu" / "raw",
        note="FineWeb-Edu (Common Crawl pages rated educational), shuffled; valid = shard 1822 as data/fineweb-edu"),
    "python": dict(
        share=0.25, bpt=3.3, repo="Avelina/python-edu-cleaned", column="text",
        license="odc-by (dataset); file contents under their GitHub repositories' licenses (The Stack v2 terms)",
        files=[f"data/train-{i:05d}-of-00027.parquet" for i in range(27)], min_chars=100,
        note="SmolLM-Corpus python-edu with the file contents (HuggingFaceTB/smollm-corpus python-edu only holds "
             "Software Heritage blob ids; bigcode/the-stack-smol is gated)"),
    "math": dict(
        share=0.20, bpt=3.9, repo="HuggingFaceTB/finemath", column="text", license="odc-by",
        files=[f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in range(64)],
        note="FineMath 4+ (math web pages with LaTeX, classifier score >= 4)"),
    "cosmopedia": dict(
        share=0.12, bpt=4.7, repo="HuggingFaceTB/smollm-corpus", column="text", license="odc-by",
        files=[f"cosmopedia-v2/train-{i:05d}-of-00104.parquet" for i in range(104)],
        note="Cosmopedia v2 (synthetic textbooks, stories, articles by Mixtral)"),
    "wikipedia": dict(
        share=0.08, bpt=4.5, repo="wikimedia/wikipedia", column="text", license="cc-by-sa-3.0, gfdl",
        files=[f"20231101.en/train-{i:05d}-of-00041.parquet" for i in range(41)], min_chars=500,
        note="English Wikipedia 2023-11-01 (articles under 500 characters dropped)"),
    "gutenberg": dict(
        share=0.07, bpt=4.3, repo="manu/project_gutenberg", column="text",
        license="public domain in the USA (Project Gutenberg eBooks; PG license headers / footers stripped)",
        files=None, prefix="data/en-", min_chars=20000, clean="gutenberg",
        note="Project Gutenberg English books, text between the *** START / *** END markers"),
    "tinystories": dict(
        share=0.03, bpt=4.2, repo="roneneldan/TinyStories (TinyStoriesV2-GPT4)", license="cdla-sharing-1.0",
        local=(DATA_DIR / "TinyStoriesV2-GPT4-train.txt", DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"),
        note="TinyStories V2 (GPT-4 stories), the text in data/"),
    "chat": dict(
        share=0.07, bpt=4.2, repo="HuggingFaceTB/smoltalk", column="messages", kind="chat",
        license="apache-2.0 (smol-magpie-ultra, smol-constraints, smol-rewrite, smol-summarize, "
                "everyday-conversations); odc-by (self-oss-instruct)",
        subsets=["smol-magpie-ultra", "smol-constraints", "smol-rewrite", "smol-summarize", "everyday-conversations",
                 "self-oss-instruct"],
        heldout_docs=2000,
        note="SmolTalk conversations (train split) as <|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|>; "
             "subsets drawn at random in proportion to their size. Left out: metamathqa-50k and numina-cot-100k "
             "(GSM8K / MetaMathQA are reserved for post-training and eval), openhermes-100k (includes MetaMath), "
             "longalign, apigen-80k, systemchats-30k / explore-instruct-rewriting (licenses unclear), the test "
             "splits. chat.sft_heldout.txt: the next 2000 conversations after valid, never in train."),
}
for _n, _c in SOURCES.items():     # chat takes 7%; the others are scaled down proportionally
    if _n != "chat":
        _c["share"] = round(_c["share"] * (1 - SOURCES["chat"]["share"]), 4)
MIN_CHARS = 50
# special tokens after <|endoftext|> = 0, at ids 1..16 (stable for post-training; part of the vocabulary size)
SPECIALS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|think|>", "<|/think|>",
            *(f"<|reserved_{i}|>" for i in range(10))]
DOC_BATCH = 1024


def path_of(src, name):
    return OUT / "text" / f"{name}.{src}.txt"


# ---------------------------------------------------------------- fetch

_PG_START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
_PG_END = re.compile(r"\n[^\n]*\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", re.I)
_PG_PRODUCED = re.compile(r"\A(\s*(Produced by|Transcribed by|E-text prepared by|This e-?text|Transcriber)[^\n]*"
                          r"(\n[^\n]+)*\n)+", re.I)
_PG_TAIL = re.compile(r"\n[^\n]*End of (the |this )?Project Gutenberg[\s\S]{0,300}\Z", re.I)


def clean_gutenberg(t):
    """The book between the *** START / *** END markers (None if they are missing), without a leading 'Produced
    by ...' paragraph."""
    s, e = _PG_START.search(t), _PG_END.search(t)
    if not s or not e or e.start() <= s.end():
        return None
    return _PG_TAIL.sub("", _PG_PRODUCED.sub("", t[s.end():e.start()].strip()))


def doc(t, cfg):
    if not t:
        return None
    if cfg.get("clean") == "gutenberg":
        t = clean_gutenberg(t)
        if t is None:
            return None
    for sp in (EOT, *SPECIALS):     # (the encoders treat a special token inside a document differently)
        t = t.replace(sp, " ")
    t = t.replace("\r\n", "\n").strip()
    return t if len(t) >= cfg.get("min_chars", MIN_CHARS) else None


def clean_turn(t):
    for sp in (EOT, *SPECIALS):
        t = t.replace(sp, " ")
    return t.replace("\r\n", "\n").strip()


def chat_doc(msgs):
    """A conversation as one document of the chat template (None without a user and an assistant turn)."""
    parts, roles = [], set()
    for m in msgs or []:
        role, c = m.get("role"), clean_turn(m.get("content") or "")
        if role in ("system", "user", "assistant") and c:
            parts.append(f"<|{role}|>{c}<|end|>")
            roles.add(role)
    return "".join(parts) if {"user", "assistant"} <= roles else None


def chat_docs(name, cfg, used, seed=0):
    """Conversations of the subsets' train files, a subset drawn at random (weights: its parquet bytes) for each
    conversation."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    sizes = {s.rfilename: s.size for s in HfApi().dataset_info(cfg["repo"], files_metadata=True).siblings}
    names = list(sizes)

    def subset(sub):
        for f in sorted(n for n in names if n.startswith(f"data/{sub}/train-")):
            used.append(f)
            for b in pq.ParquetFile(download(name, cfg, f)).iter_batches(batch_size=DOC_BATCH, columns=["messages"]):
                for msgs in b.column(0).to_pylist():
                    if (d := chat_doc(msgs)) is not None and len(d) >= MIN_CHARS:
                        yield d

    subs = list(cfg["subsets"])
    its = {s: subset(s) for s in subs}
    rng = np.random.default_rng(seed)
    w = np.array([sum(v for n, v in sizes.items() if n.startswith(f"data/{s}/train-")) for s in subs], float)
    while subs:
        k = rng.choice(len(subs), p=w / w.sum())
        try:
            yield next(its[subs[k]])
        except StopIteration:
            subs.pop(k)
            w = np.delete(w, k)


def repo_files(cfg):
    if cfg.get("files") is not None:
        return cfg["files"]
    from huggingface_hub import HfApi
    names = [s.rfilename for s in HfApi().dataset_info(cfg["repo"]).siblings]
    return sorted(n for n in names if n.startswith(cfg["prefix"]))


def download(name, cfg, fname):
    raw = cfg.get("raw", OUT / "raw" / name)
    local = raw / (fname.replace("/", "__") if cfg.get("kind") == "chat" else Path(fname).name)
    if not local.exists():
        from huggingface_hub import hf_hub_download
        t0 = time.time()
        print(f"  downloading {cfg['repo']}/{fname} ...", end="", flush=True)
        tmp = hf_hub_download(cfg["repo"], fname, repo_type="dataset", local_dir=OUT / "raw" / "_hub")
        raw.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, local)
        print(f" {local.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
    return local


def parquet_docs(name, cfg, files, used):
    import pyarrow.parquet as pq
    for f in files:
        used.append(f)
        for b in pq.ParquetFile(download(name, cfg, f)).iter_batches(batch_size=DOC_BATCH, columns=[cfg["column"]]):
            for t in b.column(0).to_pylist():
                if (d := doc(t, cfg)) is not None:
                    yield d


def text_docs(path):
    """The documents of an <|endoftext|>-separated text file, streamed."""
    rest = ""
    with open(path, encoding="utf-8", newline="") as f:
        while chunk := f.read(16 << 20):
            parts = (rest + chunk).split(EOT)
            rest = parts.pop()
            yield from parts
    yield rest


def write_docs(docs, path, n_bytes, held=None):
    """Documents into path until n_bytes of text; (bytes, docs). held: a set of document hashes; the hashes of the
    documents written are added to it, and documents already in it are skipped (exact duplicates of held-out ones)."""
    nb = nd = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for d in docs:
            b = d.encode()
            if held is not None:
                h = hashlib.blake2b(b, digest_size=16).digest()
                if h in held:
                    continue
                held.add(h)
            f.write(b + EOT_B)
            nb, nd = nb + len(b), nd + 1
            if nb >= n_bytes:
                break
    return nb, nd


def fetch(a):
    total = count(a.tokens) * a.slack
    for name, cfg in SOURCES.items():
        if a.only and name not in a.only.split(","):
            continue
        tr, va = path_of("train", name), path_of("valid", name)
        want_tr = int(total * cfg["share"] * cfg["bpt"])
        want_va = int(count(a.source_valid_tokens) * cfg["bpt"])
        if tr.exists() and va.exists() and not a.force:
            print(f"{name}: have {tr.stat().st_size / 1e6:.0f} MB train text")
            continue
        t0, used, held = time.time(), [], set()
        print(f"{name}: {want_tr / 1e6:.0f} MB train + {want_va / 1e6:.1f} MB valid text", flush=True)
        if "local" in cfg:
            clean = lambda p: (d for t in text_docs(p) if (d := doc(t, cfg)) is not None)  # noqa: E731
            vb = write_docs(clean(cfg["local"][1]), va, want_va, held)
            tb = write_docs(clean(cfg["local"][0]), tr, want_tr, held)
            used = [str(p.name) for p in cfg["local"]]
        elif cfg.get("kind") == "chat":   # valid, then held-out conversations for post-training eval, then train
            it = chat_docs(name, cfg, used)
            vb = write_docs(it, va, want_va, held)
            hb = write_docs((d for _, d in zip(range(cfg["heldout_docs"]), it)), OUT / "text" / "chat.sft_heldout.txt",
                            1 << 62, held)
            print(f"  held out {hb[1]} conversations ({hb[0] / 1e6:.1f} MB) -> text/chat.sft_heldout.txt")
            tb = write_docs(it, tr, want_tr, held)
        elif "valid_file" in cfg:
            vb = write_docs(parquet_docs(name, cfg, [cfg["valid_file"]], used), va, want_va, held)
            tb = write_docs(parquet_docs(name, cfg, repo_files(cfg), used), tr, want_tr, held)
        else:   # the first documents of the stream are validation, the rest train
            it = parquet_docs(name, cfg, repo_files(cfg), used)
            vb = write_docs(it, va, want_va, held)
            tb = write_docs(it, tr, want_tr, held)
        if tb[0] < want_tr:
            print(f"  warning: only {tb[0] / 1e6:.0f} MB of train text")
        info = dict(files=sorted(set(used)), train_bytes=tb[0], train_docs=tb[1], valid_bytes=vb[0], valid_docs=vb[1])
        (OUT / "text" / f"{name}.json").write_text(json.dumps(info, indent=1))
        print(f"  {name}: train {tb[0] / 1e6:.0f} MB / {tb[1]} docs, valid {vb[0] / 1e6:.1f} MB / {vb[1]} docs, "
              f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- tokenize helpers

PIECE_BYTES = 384 << 20     # tokenize.tern's peak memory grows with the file (~10 GB for 1.3 GB of text)


def tokenize(tok_path, txt, out, workers=None):
    """examples/tokenize.tern on a text file, in pieces of whole documents of at most ~PIECE_BYTES; the ids (in the
    format of out's directory, which tokenize.tern records in its meta.json: uint16 memory-mapped, trit11 decoded
    into memory, uint32 memory-mapped)."""
    workers = workers or os.cpu_count() or 8
    if os.path.getsize(txt) <= PIECE_BYTES:
        run_tern("tokenize", tok_path, txt, out, workers)
    else:
        piece, part = Path(f"{out}.piece.txt"), Path(f"{out}.piece.bin")
        open(out, "wb").close()
        docs, more = text_docs(txt), True
        while more:
            more = False
            with open(piece, "wb") as t:
                nb = 0
                for d in docs:
                    b = d.encode()
                    t.write(b + EOT_B)
                    nb += len(b) + len(EOT_B)
                    if nb >= PIECE_BYTES:
                        more = True
                        break
            run_tern("tokenize", tok_path, piece, part, workers)
            write_tokens(out, np.asarray(read_tokens(part)), append=True)   # (trit11: block-aligned)
        piece.unlink()
        part.unlink()
    ids = read_tokens(out)
    return ids if isinstance(ids, np.ndarray) else np.asarray(ids)


def sample_text(out, total_tokens, skip_bytes=None, plain=False):
    """A mixed text file with the target token shares (bytes = share * tokens * bpt per source), from the start of
    each source's training text after skip_bytes[source]. Returns the bytes taken per source. plain: the chat
    template's special tokens become newlines (the tokenizer's training text: they are atomic tokens, and their
    pieces '<|', 'user', '|>' must not be counted as words)."""
    sp = re.compile("|".join(re.escape(t) for t in SPECIALS).encode())
    taken = {}
    with open(out, "wb") as f:
        for name, cfg in SOURCES.items():
            want, nb, skip = int(total_tokens * cfg["share"] * cfg["bpt"]), 0, (skip_bytes or {}).get(name, 0)
            pos = 0
            for d in text_docs(path_of("train", name)):
                b = d.encode()
                pos += len(b)
                if pos <= skip or not b:
                    continue
                if plain:
                    b = sp.sub(b"\n", b).strip()
                f.write(b + EOT_B)
                nb += len(b)
                if nb >= want:
                    break
            taken[name] = pos
            if nb < want:
                print(f"  warning: sample: {name} has only {nb / 1e6:.0f} MB")
    return taken


def doc_stats(ids):
    """(text tokens, documents) of a token file: each document ends with <|endoftext|> = 0."""
    nd = int(np.count_nonzero(ids == 0))
    return len(ids) - nd, nd


def valid_bpt(tok_path, tmp):
    """Bytes per token (documents' UTF-8 bytes / their tokens, separators excluded) per source's validation text."""
    res = {}
    for name in SOURCES:
        va = path_of("valid", name)
        ids = tokenize(tok_path, va, tmp / f"v_{name}.bin")
        nt, nd = doc_stats(ids)
        res[name] = round((va.stat().st_size - nd * len(EOT_B)) / nt, 3)
    return res


# ---------------------------------------------------------------- vocab

def vocab_size(tok_path):
    j = json.loads(Path(tok_path).read_text())
    return 1 + max([*j["model"]["vocab"].values(), *(t["id"] for t in j.get("added_tokens", []))])


def vocab(a):
    sizes = [int(s) for s in a.sizes.split(",")]
    vd, tmp = OUT / "vocab", OUT / "tmp"
    vd.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    tern_binary("tokenize")
    tern_binary("train_tokenizer")
    tok_txt, rare_txt = tmp / "tok_sample.txt", tmp / "rare_sample.txt"
    if not tok_txt.exists() or a.force:
        taken = sample_text(tok_txt, count(a.tokenizer_bytes) / 4.2, plain=True)
        (tmp / "tok_sample.json").write_text(json.dumps(taken))
    taken = json.loads((tmp / "tok_sample.json").read_text())
    if not rare_txt.exists() or a.force:
        sample_text(rare_txt, count(a.rare_tokens), skip_bytes=taken)
    print(f"tokenizer sample {tok_txt.stat().st_size / 1e6:.0f} MB, rare-token sample "
          f"{rare_txt.stat().st_size / 1e6:.0f} MB")
    report = json.loads((vd / "report.json").read_text()) if (vd / "report.json").exists() else {}
    refs = {"tinystories-8192": DATA_DIR / "tokenizer.json", "fineweb-edu-32768": DATA_DIR / "fineweb-edu" / "tokenizer.json"}
    for label, p in [*((str(v), None) for v in sizes), *refs.items()]:
        if label in report and not a.force:
            continue
        r = {}
        if p is None:
            v = int(label)
            p = vd / label / "tokenizer.json"
            p.parent.mkdir(exist_ok=True)
            t0 = time.time()
            exe = tern_binary("train_tokenizer")
            res = subprocess.run(["/usr/bin/time", "-l", str(exe), str(tok_txt), str(p), str(v), str(a.workers), "0",
                                  ",".join(SPECIALS)],
                                 capture_output=True, text=True)
            if res.returncode:
                raise SystemExit(res.stdout[-500:] + res.stderr[-1000:])
            m = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
            r.update(train_seconds=round(time.time() - t0, 1), train_peak_gb=round(int(m.group(1)) / 1e9, 2) if m else None)
            print(f"V={v}: trained in {r['train_seconds']}s, peak {r['train_peak_gb']} GB", flush=True)
        r["bytes_per_token"] = valid_bpt(p, tmp)
        ids = tokenize(p, rare_txt, tmp / "rare.bin")
        vs = vocab_size(p)
        counts = np.bincount(ids, minlength=vs)
        n = len(ids)
        # scale the threshold to a 110M-token run: a token seen < rare_count times per 110M tokens
        thr = a.rare_count * n / 110e6
        r.update(vocab=vs, rare_sample_tokens=n, rare_sample_bytes_per_token=round(rare_txt.stat().st_size / n, 3),
                 rare_tokens=int(np.count_nonzero(counts[1:] < thr)), unused_tokens=int(np.count_nonzero(counts[1:] == 0)),
                 embed_params_768=vs * 768)
        del ids
        report[label] = r
        print(label, json.dumps(r), flush=True)
        (vd / "report.json").write_text(json.dumps(report, indent=1))


# ---------------------------------------------------------------- build

def doc_bounds(ids):
    """Start and end (exclusive, including the separator) of each document."""
    ends = np.flatnonzero(ids == 0) + 1
    return np.concatenate([[0], ends[:-1]]).astype(np.int64), ends.astype(np.int64)


def interleave(parts, rng):
    """Documents of several sources in one order where each source is spread evenly: parts = [(source, starts,
    ends)], each source's documents already in their (shuffled) order. A document's key is its source-relative
    position (tokens before it + a uniform fraction of its length) / the source's tokens, so any prefix of the
    result holds about the same fraction of each source's tokens. Returns (source index, start, end) arrays."""
    keys, srcs, st, en = [], [], [], []
    for k, (s, e) in enumerate(parts):
        ln = e - s
        before = np.cumsum(ln) - ln
        keys.append((before + rng.random(len(ln)) * ln) / max(1, ln.sum()))
        srcs.append(np.full(len(ln), k, np.int8))
        st.append(s)
        en.append(e)
    order = np.argsort(np.concatenate(keys), kind="stable")
    return np.concatenate(srcs)[order], np.concatenate(st)[order], np.concatenate(en)[order]


def write_mix(out, arrays, order, buf_tokens=16 << 20):
    srcs, st, en = order
    n, buf, nb = 0, [], 0
    open(out, "wb").close()
    for k, s, e in zip(srcs.tolist(), st.tolist(), en.tolist()):
        buf.append(arrays[k][s:e])
        nb += e - s
        if nb >= buf_tokens:
            write_tokens(out, np.concatenate(buf), append=True)     # (out's directory's format)
            n, buf, nb = n + nb, [], 0
    if buf:
        write_tokens(out, np.concatenate(buf), append=True)
        n += nb
    return n


def pick(starts, ends, n_tokens, rng):
    """A seeded shuffle of the documents, cut to the first ones holding n_tokens (whole documents)."""
    p = rng.permutation(len(starts))
    s, e = starts[p], ends[p]
    keep = int(np.searchsorted(np.cumsum(e - s), n_tokens)) + 1
    return s[:keep], e[:keep]


def build(a):
    tok = OUT / "vocab" / str(a.vocab) / "tokenizer.json"
    if not tok.exists():
        raise SystemExit(f"no {tok}: run the vocab stage with --sizes {a.vocab}")
    tokd = OUT / "tokens"
    tokd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (OUT / "tokenizer.json").write_bytes(tok.read_bytes())
    tr, va = {}, {}
    for name in SOURCES:
        for split, d in (("train", tr), ("valid", va)):
            out = tokd / f"{split}.{name}.bin"
            stamp = tokd / f"{split}.{name}.vocab"
            if not out.exists() or not stamp.exists() or stamp.read_text() != str(a.vocab) or a.force:
                t1 = time.time()
                tokenize(tok, path_of(split, name), out)
                stamp.write_text(str(a.vocab))
                print(f"  tokenized {split}.{name}: {os.path.getsize(out) // 2 / 1e6:.1f}M tokens in "
                      f"{time.time() - t1:.0f}s", flush=True)
            d[name] = np.memmap(out, dtype=np.uint16, mode="r")
    names = list(SOURCES)
    shares = {n: SOURCES[n]["share"] for n in names}
    have = {n: doc_stats(tr[n])[0] + doc_stats(tr[n])[1] for n in names}
    # the total that every source can fill at its share, at most --tokens
    total = min(count(a.tokens), *(have[n] / shares[n] for n in names))
    if total < count(a.tokens):
        short = min(names, key=lambda n: have[n] / shares[n])
        print(f"warning: {short} limits the mix to {total / 1e6:.0f}M tokens")
    rng = np.random.default_rng(a.seed)
    parts = [pick(*doc_bounds(tr[n]), int(total * shares[n]), rng) for n in names]
    n_train = write_mix(OUT / "train.bin", [tr[n] for n in names], interleave(parts, rng))
    vparts = [pick(*doc_bounds(va[n]), int(count(a.valid_tokens) * shares[n]), rng) for n in names]
    n_valid = write_mix(OUT / "valid.bin", [va[n] for n in names], interleave(vparts, rng))
    for n in names:
        write_tokens(OUT / f"valid_{n}.bin", np.asarray(va[n]))
    # per-source statistics
    rep = json.loads((OUT / "vocab" / "report.json").read_text()) if (OUT / "vocab" / "report.json").exists() else {}
    bpt = rep.get(str(a.vocab), {}).get("bytes_per_token", {})
    src = {}
    for k, n in enumerate(names):
        info = json.loads((OUT / "text" / f"{n}.json").read_text())
        cfg = SOURCES[n]
        ntr = int((parts[k][1] - parts[k][0]).sum())
        src[n] = dict(repo=cfg["repo"], license=cfg["license"], note=cfg["note"], files=info["files"],
                      train_tokens=ntr, train_docs=len(parts[k][0]), share=round(ntr / n_train, 4),
                      target_share=cfg["share"], valid_tokens=len(va[n]), valid_docs=doc_stats(va[n])[1],
                      bytes_per_token=bpt.get(n))
    meta = dict(source="mix", encoder="tern", vocab_size=vocab_size(tok),
                special_tokens={t["content"]: t["id"] for t in json.loads(tok.read_text())["added_tokens"]},
                train_tokens=n_train, valid_tokens=n_valid, seed=a.seed, sources=src,
                valid_files={n: f"valid_{n}.bin" for n in names},
                sft_heldout=f"text/chat.sft_heldout.txt: {SOURCES['chat']['heldout_docs']} conversations in the chat "
                            "template, never in train or valid (for evaluating post-training)",
                vocab_report="vocab/report.json (bytes/token per source and rare tokens per vocabulary size)",
                layout="train.bin / valid.bin: documents (each ending with <|endoftext|> = 0) of all sources, "
                       "stratified-shuffled so any prefix has the target shares; valid_<source>.bin: all of a "
                       "source's held-out documents (never in train)")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"mix: {n_train / 1e6:.1f}M train, {n_valid / 1e6:.2f}M valid tokens in {time.time() - t0:.0f}s")
    for n, s in src.items():
        print(f"  {n:12s} {s['train_tokens'] / 1e6:7.1f}M  share {s['share']:.3f}  valid {s['valid_tokens'] / 1e6:.2f}M"
              f"  bytes/token {s['bytes_per_token']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["fetch", "vocab", "build", "all"])
    p.add_argument("--tokens", default="1B", help="train.bin tokens")
    p.add_argument("--slack", type=float, default=1.15, help="fetch: text for this many times --tokens (estimates)")
    p.add_argument("--source-valid-tokens", default="1.1M", help="fetch: validation text per source")
    p.add_argument("--valid-tokens", default="4M", help="build: mixed valid.bin")
    p.add_argument("--only", help="fetch: comma-separated sources")
    p.add_argument("--sizes", default="16384,32768,49152,65535", help="vocab: vocabulary sizes to train")
    p.add_argument("--tokenizer-bytes", default="300M", help="vocab: balanced sample the tokenizers are trained on")
    p.add_argument("--rare-tokens", default="110M", help="vocab: mixed sample for the rare-token count")
    p.add_argument("--rare-count", type=int, default=1000, help="vocab: rare = fewer occurrences per 110M tokens")
    p.add_argument("--vocab", type=int, default=32768, help="build: the chosen vocabulary size")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    for stage, fn in (("fetch", fetch), ("vocab", vocab), ("build", build)):
        if a.stage in (stage, "all"):
            fn(a)


if __name__ == "__main__":
    main()
