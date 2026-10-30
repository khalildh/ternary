"""The corpus of the pretrain after next6 (docs/next_pretraining.md "Data for the next run (fresh tokens)";
docs/web_data.md "next-pile2"): ~1.5B fresh tokens (new shards and on-disk leftovers of next-pile's sources, Common
Pile's stack-edu / arXiv / pre-1929 books / DOAB, PRM800K, CommitPackFT Python, new seeds of the generators, recall at
1k-8k and 8k-32k) plus 25 % replay of next-pile, in data/next-pile2 in next-pile's layout (phase0/next_pile.py:
train.bin / train.mask.bin, valid.bin / valid.mask.bin, valid_<source>.bin, long_docs.npy, meta.json, READY), plus
train.docsrc.bin (uint32 per train document: its source, an index into docsrc.txt) for examples/long_starts.tern.

Stages (each resumable; --force redoes one):

  fetch      the files of the plan's download list into data/next-pile2/raw/<source>/ (hf_hub_download)
  text       every fresh source as <|endoftext|>-separated text: data/next-pile2/text/<name>.{train,valid}.txt
             (Common Pile json.gz, PRM800K, CommitPackFT, parquet shards, the pile-v5 raw sources' unsampled rows, the
             tern generators of examples/next_synth/main.tern with new seeds)
  tokenize   text -> tok/{train,valid}.<name>.bin (examples/tokenize.tern, uint32; next_pile.py's tokenize)
  seen       tok/seen.npz: the document hashes of next-pile's train / valid (injected errors removed) and the 13-gram
             hashes of data/tasks' texts
  followers  tok/followers.npz (next_pile.py's)
  build      drop seen documents and eval overlaps, pick the shares, add the replay, write the files

    uv run --with pyarrow python -m phase0.next_pile2 fetch
    uv run --with pyarrow python -m phase0.next_pile2 text --workers 2
    uv run python -m phase0.next_pile2 tokenize --workers 2
    uv run python -m phase0.next_pile2 seen
    uv run python -m phase0.next_pile2 followers
    uv run python -m phase0.next_pile2 build --tokens 2B

Python, not tern: Hugging Face downloads, pyarrow / json.gz reading and driving the tern programs (the generators, the
encoder; tern has no process builtin), as phase0/next_pile.py.
"""

import argparse
import os
import time
from pathlib import Path

from ternary.corpus import DATA_DIR

OUT = DATA_DIR / "next-pile2"
PREV = DATA_DIR / "next-pile"
RAW = OUT / "raw"
MIXRAW = DATA_DIR / "mix" / "raw"
HFRAW = DATA_DIR / "raw-pile" / "hf"

# the downloads of the 2B plan: source -> [(repo, file)]
FETCH = {
    "fineweb-edu": [("karpathy/fineweb-edu-100b-shuffle", f"shard_{i:05d}.parquet") for i in range(6, 12)],
    "wikipedia": [("wikimedia/wikipedia", "20231101.en/train-00001-of-00041.parquet")],
    "math": [("HuggingFaceTB/finemath", "finemath-4plus/train-00002-of-00064.parquet")],
    "chat": [("HuggingFaceTB/smoltalk", "data/smol-magpie-ultra/train-00001-of-00006.parquet")],
    "stack-edu": [("common-pile/stackv2_edu_filtered", "stack-edu-0094.json.gz")],
    "arxiv": [("common-pile/arxiv_papers_filtered", "arxiv-papers-0007.json.gz")],
    "books1929": [("common-pile/pre_1929_books_filtered", "public_library_1929_dolma-0025.json.gz")],
    "doab": [("common-pile/doab_filtered", "doab-0004.json.gz")],
    "commits": [("bigcode/commitpackft", "data/python/data.jsonl")],
    "prm800k": [("tasksource/PRM800K", f) for f in ("phase1_train.jsonl", "phase2_train.jsonl")],
    # (shards 0-1 on disk hold only ~600 books next-pile did not take: 2-3 for the plan's 140M tokens)
    "gutenberg": [("manu/project_gutenberg", f"data/en-0000{i}-of-00052-{h}.parquet")
                  for i, h in ((2, "835bd07d97f52cbd"), (3, "3827386b583e4d76"))],
    "math500": [("HuggingFaceH4/MATH-500", "test.jsonl")],          # (left out of PRM800K)
}


# stack-edu's files are sorted by language (stack-edu-0094: TypeScript only): a streamed prefix of one file per language
# (whole JSON lines, up to STREAM_BYTES of them uncompressed) for the variety, raw/stack-edu/<file>.prefix.jsonl
STACK_LANGS = {0: "Markdown", 18: "C", 24: "C++", 30: "C#", 36: "Go", 42: "Java", 54: "JavaScript", 66: "PHP",
               86: "Rust", 87: "Shell", 90: "Swift"}
STREAM = {"stack-edu": [("common-pile/stackv2_edu_filtered", f"stack-edu-{i:04d}.json.gz") for i in STACK_LANGS]}
STREAM_BYTES = 160 << 20


def raw_path(name, fname):
    return RAW / name / Path(fname).name


def stream_path(name, fname):
    return RAW / name / (Path(fname).name.removesuffix(".json.gz") + ".prefix.jsonl")


def stream_prefix(repo, fname, out, max_bytes=STREAM_BYTES):
    """The first whole lines of a remote .json.gz, up to max_bytes uncompressed, without downloading the rest."""
    import urllib.request
    import zlib
    from huggingface_hub import hf_hub_url
    r = urllib.request.urlopen(hf_hub_url(repo, fname, repo_type="dataset"), timeout=60)
    z, buf, nb, got = zlib.decompressobj(31), b"", 0, 0
    tmp = Path(f"{out}.part")
    with open(tmp, "wb") as f:
        while nb < max_bytes:
            ch = r.read(1 << 20)
            if not ch:
                break
            got += len(ch)
            buf += z.decompress(ch)
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                f.write(ln + b"\n")
                nb += len(ln) + 1
    r.close()
    tmp.replace(out)
    return got


def fetch(a):
    from huggingface_hub import hf_hub_download
    for name, files in FETCH.items():
        for repo, fname in files:
            local = raw_path(name, fname)
            if local.exists() and not a.force:
                continue
            t0 = time.time()
            print(f"  {repo}/{fname} ...", end="", flush=True)
            tmp = hf_hub_download(repo, fname, repo_type="dataset", local_dir=RAW / "_hub")
            local.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, local)
            print(f" {local.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
    for name, files in STREAM.items():
        for repo, fname in files:
            out = stream_path(name, fname)
            if out.exists() and not a.force:
                continue
            t0 = time.time()
            got = stream_prefix(repo, fname, out)
            print(f"  {repo}/{fname}: {out.stat().st_size / 1e6:.0f} MB of lines from {got / 1e6:.0f} MB streamed "
                  f"in {time.time() - t0:.0f}s", flush=True)
    print("fetch: done")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["fetch", "text", "tokenize", "seen", "followers", "build"])
    p.add_argument("--tokens", default="2B", help="build: train tokens")
    p.add_argument("--valid-tokens", default="2M")
    p.add_argument("--replay", type=float, default=0.25, help="build: share of the run replayed from next-pile")
    p.add_argument("--max-repeat", type=float, default=1.0, help="build: at most this many passes over a fresh source")
    p.add_argument("--inject", type=float, default=0.06, help="build: share of text documents with <|back|> errors")
    p.add_argument("--piece-mb", type=int, default=192, help="tokenize: text handed to tokenize.tern at a time")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", help="text / tokenize: comma-separated sources")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "fetch":
        return fetch(a)
    if a.stage == "text":
        from .next_pile2_stages import text
        return text(a)
    from . import next_pile2_build as B
    getattr(B, a.stage)(a)


if __name__ == "__main__":
    main()
