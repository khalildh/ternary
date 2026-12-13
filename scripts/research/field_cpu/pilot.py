"""Pinned next6-l8 stream benchmark. See docs/field_stream.md."""
import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
from tokenizers import Tokenizer

from scripts.research.field_next6 import MODEL, TOKENIZER, checked

REV = "d09ab2a96126383edccdd220f5ba580003500caa"
ROOT = Path(__file__).resolve().parents[3]
LIMIT = 4194304
MILESTONES = (32768, 131072, 1048576, 2097152, 4000000, LIMIT)


def tokenizer(src):
    return Tokenizer.from_str(checked((src / "tokenizer.json.gz").read_bytes(), TOKENIZER).decode())


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def corpus(tok):
    # Stable file order, no model outputs, third-party data fetches or repeated tiling.
    files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", REV], cwd=ROOT)
    paths = [x for x in files.splitlines() if x.endswith((b".md", b".py", b".tern"))]
    random.Random(719).shuffle(paths)
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for path in paths:
            proc.stdin.write(REV.encode() + b":" + path + b"\n")
            proc.stdin.flush()
            size = int(proc.stdout.readline().split()[-1])
            text = proc.stdout.read(size).decode("utf8", errors="replace")
            proc.stdout.read(1)
            if size < 250000:
                yield from encode(tok, text + "\n\n")


def prepare(src, out):
    tok = tokenizer(src)
    out.mkdir(parents=True, exist_ok=False)
    ids = np.fromiter(corpus(tok), dtype="<i4", count=LIMIT)
    rng = random.Random(457309)
    places = [a + " " + b for a in ("Cedar", "Silver", "Maple", "Crystal",
                                     "Granite", "Willow", "Copper", "Juniper")
              for b in ("Valley", "Bay", "Hill", "Lake")]
    rng.shuffle(places)
    positions = [128, 8031, 16670, 26531, 47504, 71103, 98719, 121600]
    positions += [160000 + i*110000 for i in range(8)]
    positions += [1110000 + i*190000 for i in range(16)]
    cases = []
    for place, pos, value in zip(places, positions, rng.sample(range(10000, 100000), 32)):
        prompt = f"\nWhat is the secret passkey for {place}? The secret passkey for {place} is"
        sentence = f"The secret passkey for {place} is {value}."
        record = encode(tok, f"\n{sentence} Remember it. {sentence}\n")
        ids[pos:pos + len(record)] = record
        cases.append(dict(prompt=prompt, answer=str(value), position=pos, length=len(record)))
    ids.tofile(out / "input.i32")
    (out / "cases.json").write_text(json.dumps(cases, indent=2))
    print("input", len(ids), hashlib.sha256(ids).hexdigest(), flush=True)


def ptr(ids):
    assert ids.dtype == np.int32 and ids.flags.c_contiguous
    return ct.c_void_p(ids.ctypes.data)


class Stream:
    def __init__(self, src, library):
        self.weights = checked(b"".join((src / f"model.{i:03}.gz").read_bytes() for i in range(6)), MODEL)
        self.lib = ct.CDLL(str(library.resolve()))
        self.lib.stream_state.restype = ct.c_void_p
        self.lib.stream_seen.restype = ct.c_int64
        self.lib.stream_bytes.restype = ct.c_size_t
        if self.lib.stream_init(self.weights):
            raise RuntimeError("incompatible next6 weights")
        self.size = self.lib.stream_bytes()
        self.state = self.lib.stream_state()

    def snapshot(self):
        return ct.string_at(self.state, self.size)

    def load(self, path):
        from .audit import validate_state
        data = path.read_bytes()
        validate_state(data, int.from_bytes(data[:8], "little"))
        if len(data) != self.size:
            raise ValueError("bad field state size")
        ct.memmove(self.state, data, self.size)


def atomic(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def ingest(src, out, library):
    stream = Stream(src, library)
    lib = stream.lib
    start = time.monotonic()
    checkpoint = out / "latest.state"
    with (out / "input.i32").open("rb") as inp, (out / "archive.i32").open("a+b") as archive:
        for n in [1, 17, 128]:
            ids = np.fromfile(inp, dtype="<i4", count=n)
            mismatch = lib.stream_check(ptr(ids), n)
            if mismatch:
                raise RuntimeError(f"uncompressed decoder mismatch at {mismatch} / {n}")
        print("residual parity passed", stream.size, flush=True)
        if checkpoint.exists():
            stream.load(checkpoint)
        pos = initial = lib.stream_seen()
        if not 0 <= pos <= LIMIT or pos % 128 or archive.tell() < pos * 4:
            raise ValueError("inconsistent checkpoint")
        inp.seek(0)
        archive.seek(0)
        digest = hashlib.sha256()
        for i in range(0, pos, 65536):
            raw = inp.read(min(pos-i, 65536)*4)
            if archive.read(len(raw)) != raw:
                raise ValueError("archive differs from input")
            digest.update(raw)
        archive.truncate(pos*4)
        while pos < LIMIT:
            target = min(pos+32768, next(m for m in MILESTONES if m > pos))
            ids = np.fromfile(inp, dtype="<i4", count=target-pos)
            if len(ids) != target-pos or lib.stream_ingest(ptr(ids), len(ids)) or lib.stream_seen() != target:
                raise RuntimeError("incomplete forward")
            archive.write(ids.tobytes())
            archive.flush()
            digest.update(ids)
            state = stream.snapshot()
            if target in MILESTONES:
                atomic(out / f"{target}.state", state)
            atomic(checkpoint, state)
            pos = target
            elapsed = time.monotonic()-start
            print(json.dumps(dict(seen=pos, seconds=round(elapsed, 2), tokens_per_s=round((pos-initial)/elapsed, 2),
                                  archive=digest.hexdigest(), state=hashlib.sha256(state).hexdigest())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "ingest"])
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--library", type=Path, default=Path("./stream.so"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.src, args.out)
    else:
        ingest(args.src, args.out, args.library)
