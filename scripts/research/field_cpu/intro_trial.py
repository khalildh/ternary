"""Score frozen memory, including a fresh paired single/repeated mention benchmark."""
import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

import numpy as np

from .pilot import Stream, encode, ptr, tokenizer
from .introgression import build


def prepare(model, library, background, out):
    """Ingest a new 32K sequence through the actual model with no archived answers."""
    tok = tokenizer(model)
    ids = np.fromfile(background, "<i4", count=32768, offset=2000000 * 4)
    if len(ids) != 32768:
        raise ValueError("expected the pinned 4M-token pilot background")
    rng = random.Random(54231)
    places = [a + " " + b for a in ("Red", "Blue", "Green", "Black", "White", "Orange")
              for b in ("Park", "Bridge", "Tower", "Garden")]
    rng.shuffle(places)
    cases = []
    for i, (place, value) in enumerate(zip(places, rng.sample(range(10000, 100000), len(places)))):
        sentence = f"The secret passkey for {place} is {value}."
        repeat = i % 2 == 0
        text = sentence + (f" Remember it. {sentence}" if repeat else "")
        record = encode(tok, "\n" + text + "\n")
        pos = 500 + i*1280 + rng.randrange(128)
        ids[pos:pos+len(record)] = record
        cases.append(dict(prompt=f"\nWhat is the secret passkey for {place}? The secret passkey for {place} is",
                          answer=str(value), position=pos, length=len(record),
                          group="repeated" if repeat else "single"))
    stream = Stream(model, library)
    if stream.lib.stream_ingest(ptr(ids), len(ids)):
        raise RuntimeError("forward failed")
    out.mkdir(exist_ok=False)
    (out / "32768.state").write_bytes(stream.snapshot())
    ids.tofile(out / "input.i32")
    (out / "cases.json").write_text(json.dumps(cases, indent=2))


def evaluate(model, binary, reader, run, seen, out, short=False):
    out.mkdir(exist_ok=False)
    state = run / f"{seen}.state"
    # Finish admission before loading any questions or target labels.
    for name in ("protected", "random"):
        build(state, run / "input.i32", out / name, random=name == "random")
    score(model, binary, reader, run, seen, out, short,
          ("none", "overlay", "wrong", "random", "replay"))


def score(model, binary, reader, run, seen, out, short, modes):
    tok = tokenizer(model)
    state = run / f"{seen}.state"
    cases = [c for c in json.loads((run / "cases.json").read_text()) if c["position"]+c["length"] <= seen]
    questions = []
    for c in cases:
        question = c["prompt"]
        if short:
            place = question.split(" for ", 1)[1].split("?", 1)[0]
            question = f"\nQuestion: What is the passkey for {place}?\nAnswer: The passkey is"
        if any(ch.isdigit() for ch in question):
            raise ValueError("unexpected digits in question")
        questions.append(",".join(map(str, encode(tok, question))))
    path = out / "questions"
    path.write_text("\n".join(questions)+"\n")
    result = dict(seen=seen, bytes=state.stat().st_size, short=short,
                  state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                  protected_sha256=hashlib.sha256((out / "protected").read_bytes()).hexdigest(), modes={})
    for mode in modes:
        memory = out / ("random" if mode == "random" else "protected")
        args = [reader.resolve(), binary.resolve(), memory.resolve(), path.resolve(),
                "overlay" if mode == "random" else mode]
        lines = subprocess.check_output(args, text=True, cwd=out).splitlines()
        groups = {}
        for line, c in zip(lines, cases, strict=True):
            n, start, generated = line.split()
            ids = list(map(int, generated.split(",")))
            if len(ids) != 6 or int(n) != seen:
                raise ValueError("invalid reader output")
            answer = tok.decode(ids, skip_special_tokens=False).strip()
            group = groups.setdefault(c.get("group", "all"), dict(queries=0, matched=0, exact=0))
            group["queries"] += 1
            group["matched"] += int(start) >= 0 and int(start) < c["position"]+c["length"] and int(start)+32 > c["position"]
            group["exact"] += answer == c["answer"]
        result["modes"][mode] = groups
        print(mode, groups, flush=True)
        (out / f"{mode}.txt").write_text("\n".join(lines)+"\n")
    (out / "results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    for name in ("model", "library", "background", "out"):
        prep.add_argument(name, type=Path)
    score = sub.add_parser("evaluate")
    for name in ("model", "binary", "reader", "run"):
        score.add_argument(name, type=Path)
    score.add_argument("seen", type=int)
    score.add_argument("out", type=Path)
    score.add_argument("--short", action="store_true")
    args = vars(p.parse_args())
    (prepare if args.pop("action") == "prepare" else evaluate)(**args)
