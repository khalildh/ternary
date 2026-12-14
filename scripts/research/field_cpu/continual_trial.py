"""Sequential updates to readouts on the frozen next6 CPU model."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import random
import re
import subprocess

import numpy as np

from .continual import Replay, fit
from .pilot import ROOT, REV, Stream, encode, ptr, tokenizer


def snippets(tok):
    """One distinct interior excerpt per file from a pinned commit."""
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", REV], cwd=ROOT).splitlines()
    rng = random.Random(271)
    seen = set()
    for suffix in (b".py", b".md", b".tern"):
        files = [path for path in paths if path.endswith(suffix)]
        rng.shuffle(files)
        count = 0
        for path in files:
            data = subprocess.check_output(["git", "show", REV.encode()+b":"+path], cwd=ROOT)
            if len(data) > 250000:
                continue
            tokens = encode(tok, data.decode(errors="replace"))
            if len(tokens) < 128:
                continue
            start = rng.randrange(48, len(tokens)-48)
            row = tuple(tokens[start:start+48])
            if row in seen:
                continue
            seen.add(row)
            yield row
            count += 1
            if count == 96:
                break
        if count != 96:
            raise ValueError("too few files")


def key(text):
    pairs = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", text)
    if len(pairs) != 1:
        raise ValueError("ambiguous key")
    return pairs[0]


def features(stream, ids):
    ids = np.asarray(ids, dtype=np.int32)
    if not 1 <= len(ids) <= 64:
        raise ValueError("expected 1 to 64 tokens")
    rows = np.empty((len(ids), 768), dtype=np.int8)
    if stream.lib.stream_features(ptr(ids), len(ids), ct.c_void_p(rows.ctypes.data)):
        raise RuntimeError("feature extraction failed")
    pooled = rows.sum(axis=0)
    return (pooled * 127 // max(1, abs(pooled).max())).astype(np.int8)


def prepare(model, library, out):
    stream = Stream(model, library)
    tok = tokenizer(model)
    snapshot = stream.snapshot()

    names = [a+" "+b for a in ("Cedar", "Silver", "Maple", "Crystal", "Granite", "Willow",
                                "Copper", "Juniper", "Ash", "Pine", "Oak", "Birch")
             for b in ("Valley", "Bay", "Hill", "Lake", "Tower", "Bridge", "Garden", "Park")]
    random.Random(87).shuffle(names)
    prompts = ("The secret passkey for {} is", "What is the passkey for {}?",
               "Give the code for {}.", "Tell me the passkey for {}?", "Which key opens {}?")
    # Optional structured key control. A single unambiguous title-case pair
    # is supplied to the encoder with the surrounding request stripped.
    for name in names:
        if any(key(prompt.format(name)) != name for prompt in prompts):
            raise ValueError("unexpected entity")
    keys = np.array([features(stream, encode(tok, key(prompts[0].format(name)))) for name in names])
    facts = np.array([[features(stream, encode(tok, prompt.format(name))) for name in names] for prompt in prompts])
    code = np.array([features(stream, ids) for ids in snippets(tok)]).reshape(3, 96, 768)
    if stream.snapshot() != snapshot:
        raise RuntimeError("feature extraction mutated history")
    np.savez(out, facts=facts, code=code, keys=keys)


def step(memory, path, ids, x, y):
    before = memory.update(ids, x, y)
    memory.save(path)
    restored = Replay.load(path)
    if not (np.array_equal(before.weights, restored.head.weights)
            and np.array_equal(before.center, restored.head.center)):
        raise RuntimeError("restart changed weights")
    return restored


def file_trial(code, out):
    results = []
    for capacity, balanced in ((0, False), (48, False), (48, True), (144, False)):
        memory = Replay(capacity, 3, balanced) if capacity else None
        head = None
        for stage, examples in enumerate(code):
            x = examples[:48]
            ids = np.arange(48)+stage*48
            y = np.full((48, 1), stage)
            if memory:
                memory = step(memory, out / f"code{capacity}-{int(balanced)}.npz", ids, x, y)
                head = memory.head
            else:
                head = fit(x, y, 3, previous=head)
            scores = [int((head.predict(block[48:]) == k).sum()) for k, block in enumerate(code[:stage+1])]
            results.append(dict(capacity=capacity, balanced=balanced, stage=stage+1, correct=scores))
    return results


def fact_trial(facts, out, templates, seed):
    rng = random.Random(seed)
    values = np.array([list(map(int, str(v))) for v in rng.sample(range(10000, 100000), 112)])
    labels = values[:96].copy()
    size = len(templates)
    memory = Replay(size*96, 10)
    path = out / f"facts{size}-{seed}.npz"
    results = []
    previous = None
    for stage in range(5):
        n = min(96, (stage+1)*24)
        ids = np.arange(n-24, n) if stage < 4 else np.arange(0, 96, 6)
        if stage == 4:
            labels[ids] = values[96:]
        x = facts[templates][:, ids].reshape(-1, 768)
        y = np.tile(labels[ids], (size, 1))
        keys = (np.arange(size)[:, None]*96 + ids).ravel()
        memory = step(memory, path, keys, x, y)
        previous = fit(x, y, 10, previous=previous)
        for mode, head in (("sequential", previous), ("replay", memory.head)):
            correct = (head.predict(facts[0, :n]) == labels[:n]).all(axis=1)
            reworded = [int((head.predict(facts[k, :n]) == labels[:n]).all(axis=1).sum()) for k in (1, 4)]
            results.append(dict(stage=stage+1, mode=mode, seen=n, updated=int(correct[ids].sum()),
                                retained=int(correct.sum()-correct[ids].sum()), reworded=reworded))
    memory.head.export(path.with_suffix(".npy"))
    return dict(seed=seed, templates=templates, stages=results, checkpoint_bytes=path.stat().st_size)


def evaluate(source, out):
    out.mkdir(exist_ok=False)
    with np.load(source) as data:
        result = dict(files=file_trial(data["code"], out), facts=[], structured=[])
        structured = out / "structured"
        structured.mkdir()
        for seed in (87, 179, 256):
            keys = np.broadcast_to(data["keys"], data["facts"].shape)
            run = fact_trial(keys, structured, [0], seed)
            result["structured"].append(run)
            print("structured", seed, run["stages"][-1], flush=True)
        print(result["files"], flush=True)
        for templates in ([0], [0, 2, 3]):
            for seed in (87, 179, 256):
                run = fact_trial(data["facts"], out, templates, seed)
                print(templates, seed, run["stages"][-2:], flush=True)
                result["facts"].append(run)
    (out / "results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, names in ((prepare, ("model", "library", "out")), (evaluate, ("source", "out"))):
        cmd = sub.add_parser(fn.__name__)
        cmd.set_defaults(fn=fn)
        for name in names:
            cmd.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
