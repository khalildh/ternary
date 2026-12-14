"""Train a small integer span selector and test it on a fresh continuation."""
import argparse
import json
from pathlib import Path
import random

import numpy as np

from .introgression import CAPACITY, SPAN, pack, select
from .pilot import Stream, encode, ptr, tokenizer

PREFIX = 4_000_000


def extend(model, library, run, out):
    tok = tokenizer(model)
    ids = np.fromfile(run / "input.i32", "<i4", count=PREFIX + 32768)
    if len(ids) != PREFIX + 32768:
        raise ValueError("expected the pinned pilot background")
    cases = json.loads((run / "cases.json").read_text())
    cases = [c for c in cases if c["position"] + c["length"] <= PREFIX]
    rng = random.Random(712)
    places = [a + " " + b for a in ("North", "South", "East", "West", "Upper", "Lower")
              for b in ("Park", "Bridge", "Tower", "Garden")]
    rng.shuffle(places)
    for i, (place, value) in enumerate(zip(places, rng.sample(range(10000, 100000), 24))):
        key = "secret passkey" if i % 2 else "access code"
        fact = f"The {key} for {place} is"
        record = encode(tok, f"\n{fact} {value}.\n")
        pos = PREFIX + 500 + i*1280 + rng.randrange(128)
        ids[pos:pos+len(record)] = record
        cases.append(dict(prompt=f"\nWhat is the {key} for {place}? {fact}",
                          answer=str(value), position=pos, length=len(record), group=key))
    stream = Stream(model, library)
    stream.load(run / f"{PREFIX}.state")
    if stream.lib.stream_ingest(ptr(ids[PREFIX:]), len(ids)-PREFIX):
        raise RuntimeError("forward failed")
    out.mkdir(exist_ok=False)
    (out / f"{len(ids)}.state").write_bytes(stream.snapshot())
    ids.tofile(out / "input.i32")
    (out / "cases.json").write_text(json.dumps(cases, indent=2))


def train(tok, background):
    """Rank a synthetic positive above the hardest background span in each block."""
    rng = random.Random(333)
    w = np.zeros(177147, dtype=np.int64)
    total = np.zeros_like(w)
    updates = 0
    for start in range(0, len(background)-SPAN+1, 8192):
        block = background[start:start+8192]
        windows = np.lib.stride_tricks.sliding_window_view(block, SPAN)[::8]
        name = rng.choice(["River", "Oak", "Pine", "Stone"]) + " " + rng.choice(["Road", "City", "Point"])
        kind = rng.choice(["secret passkey", "entry code", "reference number"])
        fact = encode(tok, f"\nThe {kind} for {name} is {rng.randrange(10000, 100000)}.\n")
        positive = rng.choice(windows).copy()
        offset = (SPAN-len(fact))//2
        positive[offset:offset+len(fact)] = fact
        scores = w[windows].sum(axis=1)
        if w[positive].sum() <= scores.max()+5:
            np.add.at(w, positive, 1)
            np.add.at(w, windows[scores.argmax()], -1)
            updates += 1
        total += w
    return total, updates


def rank(ids, weights, capacity=CAPACITY):
    # Prefer spans containing the evidence near their center.
    values = weights[ids]
    sums = np.r_[0, np.cumsum(values)]
    starts = np.arange(0, len(ids)-SPAN+1, 4)
    scores = sums[starts+SPAN]-sums[starts] + 2*(sums[starts+24]-sums[starts+8])
    order = np.argsort(scores, kind="stable")[::-1]
    blocked = np.zeros(len(ids), dtype=bool)
    chosen = []
    for i in order:
        pos = int(starts[i])
        if not blocked[pos]:
            chosen.append(pos)
            blocked[max(0, pos-31):pos+32] = True
            if len(chosen) == capacity:
                break
    return sorted(chosen)


def trial(model, binary, reader, run, out):
    from .intro_trial import score
    tok = tokenizer(model)
    ids = np.fromfile(run / "input.i32", "<i4")
    state = run / f"{len(ids)}.state"
    weights, updates = train(tok, ids[:PREFIX])
    out.mkdir(exist_ok=False)
    np.savez(out / "selector.npz", tokens=np.flatnonzero(weights), weights=weights[weights != 0])
    print("updates", updates, "parameters", np.count_nonzero(weights), flush=True)
    repeated = select(ids)
    learned = rank(ids, weights)
    hybrid = sorted(set(select(ids, CAPACITY//2)) | set(rank(ids, weights, CAPACITY//2)))
    for name, starts in (("repeat", repeated), ("trained", learned), ("hybrid", hybrid)):
        folder = out / name
        folder.mkdir()
        (folder / "protected").write_bytes(pack(state.read_bytes(), ids, starts))
        print(name, len(starts), flush=True)
        score(model, binary, reader, run, len(ids), folder, False, ("overlay",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, names in ((extend, ("model", "library", "run", "out")),
                          (trial, ("model", "binary", "reader", "run", "out"))):
        cmd = sub.add_parser(action.__name__)
        cmd.set_defaults(func=action)
        for name in names:
            cmd.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    args.pop("action")
    args.pop("func")(**args)
