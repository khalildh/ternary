"""Update a persistent next6 readout from trusted JSON lines, or export for Tern."""
import argparse
import json
from pathlib import Path

import numpy as np

from .continual import Replay
from .continual_trial import features
from .pilot import Stream, encode, tokenizer


def update(model, library, checkpoint, batch, capacity, classes, balanced, strict):
    memory = Replay(capacity, classes, balanced)
    if checkpoint.exists():
        memory = Replay.load(checkpoint)
        if (memory.capacity, memory.classes, memory.balanced) != (capacity, classes, balanced):
            raise ValueError("replay configuration mismatch")
    rows = [json.loads(line) for line in batch.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty batch")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate IDs in batch")
    stream = Stream(model, library)
    tok = tokenizer(model)
    x = np.stack([features(stream, encode(tok, row["text"])) for row in rows])
    y = np.array([row["labels"] for row in rows])
    head = memory.update(ids, x, y, require_exact=strict)
    memory.save(checkpoint)
    print(json.dumps(dict(records=len(memory.records), batch_size=len(ids),
                          exact=int((head.predict(x) == y).all(axis=1).sum()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cmd = sub.add_parser("update")
    for name in ("model", "library", "checkpoint", "batch"):
        cmd.add_argument(name, type=Path)
    cmd.add_argument("--capacity", type=int, required=True)
    cmd.add_argument("--classes", type=int, required=True)
    cmd.add_argument("--balanced", action="store_true")
    cmd.add_argument("--strict", action="store_true")
    cmd = sub.add_parser("export")
    cmd.add_argument("checkpoint", type=Path)
    cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        if args.output.suffix != ".npy" or args.output.resolve() == args.checkpoint.resolve():
            parser.error("choose a separate .npy output")
        Replay.load(args.checkpoint).head.export(args.output)
    else:
        del args.action
        update(**vars(args))


if __name__ == "__main__":
    main()
