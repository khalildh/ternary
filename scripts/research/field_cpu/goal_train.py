"""Continue the lowered actor on one-action calls across the complete operand range."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from .agent_trial import TOOLS, circuit
from .lowered_train import conversations, D
from tfs.actor_graph_curriculum import state_features


def transitions(net, actions):
    """Observe a table from the existing compiled Tern circuit. -1 denotes invalid."""
    ops, right = np.asarray(actions, dtype=np.int64).T
    if not np.isin(ops, TOOLS).all() or np.any((right < 0) | (right > 30)):
        raise ValueError("unsupported numeric action")
    left = np.arange(31)[:, None]
    ts = [D.BOS, D.BOOK_RAW, left+D.NUM, ops, right+D.NUM, D.EQ, D.PUBLISH]
    result = net(live=1, token_mode=0, **state_features([]),
                 **{f"t{i}": t for i, t in enumerate(ts)})
    return np.where(result["valid"], result["sum"], -1)


def prepare(data, folder):
    folder.mkdir()
    net = circuit(data)
    rows = {"train": [], "valid": []}
    for op in TOOLS:
        table = transitions(net, [(op, b) for b in range(31)])
        for a, b in zip(*np.where(table >= 0)):
            part = "valid" if (a*13+b*7+op) % 11 == 0 else "train"
            rows[part].extend(conversations([(op, a, b, table[a, b])], width=4))
    for part, examples in rows.items():
        tokens, masks = [], []
        for ts, ms in examples:
            tokens.extend(ts+[D.PAD]*(24-len(ts)))
            masks.extend(ms+[0]*(24-len(ms)))
        np.array(tokens+[D.PAD], dtype="<u2").tofile(folder / f"{part}.bin")
        np.array(masks+[0], dtype="u1").tofile(folder / f"{part}.mask.bin")
    return len(rows["train"])


def train(trainer, parent, data, out, steps=1000):
    out.mkdir(exist_ok=False)
    n = prepare(data, out / "data")
    starts = np.random.default_rng(419).integers(n, size=steps*8, dtype=np.int64)*24
    np.save(out / "starts.npy", starts)
    subprocess.run([trainer.resolve(), "train", out / "run", f"from={parent}", "batch=8",
                    "seq=24", f"tokens={len(starts)*24}", "lr=4294967", "eval_tokens=6144",
                    "ckpt_every=500", f"data={out}/data", f"starts={out}/starts.npy"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trainer", "parent", "data", "out"):
        p.add_argument(name, type=Path)
    train(**vars(p.parse_args()))
