"""Matched local vs long-range LoRA smoke test with an independent split."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from .replay_data import build


def run(trainer, checkpoint, source, out):
    out.mkdir(exist_ok=False)
    data = out / "data"
    build(source, data)
    ids = np.fromfile(source, "<i4")
    # Repartition before fitting either arm. Reserve the last 65536 tokens.
    cutoff = len(ids)-65536
    positions = np.arange(64, len(ids), 64)
    rows = np.concatenate([np.fromfile(data / f"{name}.bin", "<u4")[:-1].reshape(-1, 128)
                           for name in ("train", "valid")])
    distances = np.concatenate([np.load(data / f"{name}.distance.npy") for name in ("train", "valid")])
    # One high-distance example per chronological band. No target-based selection.
    bands = np.array_split(np.flatnonzero(positions < cutoff), 16)
    train = np.array([b[distances[b].argmax()] for b in bands])
    valid = np.flatnonzero((positions >= cutoff) & (distances > 0))[:16]
    if len(valid) != 16 or distances[train].max() < 4000000:
        raise ValueError("expected the pinned 4M pilot")
    for arm in ("local", "replay"):
        folder = out / arm
        folder.mkdir()
        (folder / "meta.json").write_text(json.dumps(dict(dtype="uint32", vocab_size=177147)))
        for name, idx in (("train", train), ("valid", valid)):
            batch = rows[idx]
            if arm == "local" and name == "train":
                batch[:, :48] = ids[positions[idx, None]+np.arange(-64, -16)]
            mask = np.zeros_like(batch, dtype="u1")
            mask[:, 64:] = 1
            np.append(batch, np.uint32(0)).tofile(folder / f"{name}.bin")
            np.append(mask, np.uint8(0)).tofile(folder / f"{name}.mask.bin")
        np.save(folder / "starts.npy", np.arange(len(train), dtype="<i8")*128)
        cmd = [trainer.resolve(), "train", out / f"{arm}_run", f"from={checkpoint}", "lora=4",
               "tokens=2048", "batch=1", "seq=128", f"data={folder}", f"starts={folder}/starts.npy",
               "eval_tokens=2048", "ckpt_every=16"]
        with (folder / "log").open("w") as log:
            subprocess.run(cmd, env=dict(os.environ, TERN_DEVICE="cpu", TERN_NO_GPU="1", TERN_THREADS="4"),
                           stdout=log, check=True)
        print((folder / "log").read_text(), flush=True)
    report = dict(cutoff=cutoff, train_positions=positions[train].tolist(),
                  train_distances=distances[train].tolist(), valid_positions=positions[valid].tolist())
    (out / "selection.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trainer", "checkpoint", "source", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
