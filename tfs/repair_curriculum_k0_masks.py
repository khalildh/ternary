"""Reissue sealed K0 banks with the signed loss sentinel and identical policy labels."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .curriculum_k0 import content_pin, dump, sha

UINT32_SENTINEL = np.iinfo(np.uint32).max


def repair_targets(tokens, targets, mask, vocab):
    """Require exact mask agreement before changing any stored target."""
    if tokens.dtype != np.dtype("<i8") or targets.dtype != np.dtype("<i8"):
        raise ValueError("expected int64 K0 arrays")
    if tokens.shape != mask.shape or targets.shape != (len(tokens), 1, tokens.shape[1]):
        raise ValueError("K0 token, target and mask dimensions differ")
    if not np.logical_or(mask == 0, mask == 1).all() or not mask.any(axis=1).all():
        raise ValueError("invalid K0 supervision mask")
    supervised = mask.astype(bool)
    y = targets[:, 0]
    if np.any((tokens < 0) | (tokens >= vocab)):
        raise ValueError("invalid K0 vocabulary")
    if np.any((y[supervised] < 0) | (y[supervised] >= vocab)):
        raise ValueError("invalid supervised K0 target")
    if np.any(y[:, :-1][supervised[:, :-1]] != tokens[:, 1:][supervised[:, :-1]]):
        raise ValueError("supervised K0 next-token alignment differs")
    if np.any((y[~supervised] != UINT32_SENTINEL) & (y[~supervised] != -1)):
        raise ValueError("K0 zero-loss position contains a token")
    fixed = targets.copy()
    fixed[:, 0][~supervised] = -1
    if not np.array_equal(fixed[:, 0][supervised], y[supervised]):
        raise ValueError("repair changed a supervised target")
    return fixed, int((y == UINT32_SENTINEL).sum())


def read_sealed(root):
    path = root / "manifest.json"
    pin = sha(path)
    if (root / "SEALED.sha256").read_text().strip() != pin:
        raise ValueError("input seal differs: " + str(root))
    return pin, json.loads(path.read_bytes())


def issue(source, out):
    prior_seal, index = read_sealed(source)
    record_index = source / "train_index.jsonl"
    if sha(record_index) != index["train_index_sha256"]:
        raise ValueError("source scenario index differs")
    out.mkdir(parents=True, exist_ok=False)
    os.link(record_index, out / record_index.name)

    entries = {entry["id"]: entry for entry in index["trainer"]["ordinary_buckets"]}
    count = 0
    supervised = 0
    repaired = 0
    for bank, info in index["source_inventories"].items():
        old_root = Path(info["projection_path"])
        old_seal, old = read_sealed(old_root)
        if old_seal != info["projection_seal"] or old["source_sha256"] != info["seal"]:
            raise ValueError("input bank seal or provenance differs")
        new_root = out / "banks" / bank
        new_root.mkdir(parents=True)
        for entry in old["buckets"]:
            old_bucket = old_root / entry["path"]
            row = entries[entry["id"]]
            if row["bank"] != bank or Path(row["path"]) != old_bucket or row["pin"] != entry["pin"]:
                raise ValueError("curriculum bucket inventory differs")
            if content_pin(old_bucket, entry["class"]) != entry["pin"]:
                raise ValueError("old bucket bytes differ")
            new_bucket = new_root / entry["path"]
            new_bucket.mkdir()
            tokens = np.load(old_bucket / "tokens.npy", mmap_mode="r", allow_pickle=False)
            targets = np.load(old_bucket / "targets.npy", mmap_mode="r", allow_pickle=False)
            metadata = np.empty((entry["S"], entry["N"]), dtype=np.int64)
            with (old_bucket / "sft_metadata.jsonl").open() as rows:
                for i, line in enumerate(rows):
                    item = json.loads(line)
                    if i >= entry["S"] or item["index"] != i or len(item["mask"]) != entry["N"]:
                        raise ValueError("metadata row index or width differs")
                    bits = item["mask"]
                    origins = item["origin"]
                    if len(origins) != len(bits) or any(
                        type(bit) is not int or bit not in (0, 1) or (role == "policy") != bool(bit)
                        for bit, role in zip(bits, origins, strict=True)
                    ):
                        raise ValueError("metadata mask or role differs")
                    metadata[i] = bits
                if i + 1 != entry["S"]:
                    raise ValueError("metadata row count differs")
            vocab = json.loads((old_bucket / "sft_manifest.json").read_bytes())["V"]
            fixed, changed = repair_targets(tokens, targets, metadata, vocab)
            for name in ("tokens.npy", "sft_metadata.jsonl", "sft_manifest.json"):
                os.link(old_bucket / name, new_bucket / name)
            np.save(new_bucket / "targets.npy", fixed)
            entry["pin"] = content_pin(new_bucket, entry["class"])
            (new_bucket / "bucket.pin").write_text(entry["pin"] + "\n")
            row.update(pin=entry["pin"], path=str(new_bucket.resolve()))
            count += 1
            supervised += int(metadata.sum())
            repaired += changed
        old["signed_mask_repair_from"] = old_seal
        bank_seal = dump(new_root / "manifest.json", old)
        (new_root / "SEALED.sha256").write_text(bank_seal + "\n")
        info.update(projection_path=str(new_root.resolve()), projection_seal=bank_seal)
    if count != len(entries) or not repaired:
        raise ValueError("repair did not cover the complete ordinary inventory")
    index["signed_mask_repair"] = dict(original_index_sha256=prior_seal,
                                      checked_buckets=count, supervised_target_visits=supervised,
                                      corrected_zero_loss_cells=repaired)
    seal = dump(out / "manifest.json", index)
    (out / "SEALED.sha256").write_text(seal + "\n")
    print(json.dumps(dict(seal=seal, **index["signed_mask_repair"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    issue(a.source, a.output)
