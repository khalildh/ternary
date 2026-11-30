"""Independently recompute every checkpoint and score with Python integers."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

TRAIN_SHA = "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
TEST_SHA = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"


def read_rows(archive, name, digest):
    data = archive.read("optdigits." + name)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("unexpected data split")
    return [list(map(int, line.split(b","))) for line in data.splitlines()]


def nearest(sample, centres, indices):
    return min(indices, key=lambda k: sum((x - w) ** 2 for x, w in zip(sample[:64], centres[k])))


def train_shard(base, rows):
    groups = [[] for _ in base]
    for sample in rows:
        start = 4 * sample[-1]
        groups[nearest(sample, base, range(start, start + 4))].append(sample[:64])
    return [[(sum(column) + len(group) // 2) // len(group) for column in zip(*group)]
            if group else original for group, original in zip(groups, base)]


def audit(path, fixtures):
    with ZipFile(path) as archive:
        train = read_rows(archive, "tra", TRAIN_SHA)
        test = read_rows(archive, "tes", TEST_SHA)
    classes = [[row[:64] for row in train if row[-1] == label] for label in range(10)]
    base = [group[k * len(group) // 4] for group in classes for k in range(4)]
    left, right = (train_shard(base, train[i::2]) for i in range(2))
    merged = [[(a + b + 1) // 2 for a, b in zip(u, v)] for u, v in zip(left, right)]
    report = {}
    for name, weights in (("base-score", base), ("worker0", left), ("worker1", right), ("merged-score", merged)):
        expected = json.loads((fixtures / (name + ".json")).read_text())
        digest = hashlib.sha256(json.dumps(weights, separators=(",", ":")).encode()).hexdigest()
        correct = sum(nearest(sample, weights, range(40)) // 4 == sample[-1] for sample in test)
        if digest != expected["checkpointSHA256"] or ("score" in expected and correct != expected["score"]):
            raise ValueError(f"reference disagrees with {name}")
        report[name] = correct
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).resolve().parent / "generated")
    options = parser.parse_args()
    print(json.dumps(audit(options.archive, options.fixtures), indent=2))
