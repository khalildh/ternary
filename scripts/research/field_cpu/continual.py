"""Bounded, revision-aware feature replay for integer classification heads."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


@dataclass
class Head:
    center: np.ndarray
    weights: np.ndarray

    def export(self, path):
        """Flatten output-major weights and fold centering into the bias for Tern."""
        if len(self.center) != 768 or self.weights.shape[1] > 256:
            raise ValueError("expected next6 width and at most 256 outputs")
        w = self.weights.astype(np.int64)
        w[-1] = 64*w[-1] - np.tensordot(self.center, w[:-1], axes=1)
        np.save(path, np.r_[w.shape[1], w.shape[2], w.transpose(1, 2, 0).ravel()].astype("<i8"))

    def design(self, features):
        x = features.astype(np.int64) - self.center
        return np.column_stack((x, np.full(len(x), 64, dtype=np.int64)))

    def predict(self, features):
        x = self.design(features)
        logits = x @ self.weights.reshape(len(self.center)+1, -1)
        return logits.reshape(len(x), *self.weights.shape[1:]).argmax(axis=2)


def fit(x, y, classes, previous=None, epochs=128):
    """Multiclass margin perceptron, one score vector per output and class."""
    if previous is None:
        shape = (x.shape[1]+1, y.shape[1], classes)
        head = Head(x.sum(axis=0, dtype=np.int64)//len(x), np.zeros(shape, dtype=np.int32))
    else:
        head = Head(previous.center.copy(), previous.weights.copy())
    design = head.design(x)
    # Cache training scores and apply each perceptron update in the dual.
    # Fold the coefficients back into the linear weights for deployment.
    gram = design @ design.T
    scores = (design @ head.weights.reshape(len(head.center)+1, -1)).reshape(len(x), y.shape[1], classes)
    delta = np.zeros_like(scores)
    order = np.random.default_rng(19)
    for _ in range(epochs):
        changes = 0
        for i in order.permutation(len(x)):
            target = y[i]
            outputs = np.arange(len(target))
            row = scores[i].copy()
            row[outputs, target] -= gram[i, i]//2
            rival = row.argmax(axis=1)
            cols = outputs[rival != target]
            if not len(cols):
                continue
            changes += len(cols)
            for labels, sign in ((target, 1), (rival, -1)):
                delta[i, cols, labels[cols]] += sign
                scores[:, cols, labels[cols]] += sign*gram[:, i, None]
        if not changes:
            break
    weights = head.weights + (design.T @ delta.reshape(len(x), -1)).reshape(head.weights.shape)
    if np.any(abs(weights) > np.iinfo(np.int32).max):
        raise OverflowError("readout weights exceeded int32")
    head.weights = weights.astype(np.int32)
    return head


class Replay:
    """Stable integer record IDs. A later write replaces the prior training pair."""
    def __init__(self, capacity, classes, balanced=False):
        if not 1 <= capacity <= 2048 or not 2 <= classes <= 256:
            raise ValueError("invalid capacity or class count")
        self.balanced = balanced
        self.capacity = capacity
        self.classes = classes
        self.records = {}
        self.head = None

    def update(self, ids, features, targets, *, require_exact=False):
        if (features.dtype != np.int8 or features.ndim != 2 or not features.shape[1]
                or targets.ndim != 2 or not targets.shape[1] or not len(ids)
                or not np.issubdtype(targets.dtype, np.integer)
                or targets.min() < 0 or targets.max() >= self.classes):
            raise ValueError("expected int8 features and valid class labels")
        if self.head and self.head.weights.shape[:2] != (features.shape[1]+1, targets.shape[1]):
            raise ValueError("incompatible readout shape")
        if self.balanced and targets.shape[1] != 1:
            raise ValueError("balanced eviction requires one label per record")
        pending = self.records.copy()
        for key, x, y in zip(ids, features, targets, strict=True):
            if not isinstance(key, (int, np.integer)) or not 0 <= int(key) < 2**63:
                raise ValueError("expected a nonnegative int64 id")
            pending.pop(int(key), None)
            pending[int(key)] = (x.copy(), y.astype(np.uint8))
            if len(pending) > self.capacity:
                if require_exact:
                    raise ValueError("strict update would evict a record")
                victim = next(iter(pending))
                if self.balanced:
                    counts = Counter(int(v[1][0]) for v in pending.values())
                    majority = max(counts, key=counts.get)
                    victim = next(k for k, v in pending.items() if v[1][0] == majority)
                del pending[victim]
        x, y = map(np.stack, zip(*pending.values()))
        head = fit(x, y, self.classes)
        if require_exact and not np.array_equal(head.predict(x), y):
            raise ValueError("cannot reproduce retained records, update rejected")
        self.records, self.head = pending, head
        return head

    def save(self, path):
        """Atomic single-writer snapshot. Rebuild weights from the buffer on load."""
        if not self.records:
            raise ValueError("empty replay")
        x, y = map(np.stack, zip(*self.records.values()))
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            with temp.open("wb") as dst:
                np.savez(dst, config=[1, self.capacity, self.classes, int(self.balanced)],
                         ids=np.array(list(self.records), dtype="<i8"), features=x, targets=y)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            version, capacity, classes, balanced = map(int, data["config"])
            if version != 1 or balanced not in (0, 1):
                raise ValueError("unsupported replay format")
            obj = cls(capacity, classes, bool(balanced))
            obj.update(data["ids"], data["features"], data["targets"])
            return obj
