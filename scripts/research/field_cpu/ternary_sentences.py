"""Measure packed one- to three-trit storage on the external sentence baseline."""
import argparse
import json
from pathlib import Path

import numpy as np

from .sentence_transfer import Encoder, score

GROUP = 64
POWERS = np.array([1, 3, 9, 27, 81], np.uint8)


def pack(values, trits):
    """Fit symmetric integer levels and a least-squares scale per 64 values."""
    if trits not in (1, 2, 3) or not values.size or values.size % GROUP or not np.isfinite(values).all():
        raise ValueError("expected finite groups of 64 and one to three trits")
    if np.max(np.abs(values)) > 65504:
        raise ValueError("weights exceed float16 scale range")
    x = values.astype(np.float32, copy=False).reshape(-1, GROUP)
    bound = (3**trits-1)//2
    scale = np.sqrt((x*x).mean(axis=1, keepdims=True)) * {1: 1.25, 2: 0.6, 3: 0.21}[trits]
    for _ in range(5):
        q = np.rint(x/np.maximum(scale, 1e-12)).clip(-bound, bound)
        scale = (q*x).sum(axis=1, keepdims=True)/np.maximum((q*q).sum(axis=1, keepdims=True), 1)
    codes = (q+bound).astype(np.uint8).ravel()
    digits = np.empty(codes.size*trits, np.uint8)
    for j in range(trits):
        digits[j::trits] = codes//(3**j) % 3
    padded = np.pad(digits, (0, -digits.size % 5))
    return padded.reshape(-1, 5) @ POWERS, scale.astype(np.float16).ravel()


def unpack(packed, scales, shape, trits):
    size = int(np.prod(shape))
    if (trits not in (1, 2, 3) or packed.dtype != np.uint8 or packed.ndim != 1
            or scales.ndim != 1 or size <= 0 or len(scales)*GROUP != size
            or len(packed) != (size*trits+4)//5 or np.any(packed > 242)
            or not np.isfinite(scales).all() or np.any(scales < 0)):
        raise ValueError("invalid packed weights")
    digits = (packed[:, None]//POWERS % 3).ravel()[:size*trits]
    codes = digits.reshape(-1, trits) @ POWERS[:trits]
    q = codes.astype(np.float32)-(3**trits-1)//2
    return (q.reshape(-1, GROUP)*scales[:, None]).reshape(shape)


def export(params, path, trits):
    arrays = {"trits":np.array([trits], np.int8)}
    for key, values in params.items():
        if key.startswith("pooler."):
            continue  # Sentence embedding uses the token average.
        if values.ndim == 1:
            arrays[key] = values
        else:
            arrays[key+".codes"], arrays[key+".scales"] = pack(values, trits)
            arrays[key+".shape"] = np.asarray(values.shape, np.int64)
    with path.open("xb") as f:
        np.savez(f, **arrays)


class PackedEncoder(Encoder):
    """Dequantize once at load time. Compute remains floating point."""
    def load_weights(self, path):
        self.params = {}
        with np.load(path, allow_pickle=False) as arrays:
            trits = arrays["trits"].item()
            for key in arrays.files:
                if key.endswith(".codes"):
                    name = key.removesuffix(".codes")
                    self.params[name] = unpack(arrays[key], arrays[name+".scales"],
                                               tuple(arrays[name+".shape"]), trits)
                elif key.endswith((".weight", ".bias")):
                    self.params[key] = arrays[key]


def summary(report):
    return dict(model_bytes=report["model_bytes"], splits={
        name: dict(cases=row["cases"], **row["minilm"])
        for name, row in report.items() if isinstance(row, dict)
    })


def evaluate(model, tokenizer, out):
    out.mkdir(exist_ok=False)
    original = Encoder(model, tokenizer)
    results = {}
    for trits in (1, 2, 3):
        path = out / f"model-{trits}.npz"
        export(original.params, path, trits)
        packed = PackedEncoder(path, tokenizer)
        report = score(packed, path.stat().st_size, out / str(trits))
        results[str(trits)] = summary(report)
        print(trits, path.stat().st_size, {k:v["minilm"]["exact"] for k,v in report.items()
                                         if isinstance(v, dict)}, flush=True)
    (out / "packed.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "out"):
        p.add_argument(key, type=Path)
    evaluate(**vars(p.parse_args()))
