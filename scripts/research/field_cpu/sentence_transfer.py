"""Offline external MiniLM baseline with the same integer intent head as next6."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from .clarification_cases import CLEAR, INDIRECT, OUTSIDE
from .continual import fit
from .language_cases import TRAIN, TRANSFER, DIRECT, NOVEL, REUSE
from .language_probe import flatten, lower, metrics, predict
from .layer_cases import FRESH
from tfs import request_model
from tfs.tensor_recurrence import Graph

# sentence-transformers/all-MiniLM-L6-v2, 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
MODEL = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
TOKENIZER = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("expected pinned all-MiniLM-L6-v2 files")
    return data


class Encoder:
    """Single unpadded sequence, no model-specific Python download or pickle."""
    def __init__(self, model, tokenizer):
        self.load_weights(model)
        self.tokenizer = Tokenizer.from_str(checked(tokenizer, TOKENIZER).decode())
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    def load_weights(self, model):
        data = checked(model, MODEL)
        offset = 8+int.from_bytes(data[:8], "little")
        header = json.loads(data[8:offset])
        self.params = {}
        for name, spec in header.items():
            if name != "__metadata__" and spec["dtype"] == "F32":
                self.params[name] = np.ndarray(spec["shape"], "<f4", data, offset+spec["data_offsets"][0])

    def encode(self, text):
        from scipy.special import erf, softmax
        ids = self.tokenizer.encode(text).ids
        n = len(ids)
        if not 2 < n <= 256:
            raise ValueError("expected 1 to 254 content tokens")
        p = self.params

        def norm(x, prefix):
            centered = x-x.mean(axis=1, keepdims=True)
            scale = np.sqrt((centered**2).mean(axis=1, keepdims=True)+1e-12)
            return centered/scale*p[prefix+".weight"]+p[prefix+".bias"]

        x = norm(p["embeddings.word_embeddings.weight"][ids]
                 + p["embeddings.token_type_embeddings.weight"][0]
                 + p["embeddings.position_embeddings.weight"][:n], "embeddings.LayerNorm")
        for i in range(6):
            prefix = f"encoder.layer.{i}."
            def linear(x, name):
                return x @ p[prefix+name+".weight"].T+p[prefix+name+".bias"]

            q, k, v = (linear(x, "attention.self."+key).reshape(n, 12, 32).transpose(1, 0, 2)
                       for key in ("query", "key", "value"))
            weights = softmax((q @ k.transpose(0, 2, 1))/np.float32(32**0.5), axis=-1)
            context = (weights @ v).transpose(1, 0, 2).reshape(n, 384)
            x = norm(x+linear(context, "attention.output.dense"), prefix+"attention.output.LayerNorm")
            h = linear(x, "intermediate.dense")
            h = 0.5*h*(1+erf(h/np.float32(2**0.5)))
            x = norm(x+linear(h, "output.dense"), prefix+"output.LayerNorm")
        pooled = x.mean(axis=0)
        return (pooled*127 // abs(pooled).max()).clip(-127, 127).astype(np.int8)


def evaluate(model, tokenizer, out):
    return score(Encoder(model, tokenizer), model.stat().st_size, out)


def score(encoder, model_bytes, out):
    out.mkdir(exist_ok=False)
    train = flatten(TRAIN)+flatten(TRANSFER)
    x = np.stack([encoder.encode(t) for t, _ in train])
    y = np.array([[label] for _, label in train])
    lexical = request_model.train(train)
    lower(fit(x, y, 5)).save(out / "head")
    graph = Graph.load(out / "head")
    report = {}
    times = []
    splits = dict(direct=flatten(DIRECT), novel=flatten(NOVEL), reuse=flatten(REUSE),
                  fresh=flatten(FRESH), clear=flatten(CLEAR), indirect=flatten(INDIRECT),
                  outside=[(t, 0) for t in OUTSIDE])
    with (out / "sentence.jsonl").open("x") as dst:
        for name, cases in splits.items():
            rows = []
            for text, expected in cases:
                start = time.perf_counter_ns()
                vector = encoder.encode(text)
                times.append((time.perf_counter_ns()-start)/1e6)
                a = request_model.classify(lexical, text)
                b = predict(graph, vector)
                row = dict(text=text, expected=expected, lexical=a, minilm=b,
                           agreement=a if a == b else 0)
                rows.append(row)
                dst.write(json.dumps(dict(split=name, **row))+"\n")
            report[name] = {k:metrics(rows, k) for k in ("lexical", "minilm", "agreement")}
            report[name]["cases"] = len(rows)
    report["model_bytes"] = model_bytes
    report["median_ms"] = float(np.median(times))
    (out / "sentence.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "out"):
        p.add_argument(key, type=Path)
    print(evaluate(**vars(p.parse_args())))
