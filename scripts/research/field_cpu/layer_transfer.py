"""Select next6 feature depth on training folds only. Run the chosen prefix."""
import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import numpy as np

from .continual import fit
from .language_cases import TRAIN, TRANSFER
from .language_probe import flatten, lower, metrics, predict
from .layer_cases import FRESH
from .pilot import Stream, encode, ptr, tokenizer
from tfs import request_model
from tfs.tensor_recurrence import Graph

LAYERS = 12
WIDTH = 768


def extract(stream, tokens, depth=None):
    ids = np.asarray(tokens, dtype=np.int32)
    if ids.ndim != 1 or not 1 <= len(ids) <= 64:
        raise ValueError("expected 1 to 64 token IDs")
    if depth is None:
        out = np.empty((LAYERS+1, len(ids), WIDTH), np.int8)
        status = stream.lib.stream_feature_stack(ptr(ids), len(ids), ct.c_void_p(out.ctypes.data),
                                                  ct.c_size_t(out.nbytes))
    else:
        if type(depth) is not int or not 0 <= depth <= LAYERS:
            raise ValueError("invalid feature depth")
        out = np.empty((len(ids), WIDTH), np.int8)
        status = stream.lib.stream_feature_depth(ptr(ids), len(ids), depth, ct.c_void_p(out.ctypes.data))
    if status:
        raise ValueError("native feature extraction failed")
    return out


def pool(rows):
    sums = rows.sum(axis=-2, dtype=np.int64)
    return (sums*127 // np.maximum(1, abs(sums).max(axis=-1, keepdims=True))).astype(np.int8)


def select(x, y):
    """Hold out two expressions per class per fold, one from each source."""
    scores = []
    for depth in range(x.shape[1]):
        exact = wrong = 0
        for fold in range(8):
            test = np.arange(len(x)) % 8 == fold
            graph = lower(fit(x[~test, depth], y[~test], 5))
            for v, expected in zip(x[test, depth], y[test, 0]):
                label = predict(graph, v)
                exact += int(label == expected)
                wrong += int(label != 0 and label != expected)
        scores.append(dict(depth=depth, exact=exact, wrong=wrong))
    best = min(scores, key=lambda r: (-r["exact"], r["wrong"], r["depth"]))
    return best["depth"], scores


def benchmark(stream, ids, selected):
    depths = (selected, LAYERS)
    timings = {depth: [] for depth in depths}
    for depth in depths:
        extract(stream, ids[0], depth)
    for index, tokens in enumerate(ids):
        for depth in depths[::1 if index % 2 else -1]:
            start = time.perf_counter_ns()
            extract(stream, tokens, depth)
            timings[depth].append((time.perf_counter_ns()-start)/1e6)
    return {depth: dict(median_ms=float(np.median(times)), p90_ms=float(np.percentile(times, 90)))
            for depth, times in timings.items()}


def evaluate(model, library, out):
    out.mkdir(exist_ok=False)
    stream = Stream(model, library)
    tok = tokenizer(model)
    before = stream.snapshot()
    training = flatten(TRAIN)+flatten(TRANSFER)
    x = np.stack([pool(extract(stream, encode(tok, text))) for text, _ in training])
    y = np.array([[label] for _, label in training])
    depth, cv = select(x, y)
    selected = lower(fit(x[:, depth], y, 5))
    selected.meta.update(depth=depth)
    selected.save(out / "selected")
    selected = Graph.load(out / "selected")
    final = lower(fit(x[:, -1], y, 5))
    lexical = request_model.train(training)
    rows = []
    for text, expected in flatten(FRESH):
        tokens = encode(tok, text)
        prefix = extract(stream, tokens, depth)
        all_layers = extract(stream, tokens)
        np.testing.assert_array_equal(prefix, all_layers[depth])
        rows.append(dict(text=text, expected=expected, lexical=request_model.classify(lexical, text),
                         selected=predict(selected, pool(prefix)), final=predict(final, pool(all_layers[-1]))))
    timing = benchmark(stream, [encode(tok, r["text"]) for r in rows], depth)
    if before != stream.snapshot():
        raise RuntimeError("feature extraction changed the field snapshot")
    report = dict(timing=timing, selected_depth=depth, folds=cv, training=len(x), fresh=len(rows),
                  results={key:metrics(rows, key) for key in ("lexical", "selected", "final")})
    (out / "layers.json").write_text(json.dumps(report, indent=2)+"\n")
    (out / "fresh.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "out"):
        p.add_argument(name, type=Path)
    print(evaluate(**vars(p.parse_args())))
