"""Compare lexical and frozen next6-l8 request readouts without executing actions."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from tfs import request_model
from tfs.tensor_recurrence import Graph
from .continual import Replay, fit
from .continual_trial import features
from .language_cases import DIRECT, NOVEL, REUSE, TRAIN, TRANSFER
from .pilot import Stream, encode, tokenizer


def flatten(group):
    return [(text, label) for label, texts in enumerate(group) for text in texts]


def lower(head):
    """Integer affine readout, declining tied scores."""
    g = Graph()
    width, _, classes = head.weights.shape
    op, c = g.op, g.const
    x = g.state("features", np.zeros(width-1, np.int64))
    g.outputs["features"] = x
    design = op("pack", op("sub", x, c(head.center)), c([64]))
    scores = op("matmul", design, c(head.weights[:, 0].astype(np.int64)))
    winners = op("sub", c(1), op("sign", op("sub", op("max", scores, axis=0), scores)))
    unique = op("sub", op("sum", winners, axis=0), c(1))
    best = op("sum", op("mul", winners, c(np.arange(classes))), axis=0)
    g.observers.update(intent=op("where", unique, c(0), best), scores=scores)
    return g


def predict(graph, vector):
    return graph({"features":vector.astype(np.int64)})[1]["intent"].item()


def metrics(rows, key):
    return dict(exact=sum(row[key] == row["expected"] for row in rows),
                wrong_suggestion=sum(row[key] != 0 and row[key] != row["expected"] for row in rows),
                unsupported_accepted=sum(row[key] != 0 and not row["expected"] for row in rows),
                declined=sum(row[key] == 0 for row in rows))


def evaluate(model, library, out):
    out.mkdir(exist_ok=False)
    stream = Stream(model, library)
    tok = tokenizer(model)
    before = stream.snapshot()

    @lru_cache(maxsize=256)
    def vector(text):
        return features(stream, encode(tok, text))

    train = flatten(TRAIN)
    lexical = request_model.train(train)
    x = np.stack([vector(text) for text, _ in train])
    y = np.array([[label] for _, label in train])
    head = fit(x, y, len(TRAIN))
    lower(head).save(out / "readout")
    graph = Graph.load(out / "readout")
    summary = {}
    report = {}
    for name, group in (("train", TRAIN), ("direct", DIRECT), ("transfer", TRANSFER)):
        rows = []
        for text, expected in flatten(group):
            v = vector(text)
            predicted = predict(graph, v)
            baseline = request_model.classify(lexical, text)
            rows.append(dict(text=text, expected=expected, lexical=baseline, next6=predicted,
                             agreement=baseline if baseline == predicted else 0))
        report[name] = rows
        summary[name] = {key:metrics(rows, key) for key in ("lexical", "next6", "agreement")}
        summary[name]["cases"] = len(rows)
    # Supply all 40 transfer labels as feedback only after scoring the first run.
    corrected = train + flatten(TRANSFER)
    revised_words = request_model.train(corrected)
    replay = Replay(len(corrected), len(TRAIN))
    replay.update(range(len(train)), x, y, require_exact=True)
    feedback = flatten(TRANSFER)
    replay.update(range(len(train), len(corrected)),
                  np.stack([vector(text) for text, _ in feedback]),
                  np.array([[label] for _, label in feedback]), require_exact=True)
    replay.save(out / "memory.npz")
    revised = lower(Replay.load(out / "memory.npz").head)
    for name, group in (("reuse", REUSE), ("novel", NOVEL)):
        rows = []
        for text, expected in flatten(group):
            v = vector(text)
            rows.append(dict(text=text, expected=expected,
                             lexical=request_model.classify(lexical, text),
                             next6=predict(graph, v),
                             lexical_revised=request_model.classify(revised_words, text),
                             next6_revised=predict(revised, v)))
        report[name] = rows
        summary[name] = {key:metrics(rows, key) for key in
                         ("lexical", "next6", "lexical_revised", "next6_revised")}
        summary[name]["cases"] = len(rows)
    if stream.snapshot() != before:
        raise RuntimeError("feature queries changed the persistent field")
    for key, obj in (("requests", report), ("scores", summary)):
        (out / (key+".json")).write_text(json.dumps(obj, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "out"):
        p.add_argument(name, type=Path)
    print(evaluate(**vars(p.parse_args())))
