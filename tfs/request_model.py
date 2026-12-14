"""Small supervised intent model with integer scoring and an abstain output."""
from collections import Counter
import re

import numpy as np

from .tensor_recurrence import Graph


def features(text):
    words = re.findall(r"[a-z0-9]+", text.casefold())
    words = [w for w in words if w not in {
        "a", "an", "my", "me", "it", "you", "its", "the", "this", "that", "for", "to",
        "please", "do", "can", "could", "would", "is", "make", "give", "up", "i",
    }]
    return Counter(words + [" ".join(pair) for pair in zip(words, words[1:])])


def train(examples):
    """Lower document-frequency-weighted intent prototypes to a fixed DAG."""
    rows = [(features(text), label) for text, label in examples]
    labels = sorted({label for _, label in rows})
    vocab = sorted(set().union(*(set(row) for row, _ in rows)))
    if len(labels) < 2 or not vocab:
        raise ValueError("need multiple intents and a vocabulary")
    counts = np.array([[sum(w in row for row, y in rows if y == label)
                        for w in vocab] for label in labels])
    # Discount shared vocabulary and emphasize distinctive word pairs.
    weights = (1+np.log(counts.clip(min=1))) * (counts > 0)
    weights *= np.log((1+len(labels))/(counts.astype(bool).sum(axis=0)+1))
    weights *= np.array([2 if " " in w else 1 for w in vocab])
    g = Graph()
    g.meta.update(vocab=vocab, labels=labels)
    c, op = g.const, g.op
    x = g.state("features", np.zeros(len(vocab), np.int64))
    g.outputs["features"] = x
    scores = op("matmul", c(np.rint(weights*100).astype(np.int64)), x)
    best = op("max", scores, axis=0)
    wins = op("sub", c(1), op("sign", op("sub", best, scores)))
    second = op("max", op("where", wins, c(0), scores), axis=0)
    margin = op("sub", best, second)
    unique = op("sub", c(2), op("sum", wins, axis=0))
    confident = op("maximum", c(0), op("sign", op("sub", margin, c(60))))
    value = op("sum", op("mul", wins, c(labels)), axis=0)
    g.observers.update(intent=op("where", op("maximum", c(0), op("mul", unique, confident)), value, c(0)),
                       scores=scores)
    return g


def classify(graph, text):
    # Negation and compound instructions are outside this single-intent model.
    if re.search(r"\b(no|not|never|without|except|and|instead|avoid|stop|unless|or)\b|n['’]t\b", text.casefold()):
        return 0
    tokens = features(text)
    x = np.array([int(w in tokens) for w in graph.meta["vocab"]], dtype=np.int64)
    return graph({"features": x})[1]["intent"].item()
