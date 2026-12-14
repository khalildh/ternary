"""Learn clause templates from labeled arguments and bind all words or abstain."""
import re

import numpy as np

from .tensor_recurrence import Graph


def train(examples):
    """Each example names its operation and argument strings in canonical order."""
    vocab, labels, patterns, positions = {}, [], [], []
    width = max(len(text.split()) for text, _, _ in examples)
    for text, operation, args in examples:
        words = text.lower().split()
        if not 1 <= len(args) <= 2 or any(words.count(a) != 1 for a in args) or len(set(args)) != len(args):
            raise ValueError("ambiguous demonstration")
        binding = [words.index(a) for a in args]
        row = [0]*width
        for i, word in enumerate(words):
            row[i] = -1 if i in binding else vocab.setdefault(word, len(vocab)+1)
        patterns.append(row)
        positions.append(binding+[width]*(2-len(binding)))
        labels.append(operation)

    g = Graph()
    op, c = g.op, g.const
    g.meta.update(vocab=vocab, labels=labels, width=width)
    tokens = g.state("tokens", np.zeros(width, np.int64))
    g.outputs["tokens"] = tokens
    expected = c(np.array(patterns))
    literal = op("sub", c(1), op("sign", op("abs", op("sub", expected, tokens))))
    slot = op("maximum", c(0), op("sub", c(0), expected))
    match = op("where", slot, op("sign", tokens), literal)
    missing = op("sub", c(width), op("sum", match, axis=1))
    hits = op("sub", c(1), op("sign", missing))
    g.observers.update(count=op("sum", hits, axis=0),
                       label=op("matmul", hits, c(np.arange(len(labels)))),
                       args=op("matmul", hits, c(np.array(positions))))
    return g


def interpret(graph, text):
    if not re.fullmatch(r"[a-zA-Z0-9 ,\-]+[.]?", text.strip()):
        raise ValueError("unsupported punctuation")
    text = text.strip().lower().removesuffix(".").removeprefix("please ")
    if re.search(r"\b(?:not|never|unless|except|without|or|if|only|instead)\b", text):
        raise ValueError("unsupported condition or modifier")
    clauses = re.split(r" *, *(?:and |then )?| +(?:and|then) +", text)
    if not 1 <= len(clauses) <= 5:
        raise ValueError("expected one to five clauses")
    edits = []
    for clause in clauses:
        words = clause.split()
        inputs = graph.fresh()
        width = graph.meta["width"]
        vocab = graph.meta["vocab"]
        if not 1 <= len(words) <= width:
            raise ValueError("unrecognized instruction")
        inputs["tokens"][:len(words)] = [vocab.get(w, len(vocab)+1) for w in words]
        obs = graph(inputs)[1]
        if obs["count"].item() != 1:
            raise ValueError("missing or ambiguous instruction")
        label = graph.meta["labels"][obs["label"].item()]
        args = [words[i] for i in obs["args"] if i < width]
        edits.append((label, *args))
    return edits
