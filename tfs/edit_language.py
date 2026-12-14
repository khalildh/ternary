"""Learn clause templates from labeled arguments and bind all words or abstain."""
from itertools import permutations
import re

import numpy as np

from .tensor_recurrence import Graph


def train(examples):
    """Each example names its operation and argument strings in canonical order."""
    vocab, labels, rows, arguments = {}, [], [], []
    width = max(len(text.split()) for text, _, _ in examples)
    for text, operation, args in examples:
        words = text.lower().split()
        if not 1 <= len(args) <= 2 or len(set(args)) != len(args):
            raise ValueError("ambiguous demonstration")
        row = [vocab.setdefault(word, len(vocab)+1) for word in words]
        rows.append(row + [0]*(width-len(row)))
        arguments.append([vocab.get(a, -2) for a in args] + [-1]*(2-len(args)))
        labels.append(operation)

    g = Graph()
    op, c = g.op, g.const
    g.meta.update(vocab=vocab, labels=labels, width=width)
    tokens = g.state("tokens", np.zeros(width, np.int64))
    g.outputs["tokens"] = tokens

    # Align both argument channels against every demonstration word.
    delta = op("sub", c(np.array(rows)[:, None, :]), c(np.array(arguments)[:, :, None]))
    alignment = op("sub", c(1), op("sign", op("abs", delta)))
    counts = op("sum", alignment, axis=2)
    positions = op("where", counts, op("matmul", alignment, c(np.arange(width))), c(width))
    expected = op("where", op("sum", alignment, axis=1), c(-1), c(rows))
    g.observers.update(counts=counts, patterns=expected)
    literal = op("sub", c(1), op("sign", op("abs", op("sub", expected, tokens))))
    slot = op("maximum", c(0), op("sub", c(0), expected))
    match = op("where", slot, op("sign", tokens), literal)
    missing = op("sub", c(width), op("sum", match, axis=1))
    hits = op("sub", c(1), op("sign", missing))
    g.observers.update(count=op("sum", hits, axis=0),
                       label=op("matmul", hits, c(np.arange(len(labels)))),
                       args=op("matmul", hits, positions))
    if not np.array_equal(g(g.fresh())[1]["counts"], np.array(arguments) != -1):
        raise ValueError("ambiguous demonstration")
    return g


def _clauses(text):
    if not re.fullmatch(r"[a-zA-Z0-9 ,\-]+[.]?", text.strip()):
        raise ValueError("unsupported punctuation")
    text = text.strip().lower().removesuffix(".").removeprefix("please ")
    if re.search(r"\b(?:not|never|unless|except|without|or|if|only|instead)\b", text):
        raise ValueError("unsupported condition or modifier")
    clauses = re.split(r" *, *(?:and |then )?| +(?:and|then) +", text)
    if not 1 <= len(clauses) <= 5:
        raise ValueError("expected one to five clauses")
    return clauses


def teach(examples, phrase, restatement):
    """Accept a trusted single-clause paraphrase with unchanged argument words."""
    clauses = _clauses(phrase)
    edits = interpret(train(examples), restatement)
    if len(clauses) != 1 or len(edits) != 1:
        raise ValueError("teach one clause at a time")
    return extend(examples, clauses[0], edits[0])


def extend(examples, phrase, edit):
    """Add one grounded clause without introducing ambiguous matches."""
    label, *args = edit
    candidate = (*examples, (phrase, label, tuple(args)))
    graph = train(candidate)
    patterns = graph(graph.fresh())[1]["patterns"]
    # A pair is disjoint only if some literal conflicts or lengths differ.
    previous, new = patterns[:-1], patterns[-1]
    compatible = ((previous == new) |
                  ((previous == -1) & (new > 0)) |
                  ((previous > 0) & (new == -1)))
    if compatible.all(axis=1).any():
        raise ValueError("overlapping instruction")
    if interpret(graph, phrase) != [edit]:
        raise ValueError("inconsistent instruction")
    return candidate


def interpret(graph, text):
    clauses = _clauses(text)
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


def grounding_graph(size, width):
    """Select a unique bijection from clauses to effects using argument counts."""
    if not 1 <= size <= 5:
        raise ValueError("expected one to five edits")
    orders = np.array(list(permutations(range(size))), dtype=np.int64)
    g = Graph()
    op, c = g.op, g.const
    words = g.state("words", np.zeros((size, 1, 1, width), np.int64))
    args = g.state("args", np.zeros((1, size, 2, 1), np.int64))
    g.outputs.update(words=words, args=args)
    # Word IDs start at one. Zero pads words and -1 pads absent arguments.
    delta = op("abs", op("sub", words, args))
    counts = op("sum", op("sub", c(1), op("sign", delta)), axis=3)
    required = op("maximum", c(0), op("sign", op("reshape", args, shape=[size, 2])))
    errors = op("max", op("abs", op("sub", counts, required)), axis=2)
    indices = orders + size*np.arange(size)
    cost = op("take", op("reshape", errors, shape=[size*size]), c(indices))
    hits = op("sub", c(1), op("sign", op("max", cost, axis=1)))
    g.observers.update(count=op("sum", hits, axis=0), order=op("matmul", hits, c(orders)))
    return g


def ground(examples, request, edits):
    """Learn from an unordered set of observed edits without clause labels."""
    clauses = _clauses(request)
    if len(clauses) != len(edits):
        raise ValueError("expected one change per clause")
    tokens = [clause.split() for clause in clauses]
    g = grounding_graph(len(edits), max(map(len, tokens)))
    inputs = g.fresh()
    vocab = {}
    inputs["args"].fill(-1)
    for i, words in enumerate(tokens):
        inputs["words"][i, 0, 0, :len(words)] = [vocab.setdefault(w, len(vocab)+1) for w in words]
    for j, (_, *args) in enumerate(edits):
        if not 1 <= len(args) <= 2:
            raise ValueError("unsupported arity")
        inputs["args"][0, j, :len(args), 0] = [vocab.get(a, len(vocab)+1) for a in args]
    obs = g(inputs)[1]
    if obs["count"].item() != 1:
        raise ValueError("missing or ambiguous grounding")
    for clause, j in zip(clauses, obs["order"]):
        if not examples:
            examples = extend(examples, clause, edits[j])
            continue
        try:
            known = interpret(train(examples), clause)
        except ValueError:
            examples = extend(examples, clause, edits[j])
        else:
            if known != [edits[j]]:
                raise ValueError("conflicting demonstration")
    return examples
