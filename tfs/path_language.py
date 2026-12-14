"""Learn how a numeric argument moves the two ends of a path span."""
import re

import numpy as np

from . import edit_language, path_edit
from .tensor_recurrence import Graph, inline


def _count(word):
    if not re.fullmatch("[1-9][0-9]?", word) or int(word) > path_edit.WIDTH:
        raise ValueError("expected a bounded positive count")
    return int(word)


def _fit(examples):
    """Fit each signed anchor to a constant or a unit change per count."""
    width = path_edit.WIDTH
    axis = np.arange(-width, width)
    anchors = np.stack((np.repeat(axis, len(axis)), np.tile(axis, len(axis))), axis=1)
    counts, masks = [], []
    for count, pairs in examples:
        goal = path_edit.train(pairs)
        mask = goal(goal.fresh())[1]["hits"]
        if mask.sum() != 1:
            raise ValueError("ambiguous teaching paths")
        masks.append(mask)
        counts.append(count)

    g = Graph()
    op, c = g.op, g.const
    arg = g.state("arg", 1)
    g.outputs["arg"] = arg
    observed = op("matmul", c(np.stack(masks)), c(anchors))
    slopes = c(np.array([-1, 0, 1]))
    offsets = op("sub", op("expand", observed, axis=2),
                 op("mul", c(np.array(counts)[:, None, None]), slopes))
    bias = op("take", offsets, c(0))
    error = op("max", op("abs", op("sub", offsets, bias)), axis=0)
    live = op("sub", c(1), op("sign", error))
    predicted = op("sum", op("mul", live, op("add", bias, op("mul", arg, slopes))), axis=1)
    distance = op("max", op("abs", op("sub", c(anchors), predicted)), axis=1)
    g.observers.update(matches=op("sum", live, axis=1),
                       hits=op("sub", c(1), op("sign", distance)))
    if not (g(g.fresh())[1]["matches"] == 1).all():
        raise ValueError("inconsistent or insufficient count examples")
    return g


def train(groups):
    """Each group provides one wording at different counts with paired paths."""
    templates, models = (), {}
    for i, group in enumerate(groups):
        label = str(i)
        examples = []
        for text, pairs in group:
            numbers = [w for w in text.split() if w.isdigit()]
            if len(numbers) != 1:
                raise ValueError("expected one count")
            word = numbers[0]
            if not examples:
                templates = edit_language.extend(templates, text, (label, word))
                grammar = edit_language.train(templates)
            if edit_language.interpret(grammar, text) != [(label, word)]:
                raise ValueError("inconsistent teaching phrase")
            examples.append((_count(word), pairs))
        if not examples:
            raise ValueError("empty teaching group")
        models[label] = _fit(examples)
    if not models:
        raise ValueError("missing teaching groups")
    return grammar, models


def instructions(language, request):
    """Compile a sequence of clauses to span predictors in request order."""
    grammar, models = language
    rules = []
    for label, word in edit_language.interpret(grammar, request):
        hits = models[label](dict(arg=np.asarray(_count(word))))[1]["hits"]
        if hits.sum() != 1:
            raise ValueError("argument exceeds the span domain")
        rules.append(path_edit.export_rule(hits))
    return rules


def apply(rules, path):
    for rule in rules:
        path = path_edit.predict(rule, path)
    return path


def _aligned_word(patterns, effects, observed, tokens, unknown):
    """Find one template agreeing on the span and every known token."""
    g = Graph()
    op, c = g.op, g.const
    # Effects and templates have the same leading dimension.
    delta = op("abs", op("sub", c(effects), c(observed)))
    mismatch = op("abs", op("sub", c(patterns), c(tokens)))
    known = op("mul", mismatch, c(np.asarray(tokens) != unknown))
    errors = op("add", op("max", delta, axis=1), op("max", known, axis=1))
    matches = op("sub", c(1), op("sign", errors))
    g.observers.update(count=op("sum", matches, axis=0),
                       template=op("matmul", matches, c(patterns)))
    result = g({})[1]
    if result["count"].item() != 1:
        raise ValueError("no unique wording and effect match")
    return result["template"]


def learn_words(language, demonstrations):
    """Bind a new word at one position from an unlabeled phrase and path pairs.

    All lessons refer to the original grammar. The learned substitutions can
    be combined in subsequent requests but cannot recursively teach each other.
    """
    grammar, models = language
    if grammar.meta.get("word_transfer") or grammar.meta.get("order_transfer"):
        raise ValueError("teach all word lessons against the original grammar")
    vocab = grammar.meta["vocab"].copy()
    width = grammar.meta["width"]
    patterns = grammar(grammar.fresh())[1]["patterns"]
    unknown = len(vocab)+1
    replacements = {}
    for phrase, pairs in demonstrations:
        clauses = edit_language._clauses(phrase)
        words = clauses[0].split()
        if len(clauses) != 1 or len(words) > width:
            raise ValueError("expected one clause")
        numbers = [w for w in words if w.isdigit()]
        if len(numbers) != 1:
            raise ValueError("expected one count")
        arg = np.asarray(_count(numbers[0]))
        tokens = [-1 if w.isdigit() else vocab.get(w, unknown) for w in words]
        if tokens.count(unknown) != 1:
            raise ValueError("expected one new word")
        position = tokens.index(unknown)
        tokens.extend([0]*(width-len(tokens)))
        goal = path_edit.train(pairs)
        observed = goal(goal.fresh())[1]["hits"]
        effects = np.stack([models[label](dict(arg=arg))[1]["hits"]
                            for label in grammar.meta["labels"]])
        template = _aligned_word(patterns, effects, observed, tokens, unknown)
        canonical = int(template[position])
        key = (position, words[position])
        if canonical <= 0 or replacements.setdefault(key, canonical) != canonical:
            raise ValueError("conflicting word meaning")

    if not replacements:
        raise ValueError("missing word demonstrations")
    for _, word in replacements:
        vocab.setdefault(word, len(vocab)+1)
    # Preserve padding and reserve a final ID for words absent from the vocabulary.
    stride = len(vocab)+2
    mapping = np.tile(np.arange(stride), (width, 1))
    for (position, word), canonical in replacements.items():
        mapping[position, vocab[word]] = canonical
    graph = Graph()
    graph.meta.update(grammar.meta, vocab=vocab, word_transfer=True)
    tokens = graph.state("tokens", np.zeros(width, np.int64))
    graph.outputs["tokens"] = tokens
    offsets = graph.op("add", tokens, graph.const(stride*np.arange(width)))
    normalized = graph.op("take", graph.const(mapping.ravel()), offsets)
    _, obs = inline(graph, grammar, dict(tokens=normalized))
    graph.observers.update(obs)
    return graph, models


def _alignment(patterns, effects, observed, tokens):
    """Infer canonical-to-input positions from both path effects and token identity."""
    g = Graph()
    op, c = g.op, g.const

    def equal(a, b):
        return op("sub", c(1), op("sign", op("abs", op("sub", a, b))))

    length = len(tokens)
    links = equal(c(patterns[:, :length, None]), c(tokens))
    # A valid template must use each word once in both directions.
    rows = equal(op("sum", links, axis=2), c(1))
    cols = equal(op("sum", links, axis=1), c(1))
    complete = equal(op("sum", op("mul", rows, cols), axis=1), c(length))
    lengths = op("sum", op("sign", op("abs", c(patterns))), axis=1)
    compatible = op("mul", complete, equal(lengths, c(length)))
    distance = op("max", op("abs", op("sub", c(effects), c(observed))), axis=1)
    hits = op("mul", compatible, equal(distance, c(0)))
    orders = op("matmul", links, c(np.arange(length)))
    g.observers.update(count=op("sum", hits, axis=0), order=op("matmul", hits, orders))
    result = g({})[1]
    if result["count"].item() != 1:
        raise ValueError("no unique word order consistent with the effect")
    return result["order"]


def learn_order(language, phrase, pairs):
    """Learn a word-order change from one canonical-vocabulary clause and path pairs."""
    grammar, models = language
    if grammar.meta.get("order_transfer"):
        raise ValueError("expected grammar without a learned order")
    clauses = edit_language._clauses(phrase)
    words = clauses[0].split()
    width = grammar.meta["width"]
    numbers = [w for w in words if w.isdigit()]
    if len(clauses) != 1 or len(words) > width or len(numbers) != 1:
        raise ValueError("expected one clause with a count")
    arg = np.asarray(_count(numbers[0]))
    tokens = [-1 if w.isdigit() else grammar.meta["vocab"].get(w, -2) for w in words]
    patterns = grammar(grammar.fresh())[1]["patterns"]
    effects = np.stack([models[label](dict(arg=arg))[1]["hits"]
                        for label in grammar.meta["labels"]])
    goal = path_edit.train(pairs)
    order = _alignment(patterns, effects, goal(goal.fresh())[1]["hits"], tokens)
    if np.array_equal(order, np.arange(len(words))):
        raise ValueError("already in canonical order")

    graph = Graph()
    graph.meta.update(grammar.meta, order_transfer=True)
    op, c = graph.op, graph.const
    raw = graph.state("tokens", np.zeros(width, np.int64))
    graph.outputs["tokens"] = raw
    # Keep padding and the unused argument sentinel fixed.
    permutation = np.concatenate((order, np.arange(len(words), width+1)))
    reordered = op("take", raw, c(permutation[:-1]))
    _, original = inline(graph, grammar, dict(tokens=raw))
    _, alternate = inline(graph, grammar, dict(tokens=reordered))
    length = op("sum", op("sign", raw), axis=0)
    same = op("sub", c(1), op("sign", op("abs", op("sub", length, c(len(words))))))
    count = op("mul", same, alternate["count"])
    # Ambiguous matches are rejected by interpret before using the label or slots.
    unique = op("sub", c(1), op("sign", op("abs", op("sub", count, c(1)))))
    slots = op("take", c(permutation), op("where", unique, alternate["args"], c(0)))
    graph.observers.update(patterns=original["patterns"], count=op("add", original["count"], count),
                           label=op("where", unique, alternate["label"], original["label"]),
                           args=op("where", unique, slots, original["args"]))
    edit_language.interpret(graph, phrase)
    return graph, models
