"""Learn contiguous phrase substitutions and apply them before clause matching."""
import numpy as np

from . import edit_language, path_edit
from .path_language import _count, apply, instructions
from .tensor_recurrence import Graph, inline


def _lesson(grammar, models, text, pairs):
    clauses = edit_language._clauses(text)
    words = clauses[0].split()
    numbers = [word for word in words if word.isdigit()]
    if len(clauses) != 1 or len(numbers) != 1:
        raise ValueError("expected one clause with a count")
    arg = np.asarray(_count(numbers[0]))
    goal = path_edit.train(pairs)
    observed = goal(goal.fresh())[1]["hits"]
    effects = np.stack([models[label](dict(arg=arg))[1]["hits"]
                        for label in grammar.meta["labels"]])
    patterns = grammar(grammar.fresh())[1]["patterns"]
    g = Graph()
    op, c = g.op, g.const
    error = op("max", op("abs", op("sub", c(effects), c(observed))), axis=1)
    hits = op("sub", c(1), op("sign", error))
    count = op("sum", hits, axis=0)
    unique = op("sub", c(1), op("sign", op("abs", op("sub", count, c(1)))))
    pattern = op("mul", unique, op("matmul", hits, c(patterns)))
    vocab = grammar.meta["vocab"]
    encoded = [-1 if w.isdigit() else vocab.get(w, -2) for w in words]
    # Identical words and the count slot anchor both clauses. A gap is
    # identified by how many anchors precede it on its side.
    distance = op("abs", op("sub", c(np.array(encoded)[:, None]), pattern))
    links = op("sub", c(1), op("sign", distance))
    source = op("sum", links, axis=1)
    target = op("sum", links, axis=0)

    # Every linked word must have exactly one partner and the same rank
    # on both sides. Crossed and repeated anchors cannot define safe gaps.
    def ranks(anchors, size):
        return op("matmul", anchors, c(np.triu(np.ones((size, size), np.int64))))

    left = ranks(source, len(words))
    right = ranks(target, patterns.shape[1])
    delta = op("abs", op("sub", op("expand", left, axis=1), right))
    crossings = op("sum", op("sum", op("mul", links, delta), axis=1), axis=0)
    multiplicity = op("maximum", op("max", source, axis=0), op("max", target, axis=0))
    g.observers.update(count=count, pattern=pattern, crossings=crossings,
                       multiplicity=multiplicity,
                       source=op("where", source, c(-1), left),
                       target=op("where", target, c(-1), right))
    obs = g({})[1]
    if obs["count"].item() != 1:
        raise ValueError("no unique effect")
    names = {value: key for key, value in vocab.items()}
    names[-1] = numbers[0]
    canonical = [names[i] for i in obs["pattern"] if i]
    if obs["crossings"].item() or obs["multiplicity"].item() != 1:
        raise ValueError("expected distinct anchors preserving word order")

    def groups(tokens, ids):
        result = {}
        for word, group in zip(tokens, ids):
            if group >= 0:
                result.setdefault(int(group), []).append(word)
        return result

    new = groups(words, obs["source"])
    old = groups(canonical, obs["target"])
    if not new or new.keys() != old.keys():
        raise ValueError("expected substitutions preserving the count")
    if any(all(word in vocab for word in phrase) for phrase in new.values()):
        raise ValueError("expected a new phrase in each gap")
    return [(tuple(new[i]), tuple(old[i])) for i in new]


def _compile(grammar, replacements):
    vocab = grammar.meta["vocab"].copy()
    unknown = len(vocab)+1
    old_width = grammar.meta["width"]
    width = old_width * max(map(len, replacements))
    for phrase in replacements:
        for word in phrase:
            vocab.setdefault(word, len(vocab)+1)

    g = Graph()
    g.meta.update(grammar.meta, width=width, vocab=vocab, phrase_transfer=True)
    op, c = g.op, g.const
    tokens = g.state("tokens", np.zeros(width, np.int64))
    g.outputs["tokens"] = tokens
    zero, one = c(0), c(1)

    def equal(a, b):
        return op("sub", one, op("sign", op("abs", op("sub", a, b))))

    # Each matched phrase emits a row of replacement words at its first
    # input position. Covered positions emit nothing. Overlap is ambiguous.
    covered = c(np.zeros(width, np.int64))
    emitted = c(np.zeros((width, old_width), np.int64))
    for phrase, replacement in replacements.items():
        n = len(phrase)
        positions = np.arange(width-n+1)[:, None] + np.arange(n)
        windows = op("take", tokens, c(positions))
        same = equal(windows, c([vocab[w] for w in phrase]))
        match = equal(op("sum", same, axis=1), c(n))
        spans = np.zeros((len(positions), width), np.int64)
        np.put_along_axis(spans, positions, 1, axis=1)
        covered = op("add", covered, op("matmul", match, c(spans)))
        starts = op("pack", match, c(np.zeros(n-1, np.int64)))
        values = [vocab[w] for w in replacement] + [0]*(old_width-len(replacement))
        emitted = op("add", emitted, op("mul", op("expand", starts, axis=1), c(values)))

    # Map out-of-vocabulary words back to the inner grammar's unknown ID.
    fallback = op("take", c(np.minimum(np.arange(len(vocab)+2), unknown)), tokens)
    literal = op("where", covered, zero, fallback)
    first = c((np.arange(old_width) == 0).astype(np.int64))
    emitted = op("add", emitted, op("mul", op("expand", literal, axis=1), first))
    flat = op("pack", emitted)
    occupied = op("sign", flat)
    # Each row is left-aligned, so one prefix sum over row lengths suffices.
    lengths = op("sum", op("sign", emitted), axis=1)
    before = op("matmul", lengths, c(np.triu(np.ones((width, width), np.int64), 1)))
    rank = op("pack", op("add", op("expand", before, axis=1), c(np.arange(1, old_width+1))))
    links = equal(op("expand", rank, axis=1), c(np.arange(1, old_width+1)))
    packed = op("matmul", flat, links)
    overflow = op("maximum", zero, op("sub", op("sum", occupied, axis=0), c(old_width)))
    overlap = op("maximum", zero, op("sub", op("max", covered, axis=0), one))
    valid = equal(op("add", overflow, overlap), zero)
    _, obs = inline(g, grammar, dict(tokens=op("where", valid, packed, zero)))
    count = op("mul", valid, obs["count"])
    # Restore original positions for the count and the unused slot sentinel.
    sources = op("mul", occupied, c(np.repeat(np.arange(width), old_width)))
    indices = op("pack", op("matmul", sources, links), c(width))
    slots = op("take", indices, op("where", equal(count, one), obs["args"], zero))
    g.observers.update(count=count, label=obs["label"], args=slots)
    return g


def learn(language, demonstrations):
    grammar, models = language
    if grammar.meta.get("phrase_transfer"):
        raise ValueError("provide all phrase lessons together")
    replacements = {}
    for text, pairs in demonstrations:
        for phrase, replacement in _lesson(grammar, models, text, pairs):
            if replacements.setdefault(phrase, replacement) != replacement:
                raise ValueError("conflicting phrase meanings")
    if not replacements:
        raise ValueError("missing phrase lessons")
    return _compile(grammar, replacements), models


def _contrast_edges(examples):
    """Mark prefix/suffix contrasts between equally shaped substitution pairs."""
    g = Graph()
    op, c = g.op, g.const
    vocab = {}

    def edge_changes(rows):
        ids = np.array([[vocab.setdefault(w, len(vocab)+1) for w in row] for row in rows])
        delta = op("sub", c(ids[:, None, :]), c(ids[None, :, :]))
        changes = op("sign", op("abs", delta))
        distance = op("sum", changes, axis=2)
        single = op("sub", c(1), op("sign", op("abs", op("sub", distance, c(1)))))
        edges = op("take", changes, c([0, ids.shape[1]-1]), axis=2)
        return op("mul", edges, op("expand", single, axis=2))

    phrases, meanings = zip(*examples)
    aligned = op("mul", edge_changes(phrases), edge_changes(meanings))
    g.observers["edges"] = op("max", aligned, axis=1)
    return g({})[1]["edges"]


def learn_contrasts(language, demonstrations):
    """Factor adjacent unknowns when a change at one edge tracks a changed effect."""
    grammar, models = language
    if grammar.meta.get("phrase_transfer"):
        raise ValueError("provide all phrase lessons together")
    demonstrations = tuple(demonstrations)
    groups = {}
    for text, pairs in demonstrations:
        for source, target in _lesson(grammar, models, text, pairs):
            groups.setdefault((len(source), len(target)), []).append((source, target))

    replacements = {}

    def bind(source, target):
        if replacements.setdefault(source, target) != target:
            raise ValueError("conflicting phrase meanings")

    for shape, examples in groups.items():
        if min(shape) < 2 or len(examples) == 1:
            for source, target in examples:
                bind(source, target)
            continue
        for (source, target), (first, last) in zip(examples, _contrast_edges(examples)):
            if not (first or last):
                bind(source, target)
                continue
            if first and last and min(shape) == 2 and max(shape) > 2:
                raise ValueError("incompatible contrast boundaries")
            begin = int(first)
            end = -1 if last else None
            if first:
                bind(source[:1], target[:1])
            if source[begin:end]:
                bind(source[begin:end], target[begin:end])
            if last:
                bind(source[-1:], target[-1:])
    if not replacements:
        raise ValueError("missing phrase lessons")
    if any(word in grammar.meta["vocab"] for phrase in replacements for word in phrase):
        raise ValueError("contrast lessons require unfamiliar words in each gap")
    result = _compile(grammar, replacements), models
    # If a newly separated word overlaps another phrase, the compiled
    # grammar must still reproduce every original teaching pair.
    for text, pairs in demonstrations:
        rules = instructions(result, text)
        if any(apply(rules, before) != after for before, after in pairs):
            raise ValueError("contrast failed to reproduce a demonstration")
    return result
