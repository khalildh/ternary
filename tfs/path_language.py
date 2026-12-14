"""Learn how a numeric argument moves the two ends of a path span."""
import re

import numpy as np

from . import edit_language, path_edit
from .tensor_recurrence import Graph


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
