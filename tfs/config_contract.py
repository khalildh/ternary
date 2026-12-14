"""Infer line-preserving edits over a restricted, ordered configuration schema."""
import re

import numpy as np

from .tensor_recurrence import Graph


def parse(blob):
    """Address keys by section position and name. Trivia has no editable address."""
    if not blob.endswith(b"\n"):
        raise ValueError("expected LF-terminated configuration")
    sections, lines = [], []
    seen = set()
    for line in blob.splitlines(keepends=True):
        header = re.fullmatch(rb"\[([a-z][a-z0-9-]*)\]\n", line)
        key = re.fullmatch(rb"[ \t]*([a-z][a-z0-9-]*)[ \t]*=[ \t]*[a-zA-Z0-9_ ./-]*\n", line)
        if header:
            section = header[1].decode()
            if section in sections:
                raise ValueError("duplicate section")
            sections.append(section)
            address = str(len(sections))
        elif key and sections:
            address = f"{len(sections)}.{key[1].decode()}"
        elif re.fullmatch(rb"[ \t]*(?:#[^\r\n]*)?\n", line):
            address = None
        else:
            raise ValueError("unsupported configuration syntax")
        if address is not None and address in seen:
            raise ValueError("duplicate address")
        seen.add(address)
        lines.append((address, line))
    if not sections:
        raise ValueError("missing section")
    return sections, lines


def train(examples):
    """Induce one of copy, omit or fixed replacement for each demonstrated address."""
    if len(examples) < 2:
        raise ValueError("need two or more demonstrations")
    sections, lines = parse(examples[0][0])
    keys = [k for k, _ in lines if k is not None]
    literals = {b"": 0}

    def encode(entries):
        mapping = dict(entries)
        return [literals.setdefault(mapping[k], len(literals)) if k in mapping else 0 for k in keys]

    source, target = [], []
    for before, after in examples:
        names, left = parse(before)
        _, right = parse(after)
        if names != sections or {k for k, _ in left if k} != set(keys):
            raise ValueError("inconsistent input schema")
        source.append(encode(left))
        target.append(encode(right))

    g = Graph()
    op, c = g.op, g.const
    original, expected = c(np.array(source)), c(np.array(target))
    reference = op("take", expected, c(0))

    def uniform(a, b):
        return op("sub", c(1), op("sign", op("max", op("abs", op("sub", a, b)), axis=0)))

    copy = uniform(original, expected)
    fixed = uniform(reference, expected)
    valid = op("maximum", copy, fixed)
    # Index zero is a protected line, including keys absent from training.
    rules = op("pack", c([-1]), op("where", copy, c(-1), reference))
    addresses = g.state("addresses", np.array([0], np.int64))
    g.outputs.update(addresses=addresses)
    g.observers.update(rule=op("take", rules, addresses), valid=valid)
    # Keep only emitted constants in the artifact. Copy rules need no source values.
    learned = g(dict(addresses=np.arange(1, len(keys)+1)))[1]
    if not learned["valid"].all():
        raise ValueError("conflicting demonstrations")
    emitted = set(learned["rule"].tolist())
    g.meta.update(sections=sections, keys=keys,
                  literals={str(i):line.decode() for line, i in literals.items() if i in emitted})
    for before, after in examples:
        if transform(g, before) != after:
            raise ValueError("demonstration requires unsupported edits")
    return g


def transform(graph, blob):
    sections, lines = parse(blob)
    keys = graph.meta["keys"]
    if sections != graph.meta["sections"] or not set(keys) <= {key for key, _ in lines}:
        raise ValueError("incompatible input schema")
    mapping = {key:i for i, key in enumerate(keys, 1)}
    addresses = np.array([mapping.get(key, 0) for key, _ in lines], np.int64)
    obs = graph(dict(addresses=addresses))[1]
    if not obs["valid"].all():
        raise ValueError("conflicting demonstrations")
    output = b"".join(line if rule < 0 else graph.meta["literals"][str(rule)].encode()
                      for (_, line), rule in zip(lines, obs["rule"]))
    parse(output)
    return output


def accepts(graph, before, after):
    try:
        return transform(graph, before) == after
    except ValueError:
        return False
