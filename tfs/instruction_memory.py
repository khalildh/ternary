"""Online grounding of words to demonstrated goal bits in an integer DAG."""
import hashlib
import re

import numpy as np


def encode(text, width):
    """Stable hashed unigram indicators. Reserve all-zero for abstention."""
    result = np.zeros(width, np.int64)
    words = re.findall(r"[^\W_]+", text.casefold())
    if set(words) & {"never", "not", "no", "avoid", "without", "except", "unless", "instead", "or"}:
        return result
    if re.search(r"n['’]t\b", text.casefold()):
        return result
    for word in words:
        key = hashlib.blake2b(word.encode(), digest_size=8).digest()
        result[int.from_bytes(key, "little") % width] = 1
    return result


def lower(g, facts, bits, width):
    op, c = g.op, g.const
    words = g.state("words", np.zeros(width, np.int64))
    target = g.state("teach", np.zeros(bits, np.int64))
    memory = g.state("associations", np.zeros((width, bits), np.int64))
    g.outputs["words"] = words
    g.outputs["teach"] = c(np.zeros(bits, np.int64))
    pair = op("mul", op("expand", words, axis=1), target)
    g.outputs["associations"] = op("maximum", memory, pair)
    # Words shared across demonstrations of different goals are ambiguous.
    degrees = op("sum", memory, axis=1)
    unique = op("where", op("sub", degrees, c(1)), c(0), words)
    wanted = op("sign", op("matmul", unique, memory))
    known = op("max", wanted, axis=0)
    missing = op("mul", wanted, op("sub", c(1), facts))
    goals = op("mul", known, op("sub", c(1), op("max", missing, axis=1)))
    g.observers.update(wanted=wanted, understood=known)
    g.meta["word_bins"] = width
    return goals


def request(graph, state, text):
    return dict(state, words=encode(text, graph.meta["word_bins"]))


def teach(graph, state, text, artifact):
    if type(artifact) is not int or not 0 <= artifact < graph.meta["bits"]:
        raise ValueError("invalid artifact")
    sample = request(graph, state, text)
    sample["teach"] = np.zeros(graph.meta["bits"], np.int64)
    sample["teach"][artifact] = 1
    updated = graph(sample)[0]
    updated["words"] = np.zeros_like(sample["words"])
    return updated
