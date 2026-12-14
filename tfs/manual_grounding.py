"""Compile manual retrieval and example-driven candidate elimination to tensors."""
import re

import numpy as np

from .tensor_recurrence import Graph


def terms(text):
    words = re.findall(r"[a-z]+", text.casefold())
    skip = {"a", "all", "an", "and", "as", "at", "be", "by", "each", "file", "for",
            "from", "how", "in", "input", "is", "it", "me", "of", "on", "output", "please",
            "print", "show", "standard", "the", "this", "to", "with", "num"}
    return {w.removesuffix("s") if len(w) > 3 else w for w in words if w not in skip}


def compile_index(documents, probe_count=3):
    """Each row is a manual extract plus a numeric-argument indicator."""
    if not documents:
        raise ValueError("no command documentation")
    rows = [terms(text) for text, _ in documents]
    vocab = sorted(set.union(*rows))
    matrix = np.array([[w in row for w in vocab] for row in rows], np.int64)
    weights = np.rint(100*np.log((len(rows)+1)/(matrix.sum(axis=0)+1))).astype(np.int64)
    g = Graph()
    op, c = g.op, g.const
    g.meta.update(vocab=vocab, candidates=len(rows))
    query = g.state("query", np.zeros(len(vocab), np.int64))
    numeric = g.state("numeric", np.zeros(1, np.int64))
    alive = g.state("alive", np.ones(len(rows), np.int64))
    matches = g.state("matches", np.ones(len(rows), np.int64))
    available = op("mul", alive, matches)
    g.outputs.update(query=query, numeric=numeric, alive=available, matches=c(np.ones(len(rows), np.int64)))
    kind = c(np.array([int(arg) for _, arg in documents]))
    valid = op("where", op("sub", kind, numeric), c(0), available)
    # Select the input that separates the most remaining candidate pairs.
    groups = g.state("groups", np.zeros((probe_count, len(rows)), np.int64))
    g.outputs["groups"] = groups
    split = op("sub", op("expand", groups, axis=1), op("expand", groups, axis=2))
    pairs = op("mul", valid, op("expand", valid, axis=1))
    utility = op("sum", op("sum", op("where", split, pairs, c(0)), axis=2), axis=1)
    ids = c(np.arange(probe_count))
    rank = op("sub", op("mul", utility, c(probe_count)), ids)
    top = op("max", rank, axis=0)
    candidate = op("sum", op("where", op("sub", top, rank), c(0), ids), axis=0)
    g.observers["probe"] = op("where", top, candidate, c(-1))
    scores = op("matmul", c(matrix*weights), query)
    scores = op("where", valid, scores, c(-1))
    best = op("max", scores, axis=0)
    winners = op("where", op("sub", best, scores), c(0), valid)
    count = op("sum", winners, axis=0)
    unique = op("maximum", c(0), op("sub", c(2), count))
    index = op("sum", op("mul", winners, c(np.arange(len(rows)))), axis=0)
    confident = op("maximum", c(0), op("sign", op("sub", best, c(50))))
    survivors = op("sum", valid, axis=0)
    sole = op("where", op("sub", survivors, c(1)), c(0), c(1))
    accepted = op("mul", op("maximum", confident, sole), unique)
    g.observers.update(choice=op("where", accepted, index, c(-1)), scores=scores,
                       survivors=survivors)
    return g


def query(g, text, numeric):
    words = terms(text)
    state = g.fresh()
    state["query"][:] = [w in words for w in g.meta["vocab"]]
    state["numeric"][:] = int(numeric)
    return state
