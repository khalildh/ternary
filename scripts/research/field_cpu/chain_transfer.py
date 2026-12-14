"""Stress the frozen four-call policy with alternate clause wording."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .chain_eval import Graph, init, panel, score
from .chain_policy import FIRST, REST, request
from .pilot import Stream, tokenizer

NEW_FIRST = ("add the two given values", "take away the second input", "get their product",
             "use whichever number is less", "pick whichever number is bigger")
NEW_REST = ("increment the answer by two", "take away two", "double that value",
            "keep the smaller of the answer and two", "keep the larger of the answer and two")


def evaluate(model, library, graph, queries, out, fresh=False):
    stream = Stream(model, library)
    tok = tokenizer(model)
    with np.load(queries) as f:
        data = dict(f)
    for name, phrases in (("first", NEW_FIRST if fresh else FIRST), ("tail", NEW_REST if fresh else REST)):
        data[name] = np.stack([request(stream, tok, s) for s in phrases])
    cases = [item for item in panel(data) if item[0].startswith("held")]
    with Pool(3, initializer=init, initargs=(Graph.load(graph),)) as pool, out.open("x") as f:
        for row in pool.imap(score, cases):
            f.write(json.dumps(row)+"\n")
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "graph", "queries", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--fresh", action="store_true")
    evaluate(**vars(p.parse_args()))
