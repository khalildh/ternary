"""Compare selective and forced intent decisions without invoking tools."""
import argparse
import json
from pathlib import Path

import numpy as np

from tfs import request_model, table_query
from tfs.table_dialogue import Dialogue
from tfs.clarification import calibrate
from tfs.tensor_recurrence import Graph
from .clarification_cases import CLEAR, INDIRECT, OUTSIDE
from .continual import fit
from .language_cases import TRAIN, TRANSFER, DIRECT, REUSE, NOVEL
from .language_probe import flatten, lower
from .layer_transfer import extract, pool
from .pilot import Stream, encode, tokenizer


def summary(rows, name):
    accepted = [r for r in rows if r[name] > 0]
    return dict(answered=len(accepted), wrong=sum(r[name] != r["expected"] for r in accepted),
                unsupported_accepted=sum(r["expected"] == 0 for r in accepted),
                clarify=sum(r[name] == -1 for r in rows), decline=sum(r[name] == 0 for r in rows))


def evaluate(model, library, out):
    out.mkdir(exist_ok=False)
    stream, tok = Stream(model, library), tokenizer(model)
    def feature(text):
        return pool(extract(stream, encode(tok, text), 2))

    training = flatten(TRAIN)+flatten(TRANSFER)
    x = np.stack([feature(text) for text, _ in training])
    y = np.array([[label] for _, label in training])
    neural = lower(fit(x, y, 5))
    lexical = request_model.train(training)

    def score(text):
        present = request_model.features(text)
        vector = np.array([int(w in present) for w in lexical.meta["vocab"]], np.int64)
        return dict(lexical=lexical(dict(features=vector))[1]["scores"],
                    neural=neural(dict(features=feature(text)))[1]["scores"])

    validation = flatten(DIRECT)+flatten(REUSE)+flatten(NOVEL)
    examples = [(score(text), label) for text, label in validation]
    policies = {}
    for coverage in (0.8, 0.9):
        name = f"set{round(coverage*100)}"
        calibrate(examples, coverage).save(out / name)
        policies[name] = Graph.load(out / name)
    rows, report = [], {}
    table = [["rainfall", "balance", "storage", "latency"], ["2", "7", "9", "3"], ["4", "5", "1", "8"]]
    schema_model = table_query.train()
    for split, cases in (("clear", flatten(CLEAR)), ("indirect", flatten(INDIRECT)),
                         ("outside", [(text, 0) for text in OUTSIDE])):
        batch = []
        for text, expected in cases:
            state = score(text)
            a = request_model.classify(lexical, text)
            b = state["neural"].argmax().item()
            row = dict(text=text, expected=expected, lexical=a, neural=b, agree=a if a == b else -1)
            for name, graph in policies.items():
                obs = graph(state)[1]
                row[name] = obs["decision"].item()
                row[name+"_labels"] = np.flatnonzero(obs["included"]).tolist()
            result = Dialogue(schema_model, table).ask_or_clarify(text)
            row["grounded"] = (table_query.OPS.index(result["operation"])+1
                               if "operation" in result else -1)
            batch.append(row)
        result = {name:summary(batch, name) for name in ("lexical", "neural", "agree", "grounded", *policies)}
        for name, graph in policies.items():
            result[name].update(cutoff=graph.meta["cutoff"],
                                covered=sum(r["expected"] in r[name+"_labels"] for r in batch))
        report[split] = dict(cases=len(batch), **result)
        rows.extend(dict(split=split, **r) for r in batch)
    (out / "selective.json").write_text(json.dumps(report, indent=2)+"\n")
    (out / "decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "library", "out"):
        p.add_argument(arg, type=Path)
    print(evaluate(**vars(p.parse_args())))
