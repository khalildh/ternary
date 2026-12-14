"""Bounded tensor memory of explicitly confirmed single-field requests."""
import hashlib
import re

import numpy as np

from .tensor_recurrence import Graph
from .table_query import field_span

CAPACITY = 64
KEY = "confirmed-table-phrases-v1"


def pattern(headers, text):
    """Bind one literal field. Keep every other word and the category position."""
    quoted = text.split('"')
    if len(quoted) not in (1, 3):
        raise ValueError("expected at most one quoted condition")
    category = quoted[1] if len(quoted) == 3 else None
    if category == "":
        raise ValueError("empty category")
    body = quoted[0] if category is None else quoted[0]+" @ "+quoted[2]
    if ("@" in "".join(quoted[::2]) or not re.fullmatch(r"[\w\s@]+[?.]?", body.strip())
            or re.search(r"\b(no|not|never|without|exclude|excluding|except|and|or|instead)\b", body, re.I)):
        raise ValueError("unsupported phrase")
    tokens = re.findall(r"[^\W_]+|@", body.casefold())
    a, b, index = field_span(headers, tokens)
    context = tokens[:a]+["#"]+tokens[b:]
    if any(t.isdecimal() or t in {"above", "below", "before", "after", "between", "only"}
           for t in context):
        raise ValueError("unsupported condition")
    if not any(t not in ("#", "@") for t in context):
        raise ValueError("no operation wording")
    digest = hashlib.sha256(" ".join(context).encode()).hexdigest()
    return digest, index, category


def compile_memory():
    g = Graph()
    op, c = g.op, g.const
    keys = g.state("keys", np.zeros((CAPACITY, 32), np.int64))
    labels = g.state("labels", np.zeros(CAPACITY, np.int64))
    key = g.state("key", np.zeros(32, np.int64))
    teach = g.state("teach", np.zeros(1, np.int64))
    def eq(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    used = op("sign", labels)
    same = op("max", op("abs", op("sub", keys, key)), axis=1)
    matched = op("mul", used, eq(same, c(0)))
    known = op("sum", op("mul", matched, labels), axis=0)
    size = op("sum", used, axis=0)
    fresh = op("mul", eq(known, c(0)), op("sign", teach))
    write = op("mul", fresh, eq(c(np.arange(CAPACITY)), size))
    g.outputs.update(keys=op("where", op("expand", write, axis=1), key, keys),
                     labels=op("where", write, teach, labels),
                     key=c(np.zeros(32, np.int64)), teach=c([0]))
    g.observers.update(label=known, full=op("mul", fresh, eq(size, c(CAPACITY))),
                       conflict=op("mul", op("mul", op("sign", known), op("sign", teach)),
                                   op("sub", c(1), eq(known, teach))))
    return g


class Memory:
    def __init__(self, records=None):
        self.graph = compile_memory()
        self.state = self.graph.fresh()
        for key, label in (records or {}).items():
            if not label:
                raise ValueError("missing phrase label")
            self.lookup(key, label)

    def lookup(self, key, teach=0):
        if not re.fullmatch("[a-f0-9]{64}", key) or type(teach) is not int or not 0 <= teach <= 4:
            raise ValueError("invalid phrase record")
        vector = np.frombuffer(bytes.fromhex(key), np.uint8).astype(np.int64)
        state, obs = self.graph(dict(self.state, key=vector, teach=np.array([teach], np.int64)))
        if obs["full"].item() or obs["conflict"].item():
            raise ValueError("phrase memory full or conflicting")
        self.state = state
        return obs["label"].item()

    def export(self):
        return {k.astype(np.uint8).tobytes().hex(): int(v)
                for k, v in zip(self.state["keys"], self.state["labels"]) if v}
