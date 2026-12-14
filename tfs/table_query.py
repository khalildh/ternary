"""Bind supervised reduction intents to new headers and compute in integer tensors."""
from decimal import Decimal, InvalidOperation
import re

import numpy as np

from . import request_model
from .tensor_recurrence import Graph

# Only example requests about unrelated inventory and shipping data.
EXAMPLES = {
    "min": ["minimum price", "lowest shipment cost", "smallest weight", "least distance"],
    "max": ["maximum price", "highest shipment cost", "largest weight", "greatest distance"],
    "sum": ["total price", "sum the shipment cost", "combined weight", "add up the distance"],
    "mean": ["average price", "mean shipment cost", "average weight", "on average what is the distance"],
}
OPS = tuple(EXAMPLES)
SCALE = 10**8


def train():
    return request_model.train([(text, i) for i, rows in enumerate(EXAMPLES.values(), 1) for text in rows])


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def resolve(headers, text):
    """Require a complete field mention. Reject distinct competing fields."""
    tokens = words(text)
    a, b, index = field_span(headers, tokens)
    return index, tokens[:a]+tokens[b:]


def field_span(headers, tokens):
    spans = []
    for i, header in enumerate(headers):
        key = words(header)
        if not key:
            raise ValueError("empty field")
        for start in range(len(tokens)-len(key)+1):
            if tokens[start:start+len(key)] == key:
                spans.append((start, start+len(key), i))
    maximal = [(a, b, i) for a, b, i in spans
               if not any(c <= a and b <= d and d-c > b-a for c, d, _ in spans)]
    if len(maximal) != 1:
        raise ValueError("missing or ambiguous field")
    return maximal[0]


def reduction():
    graph = Graph()
    op, c = graph.op, graph.const
    x = graph.state("values", np.zeros(1, np.int64))
    mask = graph.state("mask", np.ones(1, np.int64))
    choice = graph.state("operation", np.array([0], np.int64))
    graph.outputs.update(values=x, mask=mask, operation=choice)
    bound = c(-(1 << 62))
    n = op("sum", mask, axis=0)
    total = op("sum", op("mul", x, mask), axis=0)
    high = op("max", op("where", mask, x, bound), axis=0)
    low = op("sub", c(0), op("max", op("where", mask, op("sub", c(0), x), bound), axis=0))
    numerators = op("pack", low, high, total, total)
    denominators = op("pack", c([1, 1, 1]), n)
    graph.observers.update(numerator=op("take", numerators, choice),
                           denominator=op("take", denominators, choice), count=n)
    return graph


def query(model, headers, rows, text):
    """A single optional quoted category is matched by value in a unique column."""
    if not rows or any(len(row) != len(headers) for row in rows):
        raise ValueError("empty or ragged table")
    if text.count('"') not in (0, 2) or re.search(r"[<>!=;]|\b(?:exclude|excluding|not|no|never|without|except|or|and)\b", text, re.I):
        raise ValueError("unsupported condition")
    parts = text.split('"')
    category = parts[1] if len(parts) == 3 else None
    index, tokens = resolve(headers, " ".join(parts[::2]))
    # Unknown modifiers must not silently change the scope of a calculation.
    framing = set(
        "a an the what is of for in please give me show compute calculate find can you tell "
        "my across all rows records where equals to up on do this table dataset value values".split())
    permitted = framing | set(model.meta["vocab"])
    if set(tokens)-permitted or (category is None and {"where", "equals"} & set(tokens)):
        raise ValueError("unsupported wording")
    content = [word for word in tokens if word not in framing]
    if len(content) != 1:
        raise ValueError("expected one reduction")
    label = request_model.classify(model, content[0])
    if label == 0:
        raise ValueError("unknown or ambiguous reduction")
    return aggregate(headers, rows, index, OPS[label-1], category)


def aggregate(headers, rows, index, operation, category=None):
    """Compute a resolved query without reparsing the names as language."""
    obs, condition = reduction_result(headers, rows, index, operation, category)
    result = Decimal(obs["numerator"].item())/(SCALE*obs["denominator"].item())
    return dict(field=headers[index], operation=operation, condition=condition, category=category,
                rows=obs["count"].item(), result=str(result))


def reduction_result(headers, rows, index, operation, category):
    """Expose exact integer statistics for comparing candidate answers."""
    if not rows or any(len(row) != len(headers) for row in rows):
        raise ValueError("empty or ragged table")
    label = OPS.index(operation)+1
    mask = np.ones(len(rows), np.int64)
    condition = None
    if category is not None:
        matches = [j for j in range(len(headers)) if any(row[j] == category for row in rows)]
        if not category or len(matches) != 1:
            raise ValueError("missing or ambiguous category")
        condition = headers[matches[0]]
        mask = np.array([int(row[matches[0]] == category) for row in rows], np.int64)
    numbers = []
    limit = ((1 << 62)-1)//len(rows)
    for row in rows:
        try:
            number = Decimal(row[index])
        except InvalidOperation as exc:
            raise ValueError("nonnumeric field") from exc
        if not number.is_finite() or number.copy_abs() > limit:
            raise ValueError("nonfinite or oversized value")
        scaled = int((number*SCALE).to_integral_value())
        if abs(scaled) > limit:
            raise ValueError("integer reduction would overflow")
        numbers.append(scaled)
    _, obs = reduction()(dict(values=np.array(numbers, np.int64), mask=mask,
                              operation=np.array([label-1], np.int64)))
    return obs, condition
