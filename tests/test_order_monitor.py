from itertools import groupby
import random
import shutil

import pytest

from scripts.research.field_cpu.order_eval import evaluate
from tfs.pipeline_monitor import encode_ordered_trace, row_monitor
from tfs.tensor_recurrence import Graph


def encode(name, before, after):
    blobs = [b"".join(row+b"\n" for row in rows) for rows in (before, after)]
    return encode_ordered_trace(name, blobs, 24, 8)


def dedup(rows):
    return [key for key, _ in groupby(rows)]


def fit(operation):
    first = [b"z", b"z", b"b", b"y", b"b", b"b", b"a"]
    second = [b"x", b"y", b"y", b"y", b"a", b"a", b"b", b"y"]
    return {**encode("first", first, operation(first)), **encode("second", second, operation(second))}


@pytest.mark.parametrize("operation", [sorted, lambda rows: sorted(rows, reverse=True), dedup])
def test_order_rules_against_reference(tmp_path, operation):
    row_monitor(1, 24, row_bytes=8).save(tmp_path / "monitor")
    graph = Graph.load(tmp_path / "monitor")
    state = fit(operation)
    rng = random.Random(53)
    for _ in range(40):
        rows = rng.choices([b"", b"a", b"a\x00", b"\xff", b"\x00", b"\x80", b"\r", b"ab"],
                           k=rng.randint(1, 24))
        expected = operation(rows)
        obs = graph(dict(state, **encode("current", rows, expected)))[1]
        assert obs["retry"].item() == 0
        expected[len(expected)//2] = b"changed"
        assert graph(dict(state, **encode("current", rows, expected)))[1]["retry"].item()


def test_sorted_but_wrong_multiplicity_and_unordered_permutation():
    graph = row_monitor(1, 24, row_bytes=8)
    rows = [b"a", b"b", b"b", b"c"]
    for wrong in ([b"a", b"a", b"b", b"c"], [b"a", b"b", b"c", b"b"]):
        assert graph(dict(fit(sorted), **encode("current", rows, wrong)))[1]["retry"].item()


def test_adjacent_only_and_ambiguous_training():
    graph = row_monitor(1, 24, row_bytes=8)
    rows = [b"a", b"a", b"b", b"a"]
    state = dict(fit(dedup), **encode("current", rows, [b"a", b"b"]))
    assert graph(state)[1]["retry"].item()
    ordered = [b"a", b"b", b"c"]
    ambiguous = {k:v for name in ("first", "second", "current")
                 for k, v in encode(name, ordered, ordered).items()}
    assert graph(ambiguous)[1]["retry"].item()


def test_real_pipeline():
    if not all(shutil.which(binary) for binary in ("sort", "uniq", "tail")):
        pytest.skip("requires GNU filters")
    scores = evaluate(trials=1)
    assert scores["correct"] == 6 and scores["retries"] == 0
