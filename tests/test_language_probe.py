import numpy as np

from scripts.research.field_cpu.continual import Head, fit
from scripts.research.field_cpu.language_cases import DIRECT, NOVEL, REUSE, TRAIN, TRANSFER
from scripts.research.field_cpu.language_probe import Graph, flatten, lower, metrics, predict


def test_integer_readout_reload(tmp_path):
    rng = np.random.default_rng(772)
    x = rng.integers(-127, 128, (51, 768), dtype=np.int8)
    y = rng.integers(0, 5, (51, 1))
    head = fit(x, y, 5)
    lower(head).save(tmp_path)
    graph = Graph.load(tmp_path)
    assert [predict(graph, v) for v in x] == head.predict(x)[:, 0].tolist()
    tie = Head(head.center, np.zeros_like(head.weights))
    assert predict(lower(tie), x[0]) == 0


def test_split_separation_and_metrics():
    seen = set()
    for split in (TRAIN, DIRECT, TRANSFER, REUSE, NOVEL):
        assert len(split) == 5 and len(set(map(len, split))) == 1
        for text, _ in flatten(split):
            assert text not in seen
            seen.add(text)
    rows = [dict(expected=e, next6=a) for e, a in ((0, 0), (0, 1), (2, 3), (4, 0), (4, 4))]
    assert metrics(rows, "next6") == dict(exact=2, wrong_suggestion=2,
                                         unsupported_accepted=1, declined=2)
