from collections import Counter
from itertools import product

from scripts.research.field_cpu.path_selection import evaluate
from tfs.path_edit import WIDTH, observe, recovery, train
from tfs.tensor_recurrence import Graph


def span(path, start, stop):
    parts = path.split("/")
    if start < 0:
        start += len(parts)
    if stop < 0:
        stop += len(parts)
    if 0 <= start <= stop < len(parts):
        return "/".join(parts[start:stop+1])
    return None


def test_minimax_after_reload(tmp_path):
    rule = train([("a/b", "b"), ("c/d/e", "e")])
    probes = ("a/b", "x/y/y", "c/d/e", "same/same")
    graph = recovery(rule, "q/r/s/t", probes, attempts=2)
    graph.save(tmp_path / "policy")
    graph = Graph.load(tmp_path / "policy")
    state, _ = observe(graph, graph.fresh(), lambda x: "q")
    choices = []
    for answer in ("a", "b", "a/b"):
        possible = [(i, j) for i, j in product(range(-WIDTH, WIDTH), repeat=2)
                    if span(probes[0], i, j) == answer]

        def worst(path):
            return max(Counter(span(path, *rule) for rule in possible).values())

        next_state, _ = observe(graph, state, lambda x: answer)
        chosen = graph.meta["inputs"][next_state["index"].item()]
        assert chosen == min(probes[1:], key=worst)
        choices.append(chosen)
    assert len(set(choices)) > 1


def test_fixed_vs_adaptive():
    rows = evaluate()
    assert len(rows) == 8
    assert all(row["correct"] == 24 for row in rows)
    assert sum(row["calls"] for row in rows if row["adaptive"]) == 396
    assert sum(row["calls"] for row in rows if not row["adaptive"]) == 444


def test_live_migration_skips_redundant_probes():
    from scripts.research.field_cpu.git_config_plan import REVIEW, git, repository
    from scripts.research.field_cpu.git_discovery import discover
    from scripts.research.field_cpu.path_requests import PROBES, TOOLS, fixture, measure, migrate
    from scripts.research.field_cpu.path_selection import POOL, TARGET

    _, options = discover()
    rule = train([(x, measure(TOOLS[1], x)) for x in PROBES])
    trace = []

    def read(path):
        trace.append(path)
        return measure(TOOLS[0], path)

    with repository(fixture(TARGET)) as root:
        assert migrate(root, rule, options, read, attempts=2, probes=POOL) == "created"
        assert trace == [TARGET, "a/b", "m/n/o", TARGET]
        assert git(root, "show", REVIEW+":service.conf").stdout == (
            b"[release]\n\tartifact = site.css\n[other]\n\tartifact = keep\n")
