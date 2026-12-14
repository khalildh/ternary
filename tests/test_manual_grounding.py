import sys

import pytest

from scripts.research.field_cpu.manual_eval import DEMO, count
from scripts.research.field_cpu.manual_tools import choose, discover, pipeline
from tfs.manual_grounding import Graph, compile_index, query


def test_graph_ambiguity_and_active_split(tmp_path):
    g = compile_index([("count words", False), ("count lines", False), ("first lines", True)])
    g.save(tmp_path)
    g = Graph.load(tmp_path)
    state = query(g, "count", False)
    assert g(state)[1]["choice"] == -1
    assert g(state)[1]["probe"] == -1
    state["groups"][1] = [0, 1, 0]
    assert g(state)[1]["probe"] == 1
    state["matches"][:] = [0, 1, 1]
    state, obs = g(state)
    assert obs["choice"] == 1 and obs["probe"] == -1
    state["matches"][:] = [1, 0, 1]
    assert g(state)[1]["choice"] == -1


@pytest.fixture(scope="module")
def catalog():
    if not sys.platform.startswith("linux"):
        pytest.skip("GNU coreutils fixture")
    return discover()


def test_request_and_parameter_transfer(catalog):
    payload = b"one two\nthree\nfour five six\n"
    cmds, result = pipeline(catalog, "first 2 lines then count words", payload)
    assert len(cmds) == 2 and result == b"3\n"
    assert pipeline(catalog, "last 13 bytes", payload)[1] == payload[-13:]
    for request in ("first 1000 lines", "first 0 lines", "last 1; id", "never count words",
                    "count words then somethingunknown", "last 2 or 4 lines"):
        assert pipeline(catalog, request, payload) == ([], None)


def test_probe_for_ambiguous_example(catalog):
    probes = []
    def oracle(data):
        probes.append(data)
        return count(len(data.split()))
    text = "how many tokens are there"
    examples = [(DEMO, count(len(DEMO.split())))]
    assert choose(catalog, text, examples) is None
    assert choose(catalog, text, examples, ask=oracle) == ["/usr/bin/wc", "-w"]
    assert len(probes) == 1 and len(probes[0].split()) != probes[0].count(b"\n")
    assert choose(catalog, text, [(b"abc", b"impossible")], ask=oracle) is None
    assert len(probes) == 1
