import shutil

import pytest

from scripts.research.field_cpu.text_tools import FILES, build, run
from tfs.instruction_memory import request, teach
from tfs.tensor_discovery import Graph, compile_agent


def test_unknown_ambiguous_composite_and_negated(tmp_path):
    g = compile_agent(3, 2, word_bins=4096)
    state = g.fresh()
    state = teach(g, state, "obtain foo", 1)
    state = teach(g, state, "obtain bar", 2)
    assert not state["words"].any() and not state["teach"].any()
    g.initial.update(state)
    g.save(tmp_path)
    g = Graph.load(tmp_path)
    for text in ("obtain", "never foo", "foo or bar", "unseen"):
        _, obs = g(request(g, g.fresh(), text))
        assert not obs["understood"].item()
        assert obs["action"].item() == -1
    _, obs = g(request(g, g.fresh(), "bar and foo"))
    assert obs["wanted"].tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        teach(g, state, "oops", 3)


def test_software_and_online_teaching(tmp_path):
    if not all(shutil.which(name) for name in ("sed", "sort", "uniq", "wc", "sha256sum")):
        pytest.skip("requires text processing commands")
    build(tmp_path, seed=818)
    g = Graph.load(tmp_path)
    assert "goals" not in g.initial and "edges" not in g.initial
    payload = b"Orange\npear\nORANGE\n"
    wanted, trace, files = run(g, "hash and count", payload)
    assert wanted == ["total", "digest"] and len(trace) == 5
    assert files["distinct"] == b"orange\npear\n" and files["total"] == b"2 distinct\n"
    assert not run(g, "quux", payload)[1]
    g.initial.update(teach(g, g.fresh(), "quux", FILES.index("ordered")))
    g.save(tmp_path)
    wanted, trace, files = run(Graph.load(tmp_path), "please quux", payload)
    assert wanted == ["ordered"] and trace == ["sed", "sort"]
    assert files["ordered"] == b"orange\norange\npear\n"
