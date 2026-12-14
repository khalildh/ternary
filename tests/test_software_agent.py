import shutil

import pytest

from scripts.research.field_cpu.software_agent import PACK, build, load, run
from scripts.research.field_cpu.software_eval import TRAIN
from tfs.request_model import Graph, classify, train


@pytest.fixture(scope="module")
def agent(tmp_path_factory):
    if not all(shutil.which(name) for name in (*PACK, "sha256sum")):
        pytest.skip("requires gzip, xz, bzip2 and sha256sum")
    path = tmp_path_factory.mktemp("tools")
    assert build(path, 17) == 36
    return load(path)


@pytest.mark.parametrize("codec", PACK)
def test_original_checksum(agent, codec):
    graph, tools = agent
    task = graph, graph.fresh(), tools, 10, codec, bytes(range(256)), 28
    result = run(*task, faults=[0, 1, 3])
    assert result["success"]
    assert all(tools[i][1] != "manifest" for i, _ in result["trace"])
    corrupt = run(*task, corrupt=True)
    assert not corrupt["success"] and not corrupt["final"] & 16
    assert all(tools[i][1] != "manifest" for i, _ in corrupt["trace"])


def test_bounded_failures_and_roundtrip(agent):
    graph, tools = agent
    task = graph, graph.fresh(), tools, 1, "gzip", b"abc", 30
    assert run(*task)["success"]
    failure = run(*task, faults=range(24))
    assert not failure["success"] and len(failure["trace"]) == 5


def test_language_roundtrip(tmp_path):
    train([(s, k) for k, texts in TRAIN.items() for s in texts]).save(tmp_path)
    graph = Graph.load(tmp_path)
    assert classify(graph, "Please compress it") == 2
    assert classify(graph, "Verify it") == 28
    for text in ["", "arbitrary unknown", "Do not compress", "Never verify it", "pack and restore"]:
        assert classify(graph, text) == 0


def test_learns_switching_formats(agent):
    graph, tools = agent
    memory = graph.fresh()
    for i in range(18):
        codec = list(PACK)[i % 3]
        row = run(graph, memory, tools, 10, codec, bytes([i]), 28, carry=memory)
        assert row["success"]
        if i >= 4:
            assert len(row["trace"]) == 2
    assert memory["transitions"].sum(axis=1).max() <= 8
