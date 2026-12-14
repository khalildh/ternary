import shutil

import numpy as np
import pytest

from scripts.research.field_cpu import unified_agent as u
from tfs.tensor_recurrence import Graph


def packed(duplicate=False):
    raw = np.zeros(1, u.field.STATE)
    raw["seen"] = 128
    raw["layers"]["mass"][:, :, 0] = 95
    ids = np.arange(128, dtype=np.int32)
    if duplicate:
        ids[64:72] = ids[:8]
    return u.field.pack(raw.tobytes(), ids, [0, 64])


def test_prefix_recall_abstains_on_collision_or_miss():
    for duplicate in (False, True):
        graph = u.recall_graph(packed(duplicate))
        for start in (0, 11):
            obs = graph(dict(prefix=np.arange(start, start+8)))[1]
            assert bool(obs["found"]) == (not duplicate and not start)
            if obs["found"]:
                np.testing.assert_array_equal(obs["ids"], np.arange(32))
            else:
                assert not obs["ids"].any()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    if not all(shutil.which(x) for x in ("gzip", "xz", "bzip2", "sha256sum", "magick", "tr")):
        pytest.skip("requires archive and image tools")
    path = tmp_path_factory.mktemp("integrated")
    agent = u.build(packed())
    agent.teach("redistribute", "transfer")
    agent.save(path)
    return path


def test_routing_freezes_inactive_state_and_remembers_teaching(checkpoint):
    agent = u.Agent(Graph.load(checkpoint))
    ports = agent.graph.meta["ports"]
    assert agent.begin("redistribute", ports) == "ledger"
    agent.tick()
    for key in agent.state:
        if "." in key and not key.startswith("ledger."):
            np.testing.assert_array_equal(agent.state[key], agent.memory[key])
    for text in ("unknown", "never transfer", "counter and archive", "image and inventory"):
        assert agent.begin(text, ports) is None
    assert agent.begin("archive and image", ["files"]) is None
    assert agent.begin("transfer", ["buffers"]) is None
    assert u.request(agent, "recall", ports, prefix=list(range(8)))["ids"] == list(range(32))


def test_one_checkpoint_multiple_protocols(checkpoint):
    agent = u.Agent(Graph.load(checkpoint))
    for resource, expected in zip(("atomic", "bounded", "stationary", "receipts"),
                                  ("snapshot", "moving", "fixed", "ledger")):
        result = u.request(agent, "transfer inventory", ["files", resource])
        assert result["route"] == expected
        assert result["attempts"] == 7 and result["balance"] == u.GOAL
    assert u.request(agent, "counter", ["sandbox"], value=3)["value"] == 3


def test_verified_archive_to_repaired_execution(checkpoint, tmp_path):
    agent = u.Agent(Graph.load(checkpoint))
    data = bytes(range(48))
    result = u.request(agent, "verify archive and transform image", ["files", "buffers"], payload=data)
    assert result["archive"]["calls"] >= 3
    assert result["selected"] and result["repairs"] and result["length"] == 4
    assert result["output"] == u.byte_programs.target("mixed", data)
    agent.save(tmp_path)
    restored = u.Agent(Graph.load(tmp_path))
    np.testing.assert_array_equal(restored.memory["transform.model_lut"], agent.state["transform.model_lut"])
    assert restored.memory["transform.executing"].item() == 0
