"""Explicit native protocol: direct compiled skill calls, no host JSON registry."""
import json
import subprocess
import sys

import numpy as np
import pytest
from tokenizers import Tokenizer, models

from ternary.paths import ROOT
from tfs import act
from tfs import actor_ref as A
from tfs.actor_v2 import Layout, descriptor_table, prepare, provenance, layout_of, write_sft, write_eval

from test_actor_control import Net
from test_tfs_checkpoint import source


def test_v2_metadata_and_grouped_checkpoint(source, tmp_path):
    out = tmp_path / "native" / "step_1"
    lay = prepare(source, out, actors=3, inbox=2)
    meta = json.loads((out / "actor_v2.json").read_text())
    assert meta["version"] == 2 and not meta["trained"] and not meta["legacy_host_json_registry"]
    assert lay.handle(2) == lay.v0 + 18 and lay.count(3) == lay.v0 + 22
    assert json.loads((out / "act.json").read_text())["version"] == 1
    assert layout_of(out).v0 == lay.v0
    with pytest.raises(ValueError, match="native actor protocol"):
        act.layout_of(out)  # no silent selection of a legacy host scheduler
    tk = Tokenizer.from_file(str(out / "tokenizer.json"))
    for i, name in enumerate(lay.tokens(), lay.v0):
        assert tk.token_to_id(name) == i
    identity = provenance(lay, graph_hash="g", descriptor_hash="d", tokenizer_hash="t", backend="tern-metal")
    assert identity["actor_protocol_version"] == 2 and identity["backend"] == "tern-metal"


def test_native_dataset_carries_protocol_and_backend_provenance(tmp_path):
    lay = Layout(177147, 3, 2)
    identity = provenance(lay, graph_hash="g", descriptor_hash="d", tokenizer_hash="t", backend="tern-metal")
    write_sft(tmp_path / "train", [([lay.framing.SPAWN, 70000, lay.framing.END], [1, 1, 1])], [], identity)
    meta = json.loads((tmp_path / "train/meta.json").read_text())
    assert meta["dtype"] == "uint32" and meta["actor_protocol_version"] == 2
    assert meta["backend"] == "tern-metal"
    write_eval(tmp_path / "heldout", [([lay.framing.WAIT], [1])], identity)
    assert not (tmp_path / "heldout/train.bin").exists()
    with pytest.raises(ValueError, match="provenance"):
        write_sft(tmp_path / "wrong", [], [], {"actor_protocol_version": 1})


def test_compiled_descriptor_data_is_immutable_and_versioned(tmp_path):
    class Tool:
        kind, lo, S = "calc", 70, 19
        def tokens(self):
            return ["<|calc|>", "<|calc_eq|>"]
    class Tools:
        tools = [Tool()]
    tk = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
    meta = descriptor_table(Tools(), tk, tmp_path)
    spans = np.load(tmp_path / "descriptor_spans.npy")
    tokens = np.load(tmp_path / "descriptor_tokens.npy")
    assert meta["version"] == 2 and meta["records"][0]["where"] == "compiled-weights"
    assert spans.shape == (1, 2) and spans[0].tolist() == [0, len(tokens)]
    assert meta["tokens_sha256"]
    pages = np.load(tmp_path / "descriptor_pages.npy")
    assert meta["page_count"] == len(pages)
    assert pages[:, 1].sum() == len(tokens)


@pytest.fixture(scope="module")
def system_v2(tmp_path_factory):
    directory = tmp_path_factory.mktemp("native_actor_v2")
    cfg, lay = A.Config(actors=3, inbox=2), Layout(177147, 3, 2)
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_system_export.tern"),
                        str(directory), "3", "2", str(lay.v0), "8", "2", "2"], cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    return cfg, lay, Net(directory)


def run(system, tokens):
    cfg, lay, net = system
    state_size = cfg.size + 7 * cfg.actors
    state = np.zeros(state_size, np.int64)
    initial = net(state, [A.INIT, 0, 0, 1, 0])
    state = initial[:state_size]
    rows = []
    for token in tokens:
        row = net(state, [16, -1, token, 0, 0])
        rows.append(row)
        state = row[:state_size]
    return np.array(rows)


def test_native_handle_cancel_is_decided_in_weights(system_v2):
    cfg, lay, _ = system_v2
    L = lay.framing
    rows = run(system_v2, [L.SPAWN, 70000, L.END, L.CANCEL, lay.handle(1), L.END,
                           L.ANSWER, 120000, L.END])
    assert rows[2, 0] == 2
    assert rows[5, cfg.at(1)] == A.CANCELLED
    assert rows[5, -11] == 0  # error immediately before six dispatch outputs + enable
    assert rows[-1, 5] == 1
    assert rows[1, -5] == 0  # task payload is opaque to compiled skills


def test_v2_handle_authority_and_reserved_counts(system_v2):
    cfg, lay, _ = system_v2
    L = lay.framing
    rows = run(system_v2, [L.CANCEL, lay.handle(2), L.END, lay.count(1), L.CALL, 70000, L.END])
    assert rows[2, -11] == 4  # not an allocated direct child
    assert rows[3, -11] == 101  # count token is runtime-owned
    assert rows[-1, -11] == 8  # no legacy host JSON fallback
    assert rows[-1, 3] == 0


def test_native_tool_enable_is_emitted_by_weights(system_v2):
    _, lay, _ = system_v2
    L = lay.framing
    rows = run(system_v2, [lay.v0 - 1, L.SPAWN, lay.v0 - 1, L.END])
    assert rows[:, -5].tolist() == [1, 0, 0, 0]


def test_discovery_is_a_compiled_paged_action(system_v2):
    cfg, lay, _ = system_v2
    rows = run(system_v2, [lay.framing.TOOLS] * 3)
    assert rows[:, cfg.at(0, 10)].tolist() == [6, 6, 6]
    assert rows[:, cfg.at(0, 11)].tolist() == [0, 1, 0]
    assert rows[:, -11].tolist() == [0, 0, 0]


def test_skill_forced_actor_tokens_cannot_spawn(system_v2):
    cfg, lay, net = system_v2
    ns = cfg.size + 7 * cfg.actors
    state = net(np.zeros(ns, np.int64), [A.INIT, 0, 0, 1, 0])[:ns]
    for token in [lay.framing.SPAWN, 70000, lay.framing.END, lay.framing.RET]:
        row = net(state, [16, -1, token, 0, 1])
        state = row[:ns]
        assert row[-11] == 0
        assert row[-5] == 1  # the originating skill still clocks its own reply
    assert state[0] == 1
    assert not state[cfg.size:].any()  # no actor parser state changed
    assert state[2] == 4
