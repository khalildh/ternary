"""Architecture binding: compiled controller IDs select real integer GPU contexts."""
import os
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD
from tern import target
from tern.compiler import build
from ternary.paths import ROOT
from tfs import actor_ref as A

from test_actor_control import export
from test_hybrid_decode import make_ckpt
from test_actor_system import Reference


def test_controller_selected_model_contexts(tmp_path, monkeypatch):
    if sys.platform != "darwin" or not target.RUNS_COMPILED or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal model execution")
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    cfg = A.Config(actors=3, inbox=2)
    net = export(tmp_path / "control", cfg)
    events = [[A.INIT, 0, 0, 2, 0], [A.SPAWN, 0, 10, 2, 0], [A.WAIT, 0, 0, 0, 0],
              [A.SPAWN, 1, 20, 2, 0], [A.WAIT, 1, 0, 0, 0], [A.ANSWER, 2, 30, 1, 0],
              [A.ANSWER, 1, 40, 1, 0], [A.ANSWER, 0, 50, 1, 0]]
    state, rows = A.initial(cfg), []
    for event in events:
        row = net(state, event)
        np.testing.assert_array_equal(row, A.transition(state, event, cfg))
        rows.append(row)
        state = row[:cfg.size]
    control = np.array(rows)
    np.save(tmp_path / "control.npy", control)
    tokens = np.array([1, 3, 7, 11, 13, 17, 19, 23], np.int64)
    np.save(tmp_path / "tokens.npy", tokens)
    model_run = tmp_path / "model"
    model_run.mkdir()
    step = make_ckpt(model_run, [70, 32, 2, 2, 6, 1, 1, 16])
    np.save(step / "cfg.npy", np.load(model_run / "cfg.npy"))
    model_cfg, par = HD.load_params(str(step))
    decoders = [HD.Decoder(model_cfg, par, tmax=32) for _ in range(cfg.actors)]
    expected = []
    for row, token in zip(control, tokens):
        actor = int(row[1])
        if actor < 0:
            expected.append([-1, -1, 0])
        else:
            logits = decoders[actor].step([int(token)])[0]
            expected.append([int(np.argmax(logits)), actor, decoders[actor].pos])
    binary = tmp_path / "actor_model_bind"
    source = ROOT / "tests/actor_model_bind.tern"
    build(source.read_text(), binary, source)
    r = subprocess.run([str(binary), str(step), str(tmp_path / "control.npy"), str(tmp_path / "tokens.npy"),
                        str(tmp_path / "actual.npy")], cwd=ROOT, capture_output=True, text=True, timeout=90,
                       env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "actual.npy"), expected)
    assert "gpu" in r.stderr.lower() or "metal" in r.stderr.lower()


def test_actual_model_tokens_feed_compiled_actor_system(tmp_path, monkeypatch):
    from tfs.actor_artifact import normalize
    if sys.platform != "darwin" or not target.RUNS_COMPILED or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal model execution")
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    cfg = A.Config(actors=3, inbox=2, quantum=1)
    source_dir = tmp_path / "system"
    source_dir.mkdir()
    # All sampled IDs are direct text in this execution test; coordinated skill
    # use requires a prepared/trained actor policy, and is not claimed here.
    subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_system_export.tern"),
                    str(source_dir), "3", "2", "70", "1"], cwd=ROOT, capture_output=True, text=True, check=True)
    normalize(source_dir, tmp_path / "system.npy")
    reference = Reference(cfg, 70)
    reference.step([A.INIT, 0, 0, 0, 0])
    reference.step([A.SPAWN, 0, 10, 1, 0])
    reference.step([A.ACK, 0, 0, 0, 0])
    reference.step([A.FEED, 0, 0, 1, 0])
    initial = reference.step([A.FEED, 1, 0, 2, 0])
    np.save(tmp_path / "initial.npy", initial)
    model_run = tmp_path / "model"
    model_run.mkdir()
    step = make_ckpt(model_run, [70, 32, 2, 2, 6, 1, 1, 16])
    np.save(step / "cfg.npy", np.load(model_run / "cfg.npy"))
    model_cfg, par = HD.load_params(str(step))
    decoders = [HD.Decoder(model_cfg, par, tmax=32) for _ in range(3)]
    lg = [d.step([i + 1])[0] for i, d in enumerate(decoders)]
    lg[1] = decoders[1].step([3])[0]
    expected = []
    for _ in range(4):
        actor = int(reference.state[1])
        token = int(np.argmax(lg[actor]))
        control = reference.step([16, -1, token, 0, 0])
        expected.append(np.concatenate([control, [actor, token]]))
        lg[actor] = decoders[actor].step([token])[0]
        reference.step([A.FEED, actor, 0, 1, 0])
    binary = tmp_path / "actor_model_advance"
    source = ROOT / "tests/actor_model_advance.tern"
    build(source.read_text(), binary, source)
    r = subprocess.run([str(binary), str(step), str(tmp_path / "system.npy"), str(tmp_path / "initial.npy"),
                        str(tmp_path / "actual.npy")], cwd=ROOT, capture_output=True, text=True, timeout=90,
                       env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "actual.npy"), expected)
    assert "gpu" in r.stderr.lower() or "metal" in r.stderr.lower()
