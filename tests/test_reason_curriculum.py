import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tfs.reason_curriculum import decision_cost, schedule
from scripts.stage1_mixed_curriculum_plan import coverage_order, stop_at_tokens
from tests.test_hybrid_mixed_runner import inventory_line


ROOT = Path(__file__).resolve().parents[1]


def test_alternatives_share_a_real_action_and_committed_position():
    document = {"ids": [0, 8, 9, 10, 31, 32, 33, 18], "mask": [0, 0, 0, 0, 1, 1, 0, 1]}
    calls = [{"span": [4, 7], "forced_tokens": [33]}]
    decisions = schedule(document, calls, 68, "fork_join")
    assert [d["prescribed_k"] for d in decisions] == [2, 1]
    assert decisions[0]["committed_position"] == 3
    assert decisions[0]["minimum_successful_k"] is None
    assert [alt["target_token_ids"] for alt in decisions[0]["alternatives"]] == [[31], [68, 31], [68, 68, 31]]
    assert [alt["model_work"] for alt in decisions[0]["alternatives"]] == [1, 2, 3]
    task = {"nodes": [{"id": "x", "args": [1, 2]}, {"id": "y", "args": [{"ref": "x"}, 3]}], "result": "y"}
    assert decision_cost(task, calls)["graph_dependency_depth"] == 2


def test_mixed_cycle_covers_every_bucket():
    groups = {"skill": (1, [0, 1]), "teacher": (1, [2]), "chat": (1, [3])}
    entries = [dict(S=s, N=n) for s, n in [(10, 5), (100, 7), (20, 10), (50, 32)]]
    order, masses = coverage_order(groups, entries, {"chat"}, 30, 8, 7)
    assert [order.count(i) for i in range(3)] == [10, 100, 20]
    assert 0 < order.count(3) < 50
    assert masses["skill"] == 750 and masses["teacher"] == 200
    assert stop_at_tokens(order, entries, sum(masses.values())) == (len(order), sum(masses.values()))
    _, partial = stop_at_tokens(order, entries, 1000)
    assert 1000 <= partial < 1032


@pytest.mark.parametrize(("fault", "message"), [
    ("", ""),
    ("old_profile", "teacher N/K/profile"),
    ("think_input", "prompt contains"),
    ("early_target", "supervises committed history"),
    ("bad_final", "target sequence"),
    ("dense", "forbids captured state"),
])
def test_native_teacher_data_contract(tmp_path, fault, message):
    n, k, s = 6, 2, 1
    profile = dict(renderer_sha256="a" * 64, tokenizer_sha256="b" * 64, latent_think_id=68)
    entry = dict(N=n, K=k, S=s, state_encoding="implicit_zero", **{"class": "teacher_phase"})
    tokens = np.array([[0, 8, 68 if fault == "think_input" else 18, 19, 9, 10]], dtype="<i8")
    targets = np.full((s, k + 1, n), -1, dtype="<i8")
    targets[0, :, -1] = [68, 68, 32 if fault == "bad_final" else 31]
    if fault == "early_target":
        targets[0, 0, 2] = 68
    np.save(tmp_path / "tokens.npy", tokens)
    np.save(tmp_path / "targets.npy", targets)
    if fault == "dense":
        np.save(tmp_path / "ledger.npy", np.zeros((1, n, 32), dtype="<i4"))
    (tmp_path / "teacher_manifest.json").write_text(json.dumps(dict(
        version=1, kind="offline-first-decision-teacher-phase", split="train", N=n, K=k, S=s, D=32, V=80,
        source_sha256="c" * 64, **profile, user_token_id=8, end_token_id=9, assistant_token_id=10,
        initial_state="implicit_zero",
    )))
    (tmp_path / "teacher_metadata.jsonl").write_text(json.dumps(dict(
        index=0, id="d" * 64, document_id="e" * 64, final_token_id=31,
    )) + "\n")
    result = subprocess.run([
        sys.executable, "-m", "tern", str(ROOT / "tests/latent_teacher_data_probe.tern"), str(tmp_path),
        json.dumps(profile), json.dumps(entry), "3" if fault == "old_profile" else "4",
    ], cwd=ROOT, env={**os.environ, "TERN_PATH": str(ROOT / "examples"), "TERN_NO_GPU": "1"},
        capture_output=True, text=True, timeout=15)
    if fault:
        assert result.returncode and message in result.stderr, result.stdout + result.stderr
    else:
        names = ("tokens.npy", "targets.npy", "ledger.npy", "initial_z.npy",
                 "sft_metadata.jsonl", "sft_manifest.json", "phase_metadata.jsonl", "phase_manifest.json",
                 "teacher_metadata.jsonl", "teacher_manifest.json")
        expected = "phase-mixed-bucket-v1\nclass:teacher_phase\nstate_encoding:implicit_zero\n"
        expected += "".join(inventory_line(tmp_path, name) for name in names)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.strip() == hashlib.sha256(expected.encode()).hexdigest()


def test_streaming_file_sha_matches_standard_padding_boundaries(tmp_path):
    inputs = []
    expected = []
    for n in (0, 1, 55, 56, 63, 64, 65, 129, 131071, 131072, 131073, 131072 + 61):
        path = tmp_path / str(n)
        data = (bytes(range(256)) * ((n + 255) // 256))[:n]
        path.write_bytes(data)
        inputs.append(str(path))
        expected.append(hashlib.sha256(data).hexdigest())
    env = {**os.environ, "TERN_NO_GPU": "1", "TERN_DEVICE": "cpu"}
    binary = tmp_path / "sha_file"
    compiled = subprocess.run([
        sys.executable, "-m", "tern.compiler", str(ROOT / "tests/sha_file_probe.tern"), "-o", str(binary),
    ], cwd=ROOT, env=env, capture_output=True, text=True, timeout=45)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    result = subprocess.run([str(binary), *inputs], cwd=ROOT, env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == expected


@pytest.mark.parametrize("wrong_mask", [False, True])
def test_native_ordinary_row_mask_contract(tmp_path, wrong_mask):
    n = 4
    profile = dict(latent_think_id=68, **{name: "a" * 64 for name in (
        "renderer_sha256", "tokenizer_sha256", "package_sha256", "runtime_sha256", "operator_sha256",
    )})
    entry = dict(N=n, K=0, S=1, state_encoding="implicit_zero", **{"class": "skill_sft"})
    np.save(tmp_path / "tokens.npy", np.array([[0, 8, 10, 31]], dtype="<i8"))
    np.save(tmp_path / "targets.npy", np.array([[[-1, -1, 31, 32]]], dtype="<i8"))
    (tmp_path / "sft_manifest.json").write_text(json.dumps(dict(
        version=1, kind="ordinary-zero-state-sft-bucket", split="train", N=n, K=0, S=1, D=32, V=80,
        state_encoding="implicit_zero", source_sha256="c" * 64, **profile, **{"class": "skill_sft"},
        certified_zero_history=True, successful_latent_steps=0,
        decoder_profile=dict(query_levels=0, rope_int=1, trained_T0=0, yarn_length=0, probability_bits=15, KVQ=4),
    )))
    (tmp_path / "sft_metadata.jsonl").write_text(json.dumps(dict(
        index=0, document_id="fixture", document_sha256="d" * 64, span=[0, n + 1],
        origin=["prompt", "prompt", "policy", "policy"], mask=[0, 1 if wrong_mask else 0, 1, 1],
        successful_latent_steps=0, initial_state="zero",
    )) + "\n")
    result = subprocess.run([
        sys.executable, "-m", "tern", str(ROOT / "tests/latent_teacher_data_probe.tern"), str(tmp_path),
        json.dumps(profile), json.dumps(entry), "4",
    ], cwd=ROOT, env={**os.environ, "TERN_PATH": str(ROOT / "examples"), "TERN_NO_GPU": "1"},
        capture_output=True, text=True, timeout=15)
    if wrong_mask:
        assert result.returncode and "ordinary policy/forced loss mask" in result.stderr, result.stdout + result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
