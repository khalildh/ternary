"""Whole conversations, forced-token masks and native replay configuration."""
import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from crowd import agent_package as P
from test_agent_package import native_tools, package, record, select, dataset, kwargs, package_step, tiny_step  # noqa: F401


def test_complete_contexts_match_interpreter_without_crossing_documents(package, tmp_path, native_tools):
    _, m = package
    rows = [record(m), record(m, trace="second"), record(m, "valid", "valid-run", "valid-trace")]
    rows[1]["token_ids"] = [0, 5, 4, 3]
    rows[1]["origins"] = ["prompt", "policy", "runtime", "policy"]
    rows[1]["loss_mask"] = [0, 1, 0, 1]
    c = select(m, rows)
    d = tmp_path / "native"
    P.prepare_job_data(native_tools["tool"], c, d, steps=8, seq=7, seed=3, whole_contexts=True)
    ids = np.fromfile(d / "train.bin", "<u4").reshape(8, 8)
    mask = np.fromfile(d / "train.mask.bin", np.uint8).reshape(8, 8)
    choices = np.load(d / "train.contexts.npy")
    assert set(choices[:, 0]) == {0, 1}
    for i, (index, start, length) in enumerate(choices):
        row = rows[index]
        assert ids[i, :length].tolist() == row["token_ids"]
        assert mask[i, :length].tolist() == row["loss_mask"]
        assert not ids[i, length:].any() and not mask[i, length:].any()
    assert np.load(d / "starts.npy").tolist() == list(range(0, 64, 8))
    assert json.loads((d / "meta.json").read_text())["sampling"] == "whole-context-v1"
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    from tfs.data import write_tokens
    for split, records in (("train", rows[:2]), ("valid", rows[2:])):
        flat, loss, spans = [], [], []
        for r in records:
            spans.append([len(flat), len(r["token_ids"])])
            flat.extend(r["token_ids"] + [0]); loss.extend(r["loss_mask"] + [0])
        write_tokens(corpus / (split + ".bin"), flat, vocabulary=m["vocab_size"])
        np.asarray(loss, np.uint8).tofile(corpus / (split + ".mask.bin"))
        np.save(corpus / (split + ".spans.npy"), np.asarray(spans, np.int64))
    ref = tmp_path / "interpreted"
    subprocess.run([sys.executable, "-m", "tern", str(P.J.TOOL_SRC), "jobcontexts",
                    str(corpus / "train.bin"), str(corpus / "train.spans.npy"), str(ref), "8", "7", "3",
                    str(corpus / "valid.bin"), str(corpus / "valid.spans.npy")],
                   check=True, capture_output=True, timeout=60, env={**os.environ, "TERN_NO_GPU": "1"})
    for p in ref.iterdir():
        assert p.read_bytes() == (d / p.name).read_bytes(), p.name
    with pytest.raises(RuntimeError, match="whole conversation does not fit"):
        P.prepare_job_data(native_tools["tool"], c, tmp_path / "too-short", steps=1, seq=3, seed=3, whole_contexts=True)
    assert not (tmp_path / "too-short").exists()


def test_replay_device_is_part_of_pinned_job(tmp_path):
    p = tmp_path / "package"
    m = package_step(tiny_step(tmp_path / "source"), p, {"trainer_sha256": "a" * 64})
    data, digest = dataset(tmp_path, m)
    j = P.make_job(p, data, job_id="metal-replay", steps=1, seq=4, seed=3,
                   expires_at=1000, curriculum_sha256=digest, opts="", replay_device="gpu")
    assert j["replay_device"] == "gpu"
    P.validate_job(j, p, data, opted_in=True, **kwargs(j, m))
    altered = copy.deepcopy(j)
    altered["replay_device"] = "other"
    altered["job_sha256"] = P.digest({k: v for k, v in altered.items() if k != "job_sha256"})
    with pytest.raises(ValueError, match="unsupported native replay device"):
        P.validate_job(altered, p, data, opted_in=True, **kwargs(altered, m))


def test_ternary_embedding_update_uses_protected_replay_settings(tmp_path, native_tools):
    """Real tiny native train/replay/merge with the serializer used by full M5c."""
    data = tmp_path / "init-data"
    data.mkdir()
    for split in ("train", "valid"):
        np.tile(np.arange(8, dtype=np.uint16), 16).tofile(data / (split + ".bin"))
    run = tmp_path / "init"
    P.J.run([native_tools["trainer"], "train", run, f"data={data}", "vocab=8", "dim=8",
             "layers=1", "heads=1", "ffn_dk=2", "ffn_dv=4", "seq=4", "batch=1",
             "tokens=4", "eval_tokens=4", "ckpt_every=1", "resume_dir=0", "etrit=1", "mixed=0"])
    step = run / "step_00001"
    (step / "tokenizer.json").write_text('{"fixture":"eight-token-vocabulary"}')
    package = tmp_path / "package"
    m = package_step(step, package, {k + "_sha256": P.J.file_sha(v) for k, v in native_tools.items()})
    assert m["files"]["E.tset.txt"]["role"] == "protected"
    curriculum = select(m, [record(m), record(m, "valid", "valid-run", "valid-trace")])
    job_data = tmp_path / "data"
    digest = P.prepare_job_data(native_tools["tool"], curriculum, job_data, steps=1, seq=5, seed=3, whole_contexts=True)
    job = P.make_job(package, job_data, job_id="trit-settings", steps=1, seq=5, seed=3,
                     expires_at=1000, curriculum_sha256=digest, opts="etrit=1 mixed=0")
    trained, _ = P.J.run_job(native_tools["trainer"], tmp_path / "donor", package, job_data, 1, 5, 3,
                             "etrit=1 mixed=0", threads=1)
    update = tmp_path / "update"
    update.mkdir()
    for name in job["allowed_files"]:
        shutil.copyfile(trained / name, update / name)
    assert not (update / "E.tset.txt").exists()
    provenance = P.update_provenance(job, update, worker_id="test", opted_in=True, evidence_class="native-replay")
    candidate = tmp_path / "candidate"
    result = P.verify_and_merge(job, package, job_data, update, provenance, candidate,
                                **native_tools, **kwargs(job, m))
    assert result["native_replay_verified"]
    assert (candidate / "E.tset.txt").read_bytes() == (package / "E.tset.txt").read_bytes()
