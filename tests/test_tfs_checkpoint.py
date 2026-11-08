"""Vocabulary growth for the real model's grouped head and trit embedding."""

import numpy as np
import pytest
import os
import subprocess
import sys
from tokenizers import Tokenizer, models

from grow import core as G
from tern import intref_head2 as H2
from tern import intref_hybrid as H
from tfs.checkpoint import grow_vocabulary, vocabulary_shape
from tern.compiler import build
from ternary.paths import ROOT

from test_grow import float_params


@pytest.fixture
def source(tmp_path):
    cfg = H.Cfg(12, 16, 1, 2, 4, 1, 1, 4, 45, 0, 16, 3)
    rng = np.random.default_rng(4)
    groups = H2.balanced_groups(cfg.V, cfg.NG, rng.permutation(cfg.V))
    par = H.from_float(cfg, float_params(cfg.vec(), rng), groups=groups)
    par["E"], par["E.e"] = H.ternarize_rows(par["E"], par["E.e"])
    tr = H.Trainer(cfg, par, groups=groups, etrit=1)
    tr.step(np.array([1, 2, 3, 4]), np.array([2, 3, 4, 5]))
    src = tmp_path / "original" / "step_1"
    G.save_trainer(tr, src)
    Tokenizer(models.WordLevel({f"w{i}": i for i in range(cfg.V)}, unk_token="w0")).save(
        str(src.parent / "tokenizer.json"))
    return src


def test_grouped_trit_growth_preserves_old_rows_and_scores(source, tmp_path):
    out = tmp_path / "grown" / "step_1"
    result = grow_vocabulary(source, out, 14, tokens=["<|new_a|>", "<|new_b|>"])
    assert (result.requested_v, result.actual_v, result.cfg.NG) == (14, 16, 4)
    np.testing.assert_array_equal(result.padding_ids, [14, 15])
    for name, oldrows in (("E", 12), ("grp", 3)):
        for suffix in ("", ".e", ".m", ".r2hi", ".r2lo"):
            old = np.load(source / f"{name}{suffix}.npy")
            grown = np.load(out / f"{name}{suffix}.npy")
            np.testing.assert_array_equal(grown[:oldrows], old)
    assert H.is_trit_master(np.load(out / "E.npy"))
    np.testing.assert_array_equal(np.load(out / "E.tacc.npy")[:12], np.load(source / "E.tacc.npy"))
    assert not np.load(out / "E.tacc.npy")[12:].any()
    oldgroups = G.load_groups(str(source))
    groups = G.load_groups(str(out))
    np.testing.assert_array_equal(groups[:12], oldgroups)
    assert H2.check_groups(groups, 16)[:2] == (4, 4)
    tok = np.array([[1, 5, 7, 3]])
    np.testing.assert_array_equal(G.logits(source, tok), G.logits(out, tok)[:, :12])
    tk = Tokenizer.from_file(str(out / "tokenizer.json"))
    assert tk.token_to_id("<|new_a|>") == 12
    assert tk.token_to_id("<|new_b|>") == 13
    assert tk.token_to_id("<|skill_pad_14|>") == 14
    # The grown optimizer can resume with its grouped/trit state.
    resumed = G.load_trainer(str(out))
    assert resumed.cfg.V == 16 and resumed.tst.acc.shape == (16, 16)


def test_source_run_cannot_be_overwritten(source):
    before = (source.parent / "cfg.npy").read_bytes()
    with pytest.raises(ValueError, match="separate run"):
        grow_vocabulary(source, source.parent / "other", 14)
    assert (source.parent / "cfg.npy").read_bytes() == before


def test_real_checkpoint_group_shape():
    cfg = H.Cfg(177147, 768, 12, 8, 80, 4, 1, 1024, 45, 0, 768, 243)
    assert vocabulary_shape(cfg, cfg.V + 16) == (177876, 244)


def test_grouped_merge_keeps_padding_reserved_and_loadable(source, tmp_path):
    from tfs import merge, tools
    out = tmp_path / "tools" / "step_1"
    cfg = merge.merge(source, out, tools=["calc"], log=lambda _: None)
    ts = tools.Toolset.load(out)
    assert cfg.V == ts.V == 32 and cfg.NG == 8
    assert ts.get("calc").lo == 12
    np.testing.assert_array_equal(ts.padding, [31])
    assert ts.M[31] == -1
    assert merge.check(source, out, k=1, T=4) >= 0
    from tfs.model import ToolModel
    with pytest.raises(NotImplementedError, match="group-aware"):
        ToolModel(out)


def test_native_actor_decoder_clone(source, tmp_path, monkeypatch):
    if sys.platform != "darwin" or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal requires macOS")
    prog = ROOT / "tests/hybrid_actor_clone.tern"
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    binary = tmp_path / "actor_clone"
    build(prog.read_text(), binary, prog)
    # Copy cfg into step for the standalone driver, as real prepared steps have it.
    np.save(source / "cfg.npy", np.load(source.parent / "cfg.npy"))
    np.save(source / "padding.npy", np.array([11], np.int64))
    r = subprocess.run([str(binary), str(source)], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "TERN_DEVICE": "gpu"}, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "logits exact" in r.stdout


def test_native_model_and_compiled_skill_readout(source, tmp_path, monkeypatch):
    """Actual GPU model scores, compiled feature/circuit/priority, exact joint readout."""
    if sys.platform != "darwin" or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal requires macOS")
    from tfs import calc, merge
    from tfs.native import export_toolset
    out = tmp_path / "skills" / "step_1"
    merge.merge(source, out, tools=["calc"], log=lambda _: None)
    artifacts = tmp_path / "artifacts"
    export_toolset(out, artifacts, capacity=32)
    lay = calc.Layout(12)
    prefix = [0, *lay.call(12, "add", 34)]
    spec = calc.Spec(lay)
    for t in prefix:
        nxt = spec.feed(t)
    forced = []
    while nxt is not None:
        forced.append(nxt)
        nxt = spec.feed(nxt)
    np.save(tmp_path / "tokens.npy", np.array(prefix, np.int64))
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    prog = ROOT / "examples/skill_model_run.tern"
    binary = tmp_path / "model_skills"
    build(prog.read_text(), binary, prog)
    r = subprocess.run([str(binary), str(out), str(artifacts), "calc", str(tmp_path / "tokens.npy"),
                        str(tmp_path / "out.npy"), str(len(prefix) + len(forced)), "check"],
                       capture_output=True, text=True, timeout=90,
                       env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"}, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    result = np.load(tmp_path / "out.npy")
    np.testing.assert_array_equal(result[len(prefix)-1:len(prefix)-1+len(forced), 0], forced)
    assert "native GPU model + compiled skills" in r.stdout
    assert "gpu" in r.stderr.lower() or "metal" in r.stderr.lower()


def test_fetch_offsets_follow_actual_group_padded_vocabulary(source):
    from tfs import merge, tools
    have = [{"kind": "calc", "lo": 12, "S": 19}]
    kinds = ["fetch", "fetch2", "fetch3", "dns"]
    configs = {"fetch2": {"words": []}, "fetch3": {"words": []}}
    configs["fetch2"] = merge.fetch2_config(source, 12, kinds, configs, have, start=32)
    configs["fetch3"] = merge.fetch3_config(source, 12, kinds, configs, have, start=32)
    configs["dns"] = merge.dns_config(12, kinds, configs, have, start=32)
    assert configs["fetch2"]["fetch_lo"] == configs["fetch3"]["fetch_lo"] == configs["dns"]["fetch_lo"] == 32
    assert configs["fetch3"]["fetch2_lo"] == configs["dns"]["fetch2_lo"] == 32 + tools._size("fetch", {})


def test_actor_growth_can_rebuild_tool_features_at_final_v(source, tmp_path):
    from tfs import merge, tools
    from tfs.checkpoint import rebuild_tool_vocabulary
    initial = tmp_path / "tools" / "step_1"
    merge.merge(source, initial, tools=["calc"], log=lambda _: None)
    final = tmp_path / "actors" / "step_1"
    growth = grow_vocabulary(initial, final, 49)
    assert growth.actual_v == 52
    rebuilt = rebuild_tool_vocabulary(final, log=lambda _: None)
    loaded = tools.Toolset.load(final)
    assert rebuilt.V == loaded.V == 52
    assert loaded.get("calc").net.ftable.shape[0] == 52
    assert loaded.nb == 6
    assert loaded.get("calc").lo == 12
    assert set(loaded.padding) == {31, 49, 50, 51}


def test_combined_tools_and_native_actors_grow_once(source, tmp_path):
    from tfs.prepare_native import prepare
    from tfs.actor_v2 import layout_of
    from tfs import tools
    step = tmp_path / "combined" / "step_1"
    manifest = prepare(source, step, kinds=["calc"], actors=3, inbox=2, log=lambda _: None)
    lay = layout_of(step)
    assert lay.v0 == 31  # no intermediate group padding before the actor block
    assert manifest["requested_v"] == lay.V == 54
    assert manifest["vocabulary"] == 56
    np.testing.assert_array_equal(np.load(step / "padding.npy"), [54, 55])
    ts = tools.Toolset.load(step)
    assert ts.V == 56 and ts.get("calc").net.ftable.shape[0] == 56
    assert (step / "actor_descriptors/descriptor_tokens.npy").exists()
    assert manifest["trained"] is False


def test_token_name_collision_fails_before_copy(source, tmp_path):
    out = tmp_path / "bad_names" / "step_1"
    with pytest.raises(ValueError, match="requested ID"):
        grow_vocabulary(source, out, 14, tokens=["<|dup|>", "<|dup|>"])
    assert not out.exists()


def test_qualified_dns_names_compose_with_vm():
    from tfs import dns, vm
    legacy = dns.DnsTool(70, 500, fetch_lo=1)
    qualified = dns.DnsTool(70, 500, fetch_lo=1, qualified=True)
    assert "<|go|>" in legacy.tokens()
    assert "<|d_go|>" in qualified.tokens()
    assert not set(qualified.tokens()) & set(vm.Layout(500).tokens())
    assert qualified.config()["qualified"] is True


def test_native_metadata_survives_training_checkpoint(source, tmp_path, monkeypatch):
    from tfs.prepare_native import prepare
    from tfs import tools, data
    prepared = tmp_path / "prepared" / "step_1"
    prepare(source, prepared, kinds=["calc"], actors=3, inbox=2, log=lambda _: None)
    corpus = tmp_path / "corpus"
    for split in ("train", "valid"):
        data.write_tokens(corpus / f"{split}.bin", [0,1,2,3,4,5,6,7]*8, vocabulary=56)
        np.ones(64,np.uint8).tofile(corpus / f"{split}.mask.bin")
    (corpus / "tokenizer.json").write_bytes((prepared / "tokenizer.json").read_bytes())
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    prog = ROOT / "examples/hybrid_int_train.tern"
    binary = tmp_path / "train"
    build(prog.read_text(), binary, prog)
    run = tmp_path / "trained"
    result = subprocess.run([str(binary),"train",str(run),f"from={prepared}","from_opt=1","etrit=1",
                             f"data={corpus}","tokens=4","batch=1","seq=4","eval_tokens=4",
                             "ckpt_every=1","lr=1"], capture_output=True,text=True,timeout=60,
                            env={**os.environ,"TERN_DEVICE":"cpu"},cwd=ROOT)
    assert result.returncode == 0,result.stdout+result.stderr
    saved = run / "step_00001"
    for name in ("padding.npy","tools.json","actor_v2.json","act.json","native_bundle.json"):
        assert (saved / name).exists(),name
    np.testing.assert_array_equal(np.load(saved / "padding.npy"),[54,55])
    loaded = tools.Toolset.load(saved)
    assert loaded.V == 56 and loaded.get("calc").net.ftable.shape[0] == 56
    assert not (saved / "calc").exists()  # immutable circuit weights are explicitly referenced
