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
