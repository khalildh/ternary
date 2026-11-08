"""Full-vocabulary actor data must survive both SFT and evaluation serialization."""
import json

import numpy as np
import pytest

from tfs import act
from tfs.data import read_tokens


def test_actor_sft_widens_all_splits(tmp_path):
    act.write_sft(tmp_path, [([4, 7], [1, 1])], [([177147, 177162], [1, 0])])
    assert json.loads((tmp_path / "meta.json").read_text())["dtype"] == "uint32"
    np.testing.assert_array_equal(read_tokens(tmp_path / "train.bin"), [4, 7, 0])
    np.testing.assert_array_equal(read_tokens(tmp_path / "valid.bin"), [177147, 177162, 0])
    assert (tmp_path / "train.mask.bin").read_bytes() == bytes([1, 1, 0])


def test_actor_eval_no_uint16_wrap(tmp_path):
    act.write_eval(tmp_path, [([177146, 177147, 177162], [0, 1, 1])])
    np.testing.assert_array_equal(read_tokens(tmp_path / "eval.bin"), [177146, 177147, 177162, 0])
    assert json.loads((tmp_path / "meta.json").read_text())["dtype"] == "uint32"
    assert not (tmp_path / "train.bin").exists()
    with pytest.raises(ValueError, match="held-out"):
        act.write_sft(tmp_path, [([1], [1])])


@pytest.mark.parametrize("writer", [act.write_sft, act.write_eval])
def test_actor_dataset_rejects_invalid_ids(tmp_path, writer):
    with pytest.raises(ValueError, match="token IDs"):
        writer(tmp_path, [([-1], [1])])


def test_prepare_grouped_trit_actor_checkpoint_and_mask_padding(tmp_path):
    from grow import core as G
    from tern import intref_head2 as H2
    from tern import intref_hybrid as H
    from tfs.act_rt import RefPolicy
    from test_grow import float_params
    cfg = H.Cfg(15, 16, 1, 2, 4, 1, 1, 4, 45, 0, 16, 3)
    rng = np.random.default_rng(18)
    groups = H2.balanced_groups(cfg.V, cfg.NG, rng.permutation(cfg.V))
    par = H.from_float(cfg, float_params(cfg.vec(), rng), groups=groups)
    par["E"], par["E.e"] = H.ternarize_rows(par["E"], par["E.e"])
    trainer = H.Trainer(cfg, par, groups=groups, etrit=1)
    src, out = tmp_path / "base" / "step_0", tmp_path / "actor" / "step_0"
    G.save_trainer(trainer, src)
    lay = act.prepare(src, out, log=lambda _: None)
    grown = G.load_cfg(str(out))
    assert (lay.v0, lay.V, grown.V, grown.NG) == (15, 31, 35, 7)
    assert H.is_trit_master(np.load(out / "E.npy"))
    np.testing.assert_array_equal(np.load(out / "E.npy")[:cfg.V], np.load(src / "E.npy"))
    np.testing.assert_array_equal(np.load(out / "padding.npy"), [31, 32, 33, 34])
    assert act.layout_of(out).meta() == lay.meta()
    policy = RefPolicy(out, mask=False)
    state = policy.new()
    state["lg"] = np.zeros((1, grown.V), np.int64)
    state["lg"][0, 1] = 7
    state["lg"][0, 31:] = 100
    assert policy.choose(state, [], set()) == 1
    policy.release(state)
