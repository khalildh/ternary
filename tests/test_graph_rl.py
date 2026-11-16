"""Policy gradient signs, integer CPU/Metal parity, forced-token masking."""
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tfs.graph_rl import advantages, policy_batch, outcome
from tern import intref_hybrid as IH, target
from tern.intref import rshr
from tern.compiler import build

ROOT = Path(__file__).resolve().parents[1]


def test_mask_and_shift():
    samples = [dict(prompt=[1, 2], reply=[3, 4, 5, 6], written=[True, False, False, True]),
               dict(prompt=[1, 2], reply=[7, 8], written=[True, True])]
    tok, tgt, weights = policy_batch(samples, [65536, 0])
    assert tok.tolist() == [[1, 2, 3, 4, 5], [1, 2, 7, 0, 0]]
    assert tgt.tolist() == [[-1, 3, -1, -1, 6], [-1, 7, 8, -1, -1]]
    assert weights.tolist() == [[0, 81920, 0, 0, 81920], [0, -81920, -81920, 0, 0]]
    assert np.all(weights[tgt < 0] == 0)
    assert advantages([123, 123, 123]).tolist() == [0, 0, 0]


def test_auxiliary_does_not_make_degenerate_group_rl():
    sample = dict(prompt=[1], reply=[2, 3], written=[True, False])
    _, tgt, w = policy_batch([sample, sample], [0, 0], [([1, 4, 5], [0, 1, 0], 3277)])
    assert not w[:2].any()
    assert w[2, 0] > 0 and w[2, 1] == 0
    assert tgt[2].tolist() == [4, -1]
    _, _, control = policy_batch([sample, sample], [65536, 0], [([1, 4, 5], [0, 1, 0], 3277)], policy_q16=0)
    assert not control[:2].any()
    np.testing.assert_array_equal(w[2], control[2])


def test_short_failure_scales_whole_batch_without_overflow():
    samples = [dict(prompt=[1], reply=[2] * 1000, written=[True] + [False] * 999),
               dict(prompt=[1], reply=[3] * 1000, written=[True] * 1000)]
    (_, tgt, w), scale = policy_batch(samples, [0, 65536], return_scale=True, normalization="sequence")
    assert 0 < scale < 1
    assert np.abs(w).max() == 64 * 65536
    assert w[0, 0] < 0 and (w[1] > 0).all()
    assert not w[tgt < 0].any()
    assert abs(int(w[0, 0]) + int(w[1].sum())) <= 1000  # only Q16 rounding


def test_group_normalization_cancels_identical_action_prefix():
    # Both attempts chose the same first action, but one failed after one token.
    # Unequal length normalization wrongly assigns that common action a gradient.
    samples = [dict(prompt=[1], reply=[2], written=[True]),
               dict(prompt=[1], reply=[2, 3, 4, 5], written=[True] * 4)]
    _, _, group = policy_batch(samples, [0, 65536])
    _, _, sequence = policy_batch(samples, [0, 65536], normalization="sequence")
    assert int(group[:, 0].sum()) == 0
    assert int(sequence[:, 0].sum()) != 0
    assert int(advantages([0, 4369, 4369, 4369]).sum()) == 0


def test_reward_requires_calls_and_stopping():
    from test_tfs_graphs import V0, KINDS, CONFIGS, codec_of
    from tfs import graphs as G, tools as TL
    ts = TL.Toolset.plan(V0, KINDS, configs=CONFIGS)
    _, tm, enc, prompt = codec_of(ts)
    d = G.generate(ts, prompt, enc, tm, np.random.default_rng(71), "train", lengths=[2])
    assert d is not None
    ids, mask, _, info, graph = d
    n = info["prompt"]
    case = dict(calls=G.calls(ts, graph), value=info["value"])
    sample = dict(prompt=ids[:n], reply=ids[n:], written=mask[n:], stopped=True, invalid=False)
    result = outcome(case, sample, ts, None)
    assert result["success"] and result["reward"] == 65536
    assert not outcome(case, {**sample, "stopped": False}, ts, None)["success"]
    assert outcome(case, {**sample, "invalid": True}, ts, None)["reward"] == 0
    # Correct answer alone cannot receive terminal reward for a different graph.
    assert outcome({**case, "calls": []}, sample, ts, None)["reward"] < 65536


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    # Allow the locally built production binary, otherwise compile this source.
    if os.environ.get("GRAPH_RL_TRAIN_BINARY"):
        return Path(os.environ["GRAPH_RL_TRAIN_BINARY"])
    out = tmp_path_factory.mktemp("policy-bin") / "train"
    p = ROOT / "examples/hybrid_int_train.tern"
    build(p.read_text(), str(out), path=str(p))
    return out


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_signed_gradient_matches_reference(tmp_path, binary, grouped, device):
    if device == "gpu" and not target.METAL:
        pytest.skip("Metal required")
    from test_hybrid_int import make_dir
    d = make_dir(tmp_path / "model", cfg=[80, 32, 1, 2, 6, 1, 2, 8], batches=1, seed=48)
    cv = np.load(d / "cfg.npy").tolist()
    if grouped:
        cv += [127, 0, 32, 4]
        np.save(d / "cfg.npy", np.array(cv, np.int64))
    cfg = IH.Cfg(*cv)
    groups = np.arange(cfg.V, dtype=np.int64) % 4 if grouped else None
    par = IH.from_float(cfg, np.load(d / "params.npy"), groups=groups)
    tr = IH.Trainer(cfg, par, seed=31, groups=groups)
    for name, v in tr.state().items():
        np.save(d / f"{name}.npy", v)
    if grouped:
        np.save(d / "groups.npy", groups)
    batch = tmp_path / "batch"
    batch.mkdir()
    tok = np.load(d / "tok.npy")[0].reshape(2, 8)
    tgt = np.load(d / "tgt.npy")[0].reshape(2, 8)
    tgt[:, :2] = -1
    weights = np.array([[0, 0, 65536, -65536, 32768, 0, -32768, 65536]]*2, np.int64)
    for name, v in [("tok", tok), ("tgt", tgt), ("weights", weights)]:
        np.save(batch / f"{name}.npy", v)
    f = tr.forward(tok.ravel(), tgt.ravel())
    for key in ("dlogits", "dlg", "dgl"):
        if key in f:
            f[key] = rshr(f[key] * weights.ravel()[:, None], 16)
    want = tr.backward(f, tok.ravel(), 1)
    out = tmp_path / "grad"
    p = subprocess.run([str(binary), "policy_step", str(d), str(batch), str(out), "update=0", "seed=31"],
                       capture_output=True, text=True, timeout=180,
                       env={**os.environ, "TERN_DEVICE": device, "TERN_THREADS": "2"})
    assert p.returncode == 0, p.stdout + p.stderr
    for name, expected in want.items():
        got = np.load(out / f"{name}.grad.npy").reshape(-1)
        np.testing.assert_array_equal(got, expected.reshape(-1), err_msg=name)
    np.testing.assert_array_equal(np.load(out / "losses.npy"), f["loss"])
    if grouped:
        # A real update, including persisted optimizer state, equals the integer
        # reference. This catches signs being lost between backward and update.
        from test_hybrid_int import check_state
        tr.lr = 16777
        tr._step(tok.ravel(), tgt.ravel(), None, 1, weights.ravel())
        dest = tmp_path / "updated"
        p = subprocess.run([str(binary), "policy_step", str(d), str(batch), str(dest), "seed=31"],
                           capture_output=True, text=True, timeout=180,
                           env={**os.environ, "TERN_DEVICE": device, "TERN_THREADS": "2"})
        assert p.returncode == 0, p.stdout + p.stderr
        check_state(tr.state(), dest)
        np.testing.assert_array_equal(np.load(dest / "cfg.npy"), cv)
