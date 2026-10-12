"""anomaly/: the metrics, a short training run, and the tern scorer against its numpy reference."""

import itertools
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from anomaly import data
from anomaly.check_tern import PROGRAM, reference_scores
from anomaly.run import DEFAULTS, auroc, average_precision, evaluate, train
from tern.interp import Interpreter

native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def test_auroc_matches_pair_count():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.integers(0, 5, size=30).astype(float)  # many ties
        y = rng.integers(0, 2, size=30)
        if y.min() == y.max():
            continue
        pairs = [(a, b) for a, b in itertools.product(s[y == 1], s[y == 0])]
        want = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs])
        assert auroc(s, y) == pytest.approx(want)


def test_average_precision():
    assert average_precision([0.9, 0.8, 0.1], [1, 0, 1]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([3, 2, 1], [1, 1, 0]) == 1.0


def test_split_is_one_class():
    (split,) = data.synth(seed=0, n_normal=500, n_anom=50)
    assert split.labels.sum() == 50 and len(split.test) == len(split.labels)
    assert np.allclose(split.train.mean(0), 0, atol=1e-5)


def test_latent_free_detector_learns():
    (split,) = data.synth(seed=0, n_normal=1200, n_anom=200)
    model, _, _ = train("latentfree", split, 64, DEFAULTS["latentfree"], 0, epochs=8)
    for layer in model.layers:
        assert set(np.unique(np.array(layer.weight)).tolist()) <= {-1.0, 0.0, 1.0}
    assert evaluate(model, split)["auroc"] > 0.75


def random_model(path, rng, dims=(12, 16, 4, 16, 12), n=40):
    arrays = {f"w{i}": rng.integers(-1, 2, size=(b, a)).astype(np.int8) for i, (a, b) in enumerate(zip(dims, dims[1:]))}
    arrays["scales"] = rng.uniform(0.05, 0.5, size=4)
    arrays["x"] = rng.normal(size=(n, dims[0]))
    arrays["x"][3] = 0.0  # an all-zero row: the activation scale's EPS guard
    np.savez(path, **arrays)
    return arrays


def test_tern_scorer_matches_reference(tmp_path):
    arrays = random_model(tmp_path / "m.npz", np.random.default_rng(1))
    Interpreter(out=lambda *_: None, argv=[str(tmp_path / "m.npz"), str(tmp_path / "s.npy")]).run(PROGRAM.read_text())
    np.testing.assert_allclose(np.load(tmp_path / "s.npy"), reference_scores(arrays), rtol=1e-12, atol=0)


@native
def test_tern_scorer_compiled(tmp_path):
    from tern.compiler import build

    arrays = random_model(tmp_path / "m.npz", np.random.default_rng(2))
    exe = tmp_path / "prog"
    build(PROGRAM.read_text(), exe)
    subprocess.run([str(exe), str(tmp_path / "m.npz"), str(tmp_path / "s.npy")], check=True, timeout=120,
                   capture_output=True)
    np.testing.assert_allclose(np.load(tmp_path / "s.npy"), reference_scores(arrays), rtol=1e-12, atol=0)


def test_online_stream_and_self_training(tmp_path):
    import argparse

    from anomaly.online import DriftStream, run_stream

    st = DriftStream(0, 1000, kind="fault", anom_rate=0.5)
    x, y = st.batch(0, 64)
    assert x.shape == (64, 32) and 0 < y.sum() < 64
    assert np.allclose(x[np.ix_(y == 1, st.fault)], 0.5, atol=0.2)
    assert DriftStream(0, 1000).theta(499) < DriftStream(0, 1000).theta(500) - 1.5  # the abrupt jump

    args = argparse.Namespace(stream=3000, batch=32, minibatch=64, updates=1, replay=512, warmup=200,
                              warmup_epochs=3, hidden=32, float_layers=[1, 2], anom_rate=0.1, flag_rate=0.1,
                              window=500, drift_at=0.5, eval_window=1000, kind="fault")
    r = run_stream("latentfree", "self", 0, args)
    assert len(r["auroc_windows"]) == 3 and 0 <= r["contamination"] < 0.1  # the filter rejects faults
