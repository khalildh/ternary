"""Isolated Tern H-Net correctness; these tests never claim learned quality."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("compiled", [False, True])
def test_tryte_hnet(compiled):
    command = [sys.executable, "-m", "tern.test"]
    if compiled:
        command.append("--compiled")
    command += ["examples/tryte_hnet_test.tern"]
    env = dict(os.environ, TERN_NO_GPU="1")
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 passed" in result.stdout, result.stdout


@pytest.mark.parametrize("body,expected", [
    ("let x = C.feed(p, C.CONTROL, 0)", "data cannot create control"),
    ("let x = C.feed(p, C.DATA, 0)\nC.finish(p)", "truncated legacy event"),
    ("let x = C.feed(p, C.DATA, 1)\nlet y = C.feed(p, C.DIGIT, 2)", "provenance changed"),
    ("let x = C.feed(p, C.DATA, 1)\nlet y = C.feed(p, 42, 1)", "invalid frame digit"),
    ("let x = C.feed(p, 729, 1)", "symbol out of range"),
])
def test_malformed_and_provenance(tmp_path, body, expected):
    source = tmp_path / "bad.tern"
    (tmp_path / "tryte_codec.tern").write_text((ROOT / "examples/tryte_codec.tern").read_text())
    source.write_text('import tryte_codec as C\n'
                      'let p = C.new_parser(179334)\n' + body + '\n')
    result = subprocess.run([sys.executable, "-m", "tern", str(source)], cwd=ROOT,
                            text=True, capture_output=True, timeout=10)
    assert result.returncode != 0
    assert expected in result.stderr + result.stdout


def reference(w, symbols, targets, reference_probability=None):
    """Independent float64 equations, including a locally frozen STE target."""
    embedding, enc, wq, wk, down, up, residual, dec, head = w
    hs, h = [], np.zeros(enc.shape[0])
    for symbol in symbols:
        h = np.tanh(embedding[symbol] + enc @ h)
        hs.append(h)
    h = np.array(hs)
    q, k = h @ wq.T, h @ wk.T
    prob = np.r_[1., .5 * (1 - (q[1:] * k[:-1]).sum(-1) /
                          ((np.linalg.norm(q[1:], axis=-1) + 1e-6) *
                           (np.linalg.norm(k[:-1], axis=-1) + 1e-6)))]
    starts = np.flatnonzero(prob >= .5)
    owners = np.cumsum(prob >= .5) - 1
    z = h[starts] @ down.T @ up.T
    smooth, state = [], np.zeros(enc.shape[0])
    for at, row in zip(starts, z):
        state = prob[at] * row + (1 - prob[at]) * state
        smooth.append(state)
    confidence = np.ones(len(symbols))
    if reference_probability is not None:
        sign = np.where(prob >= .5, 1., -1.)
        confidence += sign * (prob - reference_probability)
    decoded, state = [], np.zeros(enc.shape[0])
    for i in range(len(symbols)):
        state = np.tanh(smooth[owners[i]] * confidence[i] + residual @ h[i] + dec @ state)
        decoded.append(state)
    logits = np.array(decoded) @ head.T
    selected = np.flatnonzero(np.array(targets) >= 0)
    rows = logits[selected]
    maximum = rows.max(-1)
    nll = (np.log(np.exp(rows - maximum[:, None]).sum(-1)) + maximum -
           rows[np.arange(len(selected)), np.array(targets)[selected]]).mean()
    F, G = len(starts) / len(symbols), prob.mean()
    ratio = 4 / 3 * (3 * F * G + (1 - F) * (1 - G))
    return nll + .03 * ratio, logits, prob


@pytest.mark.parametrize("compiled", [False, True])
def test_numerical_outer_gradient(tmp_path, compiled):
    rng = np.random.default_rng(314)
    names = ["embedding", "enc", "wq", "wk", "down", "up", "residual", "dec", "head"]
    shapes = [(729, 3)] + [(3, 3)] * 7 + [(729, 3)]
    weights = [rng.normal(0, .3, size=s).astype(np.float32) for s in shapes]
    symbols, targets = [6, 9, 8, 4, 2, 5], [9, 8, -1, 2, 5, 6]
    for name, w in zip(names, weights):
        np.save(tmp_path / (name + ".npy"), w)
    np.save(tmp_path / "symbols.npy", np.array(symbols, np.int64))
    np.save(tmp_path / "targets.npy", np.array(targets, np.int64))
    if compiled:
        from tern.compiler import build
        source = ROOT / "examples/tryte_hnet_gradient.tern"
        executable = tmp_path / "gradient"
        build(source.read_text(), str(executable), path=str(source))
        command = [str(executable)]
    else:
        command = [sys.executable, "-m", "tern", "examples/tryte_hnet_gradient.tern"]
    result = subprocess.run([*command, str(tmp_path), str(tmp_path)], cwd=ROOT,
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    double = [w.astype(np.float64) for w in weights]
    _, logits, probability = reference(double, symbols, targets)
    np.testing.assert_allclose(np.load(tmp_path / "logits.npy"), logits, atol=1e-6)
    np.testing.assert_allclose(np.load(tmp_path / "probability.npy"), probability, atol=1e-6)
    assert np.min(np.abs(probability[1:] - .5)) > .02
    for m, w in enumerate(double):
        analytic = np.load(tmp_path / f"g{m}.npy")
        coords = [(0, 0), (1, 1), (2, 2)] if w.shape[0] == 3 else [(symbols[0], 0), (symbols[1], 1)]
        for coord in coords:
            original = w[coord]
            w[coord] = original + 1e-5
            plus = reference(double, symbols, targets, probability)[0]
            w[coord] = original - 1e-5
            minus = reference(double, symbols, targets, probability)[0]
            w[coord] = original
            numerical = (plus - minus) / 2e-5
            assert analytic[coord] == pytest.approx(numerical, rel=.003, abs=2e-6), (names[m], coord)


def test_compiled_skill_transport_exact(tmp_path):
    # Reuse the real calculator + labelled FS plumbing fixture. This checks
    # transport and arbitration, not real filesystem semantics/model routing.
    from test_skill_session_v2 import fixture
    from tfs.native import file_sha256
    from tfs.skill_calls import prepare
    _, calc, bundle = fixture(tmp_path)
    calls = tmp_path / "calls"
    prepare(bundle, file_sha256(bundle / "manifest.json"), calls, max_calls=2, actors=1)
    c = calc.lay
    rows = [[0, 0, 1]]
    for _ in range(2):
        rows.extend([token, 0, 1] for token in (c.CALC, c.own[1], c.ADD, c.own[2], c.EQ))
        rows.append([c.CALC, 3, 0])  # opaque replay while result is pending
        rows.extend([token, 1, 1] for token in (c.own[3], c.DONE))
    rows.append([c.CALC, 0, 1])  # call budget refusal is preserved too
    np.save(tmp_path / "tape.npy", np.array(rows, np.int64))
    control = np.zeros(670, np.int8)
    control[512:] = 1
    np.save(tmp_path / "controls.npy", control)
    result = subprocess.run([sys.executable, "-m", "tern", "examples/tryte_skill_bridge_test.tern",
                             str(bundle), str(calls), str(tmp_path / "tape.npy"), str(tmp_path / "controls.npy")],
                            cwd=ROOT, env=dict(os.environ, TERN_DEVICE="cpu", TERN_NO_GPU="1"),
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS tryte framed exact" in result.stdout
