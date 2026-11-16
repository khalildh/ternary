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


def test_aligned_byte_and_legacy_data(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from tern.compiler import build
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(["caf\u00e9 19", "x = 41\n"], trainers.BpeTrainer(
        vocab_size=280, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<|endoftext|>"]))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    docs = [tokenizer.encode("caf\u00e9 19").ids, tokenizer.encode("x = 41\n").ids]
    ids = np.array([0, *docs[0], 0, *docs[1], 0], dtype="<u4")
    ids.tofile(tmp_path / "train.bin")
    mask = np.ones(len(ids), np.uint8)
    # Corpus BOS can be marked supervised; conditioning must still exclude
    # every symbol in its expanded frame, matching baseline token likelihood.
    mask[2] = 0
    mask.tofile(tmp_path / "train.mask.bin")
    (tmp_path / "meta.json").write_text('{"dtype":"uint32"}')
    source = ROOT / "examples/tryte_hnet_data.tern"
    executable = tmp_path / "prepare"
    build(source.read_text(), str(executable), path=str(source))
    for mode in ("bytes", "legacy"):
        out = tmp_path / mode
        result = subprocess.run([str(executable), mode, str(tmp_path / "tokenizer.json"),
                                 str(tmp_path / "train.bin"), str(tmp_path / "train.mask.bin"),
                                 str(out), str(len(ids))], cwd=ROOT,
                                env=dict(os.environ, TERN_DEVICE="cpu", TERN_NO_GPU="1"),
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        symbols = np.load(out / "symbols.npy")
        labels = np.load(out / "labels.npy")
        offsets = np.load(out / "legacy_offsets.npy")
        documents = np.load(out / "documents.npy")
        np.testing.assert_array_equal(np.load(out / "legacy_ids.npy"), ids[:-1])
        assert documents.shape == (2, 6)
        for i in range(len(ids) - 1):
            section = slice(offsets[i], offsets[i + 1])
            if mask[i] and ids[i] != 0:
                np.testing.assert_array_equal(labels[section], symbols[section])
            else:
                assert (labels[section] == -1).all()
            if mode == "legacy" or ids[i] == 0:
                frame = symbols[section]
                assert len(frame) == 5 and frame[-1] == 258
                assert sum((int(frame[j + 1]) - 259) * 256 ** j for j in range(3)) == ids[i]
        if mode == "bytes":
            for d, text in enumerate(["caf\u00e9 19", "x = 41\n"]):
                begin, end = documents[d, 2:4]
                # Document BOS frame is not language data; remaining symbols
                # reproduce UTF8 exactly, including multi-byte characters.
                assert bytes(symbols[begin + 5:end].tolist()) == text.encode()
                assert documents[d, 4] == len(text.encode())


def test_adaptation_and_matched_baseline_windows(tmp_path):
    """Small identity trunk is only an end-to-end driver/denominator test."""
    from tern.compiler import build
    from tern.intref_hybrid import Cfg, mat_names, gain_names
    base, data = tmp_path / "base", tmp_path / "data"
    base.mkdir()
    data.mkdir()
    cfg = Cfg(729, 8, 1, 1, 4, 4, 1, 8)
    np.save(base / "cfg.npy", cfg.vec())
    for name, rows, cols in mat_names(cfg):
        np.save(base / (name + ".npy"), np.zeros((rows, cols), np.int16))
        np.save(base / (name + ".e.npy"), np.ones(rows, np.int64))
    for name in gain_names(cfg):
        np.save(base / (name + ".npy"), np.full(8, 65536, np.int64))
    symbols = np.array([257, 259, 259, 259, 258, 97, 98, 99, 100] * 2, np.int16)
    labels = symbols.copy()
    labels[:5] = labels[9:14] = -1
    flags = np.array([0] * 5 + [1] * 4, np.int8)
    controls = np.zeros(729, np.int8)
    controls[0] = 1
    arrays = dict(symbols=symbols, labels=labels, byte_flags=np.tile(flags, 2),
                  legacy_ids=np.array([0, 100, 101, 0, 102, 103], np.int32),
                  legacy_mask=np.array([0, 1, 1] * 2, np.int8),
                  legacy_offsets=np.array([0, 5, 7, 9, 14, 16, 18], np.int64),
                  documents=np.array([[0, 3, 0, 9, 4, 4], [3, 6, 9, 18, 4, 4]], np.int64), controls=controls)
    for name, value in arrays.items():
        np.save(data / (name + ".npy"), value)
    binaries = {}
    for name in ("adapt", "baseline", "score", "generate", "scale_test", "baseline_event"):
        source = ROOT / f"examples/tryte_hnet_{name}.tern"
        binary = tmp_path / name
        build(source.read_text(), str(binary), path=str(source))
        binaries[name] = binary
    env = dict(os.environ, TERN_NO_GPU="1", TERN_DEVICE="cpu")
    def invoke(name, *arguments):
        result = subprocess.run([str(binaries[name]), *map(str, arguments)], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    trained, evaluated, reference_out = (tmp_path / n for n in ("trained", "evaluated", "reference"))
    invoke("adapt", base, data, trained, "-", 2, 16, .001, 0)
    invoke("adapt", base, data, evaluated, trained, -2, 16, .001, 0)
    invoke("baseline", base, data, reference_out, 2, 16, 0)
    baseline_events = tmp_path / "baseline_events"
    invoke("baseline_event", base, data, baseline_events, 2, 0)
    np.testing.assert_array_equal(np.load(baseline_events / "cases.npy")[:, 3], [100, 102])
    scored = tmp_path / "scored"
    invoke("score", base, data, scored, trained, 2, 16, 0)
    hnet = np.load(evaluated / "documents.npy")
    score = np.load(scored / "documents.npy")
    np.testing.assert_allclose(score[:, :7], hnet[:, :7], atol=1e-6)
    np.testing.assert_array_equal(score[:, 8:10], hnet[:, 8:10])
    baseline = np.load(reference_out / "documents.npy")
    np.testing.assert_array_equal(hnet[:, :3], baseline[:, :3])
    np.testing.assert_array_equal(hnet[:, 4], [4, 4])
    np.testing.assert_array_equal(hnet[:, 4], baseline[:, 4])
    np.testing.assert_allclose(baseline[:, 5], 2 * np.log(729), atol=5e-4)
    for path in base.glob("*.npy"):
        if path.stem not in {"cfg", *gain_names(cfg)} and not path.stem.endswith(".e"):
            assert not np.load(path).any(), "frozen source checkpoint changed"
    graph = tmp_path / "graph"
    graph.mkdir()
    framed = np.array([257, 259, 259, 259, 258, 256, 356, 259, 259, 258], np.int16)
    for name, value in dict(symbols=np.tile(framed, 2),
                            labels=np.tile(np.array([-1] * 5 + framed[5:].tolist(), np.int16), 2),
                            documents=np.array([[0, 2, 0, 10, 0, 0], [2, 4, 10, 20, 0, 0]], np.int64),
                            controls=controls).items():
        np.save(graph / (name + ".npy"), value)
    proposed = tmp_path / "proposed"
    invoke("generate", base, graph, proposed, trained, 2, 5, 0)
    np.testing.assert_array_equal(np.load(proposed / "expected.npy"), np.tile(framed[5:], (2, 1)))
    assert np.load(proposed / "generated.npy").shape == (2, 5)
    scaled = tmp_path / "scaled"
    scaled.mkdir()
    invoke("scale_test", base, scaled)
    interpreted = tmp_path / "scaled_interpreted"
    interpreted.mkdir()
    result = subprocess.run([sys.executable, "-m", "tern", "examples/tryte_hnet_scale_test.tern",
                             str(base), str(interpreted)], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS signed retry/direct final-scale all9 families" in result.stdout
    for i in range(9):
        x, y = (np.load(folder / f"gradient_{i}.npy") for folder in (scaled, interpreted))
        assert np.isfinite(x).all() and np.isfinite(y).all()
        np.testing.assert_allclose(x, y, atol=1e-3, rtol=1e-4)
