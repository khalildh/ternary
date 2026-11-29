"""Gathered-head buffer reuse must preserve complete updates, including stale
copies, untouched rows, the first CPU trit update and subsequent GPU updates."""
import pytest
from test_hybrid_int import exe, needs_metal  # noqa: F401
import test_hybrid_e_rows as rows


@needs_metal
@pytest.mark.parametrize("clip,elazy", [(1, 0), (0, 0), (1, 1)])
def test_integer_rule(monkeypatch, tmp_path, exe, clip, elazy):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_compiled(tmp_path, exe, "gpu", clip, elazy)


@needs_metal
@pytest.mark.parametrize("device", ["gpu", "gpu-cpustep"])
@pytest.mark.parametrize("clip", [1, 0])
def test_trit_rule(monkeypatch, tmp_path, exe, device, clip):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_trit_compiled(tmp_path, exe, device, clip)


def test_simulated_inplace_gradient(monkeypatch, tmp_path):
    # The kernel simulator also checks races and uninitialized reads.
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_trit_interpreter(tmp_path, "gpu", 1)


@needs_metal
@pytest.mark.parametrize("clip,elazy", [(1, 0), (0, 0), (1, 1)])
def test_portable_integer_rule(monkeypatch, tmp_path, exe, clip, elazy):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_compiled(tmp_path, exe, "cpu", clip, elazy)


@needs_metal
@pytest.mark.parametrize("clip", [1, 0])
def test_portable_trit_rule(monkeypatch, tmp_path, exe, clip):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_trit_compiled(tmp_path, exe, "cpu", clip)


def test_portable_interpreter(monkeypatch, tmp_path):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_trit_interpreter(tmp_path, "cpu", 1)


@needs_metal
def test_scaled_int32_update(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    source = (ROOT / "tests/trit_update_scaled32.tern").read_text()
    expected = ("scaled int32 update exact\n", 0)
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected


@needs_metal
def test_chunked_momentum_boundaries(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    source = (ROOT / "tests/int_params_low_memory.tern").read_text()
    monkeypatch.delenv("TERN_H2_LOW_MEMORY", raising=False)
    expected = interpret(source)
    assert expected[1] == 0
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected


@needs_metal
def test_loaded_momentum(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    monkeypatch.setenv("TERN_GC_STRESS", "1")
    source = (ROOT / "tests/hybrid_loaded_momentum.tern").read_text()
    expected = ("loaded momentum matches resumed state\n", 0)
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected


@needs_metal
def test_indexed_int32_update(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    monkeypatch.setenv("TERN_GC_STRESS", "1")
    source = (ROOT / "tests/trit_update_indexed32.tern").read_text()
    expected = ("indexed int32 update exact\n", 0)
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected


@needs_metal
@pytest.mark.parametrize("clip", [0, 1])
def test_compact_gradient_updates(monkeypatch, tmp_path, exe, clip):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    monkeypatch.setenv("TERN_H2_COMPACT_GRAD", "1")
    rows.test_trit_compiled(tmp_path, exe, "cpu", clip)


def test_compact_gradient_interpreter(monkeypatch, tmp_path):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    monkeypatch.setenv("TERN_H2_COMPACT_GRAD", "1")
    rows.test_trit_interpreter(tmp_path, "cpu", 1)


@needs_metal
def test_compact_gradient_all_masked(monkeypatch, tmp_path, exe):
    import numpy as np
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    monkeypatch.setenv("TERN_H2_COMPACT_GRAD", "1")
    make = rows.make_dir
    def masked(*args, **kwargs):
        d = make(*args, **kwargs)
        target = np.load(d / "tgt.npy")
        np.save(d / "tgt.npy", np.full_like(target, -1))
        return d
    monkeypatch.setattr(rows, "make_dir", masked)
    rows.test_trit_compiled(tmp_path, exe, "cpu", 1)


@needs_metal
def test_bounded_backward_partial_blocks(monkeypatch, tmp_path, exe):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    monkeypatch.setenv("TERN_H2_COMPACT_GRAD", "1")
    make = rows.make_dir
    def partial(*args, **kwargs):
        kwargs["cfg"] = [72, 48, 2, 2, 7, 1, 1, 19, 127, 0, 48, 24]
        return make(*args, **kwargs)
    monkeypatch.setattr(rows, "make_dir", partial)
    rows.test_trit_compiled(tmp_path, exe, "cpu", 1)


@needs_metal
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("vocab", [72, 576])
@pytest.mark.parametrize("elr", ["0", "0.0001"])
def test_streamed_trit_checkpoint_resume(monkeypatch, tmp_path, exe, paged, vocab, elr):
    import shutil
    import numpy as np
    from test_hybrid_int import run
    from test_hybrid_trit_e import ARGS
    d = rows.make_dir(tmp_path / "initial", seed=3, cfg=[vocab, 32, 2, 2, 6, 1, 1, 19, 127, 0, 32, 24])
    cpu = {"TERN_DEVICE": "cpu"}
    run(rows.CAP + [str(exe), "steps", str(d), "2", "10", "2", "0", "8589935", *ARGS], cpu)
    ck = d / "tern"
    shutil.copy(d / "cfg.npy", ck / "cfg.npy")
    # The trit optimizer leaves this unused SRM state unchanged, even if nonzero.
    momentum = np.load(ck / "E.m.npy")
    momentum.flat[0], momentum.flat[-1] = -1234, 5678
    np.save(ck / "E.m.npy", momentum)
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(5)
    rng.integers(0, vocab, 1200).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, vocab, 400).astype(np.uint16).tofile(data / "valid.bin")
    opts = [f"from={ck}", "from_opt=1", "etrit=1", "head=two", f"data={data}",
            "batch=2", "seq=20", "tokens=120", "ckpt_every=1", "eval_tokens=40", f"elr={elr}"]
    baseline, streamed = tmp_path / "baseline", tmp_path / "streamed"
    run(rows.CAP + [str(exe), "train", str(baseline), *opts], cpu)
    low = {**cpu, "TERN_H2_LOW_MEMORY": "1", "TERN_H2_COMPACT_GRAD": "1", "TERN_H2_STREAM_E": "1"}
    if paged: low["TERN_H2_PAGED"] = "1"
    out = run(rows.CAP + [str(exe), "train", str(streamed), *opts, "stop=1"], low)
    assert "streamed checkpoint storage" in out
    out = run(rows.CAP + [str(exe), "train", str(streamed), *opts], low)
    assert "resumed" in out and "streamed checkpoint storage" in out
    if paged and vocab == 576:
        import re
        assert max(map(int, re.findall(r"embedding gradient: (\d+)", out))) > 256
    for step in ("step_00001", "step_00002", "step_00003"):
        files = sorted((baseline / step).iterdir())
        assert files
        for f in files:
            assert f.read_bytes() == (streamed / step / f.name).read_bytes(), (step, f.name)
    np.testing.assert_array_equal(np.load(streamed / "step_00003/E.m.npy"), momentum)


@needs_metal
def test_deferred_checkpoint_copies(tmp_path, exe):
    import shutil
    from pathlib import Path
    import numpy as np
    from test_hybrid_int import run
    from test_hybrid_trit_e import ARGS
    d = rows.make_dir(tmp_path / "initial", seed=3, cfg=[72, 32, 2, 2, 6, 1, 1, 19, 127, 0, 32, 24])
    cpu = {"TERN_DEVICE": "cpu"}
    run(rows.CAP + [str(exe), "steps", str(d), "2", "10", "2", "0", "8589935", *ARGS], cpu)
    ck = d / "tern"
    shutil.copy(d / "cfg.npy", ck / "cfg.npy")
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(5)
    for name in ("train", "valid"):
        rng.integers(0, 72, 400).astype(np.uint16).tofile(data / (name + ".bin"))
    opts = [f"from={ck}", "from_opt=1", "etrit=1", "head=two", f"data={data}",
            "batch=1", "seq=20", "tokens=20", "ckpt_every=1", "eval_tokens=20", "resume_dir=0"]
    env = {**cpu, "TERN_H2_LOW_MEMORY": "1", "TERN_H2_COMPACT_GRAD": "1",
           "TERN_H2_STREAM_E": "1", "TERN_H2_PAGED": "1"}
    baseline, deferred = tmp_path / "baseline", tmp_path / "deferred"
    run(rows.CAP + [str(exe), "train", str(baseline), *opts], env)
    run(rows.CAP + [str(exe), "train", str(deferred), *opts], {**env, "TERN_H2_DEFER_COPY": "1"})
    markers = list(deferred.rglob("*.tern-copy"))
    assert markers
    for marker in markers:
        target = Path(str(marker)[:-len(".tern-copy")])
        assert not target.exists()
        shutil.copyfile(marker.read_text(), target)
        marker.unlink()
    for original in (baseline / "step_00001").iterdir():
        assert original.read_bytes() == (deferred / "step_00001" / original.name).read_bytes(), original.name


@needs_metal
def test_streamed_trit_codec(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    monkeypatch.setenv("TERN_GC_STRESS", "1")
    trainer = (ROOT / "examples/hybrid_int_train.tern").read_text()
    helpers = trainer[trainer.index("fn i16_matrix_header("):trainer.index("let FROZEN =")]
    src = '''import hybrid_int_model as HM
fn fdiv(a, b) { return HM.fdiv(a, b) }
''' + helpers + '''
let W = zeros("int8", [257, 257])
for i in 0..257 { assign(W[i], i % 3) }
let path = "''' + str(tmp_path / "stream.npy") + '''"
save_streamed_trit(W, path)
assert(load_streamed_trit(path, 257, 257) == W, "streamed chunk roundtrip")
save_tensor(path + ".ref.npy", cast(shl(cast(W, "int64"), 8), "int16"))
let a = read_bytes(path)
let b = read_bytes(path + ".ref.npy")
assert(len(a) == len(b), "serialized size")
for i in 0..len(a) { assert(a[i] == b[i], "serialized byte") }
print("streamed trit codec exact")
'''
    assert interpret(src) == ("streamed trit codec exact\n", 0)
    assert compiled(src, tmp_path) == ("streamed trit codec exact\n", 0)
    # Never silently round a non-ternary master while dropping its int16 copy.
    invalid = src + '''
let bytes = read_bytes(path)
bytes[len(i16_matrix_header(257, 257))] = 1
write_bytes(path, bytes)
let bad = load_streamed_trit(path, 257, 257)
'''
    for result in (interpret(invalid), compiled(invalid, tmp_path)):
        assert result[1] != 0 and "streamed master must already be ternary" in result[0]
