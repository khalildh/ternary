"""Vocabularies above 2^15, up to 3^11 = 177,147 tokens (docs/integer_hybrid.md "Two-level head",
docs/next_pretraining.md "The output head for 3^11 tokens"): trit11 and uint32 token files (a data dir's meta.json
"dtype"; ternary/corpus.py, tern/std/tokfile.tern), the two-level trainer at V = 3^11 as 243 groups of 729 (tiny D) bit for bit its spec, and a
synthetic 3^11 corpus whose ids pass 65535 end to end: train (CPU and GPU the same numbers), eval, the decoder
(hybrid_int_gen: the full distribution, greedy and sampled tokens against the spec), modelbench (the two-level
log-probabilities against the spec's loss)."""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_head2 as H2
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import target
from tern.compiler import build
from ternary import corpus as C
from ternary.paths import ROOT

from test_head2_train import make_dir, reference
from test_hybrid_int import PROG, check_state, exe, lines_of, run  # noqa: F401

needs_metal = pytest.mark.skipif(not target.METAL, reason="needs clang and Metal on Apple Silicon")
V = 3 ** 11
CFG = [V, 16, 1, 2, 4, 1, 2, 16, 127, 0, 16, 243]   # 243 groups of 729
TOKFILE = """
import tokfile
for p in args() { print(tokfile.width(p), tokfile.count(p), tokfile.load(p, 1, 3)) }
"""


def test_token_files(tmp_path):
    """uint16 by default, trit11 / uint32 with the dtype marker: written and read back by the Python side and by
    tern."""
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    C.set_dtype(a, "uint16")
    C.set_dtype(b, "uint32")
    C.set_dtype(c, "trit11")
    assert not (a / "meta.json").exists() and json.loads((b / "meta.json").read_text()) == {"dtype": "uint32"}
    C.write_tokens(a / "train.bin", [0, 65535, 7, 9])
    C.write_tokens(b / "train.bin", [0, V - 1, 65536, 9])
    C.write_tokens(b / "train.bin", [123456], append=True)
    with pytest.raises(ValueError):
        C.write_tokens(a / "valid.bin", [65536])
    assert C.read_tokens(a / "train.bin").dtype == np.uint16 and os.path.getsize(b / "train.bin") == 20
    assert C.read_tokens(b / "train.bin").tolist() == [0, V - 1, 65536, 9, 123456]
    assert C.dtype_for_vocab(65536) == "uint16" and C.dtype_for_vocab(V) == "trit11"
    assert C.dtype_for_vocab(V + 1) == "uint32"
    C.write_tokens(c / "train.bin", [0, V - 1, 65536])          # a partial block, then an append completing it
    C.write_tokens(c / "train.bin", [9, 123456, 42], append=True)
    with pytest.raises(ValueError):
        C.write_tokens(c / "valid.bin", [V])
    assert os.path.getsize(c / "train.bin") == 11 + 3 and C.read_tokens(c / "train.bin").tolist() == \
        [0, V - 1, 65536, 9, 123456, 42]
    (b / "meta.json").write_text(json.dumps({"source": "x", "dtype": "uint32"}))
    C.set_dtype(b, "uint32")
    assert json.loads((b / "meta.json").read_text()) == {"source": "x", "dtype": "uint32"}
    src = tmp_path / "tf.tern"
    src.write_text(TOKFILE)
    args = [str(a / "train.bin"), str(b / "train.bin"), str(c / "train.bin")]
    want = ("2 4 <ints [65535, 7, 9] len 3>\n4 5 <ints [177146, 65536, 9] len 3>\n"
            "11 6 <ints [177146, 65536, 9] len 3>\n")
    r = subprocess.run([sys.executable, "-m", "tern", str(src), *args], capture_output=True, text=True, cwd=ROOT)
    assert r.stdout == want, r.stderr
    if target.RUNS_COMPILED:
        build(TOKFILE, str(tmp_path / "tf"), str(src))
        assert subprocess.run([str(tmp_path / "tf"), *args], capture_output=True, text=True).stdout == want


def test_spec_bounds():
    """The spec's Cfg: a flat head up to 2^17 tokens, a two-level one up to 2^20 (3^11 here)."""
    IH.Cfg(1 << 17, 16, 1, 2, 4, 1, 1, 8)
    IH.Cfg(*CFG)
    with pytest.raises(AssertionError):
        IH.Cfg((1 << 17) + 1, 16, 1, 2, 4, 1, 1, 8)


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_steps_match_reference(tmp_path, exe, device):
    """Two steps of the two-level trainer at V = 3^11 (ids above 65535 in the batches, masked targets): bit for bit
    the spec, compiled on the CPU and on the GPU."""
    d = make_dir(tmp_path / "m", cfg=CFG, seed=7, masked=True)
    assert np.load(d / "tok.npy").max() > 65535
    lines, state = reference(d, 2, 10, 2)
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "2", "10", "2"]
    out = run(cmd, {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_flat_head_at_2_17(tmp_path, exe, device):
    """The flat head at its new bound V = 2^17 (the dX GEMM's int32 sums of 127^2 V terms): bit for bit the spec."""
    import test_hybrid_int as HI
    d = HI.make_dir(tmp_path / "f", cfg=[1 << 17, 16, 1, 2, 4, 1, 2, 16], seed=8)
    lines, state = HI.reference(d, 2, 10, 2)
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "2", "10", "2"]
    assert lines_of(run(cmd, {"TERN_DEVICE": device})) == lines
    check_state(state, d / "tern")


@pytest.fixture(scope="module")
def gen_exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin")
    for name in ("hybrid_int_gen", "modelbench_hybrid"):
        prog = ROOT / "examples" / f"{name}.tern"
        build(prog.read_text(), str(out / name), str(prog))
    return out


@needs_metal
@pytest.mark.parametrize("fmt", ["trit11", "uint32"])
def test_corpus_train_eval_decode_bench(tmp_path, exe, gen_exe, fmt):
    data = tmp_path / "data"
    rng = np.random.default_rng(11)
    C.set_dtype(data, fmt)
    C.write_tokens(data / "train.bin", (rng.zipf(1.3, 30000) * 7919) % V)
    C.write_tokens(data / "valid.bin", (rng.zipf(1.3, 3000) * 7919) % V)
    assert np.asarray(C.read_tokens(data / "train.bin")).max() > 65535
    gf = tmp_path / "groups.npy"
    np.save(gf, H2.balanced_groups(V, 243, rng.permutation(V)))
    opts = [f"vocab={V}", "dim=16", "layers=1", "heads=2", "ffn_dk=4", "batch=2", "seq=32", "tokens=640",
            "eval_tokens=128", f"data={data}", "head=two", f"groups={gf}", "ckpt_every=10"]
    cap = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "train"]
    logs = {}
    for dev in ("cpu", "gpu"):
        r = tmp_path / f"run_{dev}"
        run(cap + [str(r)] + opts, {"TERN_DEVICE": dev})
        logs[dev] = [ln.split()[:4] for ln in (r / "log.txt").read_text().splitlines()]
    assert logs["cpu"] == logs["gpu"]
    ck = tmp_path / "run_gpu" / "step_00010"
    val = [ln for ln in logs["gpu"] if ln[:2] == ["val", "10"]][0][3]
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "ev" + "al", str(ck), f"data={data}",
               "eval_tokens=128"], {"TERN_DEVICE": "gpu"})
    assert float(out.split()[-1]) == float(val)
    # the decoder: a prompt of ids above 65535, its full distribution and tokens against the spec
    cfg, par = HD.load_params(str(ck))
    groups = HD.load_groups(str(ck))
    prompt = [0, 70001, 123456, V - 1, 5]
    dec = HD.Decoder(cfg, par, rows=1)
    for t in prompt:
        lg = dec.step([t])
    want = H2.full_dist(dec.gl, lg, groups)[0]
    gen = gen_exe / "hybrid_int_gen"
    for dev in ("cpu", "gpu"):
        pre = tmp_path / f"dist_{dev}"
        run([str(gen), str(ck), "ids=" + ",".join(map(str, prompt)), f"dist={pre}"], {"TERN_DEVICE": dev})
        assert np.array_equal(np.load(f"{pre}.npy")[0], want)
        for temp, k, seed in (("1.0", 0, 3), ("0", 0, 0)):
            ref = HD.generate(HD.Decoder(cfg, par, rows=1), [prompt], 8, HD.q16(temp), k, seed, groups=groups)
            out = run([str(gen), str(ck), "ids=" + ",".join(map(str, prompt)), "n=8", f"temp={temp}", f"topk={k}",
                       f"seed={seed}", "out=ids", "stop=-1"], {"TERN_DEVICE": dev})
            got = [[int(x) for x in ln.split()[1].split(",")] for ln in out.splitlines() if ln.startswith("[")]
            assert got == ref, (dev, temp)
    # modelbench: the lm loss over windows of the uint32 valid.bin is the spec's two-level loss
    res = tmp_path / "bench.jsonl"
    run([str(gen_exe / "modelbench_hybrid"), str(ck), "--data", str(data / "valid.bin"), "--tokenizer", "none",
         "--seqs", "2", "--len", "16", "--only", "lm,consistency", "--out", str(res)], {"TERN_DEVICE": "cpu"})
    rec = json.loads(res.read_text().splitlines()[-1])
    w = C.read_tokens(data / "valid.bin")[:34].astype(np.int64).reshape(2, 17)
    nll = []
    for row in w:
        f = IH.Trainer(IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 16, cfg.CQ, D0=cfg.D0, NG=cfg.NG), par,
                       groups=groups).forward(row[:-1], row[1:])
        nll.append(f["loss"].mean() / 65536)
    got = rec["series"]["lm.nll"]
    assert len(got) == 2 and np.allclose(got, nll, rtol=1e-5), (got, nll)
    assert rec["metrics"]["consistency.decoder_max_abs_diff"] < 1e-5
    assert math.isfinite(rec["metrics"]["lm.nll"])
