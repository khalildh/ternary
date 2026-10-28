"""The slim inference-only export of an integer hybrid checkpoint (examples/slim_ckpt.tern, scripts/slim_ckpt.py) on a
tiny two-level checkpoint with a trit E and quantized queries: pack drops the training state and writes E as packed
trits (.t5, read back by tern/storage.py), the other matrices as int8 W8; unpack gives int16 masters with the same
W8 (not the same P), byte-equal scales, gains and run files, and the spec decoder's logits and group scores are the
original's. The compiled program writes the same bytes as the interpreter."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import storage
from tern import target
from ternary.paths import ROOT

SCRIPT = ROOT / "scripts" / "slim_ckpt.py"
CFG = [72, 32, 2, 2, 6, 1, 1, 16, 127, 0, 32, 8]   # V D NL H F KVQ B T CQ DI D0 NG: a two-level head, 8 groups
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]
STATE = (".m", ".ct", ".r2hi", ".r2lo")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from tern import intref_head2 as H2
    run = tmp_path_factory.mktemp("slimrun")
    cfg = IH.Cfg(*CFG)
    rng = np.random.default_rng(7)
    V, D, NL, H, F = CFG[:5]
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    groups = H2.balanced_groups(V, CFG[11], rng.permutation(V))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32), groups=groups)
    # trit E with masters that are not W8 << 8 (low bits in -128..127 round away): unpack's P differs, W8 does not
    par["E"] = (rng.choice([-1, 0, 0, 1], size=(V, D)).astype(np.int64) << 8) + rng.integers(-128, 128, (V, D))
    par["E.e"] = np.asarray(par["E.e"], dtype=np.int64) * 64
    par["grp"] = rng.integers(-32512, 32513, (CFG[11], D))
    par["grp.e"] = par["E.e"][:CFG[11]] * 2
    np.save(run / "cfg.npy", np.array(CFG, dtype=np.int64))
    np.save(run / "groups.npy", groups)
    np.save(run / "qlevels.npy", np.array([4], dtype=np.int64))
    np.save(run / "diffusion.npy", np.array([7, 32, 4], dtype=np.int64))     # a mixed= run's sampler settings
    (run / "tokenizer.json").write_text('{"model": {"type": "BPE", "vocab": {"\\u00e9": 0}}}\n')
    d = run / "step_00042"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", np.asarray(par[n + ".e"]).astype(np.int64))
        for s in STATE:      # training state: dropped
            np.save(d / f"{n}{s}.npy", np.ones(3, np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", np.asarray(par[n]).astype(np.int64))
    np.save(d / "E.tacc.npy", np.ones(5, np.int64))
    (d / "E.tset.txt").write_text("egamma=0.0005\n")
    return d


def slim(*args):
    r = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, cwd=ROOT,
                       timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def packed(ckpt, tmp_path_factory):
    out = tmp_path_factory.mktemp("slim") / "tiny-slim"
    slim("pack", ckpt, out, "--archive", "zst", "--interp")
    return out


def test_pack_layout(ckpt, packed):
    s = packed / "step_00042"
    files = sorted(os.listdir(s))
    assert "E.t5" in files and "E.npy" not in files and not any(x in f for f in files for x in STATE + (".tacc", ".tset"))
    assert sorted(os.listdir(packed)) == ["README.md", "cfg.npy", "diffusion.npy", "groups.npy", "qlevels.npy",
                                          "step_00042", "tokenizer.json"]
    assert (packed.parent / "tiny-slim.tar.zst").exists()
    # E: the forward's W8 as packed trits, readable by tern/storage.py (the interpreter's .t5 reader)
    (codes, scale), = storage.load(str(s / "E.t5")).values()
    assert scale is None and np.array_equal(codes, IH.w8(np.load(ckpt / "E.npy").astype(np.int64)))
    assert os.path.getsize(s / "E.t5") == 4 + 8 + 2 + 2 + 16 + 8 + -(-CFG[0] * CFG[1] // 5)
    for n in ("0.qkv", "1.C", "grp"):
        w = np.load(s / f"{n}.w8.npy")
        assert w.dtype == np.int8 and np.array_equal(w, IH.w8(np.load(ckpt / f"{n}.npy").astype(np.int64)))


def test_compiled_pack_same_bytes(ckpt, packed, tmp_path):
    if not target.METAL:
        pytest.skip("the compiled program needs Apple Silicon")
    out = tmp_path / "c"
    slim("pack", ckpt, out, "--archive", "none")
    for d, _, fs in os.walk(packed):
        for f in fs:
            if f != "README.md":
                p = os.path.join(d, f)
                q = os.path.join(out, os.path.relpath(p, packed))
                assert open(p, "rb").read() == open(q, "rb").read(), p


@pytest.mark.parametrize("src", ["dir", "archive"])
def test_unpack_round_trip(ckpt, packed, tmp_path, src):
    out = tmp_path / "full"
    slim("unpack", packed if src == "dir" else packed.parent / "tiny-slim.tar.zst", out, "--interp")
    u = out / "step_00042"
    slim("verify", ckpt, out, "--interp")
    cfg0, par0 = HD.load_params(str(ckpt))
    cfg1, par1 = HD.load_params(str(u))
    assert not np.array_equal(par0["E"], par1["E"])                 # the masters differ ...
    for n, _, _ in IH.mat_names(cfg0):                              # ... their W8 do not
        assert np.load(u / f"{n}.npy").dtype == np.int16
        assert np.array_equal(IH.w8(par0[n]), IH.w8(par1[n])), n
        assert open(ckpt / f"{n}.e.npy", "rb").read() == open(u / f"{n}.e.npy", "rb").read()
    for n in IH.gain_names(cfg0):
        assert open(ckpt / f"{n}.npy", "rb").read() == open(u / f"{n}.npy", "rb").read()
    for f in ("cfg.npy", "diffusion.npy", "groups.npy", "qlevels.npy", "tokenizer.json"):
        assert open(ckpt.parent / f, "rb").read() == open(out / f, "rb").read(), f
    assert cfg1.qlevels == 4 and np.array_equal(cfg1.groups, cfg0.groups)
    # the spec decoder: the same logits and group scores, position by position
    d0 = HD.Decoder(cfg0, par0, qlevels=cfg0.qlevels)
    d1 = HD.Decoder(cfg1, par1, qlevels=cfg1.qlevels)
    for t in PROMPT:
        l0, l1 = d0.step([t]), d1.step([t])
        assert np.array_equal(l0, l1) and np.array_equal(d0.gl, d1.gl)
    assert len(np.unique(l0)) > 30


def test_verify_catches_a_difference(ckpt, packed, tmp_path):
    out = tmp_path / "full"
    slim("unpack", packed, out, "--interp")
    p = out / "step_00042" / "1.o.npy"
    w = np.load(p)
    w[3, 4] += 256
    np.save(p, w)
    r = subprocess.run([sys.executable, str(SCRIPT), "verify", str(ckpt), str(out), "--interp"], capture_output=True,
                       text=True, cwd=ROOT, timeout=900)
    assert r.returncode != 0 and "1.o: W8 differs" in r.stdout + r.stderr
    shutil.rmtree(out)
