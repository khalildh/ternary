"""The diffusion mode drafting for the AR mode in the integer hybrid's decoder (docs/diffusion.md "Generation on
next6"; examples/hybrid_int_decode.tern speculate / remask, examples/hybrid_int_gen.tern spec=1 / remask=R):

- self-speculative decoding is exact: its tokens are the AR decoder's (hybrid_int_gen without diffusion=), greedy and
  sampled (the same integer sampler and PRNG counter), with stop ids, the context's end, blocks of 1..k and the
  two-level head; with an oracle's drafts (the AR output with tokens changed: Dec.set_oracle) the acceptance and the
  rollback after a mismatch run too, and the acceptance counts are the expected ones;
- remasking runs and counts its passes;
- the MASK id: a run's diffusion.npy (written by hybrid_int_train mixed=) is the decoder's default, and another
  mask_id= stops with an error, in the decoder and in the trainer.

The models: the tiny mixed=2 checkpoints of tests/test_hybrid_diffusion_decode.py (MASK id 8); the tensor code in the
interpreter and the gpu kernels' simulation; compiled on the CPU and Metal on Apple Silicon (`exe` skips elsewhere)."""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

from test_hybrid_diffusion_decode import CFG, MASK, PROMPT, train_mixed, train_mixed2

PROG = ROOT / "examples" / "hybrid_int_gen.tern"
TRAIN = ROOT / "examples" / "hybrid_int_train.tern"
INTERP = [sys.executable, "-m", "tern", str(PROG)]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return train_mixed(tmp_path_factory.mktemp("spec1"), CFG)


@pytest.fixture(scope="module")
def ckpt2(tmp_path_factory):
    return train_mixed2(tmp_path_factory.mktemp("spec2"))


def run(cmd, env=None, t=900, ok=True):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    if ok:
        assert r.returncode == 0, r.stderr[-3000:]
    return r


def gen(cmd, ckpt, prompt, extra, dev="cpu"):
    """(row 0's ids, the metrics fields) of one hybrid_int_gen run"""
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, prompt)), "out=ids", f"mask_id={MASK}", *extra],
              env={"TERN_DEVICE": dev}).stdout
    row = [ln for ln in out.splitlines() if ln.startswith("[0] ")][0]
    ids = [int(x) for x in row[4:].split(",") if x]
    met = [ln for ln in out.splitlines() if ln.startswith("metrics ")][0]
    return ids, dict(f.split("=", 1) for f in met.split()[1:])


# (prompt, n, temp, topk, seed, k, dsteps, stop, tmax)
CASES = [(PROMPT, 9, "0", 0, 0, 4, 2, -1, 16), (PROMPT, 9, "1.5", 9, 3, 4, 1, -1, 16),
         ([0], 14, "4.0", 0, 5, 3, 3, -1, 16), (PROMPT, 30, "1.5", 0, 2, 4, 2, -1, 12),
         ([0, 5], 9, "0", 0, 0, 1, 1, -1, 16), (PROMPT, 9, "1.5", 5, 1, 8, 2, -1, 16)]


def opts(case):
    _, n, temp, topk, seed, k, S, stop, tmax = case
    return [f"n={n}", f"temp={temp}", f"topk={topk}", f"seed={seed}", f"stop={stop}", f"tmax={tmax}"], \
        [f"dblock={k}", f"dsteps={S}"]


def check(cmd, ck, case, dev="cpu", oracle=True):
    """spec=1's tokens == the AR decoder's; with an oracle (the AR tokens, every 3rd from the 2nd changed) as well, its
    rounds accepting what they should"""
    base, sp = opts(case)
    want, _ = gen(cmd, ck, case[0], base, dev)
    got, m = gen(cmd, ck, case[0], base + sp + ["spec=1"], dev)
    assert got == want, case
    k = case[5]
    assert sum(map(int, m["acc"].split(","))) == int(m["rounds"]) and len(m["acc"].split(",")) == k
    assert int(m["passes"]) <= int(m["rounds"]) * (case[6] + 1)
    if not oracle or k == 1:
        return want
    full = list(case[0]) + want
    bad = [t if i < len(case[0]) or (i - len(case[0])) % 3 != 1 else (t + 1) % 70 for i, t in enumerate(full)]
    for orc in (full, bad):
        got, m = gen(cmd, ck, case[0], base + sp + ["spec=1", "oracle=" + ",".join(map(str, orc))], dev)
        assert got == want, (case, orc is bad)
        acc = list(map(int, m["acc"].split(",")))
        rounds = int(m["rounds"])
        if orc is full:
            # every draft accepted: rounds of k tokens (but at the ends)
            assert rounds <= -(-len(want) // k) + 1
            if len(want) >= 2 * k:
                assert acc[k - 1] >= 1
        elif k >= 4 and len(want) >= 2 * k:
            # a changed token in every 3 positions: some drafts accepted, never a whole block's
            assert acc[0] < rounds and acc[k - 1] == 0
    return want


def test_speculative_is_ar_interpreter(ckpt):
    """the tensor code: speculative == AR, greedy and sampled, blocks of 1, 3, 4 and 8, the context's end (n past
    tmax), a one-token prompt; with the oracle's drafts the accepted runs and the rollbacks"""
    for case in CASES:
        check(INTERP, ckpt, case)


def test_speculative_stop(ckpt):
    """a stop id ends it where the AR decoder ends (inside an accepted run of the oracle)"""
    base, sp = opts(CASES[1])
    ar, _ = gen(INTERP, ckpt, PROMPT, base)
    sid = ar[4]
    case = CASES[1][:7] + (sid, 16)
    want = check(INTERP, ckpt, case)
    assert want == ar[:ar.index(sid)]


def test_speculative_two_level(ckpt2):
    """the two-level head (sample2 / the certified greedy2 on the causal rows)"""
    for case in CASES[:3]:
        check(INTERP, ckpt2, case)


def test_speculative_gpu_simulated(ckpt, ckpt2):
    """the gpu kernels' simulation: the causal rows by the batched prefill's kernels (pf_rows bd 0) == the AR decoder's
    matrix-vector steps"""
    check(INTERP, ckpt, CASES[0], "gpu")
    check(INTERP, ckpt2, CASES[1], "gpu", oracle=False)


def test_remask(ckpt):
    """remask=R: R rounds at most; a threshold nothing falls below re-masks nothing (passes: d + 1 per block), one
    everything falls below re-masks every round; n tokens either way"""
    base, sp = opts(CASES[1])
    got, m = gen(INTERP, ckpt, PROMPT, base + sp + ["remask=2", "rthr=1000"])
    assert len(got) == 9 and m["rem"] == "0" and int(m["passes"]) == int(m["rounds"]) * 2
    got, m = gen(INTERP, ckpt, PROMPT, base + sp + ["remask=2", "rthr=0", "rsteps=1"])
    assert len(got) == 9 and int(m["rem"]) > 0 and int(m["passes"]) <= int(m["rounds"]) * 6
    assert MASK not in got


def test_judge(ckpt):
    """judge=1: the AR mode's mean NLL of the new tokens (== score= over prompt + tokens) and the 4-gram repetition"""
    base, _ = opts(CASES[1])
    ids, m = gen(INTERP, ckpt, PROMPT, base + ["judge=1"])
    with tempfile.TemporaryDirectory() as td:
        run([*INTERP, str(ckpt), "ids=" + ",".join(map(str, PROMPT + ids)), f"score={td}/s"], env={"TERN_DEVICE": "cpu"})
        lp = np.load(f"{td}/s.npy")
    assert abs(float(m["nll"]) + lp[len(PROMPT) - 1:].mean()) < 1e-9
    grams = [tuple(ids[i - 3:i + 1]) for i in range(3, len(ids))]
    assert float(m["rep4"]) == sum(g in grams[:i] for i, g in enumerate(grams)) / len(grams)


def test_mask_id_from_the_run(tmp_path, ckpt):
    """RUN/diffusion.npy: the decoder's default mask_id, another one an error; a run without it takes mask_id="""
    run_dir = tmp_path / "r"
    run_dir.mkdir()
    for f in ckpt.parent.iterdir():
        if f.is_file():
            (run_dir / f.name).write_bytes(f.read_bytes())
    ck = run_dir / ckpt.name
    ck.mkdir()
    for f in ckpt.iterdir():
        (ck / f.name).write_bytes(f.read_bytes())
    args = ["ids=" + ",".join(map(str, PROMPT)), "n=6", "out=ids", "temp=0", "stop=-1", "diffusion=1", "dblock=4"]
    env = {"TERN_DEVICE": "cpu"}
    ids = lambda out: [ln for ln in out.splitlines() if ln.startswith("[0] ")]  # noqa: E731
    want = ids(run([*INTERP, str(ckpt), *args, f"mask_id={MASK}"], env).stdout)
    seven = run([*INTERP, str(ckpt), *args], env).stdout
    assert "no diffusion.npy" in seven and "mask id 7 assumed" in seven
    np.save(run_dir / "diffusion.npy", np.array([MASK, 4, 8, 2], np.int64))
    assert ids(run([*INTERP, str(ck), *args], env).stdout) == want
    assert ids(run([*INTERP, str(ck), *args, f"mask_id={MASK}"], env).stdout) == want
    r = run([*INTERP, str(ck), *args, "mask_id=7"], env, ok=False)
    assert r.returncode != 0 and "trained with mask id 8" in r.stderr + r.stdout
    r = run([*INTERP, str(ck), "ids=0,5", "n=3", "spec=1", "dblock=4", "mask_id=7"], env, ok=False)
    assert r.returncode != 0 and "trained with mask id 8" in r.stderr + r.stdout


def test_trainer_keeps_diffusion_settings(tmp_path):
    """hybrid_int_train mixed=: RUN/diffusion.npy = [mask_id, dblock, dlen, mixed]; a resume without mask_id= keeps the
    run's (the same log as with it), with another mask_id= it stops; a session without mixed= leaves the file"""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(5)
    rng.integers(0, 70, 4000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 1000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=1", "heads=2", "ffn_dk=6", "batch=2", "seq=16", "tokens=192",
            "ckpt_every=4", "eval_tokens=32", f"data={data}", "mixed=2", "dlen=8", "dblock=4"]
    env = {"TERN_DEVICE": "cpu"}
    cmd = [sys.executable, "-m", "tern", str(TRAIN), "train"]
    a = tmp_path / "a"
    run(cmd + [str(a)] + opts + ["mask_id=9", "stop=4"], env, t=1800)
    assert np.load(a / "diffusion.npy").tolist() == [9, 4, 8, 2]
    r = run(cmd + [str(a)] + opts + ["mask_id=7"], env, t=1800, ok=False)
    assert r.returncode != 0 and "trained with mask id 9" in r.stderr + r.stdout
    out = run(cmd + [str(a)] + opts, env, t=1800).stdout
    assert "resumed" in out and "mask id 9" in out
    assert np.load(a / "diffusion.npy").tolist() == [9, 4, 8, 2]
    b = tmp_path / "b"
    run(cmd + [str(b)] + opts + ["mask_id=9"], env, t=1800)
    strip = lambda p: [" ".join(ln.split()[:4]) for ln in (p / "log.txt").read_text().splitlines()  # noqa: E731
                       if not ln.startswith(("val 4 ", "vald 4 "))]
    assert strip(a) == strip(b)


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(PROG.read_text(), str(out), str(PROG))
    return out


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_speculative_compiled(exe, ckpt, ckpt2, dev):
    """compiled (Apple Silicon): the CPU path and Metal (the AR decoder's matrix-vector steps and the GPU sampler
    against the batched causal rows)"""
    for case in CASES:
        check([str(exe)], ckpt, case, dev)
    for case in CASES[:3]:
        check([str(exe)], ckpt2, case, dev)
