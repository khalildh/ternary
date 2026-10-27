"""The long-context phase's schedule (docs/long_context_phase.md "lr"): examples/hybrid_int_train.tern's lr mode
prints wsd_factor's lr per step; with warmup_tokens=0 and a decay longer than the run, a from= run of another batch
shape continues a parent's decay lr for lr; next6's stages L4 (4096 x 1) and L8 (8192 x 1, the first of each two
steps' lr) equal next6's schedule at every step."""

import os
import subprocess

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "hybrid_int_train.tern"
NEXT6 = [1, 31744, 268435, 6, 126980, 6554, 0, 317449, 0]


def wsd(sc, i):
    """wsd_factor (linear decay) in Python: floor divisions as fdiv."""
    warm, ds, steps, lmin = sc[1], sc[4], sc[7], sc[5]
    if i < warm:
        return (i + 1) * 65536 // warm
    if ds <= 0 or i < steps - ds:
        return 65536
    f = (i - (steps - ds) + 1) * 65536 // ds
    return 65536 - (65536 - lmin) * f // 65536


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.RUNS_COMPILED:
        pytest.skip("needs a native target")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


def lrs(exe, sched, a, b):
    out = subprocess.run([str(exe), "lr", str(sched), str(a), str(b)], capture_output=True, text=True, timeout=300,
                         env=dict(os.environ, TERN_DEVICE="cpu"), check=True).stdout
    return {int(x.split()[1]): (int(x.split()[3]), int(x.split()[5])) for x in out.splitlines()}


def test_next6_stages_continue_its_decay(exe, tmp_path):
    for name, sc in (("n6", NEXT6), ("l4", [1, 0, 268435, 61, 126980, 6554, 0, 23817, 0]),
                     ("l8", [1, 0, 268435, 62, 63490, 6554, 0, 3973, 0])):
        np.save(tmp_path / f"{name}.npy", np.array(sc, np.int64))
    n6 = lrs(exe, tmp_path / "n6.npy", 1, 317449)
    assert all(n6[s][0] == wsd(NEXT6, s - 1) for s in range(1, 317450, 997))
    l4 = lrs(exe, tmp_path / "l4.npy", 1, 15872)
    l8 = lrs(exe, tmp_path / "l8.npy", 1, 3973)
    assert all(l4[s] == n6[293632 + s] for s in l4)
    assert all(l8[s] == n6[309503 + 2 * s] for s in l8 if 309503 + 2 * s <= 317449)
    assert (l4[1][1], l4[15872][1], l8[1][1], l8[3973][1]) == (72159, 41963, 41959, 26845)


def test_warmup_zero_from_run_continues_the_parent(exe, tmp_path):
    """A wsd parent decaying over its last 8 of 20 steps (64 tokens a step); a from= run of twice the batch from its
    step 12 with warmup_tokens=0, decay_tokens= the parent's decay, tokens= its remaining tokens: no warmup in
    sched.npy, and step s's lr is the parent's of step 12 + 2 s (the second of its two; next6's L8 takes the first, by
    the parity of its decay's start)."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(6)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "seq=32", "ckpt_every=4", "eval_tokens=128",
            f"data={data}", "sched=wsd", "lr=40000"]
    env = dict(os.environ, TERN_DEVICE="cpu")
    run = lambda *a: subprocess.run([str(exe), "train", *map(str, a)], capture_output=True, text=True, timeout=600,
                                    env=env, check=True)
    a, b = tmp_path / "a", tmp_path / "b"
    run(a, "batch=2", "tokens=1280", "warmup_tokens=192", "decay_tokens=512", *opts)
    pa = lrs(exe, a, 1, 20)
    run(b, f"from={a / 'step_00012'}", "from_opt=1", "batch=4", "tokens=512", "warmup_tokens=0", "decay_tokens=512",
        *opts)
    sb = np.load(b / "sched.npy").tolist()
    assert sb[1] == 0 and sb[4] == 4 and sb[7] == 4
    pb = lrs(exe, b, 1, 4)
    assert [pb[s] for s in range(1, 5)] == [pa[12 + 2 * s] for s in range(1, 5)]
