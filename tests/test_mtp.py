"""Multi-token prediction heads and Soft-MTP on the integer hybrid (tern/intref_mtp.py, docs/soft_mtp.md): the spec's
identities, and examples/hybrid_int_mtp.tern against it bit for bit (interpreted; compiled where the host runs it)."""

import os
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_mtp as M
from ternary.paths import ROOT

I64 = np.int64
CFGV = (40, 16, 2, 2, 4, 1, 2, 8)          # V D NL H F KVQ B T


def model(seed=0, cfgv=CFGV):
    cfg = IH.Cfg(*cfgv)
    V, D, NL, F = cfg.V, cfg.D, cfg.NL, cfg.F
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    flat = np.concatenate(parts).astype(np.float32)
    return cfg, flat, IH.from_float(cfg, flat)


def batches(cfg, n, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        w = rng.integers(0, cfg.V, (cfg.B, cfg.T + 1))
        out.append((w[:, :-1].reshape(-1).astype(I64), w[:, 1:].reshape(-1).astype(I64)))
    return out


def test_shifted():
    cfg = IH.Cfg(*CFGV)
    tok = np.arange(cfg.N, dtype=I64)
    tgt = tok + 100
    tk, tg = M.shifted(tok, tgt, cfg, 2)
    assert list(tk[:8]) == [2, 3, 4, 5, 6, 7, 0, 0]
    assert list(tg[8:]) == [110, 111, 112, 113, 114, 115, -1, -1]


def test_k0_is_the_trainer():
    """No heads: the trunk's step exactly (the hooks change nothing when unused)."""
    cfg, _, par = model()
    a = IH.Trainer(cfg, par, seed=3, steps=4)
    b = M.MTPTrainer(cfg, par, [], seed=3, steps=4)
    for tok, tgt in batches(cfg, 3):
        ia, ib = a.step(tok, tgt), b.step(tok, tgt)
        assert ia["loss"] == ib["loss"] and ia["gmul"] == ib["gmul"]
    sa, sb = a.state(), b.state()
    assert sa.keys() == sb.keys() and all((sa[k] == sb[k]).all() for k in sa)


def test_lam0_leaves_the_trunk():
    """lam = 0: the heads' dlogits are 0, so the trunk trains as without them (its states bit for bit)."""
    cfg, _, par = model()
    a = IH.Trainer(cfg, par, seed=3, steps=4)
    for mode in ("hard", "soft"):
        b = M.MTPTrainer(cfg, par, M.init_heads(par, cfg, 2), mode=mode, lam=0, seed=3, steps=4)
        a = IH.Trainer(cfg, par, seed=3, steps=4)
        for tok, tgt in batches(cfg, 3):
            ia, ib = a.step(tok, tgt), b.step(tok, tgt)
            assert ia["loss"] == ib["loss"]
        sa, sb = a.state(), b.state()
        assert all((sa[k] == sb[k]).all() for k in sa)


def test_soft_is_hard_minus_residual():
    """With w = 1 (lam = K): hard dlogits - soft dlogits = q - onehot (the trunk's own dlogits at row t + k), and E's
    gradient dlogits are the hard ones in both modes."""
    cfg, _, par = model()
    K = 2
    tok, tgt = batches(cfg, 1)[0]
    fh = M.MTPTrainer(cfg, par, M.init_heads(par, cfg, K), mode="hard", lam=K << 16).forward(tok, tgt)
    fsft = M.MTPTrainer(cfg, par, M.init_heads(par, cfg, K), mode="soft", lam=K << 16).forward(tok, tgt)
    for k in range(1, K + 1):
        assert (fh[k]["dlogits"] == fsft[k]["dlogits"]).all() and "dlx" not in fh[k]
        res = M.shift_rows(fh[0]["dlogits"], cfg, k)
        keep = (fh[k]["tgt"] >= 0)[:, None]
        assert (fh[k]["dlogits"] - fsft[k]["dlx"] == np.where(keep, res, 0)).all()


def test_soft_differs_and_learns():
    cfg, _, par = model()
    out = {}
    for mode in ("hard", "soft"):
        mt = M.MTPTrainer(cfg, par, M.init_heads(par, cfg, 2), mode=mode, seed=1, steps=6, lr=IH.LR * 4)
        bs = batches(cfg, 2)
        infos = [mt.step(*bs[s % 2]) for s in range(6)]
        assert infos[-1]["loss"] < infos[0]["loss"]
        out[mode] = mt.state()
    assert any((out["hard"][k] != out["soft"][k]).any() for k in out["hard"])


def test_eval_and_accept():
    cfg, _, par = model()
    mt = M.MTPTrainer(cfg, par, M.init_heads(par, cfg, 2))
    valid = np.random.default_rng(5).integers(0, cfg.V, 3 * cfg.N + 1)
    ntp, hs = M.mtp_eval(mt, valid, 2 * cfg.N)
    assert ntp[1] == 2 * cfg.N and [h[4] for h in hs] == [2 * cfg.B * (cfg.T - k) for k in (1, 2)]
    assert all(h[1] >= 0 and h[3] <= h[4] for h in hs)
    rounds, acc, n = M.greedy_accept(mt, valid[:cfg.B * 3].reshape(cfg.B, 3), 5)
    assert n == cfg.B * 5 and rounds + acc == n and 0 <= acc <= 2 * rounds


def test_accept_oracle():
    """Heads that copy the verifier: every draft accepted (rounds of 1 + K tokens)."""
    cfg, _, par = model()
    mt = M.MTPTrainer(cfg, par, M.init_heads(par, cfg, 2))
    import types

    real = mt.forward

    def oracle(self, tok, tgt):
        fs = real(tok, tgt)
        g = np.asarray(tok).reshape(cfg.B, cfg.T)
        for k, f in enumerate(fs[1:], 1):
            nxt = np.zeros((cfg.B, cfg.T), I64)
            nxt[:, :cfg.T - k - 1] = g[:, k + 1:]
            f["logits"] = np.where(np.arange(cfg.V) == nxt.reshape(-1, 1), 1 << 20, 0)
        return fs
    mt.forward = types.MethodType(oracle, mt)
    rounds, acc, n = M.greedy_accept(mt, np.zeros((cfg.B, 1), I64), 7)
    assert (rounds, acc) == (cfg.B * 3, cfg.B * 4)       # 7 tokens: 1 + 2, 1 + 2, 1


# ---------------------------------------------------------------- examples/hybrid_int_mtp.tern against the spec

PROG = ROOT / "examples" / "hybrid_int_mtp.tern"
SMALL = [70, 32, 2, 2, 6, 1, 2, 20]   # V D NL H F KVQ B T (tests/test_hybrid_int.py's)


def make_dir(d, cfg=SMALL, batches=3, seed=0):
    from test_hybrid_int import make_dir as mk
    return mk(d, cfg, batches, seed)


def spec_lines(d, steps, total, warmup, K, mode, lam):
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    mt = M.MTPTrainer(cfg, par, M.init_heads(par, cfg, K), mode=mode, lam=lam, seed=0, steps=total, warmup=warmup)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = mt.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} mtp {i['mtp']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} "
                     f"gmul {i['gmul']} clips {i['clips']}")
    return lines, mt.state()


def check(d, steps, K, mode, lam, cmd):
    lines, state = spec_lines(d, steps, 10, 2, K, mode, lam)
    r = subprocess.run(cmd + ["steps", str(d), str(steps), "10", "2", "0", str(IH.LR), f"K={K}", f"mode={mode}", f"lam={lam / 65536}"],
                       capture_output=True, text=True, timeout=1200, cwd=ROOT, env=dict(os.environ, TERN_DEVICE="cpu"))
    assert r.returncode == 0, r.stderr[-3000:]
    assert [ln for ln in r.stdout.splitlines() if ln.startswith("step ")] == lines
    for k, v in state.items():
        got = np.load(d / "tern" / (k + ".npy")).astype(I64).reshape(-1)
        assert np.array_equal(got, np.asarray(v, I64).reshape(-1)), k


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_interpreter_matches_spec(tmp_path, mode):
    """3 steps of a 10-step schedule (clipping and the cosine act), K = 2 blocks, lam = 0.5."""
    check(make_dir(tmp_path / "m"), 3, 2, mode, 1 << 15, [sys.executable, "-m", "tern", str(PROG)])


def eval_spec(d, K, mode, lam, steps):
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    mt = M.MTPTrainer(cfg, par, M.init_heads(par, cfg, K), mode=mode, lam=lam, seed=0, steps=10, warmup=2)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    for s in range(steps):
        mt.step(toks[s % len(toks)], tgts[s % len(tgts)])
    valid = np.fromfile(d / "valid.bin", np.uint16).astype(I64)
    ntp, hs = M.mtp_eval(mt, valid, cfg.N)
    ev = ntp + [v for h in hs for v in h]
    acc = M.greedy_accept(mt, toks[0].reshape(cfg.B, cfg.T)[:, :2], 4)
    return f"eval {ev}", f"accept {list(acc)}"


def check_eval(d, cmd, K=2, mode="soft"):
    lam = 1 << 16
    rng = np.random.default_rng(9)
    rng.integers(0, SMALL[0], 4 * SMALL[6] * SMALL[7]).astype(np.uint16).tofile(d / "valid.bin")
    want = eval_spec(d, K, mode, lam, 2)
    r = subprocess.run(cmd + ["steps", str(d), "2", "10", "2", "0", str(IH.LR), f"K={K}", f"mode={mode}", "lam=1.0",
                              "eval=1", "prompt=2", "new=4"],
                       capture_output=True, text=True, timeout=1200, cwd=ROOT, env=dict(os.environ, TERN_DEVICE="cpu"))
    assert r.returncode == 0, r.stderr[-3000:]
    got = [ln for ln in r.stdout.splitlines() if ln.startswith(("eval ", "accept "))]
    assert got == list(want)


def test_interpreter_eval_matches_spec(tmp_path):
    check_eval(make_dir(tmp_path / "m"), [sys.executable, "-m", "tern", str(PROG)])


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    from tern import target
    from tern.compiler import build
    if not target.RUNS_COMPILED:
        pytest.skip("compiled programs don't run on this host")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_mtp"
    build(PROG.read_text(), p, PROG)
    return p


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_compiled_matches_spec(tmp_path, exe, mode):
    """The compiled program (the CPU tensor code): 4 steps, K = 3, lam = 1, then the evaluation and the acceptance."""
    d = make_dir(tmp_path / "m", seed=2)
    check(d, 4, 3, mode, 1 << 16, [str(exe)])
    check_eval(make_dir(tmp_path / "e", seed=3), [str(exe)], K=3, mode=mode)
