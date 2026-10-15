"""A natural language autoencoder in tern (examples/nla.tern, phase0/nla_prep.py, docs/nla_tern.md), in the
interpreter on tiny random hybrids (no MLX, no tokenizer):

(a) the soft-token override with the token embeddings themselves changes no bit (hybrid_model forward_ov vs forward_w,
    attn_model forward_with vs forward), and the base commit's hybrid_model / attn_model give the bits of today's on
    the old entry points (forward_w, backward, forward, step_slots);
(b) the AV's adapter gradient (through hybrid_model backward_ov's input gradient) matches finite differences of the
    numpy float64 forward (phase0/nla_prep.py forward, itself checked against tern's forward);
(c) the AR head's gradient matches numpy, the AR reader's (backward_h) finite differences;
(d) tern's FVE equals the Python contract's;
(e) rewards, the k1 KL and the group-normalized advantages equal chat/nla_train.py's numpy functions (local copies);
(f) sft and rl run end to end, finite, and the SFT loss falls; export + TernNLA (verbalize / reconstruct) round-trip.
Native-only: the same compiled (bit-identical to the interpreter)."""

import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from phase0 import nla_prep as NP

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "nla.tern"
BASE = "f85eea4"                     # the commit before the override entry points (tests/test_nla_tern.py (a))
native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang and Metal on Apple Silicon",
)


def run(cmd, t=900):
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", *map(str, cmd)], capture_output=True, text=True,
                       timeout=t + 30, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-4000:]
    return r.stdout


def interp(*args, t=900):
    return run([sys.executable, "-m", "tern", PROG, *args], t)


def tiny_params(c, seed=0):
    """Random flat parameters in hybrid_model.tern's layout, every block with some weight."""
    rng = np.random.default_rng(seed)
    L = NP.layout(c)
    V, D, F = c["V"], c["D"], c["F"]
    P = np.zeros(L["total"])
    P[:V * D] = rng.normal(0, 0.5, V * D)
    for layer in range(c["NL"]):
        o = L["layer0"] + layer * L["lsize"]
        P[o + L["an"]:o + L["an"] + D] = 1 + rng.normal(0, 0.1, D)
        P[o + L["qkv"]:o + L["qkv"] + 3 * D * D] = rng.normal(0, 0.3, 3 * D * D)
        P[o + L["wo"]:o + L["wo"] + D * D] = rng.normal(0, 0.2, D * D)
        P[o + L["mn"]:o + L["mn"] + D] = 1 + rng.normal(0, 0.1, D)
        P[o + L["xy"]:o + L["xy"] + 2 * F * D] = rng.uniform(-1, 1, 2 * F * D) / math.sqrt(D)
        P[o + L["c"]:o + L["c"] + F * F * D] = rng.normal(0, 0.1, F * F * D)
    P[L["norm"]:L["norm"] + D] = 1 + rng.normal(0, 0.1, D)
    return P.astype(np.float32)


def tiny_dir(d, kvq=0, n=10, k=2, max_new=5, layer=0, seed=0, rows=4):
    """A tiny nla.tern input directory: V 40, D 16, 2 layers, 2 heads, F 4; n targets (the last 3 held out), random
    warm-start explanations (no stop token in them) and templates, one byte per token."""
    c = dict(V=40, D=16, NL=2, H=2, F=4, KVQ=kvq)
    P = tiny_params(c, seed)
    rng = np.random.default_rng(seed + 1)
    prompt = [0, 5, 6] + [0] * k + [7, 8]
    A = []
    for i in range(n):
        w = [0] + rng.integers(1, 40, 6).tolist()
        A.append(NP.forward(c, P, w)["X"][layer + 1][3 + i % 3])
    A = np.array(A)
    split = [0] * (n - 3) + [1] * 3
    tr = A[: n - 3]
    ex = [rng.integers(1, 40, int(rng.integers(2, max_new + 1))).tolist() for _ in range(n)]
    tm = [rng.integers(1, 40, 3).tolist() for _ in range(n)]
    NP.write_dir(d, c, P, layer=layer, k=k, prompt=prompt, ph=3, A=A, mean=tr.mean(0), std=tr.std(0), split=split,
                 ex_rows=ex, tm_rows=tm, vocab_rows=[[97 + i % 26] for i in range(40)], max_new=max_new, rows=rows,
                 meta={"run": str(d)})
    return c, P


def ce_loss(c, P, W, s, z, toks_list, plen, ph, k):
    """The AV's loss (1 / R) Σ_seq Σ_reply -log p, the soft tokens s · W [z, 1] at rows ph .. ph + k (float64)."""
    tot, R = 0.0, 0
    for zz, toks in zip(z, toks_list):
        emb = (s * (W @ np.append(zz, 1.0))).reshape(k, -1)
        lg = NP.forward(c, P, toks[:-1], list(range(ph, ph + k)), emb)["logits"]
        lp = lg - lg.max(-1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
        for j in range(plen - 1, len(toks) - 1):
            tot -= lp[j, toks[j + 1]]
            R += 1
    return tot / R


def pooled(c, Q, exps, eos=0):
    """The AR's features [h, 1]: the mean final normed hidden state over the explanation's rows of [BOS] + toks."""
    out = []
    for e in exps:
        hf = NP.forward(c, Q, [eos] + list(e))["HF"]
        out.append(np.append(hf[1:].mean(0) if len(e) else hf[0], 1.0))
    return np.array(out)


# ------------------------------------------------------------------ (a)

def test_numpy_forward_matches_tern(tmp_path):
    """The prep's float64 forward (the targets' source) gives tern's attn_model logits to float32 rounding."""
    c, P = tiny_dir(tmp_path, kvq=0)
    out = interp("check", tmp_path)
    assert "check hybrid true attn true before true after false" in out, out
    prompt = np.load(tmp_path / "prompt.npy")
    ref = NP.forward(c, P, prompt)["logits"]
    got = np.load(tmp_path / "check_logits.npy")
    assert np.abs(got - ref).max() < 1e-4 * max(1.0, np.abs(ref).max())


def test_override_identity_ternary_kv(tmp_path):
    tiny_dir(tmp_path, kvq=1)
    out = interp("check", tmp_path)
    assert "check hybrid true attn true before true after false" in out, out


PROBE = """
import hybrid_model as HM
import attn_model as A
let dir = args()[0]
let c = HM.cfg_of(load_tensor(dir + "/cfg.npy", "int64", 1))
let P = load_tensor(dir + "/params.npy", "float32", 1)
let X0 = HM.ctx(c)
let X = HM.with_rows(X0, 2, 6)
let x = zeros("int64", [12])
let y = zeros("int64", [12])
let w = HM.fzeros(12)
for i in 0..12 {
    x[i] = (i * 7 + 3) % (c.V - 1) + c.V / 2
    y[i] = (i * 5 + 1) % (c.V - 1) + c.V / 2
    w[i] = float(i % 3) - 0.5
}
let G = HM.fzeros(len(P))
gpu_batch_begin()
let L = HM.forward_w(X, P, x, y, w, 0.25)
HM.backward(X, P, G, x)
gpu_batch_end()
save_tensor(dir + "/probe_loss.npy", contiguous(L))
save_tensor(dir + "/probe_grad.npy", G)
let N = A.from_hybrid(load_tensor(dir + "/cfg.npy", "int64", 1), P)
A.reset(N)
let lg = A.forward(N, tensor([0, 5, 6, 7, 8], "int64"))
let M = A.slots(N, 2, 16)
A.fork(N, M, 0)
A.fork(N, M, 1)
let lg2 = A.step_slots(N, M, [0, 1], [3, 9])
save_tensor(dir + "/probe_logits.npy", lg)
save_tensor(dir + "/probe_slots.npy", lg2)
"""


def test_existing_entry_points_bit_identical_to_base(tmp_path):
    """hybrid_model forward_w + backward and attn_model forward + step_slots of the base commit (before the override
    entry points) and of today give the same bits."""
    files = ["hybrid_model.tern", "hybrid_kernels.tern", "attn_model.tern"]
    try:
        old = {f: subprocess.run(["git", "show", f"{BASE}:examples/{f}"], capture_output=True, text=True, check=True,
                                 cwd=ROOT).stdout for f in files}
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"git history with {BASE} needed")
    tiny_dir(tmp_path / "d", kvq=1)
    res = {}
    for name in ("old", "new"):
        p = tmp_path / name
        p.mkdir()
        for f in files:
            (p / f).write_text(old[f] if name == "old" else (ROOT / "examples" / f).read_text())
        (p / "probe.tern").write_text(PROBE)
        run([sys.executable, "-m", "tern", p / "probe.tern", tmp_path / "d"])
        res[name] = {k: np.load(tmp_path / "d" / f"probe_{k}.npy") for k in ("loss", "grad", "logits", "slots")}
    assert "forward_ov" not in old["hybrid_model.tern"] and "forward_with" not in old["attn_model.tern"]
    for k in res["old"]:
        assert res["old"][k].tobytes() == res["new"][k].tobytes(), k
    assert np.abs(res["new"]["grad"]).sum() > 0


# ------------------------------------------------------------------ (b), (c)

@pytest.mark.parametrize("ar_reader", [0, 1])
def test_adapter_and_ar_gradients(tmp_path, ar_reader):
    c, P = tiny_dir(tmp_path, kvq=0)
    out = tmp_path / "out"
    o = interp("grad", tmp_path, out, "n=3", f"ar_reader={ar_reader}", "seed=4")
    f = dict(zip(o.split()[1::2], map(float, o.split()[2::2])))
    W = np.load(out / "adapter0.npy").astype(np.float64)
    head = np.load(out / "head0.npy").astype(np.float64)
    g_av = np.load(out / "g_av.npy").astype(np.float64)
    g_ar = np.load(out / "g_ar.npy").astype(np.float64)
    Z = np.load(tmp_path / "z.npy").astype(np.float64)
    ex = NP.load_ragged(tmp_path, "ex_tok")[:3]
    prompt = np.load(tmp_path / "prompt.npy").tolist()
    seqs = [prompt + e + [0] for e in ex]
    s = NP.emb_rms(c, P)
    assert abs(s - f["s"]) < 1e-6
    Pd = P.astype(np.float64)
    loss = ce_loss(c, Pd, W, s, Z[:3], seqs, len(prompt), 3, 2)
    assert abs(loss - f["av_loss"]) < 1e-4
    # (b) the adapter's gradient against central differences, on entries of both soft tokens and the bias column
    nP = len(P)
    gW = g_av[nP:].reshape(W.shape)
    rng = np.random.default_rng(1)
    picks = [(int(rng.integers(0, W.shape[0])), int(rng.integers(0, W.shape[1]))) for _ in range(6)]
    picks += [(0, W.shape[1] - 1), (W.shape[0] - 1, 3)]
    h = 1e-4
    for i, j in picks:
        Wp, Wm = W.copy(), W.copy()
        Wp[i, j] += h
        Wm[i, j] -= h
        fd = (ce_loss(c, Pd, Wp, s, Z[:3], seqs, len(prompt), 3, 2) -
              ce_loss(c, Pd, Wm, s, Z[:3], seqs, len(prompt), 3, 2)) / (2 * h)
        assert abs(gW[i, j] - fd) < 2e-3 * max(1.0, abs(fd)) + 1e-5, (i, j, gW[i, j], fd)
    assert np.abs(gW).max() > 1e-3
    # (c) the AR: ẑ, the MSE and the head's gradient against numpy
    Fh = pooled(c, Pd, ex)
    zh = Fh @ head.T
    assert np.abs(zh - np.load(out / "ar_zhat.npy")).max() < 1e-4
    e = zh - Z[:3]
    assert abs((e ** 2).mean() - f["ar_mse"]) < 1e-5
    gh = 2 * e.T @ Fh / e.size
    hoff = nP if ar_reader else 0
    assert np.abs(g_ar[hoff:].reshape(gh.shape) - gh).max() < 1e-5 * max(1.0, np.abs(gh).max())
    if ar_reader:
        # backward_h: the AR reader's gradient against central differences of the numpy MSE
        def mse(Q):
            return ((pooled(c, Q, ex) @ head.T - Z[:3]) ** 2).mean()
        L = NP.layout(c)
        o1 = L["layer0"] + L["lsize"]
        ids = [5 * c["D"] + 3, L["layer0"] + L["qkv"] + 17, o1 + L["an"] + 2, o1 + L["c"] + 9, L["norm"] + 4,
               o1 + L["xy"] + 5, L["layer0"] + L["wo"] + 30]
        for i in ids:
            Qp, Qm = Pd.copy(), Pd.copy()
            Qp[i] += 1e-5
            Qm[i] -= 1e-5
            fd = (mse(Qp) - mse(Qm)) / 2e-5
            assert abs(g_ar[i] - fd) < 2e-3 * max(1e-2, abs(fd)), (i, g_ar[i], fd)
        assert np.abs(g_ar[:c["V"] * c["D"]]).sum() > 0
    else:
        assert len(g_ar) == head.size


# ------------------------------------------------------------------ (d), (e)

def test_fve_matches_python(tmp_path):
    tiny_dir(tmp_path)
    Z = np.load(tmp_path / "z.npy")
    mean, std = np.load(tmp_path / "mean.npy"), np.load(tmp_path / "std.npy")
    rng = np.random.default_rng(3)
    idx = np.array([0, 2, 5, 9, 2])
    zh = (Z[idx] + rng.normal(0, 0.7, (len(idx), Z.shape[1]))).astype(np.float32)
    zh[1] = 0                                                   # the mean: fve 0
    q = tmp_path / "q"
    q.mkdir()
    np.save(q / "zhat.npy", zh)
    np.save(q / "idx.npy", idx)
    out = interp("fve", tmp_path, q).splitlines()
    a = mean + std * Z[idx].astype(np.float64)
    ah = mean + std * zh.astype(np.float64)
    assert abs(float(out[0].split()[1]) - NP.fve(ah, a, mean)) < 1e-12
    rows = np.array(out[1].split()[1:], float)
    assert np.abs(rows - NP.fve_rows(ah, a, mean)).max() < 1e-12
    assert abs(rows[1]) < 1e-15


def test_rl_math_matches_nla_train(tmp_path):
    G, B, max_new = 4, 3, 16
    rng = np.random.default_rng(2)
    fv = rng.uniform(-3, 1, G * B)
    fv[4:8] = 0.25                                             # a group with equal rewards: advantages 0
    lens = rng.integers(0, max_new + 1, G * B)
    lens[4:8] = 7
    ce, ce_ref = rng.uniform(0, 30, G * B), rng.uniform(0, 30, G * B)
    ce_ref[4:8] = ce[4:8]
    for n, a in (("fve", fv), ("len", lens.astype(np.int64)), ("ce", ce), ("ce_ref", ce_ref)):
        np.save(tmp_path / f"{n}.npy", a)
    out = {ln.split()[0]: np.array(ln.split()[1:], float) for ln in
           interp("rlmath", tmp_path, f"group={G}", f"max_new={max_new}", "len_pen=0.05", "beta=0.02").splitlines()}
    # kl_k1 from per-token log-probabilities whose sums are -ce, -ce_ref
    T = 5
    lp = np.repeat((-ce / T)[:, None], T, 1)
    lpr = np.repeat((-ce_ref / T)[:, None], T, 1)
    kl = NP.kl_k1(lp, lpr, np.ones((G * B, T)))
    assert np.abs(out["kl"] - kl).max() < 1e-9
    rw = NP.rewards(fv, lens, kl, max_new, 0.05, 0.02)
    assert np.abs(out["rewards"] - rw).max() < 1e-12
    adv = NP.grpo_advantages(rw.reshape(B, G)).reshape(-1)
    assert np.abs(out["adv"] - adv).max() < 1e-9
    assert np.all(out["adv"][4:8] == 0) and np.abs(out["adv"]).max() > 0.5
    try:                                                         # the MLX trainer's own functions, where they exist
        from chat import nla_train as T2
    except ImportError:
        return
    assert np.allclose(T2.grpo_advantages(rw.reshape(B, G)).reshape(-1), adv)
    assert np.allclose(T2.rewards(fv, lens, kl, max_new, 0.05, 0.02), rw)


# ------------------------------------------------------------------ (f)

def sft_losses(log):
    return [float(ln.split()[3]) for ln in log.read_text().splitlines() if ln.startswith("it ")]


def test_sft_rl_eval_end_to_end(tmp_path):
    d = tmp_path / "d"
    tiny_dir(d, kvq=1, n=10)
    out = d / "out"
    interp("sft", d, out, "iters=4", "batch=4", "lr=0.01", "ar_lr=0.01", "warmup=1", "seed=1")
    log = (out / "sft_log.txt").read_text()
    assert log.startswith("ridge head: fve ")
    assert float(log.split()[3]) > 0.0                            # the ridge fit explains some variance
    ce = sft_losses(out / "sft_log.txt")
    assert len(ce) == 4 and all(np.isfinite(ce))
    assert ce[-1] < ce[0]
    cfg = json.loads((out / "sft_config.json").read_text())
    assert cfg["k"] == 2 and cfg["stage"] == "sft" and cfg["iters"] == 4
    W = np.load(out / "sft_adapter.npy")
    assert W.shape == (2 * 16, 17) and np.isfinite(W).all()
    o = interp("rl", d, out, "iters=2", "batch=2", "group=2", "max_new=3", "lr=0.01", "ar_lr=0.01", "warmup=1",
               "ar_every=1", "beta=0.1", "seed=2")
    lines = [ln for ln in (out / "rl_log.txt").read_text().splitlines()]
    assert len(lines) == 2
    for ln in lines:
        f = ln.split()
        vals = dict(zip(f[0::2], f[1::2]))
        for k in ("fve", "reward", "kl", "nll", "ar_mse", "gnorm"):
            assert np.isfinite(float(vals[k])), (k, ln)
    samples = (out / "rl_samples.txt").read_text().splitlines()
    assert len(samples) == 2 * 2 * 2
    assert not np.array_equal(np.load(out / "rl_params.npy"), np.load(out / "sft_params.npy")) or \
        "groups 0" in o
    ev = json.loads(interp("eval", d, out, "samples=1").strip().splitlines()[-1])
    assert ev["stage"] == "rl" and ev["n"] == 3 and abs(ev["fve_mean"]) < 1e-12
    for k in ("fve_av_ar_greedy", "fve_av_ar_sampled", "fve_warm_ar", "fve_template_ar"):
        assert np.isfinite(ev[k])
    ex = interp("explain", d, out, "7", "n=1")
    assert ex.count("fve") == 2 and "greedy" in ex
    # export and the Python loader (interpreted)
    dest = NP.export(d, out, dest=tmp_path / "exp")
    assert json.loads((dest / "config.json").read_text())["stage"] == "rl"
    t = NP.TernNLA(dest, tokenizer=None)
    z = np.load(d / "z.npy")[7:9]
    ids = t.verbalize_ids(z, n=2, temperature=1.0, seed=3)
    assert len(ids) == 2 and all(len(r) == 2 for r in ids)
    zh = t.reconstruct_ids([ids[0][0], ids[1][1], []])
    assert zh.shape == (3, 16) and np.isfinite(zh).all()


def test_prep_from_tern_run(tmp_path):
    """prep on a tern run directory (cfg.npy + params.npy + tokenizer.json, a byte-level BPE trained here) with a text
    file and an explanations.jsonl record: the targets are the numpy forward's residuals, the record is the warm start
    of its context, templates elsewhere; then one SFT step runs on it."""
    tk = pytest.importorskip("tokenizers")
    from tokenizers import decoders, models, pre_tokenizers, trainers
    text = "once upon a time there was a cat. the cat sat on the mat and the dog ran to the park. " * 6
    t = tk.Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator([text], trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    t.save(str(run_dir / "tokenizer.json"))
    c = dict(V=300, D=16, NL=2, H=2, F=4, KVQ=1)
    P = tiny_params(c, 7)
    np.save(run_dir / "cfg.npy", np.array([300, 16, 2, 2, 4, 1, 4, 32], np.int64))
    np.save(run_dir / "params.npy", P)
    (tmp_path / "story.txt").write_text(text)
    ids = [0] + t.encode("once upon a time there was a cat").ids
    (run_dir / "nla").mkdir()
    (run_dir / "nla" / "explanations.jsonl").write_text(
        json.dumps({"ids": ids, "pos": 3, "layer": 1, "explanation": "the word time", "fve": 0.1,
                    "source": "claude"}) + "\n" +
        json.dumps({"ids": ids, "pos": 3, "layer": 1, "explanation": "worse", "fve": 0.5, "source": "x"}) + "\n")
    d = tmp_path / "d"
    NP.prep(d, run_dir, layer=1, k=2, text=tmp_path / "story.txt", windows=4, length=12, positions=3, heldout=0.25,
            max_new=6, rows=4)
    nc = np.load(d / "nla_cfg.npy")
    assert list(nc[:6]) == [1, 2, nc[2], 16, 6, 0] and nc[6] + nc[7] == 13
    prompt = np.load(d / "prompt.npy")
    assert t.decode(prompt[1:nc[2]].tolist()) == "User: Describe this activation:"
    A = np.load(d / "a.npy")
    assert np.allclose(A[-1], NP.forward(c, P, ids)["X"][2][3])
    texts = json.loads((d / "texts.json").read_text())
    assert texts["warm"][-1] == "the word time" and texts["warm"][0].startswith("The current token is ")
    assert len(NP.load_ragged(d, "vocab")) == 300
    Z = np.load(d / "z.npy")
    tr = np.load(d / "split.npy") == 0
    assert np.abs(Z[tr].mean(0)).max() < 1e-5
    interp("sft", d, d / "out", "iters=1", "batch=4")
    assert (d / "out" / "sft_adapter.npy").exists()


@native
def test_compiled_equals_interpreter(tmp_path):
    """sft and rl compiled (Metal kernels) give the interpreter's numbers bit for bit."""
    from tern.compiler import build
    exe = tmp_path / "nla"
    build(PROG.read_text(), exe, PROG)
    res = {}
    for name, cmd in (("c", [exe]), ("i", [sys.executable, "-m", "tern", PROG])):
        d = tmp_path / name
        tiny_dir(d, kvq=1)
        run([*cmd, "sft", d, d / "out", "iters=2", "batch=4", "lr=0.01", "warmup=1"])
        run([*cmd, "rl", d, d / "out", "iters=1", "batch=2", "group=2", "max_new=3", "lr=0.01", "ar_every=1"])
        res[name] = d / "out"
    for f in ("sft_params.npy", "sft_adapter.npy", "sft_ar_head.npy", "rl_params.npy", "rl_adapter.npy",
              "rl_ar_head.npy", "rl_samples.txt"):
        assert (res["c"] / f).read_bytes() == (res["i"] / f).read_bytes(), f
