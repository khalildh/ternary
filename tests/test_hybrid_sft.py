"""Supervised fine-tuning with a loss mask in the integer hybrid trainer (docs/integer_hybrid.md "Fine-tuning with a loss
mask"): a target < 0 (tern/intref_hybrid.py IGNORE; the trainer's data dirs: train.mask.bin / valid.mask.bin) has loss
0 and a zero dlogits row. The spec: masked targets contribute nothing, an all-ones mask is the unmasked path bit for
bit, a batch with no trained target is a step like any other; reference == interpreter (tensor code, the gpu kernels'
simulation) == compiled CPU == GPU on masked batches; `train` / `eval` with mask files (all ones == none, the masked
val loss == the reference's), `from=` with a fresh optimizer; the SFT data builder (phase0/sft_data.py)."""

import sys

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

from test_hybrid_int import PROG, ROOT, check_state, lines_of, make_dir, needs_metal, on_metal, run
from tern.compiler import build


def eval_fields(out):
    """The fields of the first loss line ("eval DIR DATA LOSS ...") of hybrid_int_train eval's output."""
    return next(ln.split() for ln in out.splitlines() if ln.startswith("eval "))


def mask_batches(d, seed=0, full=None):
    """Mask d's targets (tgt.npy) at random (about half), batch `full` entirely; the masks as 0/1 (B*T per batch)."""
    tgt = np.load(d / "tgt.npy")
    m = np.random.default_rng(seed).integers(0, 2, tgt.shape)
    if full is not None:
        m[full] = 0
    np.save(d / "tgt.npy", IH.masked_targets(tgt, m))
    return m


def reference(d, steps, total, warmup):
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=total, warmup=warmup)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines, infos = [], []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        infos.append(i)
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state(), infos, tr


# ---------------------------------------------------------------- the spec

def test_spec_mask_semantics(tmp_path):
    """Masked targets: loss 0 and dlogits 0 (the gradient flows from the other targets only, whose losses and dlogits
    are the unmasked forward's); an all-ones mask is the unmasked path bit for bit; a batch with every target masked (loss 0, no gradient) runs."""
    d = make_dir(tmp_path / "m", seed=2)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    _, plain, _, _ = reference(d, 3, 10, 2)
    np.save(d / "tgt.npy", IH.masked_targets(tgts, np.ones_like(tgts)))
    _, ones, _, _ = reference(d, 3, 10, 2)
    assert plain.keys() == ones.keys() and all(np.array_equal(plain[k], ones[k]) for k in plain)

    m = np.random.default_rng(3).integers(0, 2, tgts.shape)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    tr = IH.Trainer(cfg, par, steps=10, warmup=2)
    f = tr.forward(toks[0], IH.masked_targets(tgts[0], m[0]))
    off = m[0] == 0
    assert off.any() and (~off).any()
    assert (f["loss"][off] == 0).all() and (f["dlogits"][off] == 0).all() and (f["loss"][~off] > 0).all()
    full = IH.Trainer(cfg, par, steps=10, warmup=2).forward(toks[0], tgts[0])
    assert np.array_equal(f["loss"][~off], full["loss"][~off])
    assert np.array_equal(f["dlogits"][~off], full["dlogits"][~off])

    t = IH.Trainer(cfg, par, steps=10, warmup=2)
    infos = [t.step(toks[s], IH.masked_targets(tgts[s], m[s])) for s in range(3)]
    assert [i["n"] for i in infos] == [int(x) for x in m.sum(axis=1)]
    assert any(not np.array_equal(t.state()[k], plain[k]) for k in plain)

    t = IH.Trainer(cfg, par, steps=10, warmup=2)
    i = t.step(toks[0], np.full_like(tgts[0], IH.IGNORE))
    assert i["loss"] == 0 and i["n"] == 0 and i["S2"] == 0 and i["gmul"] == 1 << 16
    assert all(np.isfinite(v).all() for v in t.state().values())
    t.step(toks[1], tgts[1])                     # and training goes on


def test_spec_evaluate_mask(tmp_path):
    """evaluate with a mask: the sum and count over the unmasked targets; an all-ones mask == no mask."""
    d = make_dir(tmp_path / "m", seed=2)
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")))
    valid = np.random.default_rng(1).integers(0, cfg.V, 400)
    mask = np.random.default_rng(2).integers(0, 2, 400).astype(np.uint8)
    assert tr.evaluate(valid, 80) == tr.evaluate(valid, 80, np.ones(400, np.uint8))
    tot, n = tr.evaluate(valid, 80, mask)
    want = sum(int(mask[b * 40 + i * 20 + 1:b * 40 + i * 20 + 21].sum()) for b in range(2) for i in range(2))
    assert n == want and 0 < tot < tr.evaluate(valid, 80)[0]


# ---------------------------------------------------------------- the trainer's paths

@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_masked_steps(tmp_path, device):
    """Masked batches (the second one entirely) in the tensor code and the gpu kernels' simulation == the reference."""
    d = make_dir(tmp_path / "m", seed=5)
    mask_batches(d, seed=6, full=1)
    lines, state, infos, _ = reference(d, 3, 10, 2)
    assert infos[1]["loss"] == 0 and infos[0]["loss"] > 0
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


CAP = ["perl", "-e", "alarm 300; exec @ARGV"]


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_masked_steps(tmp_path, exe, device):
    d = make_dir(tmp_path / "m", seed=7)
    mask_batches(d, seed=8, full=2)
    lines, state, _, _ = reference(d, 3, 10, 2)
    out = run(CAP + [str(exe), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def write_data(d, rng, n_train, n_valid, V=70, mask=None):
    d.mkdir()
    rng.integers(0, V, n_train).astype(np.uint16).tofile(d / "train.bin")
    rng.integers(0, V, n_valid).astype(np.uint16).tofile(d / "valid.bin")
    if mask == "ones":
        np.ones(n_train, np.uint8).tofile(d / "train.mask.bin")
        np.ones(n_valid, np.uint8).tofile(d / "valid.mask.bin")
    elif mask == "random":
        rng.integers(0, 2, n_train).astype(np.uint8).tofile(d / "train.mask.bin")
        rng.integers(0, 2, n_valid).astype(np.uint8).tofile(d / "valid.mask.bin")
    return d


@needs_metal
def test_train_with_masks(tmp_path, exe):
    """train / eval with mask files: all-ones masks == no masks (checkpoints byte for byte, log); random masks change
    the run, and eval's masked val loss and count are the reference's (the mean over the unmasked targets); from= a
    checkpoint of another run on SFT data starts with a fresh optimizer (rule step counts from 0) or, from_opt=1, the
    checkpoint's."""
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "eval_tokens=128",
             "tokens=640"]
    env = {"TERN_DEVICE": "gpu"}
    cmd = CAP + [str(exe), "train"]
    datas = {}
    for name, mask in (("plain", None), ("ones", "ones"), ("rand", "random")):
        datas[name] = write_data(tmp_path / ("d_" + name), np.random.default_rng(9), 20000, 3000, mask=mask)
        if mask == "ones":    # the same tokens
            assert (datas[name] / "train.bin").read_bytes() == (datas["plain"] / "train.bin").read_bytes()
        out = run(cmd + [str(tmp_path / name), f"data={datas[name]}"] + shape, env)
        assert ("loss masks" in out) == (mask is not None)
    a, b, c = tmp_path / "plain", tmp_path / "ones", tmp_path / "rand"
    for f in sorted((a / "step_00010").iterdir()):
        assert f.read_bytes() == (b / "step_00010" / f.name).read_bytes(), f.name
    strip = lambda p: [" ".join(ln.split()[:4]) for ln in p.read_text().splitlines()]   # (the times differ)
    assert strip(a / "log.txt") == strip(b / "log.txt")
    assert (a / "step_00010" / "E.npy").read_bytes() != (c / "step_00010" / "E.npy").read_bytes()

    ck = c / "step_00010"
    out = eval_fields(run(CAP + [str(exe), "eval", str(ck), f"data={datas['rand']}", "eval_tokens=128"], env))
    cfg, par = HD.load_params(ck)
    tot, n = IH.Trainer(cfg, par).evaluate(np.fromfile(datas["rand"] / "valid.bin", np.uint16), 128,
                                            np.fromfile(datas["rand"] / "valid.mask.bin", np.uint8))
    assert out[4] == "masked" and int(out[5]) == n and 0 < n < 128
    assert abs(float(out[3]) - tot / 65536 / n) < 1e-9
    val = [ln.split() for ln in (c / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    assert float(out[3]) == float(val)

    for fo, want in (([], 5), (["from_opt=1"], 15)):
        ft = tmp_path / ("ft" + str(want))
        out = run(cmd + [str(ft), f"from={a / 'step_00010'}", f"data={datas['rand']}", "tokens=320", "seed=3",
                         "sched=wsd", "lr=4000000", "eval_tokens=128"] + fo, env)
        assert "fine-tuning" in out and "loss masks" in out
        assert np.array_equal(np.load(ft / "cfg.npy"), np.load(a / "cfg.npy"))
        assert np.load(ft / "step_00005" / "E.ct.npy")[1] == want


# ---------------------------------------------------------------- the data builder

def test_chat_mask():
    """1 from the token after <|assistant|> through its <|end|>; 0 on system / user turns, the marker, <|endoftext|>."""
    from phase0 import sft_data as SD
    assert (SD.EOT_ID, SD.SYSTEM, SD.USER, SD.ASSISTANT, SD.END) == (0, 1, 2, 3, 4)
    ids = [1, 50, 51, 4, 2, 60, 4, 3, 70, 71, 72, 4, 2, 61, 4, 3, 73, 4, 0, 2, 62, 4, 3, 74]
    want = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1]
    assert SD.chat_mask(np.array(ids, np.uint16)).tolist() == want


TOKENIZER = ROOT / "data" / "mix" / "tokenizer.json"


@pytest.mark.skipif(not TOKENIZER.exists(), reason="needs data/mix/tokenizer.json")
def test_sft_data_build(tmp_path):
    """A tiny build: the conversations tokenized as the mix (special tokens atomic), the masks exactly the assistant
    replies with their <|end|>, the pretraining documents whole with mask 1, valid = the held-out conversations."""
    from tokenizers import Tokenizer
    from phase0 import sft_data as SD
    convs = [("<|system|>Be brief.<|end|><|user|>Hi there<|end|><|assistant|>Hello! How can I help?<|end|>"
              "<|user|>Add 2 and 3.<|end|><|assistant|>5<|end|>"),
             "<|user|>Name a colour.<|end|><|assistant|>Blue.<|end|>"] * 5
    (tmp_path / "chat.txt").write_text("<|endoftext|>".join(convs) + "<|endoftext|>")
    (tmp_path / "held.txt").write_text(convs[1] + "<|endoftext|>")
    rng = np.random.default_rng(0)
    pre = np.concatenate([np.append(rng.integers(20, 30000, int(n)), 0) for n in rng.integers(5, 40, 200)])
    pre.astype(np.uint16).tofile(tmp_path / "pre.bin")
    meta = SD.build(tmp_path / "out", tmp_path / "chat.txt", tmp_path / "held.txt", tmp_path / "pre.bin", TOKENIZER,
                    pretrain_frac=0.25, seed=1)
    tok = Tokenizer.from_file(str(TOKENIZER))
    ids = np.fromfile(tmp_path / "out" / "train.bin", np.uint16)
    m = np.fromfile(tmp_path / "out" / "train.mask.bin", np.uint8)
    assert len(ids) == len(m) == meta["train"]["tokens"] and ids[-1] == 0
    n_chat = meta["train"]["chat_tokens"]
    assert 0.2 < meta["train"]["pretrain_tokens"] / (n_chat + meta["train"]["pretrain_tokens"]) < 0.3
    replies, pre_docs, chats = [], 0, 0
    ends = np.flatnonzero(ids == 0)
    for a, b in zip(np.concatenate([[-1], ends[:-1]]), ends):
        d, dm = ids[a + 1:b + 1], m[a + 1:b + 1]
        if d[0] in (SD.SYSTEM, SD.USER):                       # a conversation
            chats += 1
            assert tok.decode(d.tolist(), skip_special_tokens=False) in [c + "<|endoftext|>" for c in convs]
            on = np.flatnonzero(dm)
            runs = np.split(on, np.flatnonzero(np.diff(on) != 1) + 1)
            for r in runs:
                assert d[r[0] - 1] == SD.ASSISTANT and d[r[-1]] == SD.END and not np.isin(d[r[:-1]], SD.MARKERS).any()
                replies.append(tok.decode(d[r].tolist(), skip_special_tokens=False))
            assert dm.sum() == sum(len(r) for r in runs) and dm[-1] == 0
        else:                                                    # a pretraining document, wholly trained
            pre_docs += 1
            assert dm.all() and any(np.array_equal(d, pre[x + 1:x + 1 + len(d)]) for x in np.flatnonzero(pre == 0)[:-1])
    assert chats == 10 and pre_docs == meta["train"]["pretrain_docs"] > 0
    assert sorted(set(replies)) == ["5<|end|>", "Blue.<|end|>", "Hello! How can I help?<|end|>"]
    vi = np.fromfile(tmp_path / "out" / "valid.bin", np.uint16)
    vm = np.fromfile(tmp_path / "out" / "valid.mask.bin", np.uint8)
    assert tok.decode(vi[vm == 1].tolist(), skip_special_tokens=False) == "Blue.<|end|>"
    assert tok.decode(vi.tolist(), skip_special_tokens=False) == convs[1] + "<|endoftext|>"
