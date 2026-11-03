"""Image post-training of the integer hybrid (docs/vlm.md): the image projector "proj" (cfg DI > 0) adds projected
feature rows to the embedding input at the image placeholders, trained with the rest (stage 2) or alone (freeze=1,
stage 1). The spec (tern/intref_hybrid.py: init_proj, image_rows, Trainer forward / backward / freeze) == the
interpreter (tensor code, the gpu kernels' simulation) == compiled CPU == GPU, bit for bit, on small shapes; freeze
leaves every tensor of the language model as it was; `train` / `eval` on a data dir with images (train.img.bin and
the feature store, as phase0/vlm_data.py writes it); the data builder's pieces (int8 rows, documents, masks)."""

import sys

import json

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

from test_hybrid_int import PROG, ROOT, check_state, lines_of, make_dir, needs_metal, on_metal, run
from tern.compiler import build

DI = 24
CFG = [70, 32, 2, 2, 6, 1, 2, 20, 127, DI]      # V D NL H F KVQ B T CQ DI


def eval_fields(out):
    """The fields of the first loss line ("eval DIR DATA LOSS ...") of hybrid_int_train eval's output."""
    return next(ln.split() for ln in out.splitlines() if ln.startswith("eval "))


def make_vlm_dir(d, seed=0, batches=3, cfg=CFG):
    """make_dir's model and batches, cfg with DI, image rows: per window a run of 6 rows (at a random offset) with
    random int8 features and Q24 units (img8.npy, imga.npy), one batch without images."""
    make_dir(d, cfg=cfg[:8], batches=batches, seed=seed)
    np.save(d / "cfg.npy", np.array(cfg, np.int64))
    rng = np.random.default_rng(seed + 100)
    B, T, di = cfg[6], cfg[7], cfg[9]
    f8 = np.zeros((batches, B * T, di), np.int8)
    fa = np.zeros((batches, B * T), np.int64)
    for s in range(batches - 1):
        for b in range(B):
            o = b * T + int(rng.integers(0, T - 6))
            f8[s, o:o + 6] = rng.integers(-127, 128, (6, di))
            fa[s, o:o + 6] = rng.integers(200000, 900000, 6)
    np.save(d / "img8.npy", f8)
    np.save(d / "imga.npy", fa)
    return d


def reference(d, steps, total, warmup, freeze=False):
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=total, warmup=warmup,
                    freeze=freeze)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    f8, fa = np.load(d / "img8.npy").astype(np.int64), np.load(d / "imga.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)], (f8[s % len(f8)], fa[s % len(fa)]))
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state(), tr


def steps_cmd(d, steps, freeze):
    return ["steps", str(d), str(steps), "10", "2", "0", str(IH.LR)] + (["freeze=1"] if freeze else [])


# ---------------------------------------------------------------- the spec

def test_spec_projector():
    """init_proj: int16 masters on +-32512, one row scale giving rows of about the embedding's RMS; image_rows: zero
    rows and units where rows < 0."""
    cfg = IH.Cfg(*CFG)
    rng = np.random.default_rng(0)
    PE, eE = IH.quantize_rows(rng.normal(0, 0.05, (cfg.V, cfg.D)))
    P, e = IH.init_proj(cfg, PE, eE, 0)
    assert P.shape == (cfg.D, DI) and np.abs(P).max() <= IH.QMAX16 and len(set(e.tolist())) == 1
    w = IH.w8(P) * (e[:, None] / 2.0 ** 32)
    out = w @ rng.normal(0, 1, (DI, 4000))                     # rows of RMS 1 -> about the embedding's RMS
    assert 0.8 < out.std() / 0.05 < 1.25
    f8, fa = rng.integers(-127, 128, (10, DI)), rng.integers(1, 1 << 22, 10)
    F8, FA = IH.image_rows([3, -1, 9, -1], f8, fa)
    assert (F8[1] == 0).all() and (F8[3] == 0).all() and FA[1] == 0 and FA[3] == 0
    assert (F8[0] == f8[3]).all() and FA[2] == fa[9]


def test_spec_images_and_freeze(tmp_path):
    """No image rows (FA = 0) == the model without a projector (the same losses and LM updates); the image rows change
    the forward; freeze: the LM's tensors (parameters, momentum, rule states) stay as loaded, the projector trains, the
    clipping norm is the projector's."""
    d = make_vlm_dir(tmp_path / "v", seed=1)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    f8, fa = np.load(d / "img8.npy").astype(np.int64), np.load(d / "imga.npy")
    c0 = IH.Cfg(*CFG[:8])
    plain = IH.Trainer(c0, {k: v for k, v in par.items() if not k.startswith("proj")}, steps=10, warmup=2)
    with_p = IH.Trainer(cfg, par, steps=10, warmup=2)
    a = plain.step(toks[2], tgts[2])
    b = with_p.step(toks[2], tgts[2], (f8[2], fa[2]))           # (batch 2 has no image rows)
    assert a["loss"] == b["loss"]
    sa, sb = plain.state(), with_p.state()
    assert all(np.array_equal(sa[k], sb[k]) for k in sa)
    f_img = IH.Trainer(cfg, par).forward(toks[0], tgts[0], (f8[0], fa[0]))
    f_none = IH.Trainer(cfg, par).forward(toks[0], tgts[0])
    rows = fa[0] > 0
    assert (f_img["layers"][0]["x"][rows] != f_none["layers"][0]["x"][rows]).any()
    assert np.array_equal(f_img["layers"][0]["x"][~rows], f_none["layers"][0]["x"][~rows])

    tr = IH.Trainer(cfg, par, steps=10, warmup=2, freeze=True)
    before = tr.state()
    for s in range(3):
        tr.step(toks[s], tgts[s], (f8[s], fa[s]))
    after = tr.state()
    for k in before:
        assert k.startswith("proj") or np.array_equal(before[k], after[k]), k
    assert all(not np.array_equal(before[k], after[k]) for k in ("proj", "proj.m", "proj.ct"))
    with pytest.raises(AssertionError):
        IH.Trainer(c0, plain.params(), freeze=True)


# ---------------------------------------------------------------- the trainer's paths

@pytest.mark.parametrize("device,freeze", [("cpu", False), ("cpu", True), ("gpu", False), ("gpu", True)])
def test_interpreter_images(tmp_path, device, freeze):
    """3 steps (one batch without images) with the projector: the tensor code and the gpu kernels' simulation == the
    reference, every state array (the projector's too)."""
    d = make_vlm_dir(tmp_path / "v", seed=3)
    lines, state, _ = reference(d, 3, 10, 2, freeze)
    out = run([sys.executable, "-m", "tern", str(PROG)] + steps_cmd(d, 3, freeze), {"TERN_DEVICE": device})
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
@pytest.mark.parametrize("device,freeze", [("cpu", False), ("cpu", True), ("gpu", False), ("gpu", True)])
def test_compiled_images(tmp_path, exe, device, freeze):
    d = make_vlm_dir(tmp_path / "v", seed=5)
    lines, state, _ = reference(d, 3, 10, 2, freeze)
    out = run(CAP + [str(exe)] + steps_cmd(d, 3, freeze), {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_compiled_images_d768_width(tmp_path, exe):
    """The projector at the d768 model's widths (D 768, DI 768: rule16's rows, the GEMMs' 64-tiles), one layer, on the
    GPU, against the reference."""
    cfg = [300, 768, 1, 8, 10, 4, 1, 64, 45, 768]
    d = make_vlm_dir(tmp_path / "v", seed=7, batches=2, cfg=cfg)
    lines, state, _ = reference(d, 2, 10, 2, False)
    out = run(CAP + [str(exe)] + steps_cmd(d, 2, False), {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def write_vlm_data(d, rng, n_train=6000, n_valid=1500, V=70, R=40):
    """A data dir with images: random tokens, runs of 6 image rows (placeholder token 7) every ~50 tokens, masks, and a
    feature store of R rows."""
    d.mkdir()
    for name, n in (("train", n_train), ("valid", n_valid)):
        ids = rng.integers(8, V, n).astype(np.uint16)
        rows = np.full(n, -1, np.int32)
        for o in range(5, n - 10, 50):
            r = int(rng.integers(0, R - 6))
            ids[o:o + 6] = 7
            rows[o:o + 6] = np.arange(r, r + 6)
        ids.tofile(d / f"{name}.bin")
        (ids != 7).astype(np.uint8).tofile(d / f"{name}.mask.bin")
        rows.astype("<i4").tofile(d / f"{name}.img.bin")
    rng.integers(-127, 128, (R, DI)).astype(np.int8).tofile(d / "feats.i8")
    rng.integers(200000, 900000, R).astype("<i4").tofile(d / "feats.unit")
    np.save(d / "feats.npy", np.array([R, DI], np.int64))
    return d


@needs_metal
def test_train_eval_with_images(tmp_path, exe):
    """train on a data dir with images: from= a checkpoint without a projector gets one (cfg DI from the store); a
    frozen run changes only the projector; eval's masked val loss == the reference's on the checkpoint (the windows'
    image rows read from the store)."""
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "eval_tokens=128"]
    env = {"TERN_DEVICE": "gpu"}
    plain = tmp_path / "plain"
    np.random.default_rng(1).integers(0, 70, 8000).astype(np.uint16).tofile(tmp_path / "x.bin")
    (tmp_path / "pd").mkdir()
    for n in ("train", "valid"):
        (tmp_path / "pd" / f"{n}.bin").write_bytes((tmp_path / "x.bin").read_bytes())
    run(CAP + [str(exe), "train", str(plain), f"data={tmp_path / 'pd'}", "tokens=640"] + shape, env)
    data = write_vlm_data(tmp_path / "vd", np.random.default_rng(2))
    base = plain / "step_00010"
    for fr in ("0", "1"):         # (the frozen run with batch=1: from= takes the batch's shape)
        out = run(CAP + [str(exe), "train", str(tmp_path / ("v" + fr)), f"from={base}", f"data={data}", "tokens=320",
                         f"freeze={fr}", "eval_tokens=128", "lr=4000000"] + (["batch=1"] if fr == "1" else []), env)
        assert "no image projector, initialized" in out and "images: train" in out
        assert ("frozen" in out) == (fr == "1")
        cfg = np.load(tmp_path / ("v" + fr) / "cfg.npy").tolist()
        want = np.load(plain / "cfg.npy").tolist() + [127, DI]
        assert cfg == want[:6] + [1 if fr == "1" else 2] + want[7:]
    ck = tmp_path / "v1" / "step_00005"
    for f in sorted(base.glob("*.npy")):
        if not f.name.endswith((".r2hi.npy", ".r2lo.npy", ".ct.npy", ".m.npy")):
            assert f.read_bytes() == (ck / f.name).read_bytes(), f.name
    assert (ck / "proj.npy").exists()
    for ck in (tmp_path / "v0" / "step_00005", tmp_path / "v1" / "step_00005"):
        out = eval_fields(run(CAP + [str(exe), "eval", str(ck), f"data={data}", "eval_tokens=128"], env))
        cfg, par = HD.load_params(ck)
        f8 = np.fromfile(data / "feats.i8", np.int8).reshape(-1, DI)
        fa = np.fromfile(data / "feats.unit", "<i4")
        tot, n = IH.Trainer(cfg, par).evaluate(np.fromfile(data / "valid.bin", np.uint16), 128,
                                                np.fromfile(data / "valid.mask.bin", np.uint8),
                                                np.fromfile(data / "valid.img.bin", "<i4"), (f8, fa))
        assert out[4] == "masked" and int(out[5]) == n
        assert abs(float(out[3]) - tot / 65536 / n) < 1e-9


# ---------------------------------------------------------------- the data builder

def test_int8_rows():
    from phase0 import vlm_data as VD
    f = np.random.default_rng(0).normal(0, 3, (5, VD.DIM)) + 2
    q, a = VD.int8_rows(f)
    assert q.dtype == np.int8 and a.dtype == np.int32 and (np.abs(q).max(axis=1) == 127).all()
    g = f / np.sqrt((f * f).mean(axis=1, keepdims=True))
    assert np.abs(q * (a[:, None] / 2.0 ** 24) - g).max() < 0.03


TOKENIZER = ROOT / "data" / "mix" / "tokenizer.json"


@pytest.mark.skipif(not TOKENIZER.exists(), reason="needs data/mix/tokenizer.json")
def test_documents():
    """A conversation with an image: 64 placeholders (id 7) carrying the image's feature rows where the user turn has
    <image> (or first in the first user turn); mask 1 on the assistant replies through their <|end|>."""
    from tokenizers import Tokenizer

    from phase0 import vlm_data as VD
    d = VD.Docs(Tokenizer.from_file(str(TOKENIZER)))
    d.conversation([("user", "What is this?\n<image>"), ("assistant", "A cat."), ("user", "Sure?"),
                    ("assistant", "Yes.")], 128)
    d.conversation([("user", "Describe the image briefly."), ("assistant", "A dog.")], 640)
    for (ids, m, r), row0 in zip(d.docs, (128, 640)):
        img = np.flatnonzero(r >= 0)
        assert len(img) == VD.ROWS and (ids[img] == VD.IMAGE_ID).all() and (np.diff(img) == 1).all()
        assert r[img].tolist() == list(range(row0, row0 + VD.ROWS)) and (m[img] == 0).all()
        assert ids[0] == 2 and ids[-1] == 0 and m[-1] == 0
        reply = np.flatnonzero(m)
        assert len(reply) > 0 and all(ids[i - 1] in (3,) or m[i - 1] for i in reply)
    ids, _, r = d.docs[1]
    assert np.flatnonzero(r >= 0)[0] == 1                        # the image first, then the prompt
    assert VD.tidy_caption("a man  riding a horse") == "A man riding a horse."


def test_pool():
    from phase0 import siglip_mlx as S
    f = np.arange(16 * 3, dtype=np.float32).reshape(1, 16, 3)      # a 4 x 4 grid of rows
    p = S.pool(f)
    assert p.shape == (1, 4, 3)
    assert np.allclose(p[0, 0], f[0, [0, 1, 4, 5]].mean(axis=0))
    assert np.allclose(p[0, 3], f[0, [10, 11, 14, 15]].mean(axis=0))


ENCODER = ROOT / "data" / "vlm" / "encoder"


@pytest.mark.skipif(not (ENCODER / "model.safetensors").exists(),
                    reason="needs data/vlm/encoder (phase0.vlm_data encoder)")
def test_siglip_matches_transformers(tmp_path):
    """The MLX tower == transformers' SiglipVisionModel (run with
    `uv run --with torch --with transformers python -m pytest tests/test_vlm.py -k siglip`; measured on two COCO
    images: 1.4e-5 relative, max |diff| 8e-4 on values up to 38)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import mlx.core as mx
    from PIL import Image

    from phase0 import siglip_mlx as S
    rng = np.random.default_rng(0)
    paths = []
    for i in range(2):
        p = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 256, (200 + 37 * i, 300, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    m = S.load(ENCODER)
    x = np.stack([S.pixels(p, m) for p in paths])
    proc = transformers.AutoImageProcessor.from_pretrained(ENCODER)
    px = proc(images=[Image.open(p).convert("RGB") for p in paths], return_tensors="np")["pixel_values"]
    assert np.abs(px - x.transpose(0, 3, 1, 2)).max() < 1e-5
    hf = transformers.SiglipVisionModel.from_pretrained(ENCODER).eval()
    with torch.no_grad():
        want = hf(pixel_values=torch.tensor(px)).last_hidden_state.numpy()
    got = np.array(m(mx.array(x)))
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-4


def test_replay_stage(tmp_path):
    """phase0.vlm_data replay: stage 2's documents (their image rows intact) + whole replay documents, shuffled."""
    from phase0 import vlm_data as VD
    rng = np.random.default_rng(0)
    s2 = tmp_path / "vlm" / "stage2"
    s2.mkdir(parents=True)

    def docs(n, base, img):
        ids, m, r = [], [], []
        for i in range(n):
            L = int(rng.integers(3, 9))
            ids += [base + i] * L + [0]
            m += [1] * (L + 1)
            r += ([100 + i] * L if img else [-1] * L) + [-1]
        return np.array(ids, np.uint16), np.array(m, np.uint8), np.array(r, "<i4")

    a, b, c = docs(20, 10, True)
    a.tofile(s2 / "train.bin"), b.tofile(s2 / "train.mask.bin"), c.tofile(s2 / "train.img.bin")
    for f in ("valid.bin", "valid.mask.bin", "valid.img.bin", "tokenizer.json"):
        (s2 / f).write_bytes(b"x")
    (s2 / "meta.json").write_text("{}")
    sft = tmp_path / "sft"
    sft.mkdir()
    a2, b2, _ = docs(30, 1000, False)
    a2.tofile(sft / "train.bin"), b2.tofile(sft / "train.mask.bin")
    a3, _, _ = docs(40, 5000, False)
    a3.tofile(tmp_path / "pre.bin")
    VD.main(["replay", "--root", str(tmp_path / "vlm"), "--replay-sft", str(sft), "--replay-bin",
             str(tmp_path / "pre.bin"), "--replay-chat", "60", "--replay-pretrain", "60"])
    out = tmp_path / "vlm" / "stage2-mix"
    ids = np.fromfile(out / "train.bin", np.uint16)
    img = np.fromfile(out / "train.img.bin", "<i4")
    for d in VD.split_docs(ids, img):
        t = int(d[0][0])
        if t < 1000:
            assert (d[1][:-1] == 100 + t - 10).all()       # an image document keeps its rows
        else:
            assert (d[1] == -1).all()
    meta = json.loads((out / "meta.json").read_text())["train"]
    assert meta["image_docs"] == 20 and 60 <= meta["replay_chat_tokens"] < 60 + 10
    assert sorted(set(ids[ids < 1000].tolist()) - {0}) == list(range(10, 30))
