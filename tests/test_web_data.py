"""Training corpora (ternary/corpus.py corpus_dir / set_corpus, phase0/web_data.py build): a corpus directory from
document batches, without the network (the download and parquet reading are the only untested parts)."""

import json
import os

import numpy as np
import pytest
from tokenizers import Tokenizer

import phase0.data as D
from phase0 import web_data as W
from ternary import corpus as C

DOCS = [f"Document {i}: the {w} river flows {i % 7} miles to the sea, past {i * 3} houses."
        for i, w in enumerate(["long", "wide", "cold", "slow"] * 60)]


def batches(docs, size=16):
    return lambda: iter([docs[i:i + size] for i in range(0, len(docs), size)])


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DATA_DIR", tmp_path)
    monkeypatch.setattr(C, "CORPUS", "tinystories")
    monkeypatch.delenv("TERN_CORPUS", raising=False)
    return tmp_path


def test_count():
    assert [W.count(s) for s in ("300M", "2.5B", "4k", "100000")] == [300_000_000, 2_500_000_000, 4000, 100_000]


def test_build_corpus(data_dir):
    out = data_dir / "web"
    n_train, n_valid = W.build(out, batches(DOCS[:200]), batches(DOCS[200:]), vocab_size=400, tokens=3000,
                               valid_tokens=10 ** 6, tokenizer_bytes=4000)
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    assert tok.get_vocab_size() == 400 and tok.token_to_id(C.EOT) == 0
    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    valid = np.fromfile(out / "valid.bin", dtype=np.uint16)
    assert (len(train), len(valid)) == (n_train, n_valid) and n_train == 3000   # cut at --tokens
    want = [i for d in DOCS[200:] for i in (*tok.encode(d).ids, 0)]
    assert valid.tolist() == want                                               # all of it: docs, <|endoftext|>
    assert tok.decode(train[:len(tok.encode(DOCS[0]).ids)].tolist()) == DOCS[0]

    assert C.set_corpus("web") == "web" and C.CORPUS == "web" and D.CORPUS == "web"  # (the phase0.data shim follows)
    assert C.vocab_size() == 400 and C.tokenizer_path() == out / "tokenizer.json"
    assert C.TokenStream("valid").tokens.tolist() == want
    x, y = C.TokenStream("train").sample(np.random.default_rng(0), 4, 32)
    assert x.shape == y.shape == (4, 32) and int(x.max()) < 400


def test_reuse_tokenizer(data_dir):
    W.build(data_dir / "a", batches(DOCS), batches(DOCS[:10]), vocab_size=300, tokens=500, tokenizer_bytes=4000)
    W.build(data_dir / "b", batches(DOCS[::-1]), batches(DOCS[:10]), tokens=500, tokenizer=data_dir / "a" / "tokenizer.json")
    assert (data_dir / "a" / "tokenizer.json").read_text() == (data_dir / "b" / "tokenizer.json").read_text()
    assert (data_dir / "a" / "valid.bin").read_bytes() == (data_dir / "b" / "valid.bin").read_bytes()


def test_vocab_limit(data_dir):
    with pytest.raises(SystemExit, match="2\\^20"):
        W.build(data_dir / "x", batches(DOCS), batches(DOCS), vocab_size=(1 << 20) + 1)
    with pytest.raises(SystemExit, match="2\\^18"):
        W.build(data_dir / "x", batches(DOCS), batches(DOCS), vocab_size=300000, encoder="tern")


@pytest.mark.skipif(not W.native_ok(), reason="the tern compiler targets ARM64 macOS")
def test_trit11_corpus_tern_encoder(data_dir):
    """encoder="tern" into a trit11 corpus (vocab_size above 65536 up to 3^11) writes the ids HF's encoder does, packed
    the same way (5 ids in 11 bytes)."""
    W.build(data_dir / "a", batches(DOCS), batches(DOCS[:10]), vocab_size=300, tokens=500, tokenizer_bytes=4000)
    for enc in ("python", "tern"):
        W.build(data_dir / enc, batches(DOCS), batches(DOCS[:10]), vocab_size=177147, tokens=500,
                tokenizer=data_dir / "a" / "tokenizer.json", encoder=enc)
    for f in ("train.bin", "valid.bin"):
        assert (data_dir / "python" / f).read_bytes() == (data_dir / "tern" / f).read_bytes()
    assert len((data_dir / "tern" / "train.bin").read_bytes()) == 11 * 500 // 5


def test_wide_corpora(data_dir):
    """A vocabulary above 65536 gets trit11 token files up to 3^11 and uint32 above (meta.json "dtype"), read back
    as the same ids."""
    W.build(data_dir / "a", batches(DOCS), batches(DOCS[:10]), vocab_size=300, tokens=500, tokenizer_bytes=4000)
    a = np.fromfile(data_dir / "a" / "valid.bin", np.uint16)
    for name, vocab, fmt in (("w", 177147, "trit11"), ("u", 177148, "uint32")):
        W.build(data_dir / name, batches(DOCS), batches(DOCS[:10]), vocab_size=vocab, tokens=500,
                tokenizer=data_dir / "a" / "tokenizer.json")
        assert json.loads((data_dir / name / "meta.json").read_text())["dtype"] == fmt
        assert C.token_format(data_dir / name) == fmt and C.token_dtype(data_dir / name) == np.uint32
        assert C.read_tokens(data_dir / name / "valid.bin").tolist() == a.tolist()
        assert C.TokenStream("valid", name).tokens.tolist() == a.tolist()
    assert C.token_dtype(data_dir / "a") == np.uint16
    assert os.path.getsize(data_dir / "u" / "valid.bin") == 4 * len(a)


def test_missing_corpus(data_dir):
    with pytest.raises(SystemExit, match=r"'nope': tokenizer.json, train.bin, valid.bin missing .*phase0.web_data nope"):
        C.set_corpus("nope")
    assert C.CORPUS == "tinystories" and C.corpus_dir() == data_dir and C.corpus_dir("web") == data_dir / "web"


@pytest.mark.skipif(not W.native_ok(), reason="the tern compiler targets ARM64 macOS")
def test_tern_encoder_matches_python(data_dir, monkeypatch):
    """encoder="tern" (examples/train_tokenizer.tern and examples/tokenize.tern, compiled) writes the same files as
    HF tokenizers: the same tokenizer.json and tokens, also when the text goes to tern in several pieces
    and the token budget ends inside one; documents are normalized by doc()."""
    docs = DOCS + [W.doc("  Ünïcödé — “quotes”, emoji 🙂, tabs\t and <|endoftext|> inside.\n\n")] * 3
    monkeypatch.setattr(W, "PIECE_BYTES", 3000)
    W.build(data_dir / "py", batches(docs), batches(docs[:50]), vocab_size=400, tokens=4100, tokenizer_bytes=6000)
    W.build(data_dir / "tern", batches(docs), batches(docs[:50]), vocab_size=400, tokens=4100, tokenizer_bytes=6000,
            encoder="tern")
    for f in ("train.bin", "valid.bin"):
        assert (data_dir / "py" / f).read_bytes() == (data_dir / "tern" / f).read_bytes(), f
    tok = [json.loads((data_dir / d / "tokenizer.json").read_text()) for d in ("py", "tern")]
    assert tok[0] == tok[1]                     # (HF writes it indented, tern compact)
    assert len((data_dir / "tern" / "train.bin").read_bytes()) == 2 * 4100
    assert "<|endoftext|>" not in docs[-1] and docs[-1].startswith("Ünïcödé")


@pytest.mark.skipif(not W.native_ok(), reason="the tern compiler targets ARM64 macOS")
@pytest.mark.parametrize("vocab", [300, 700])
def test_tern_trainer_matches_hf(tmp_path, vocab):
    """examples/bpe_train.tern is HF's BpeTrainer: the same tokenizer.json on text with repeated
    letters ("aaaa": overlapping pairs), digits, punctuation, Unicode, whitespace runs, and a vocabulary larger than
    the text supports (the trainer stops when no pair is left)."""
    rng = np.random.default_rng(1)
    words = ["aaaa", "aaa", "banana", "Ünïcödé", "🙂🙂", "   ", "\n\n", "x1", "2024", "it's", "—", "ab", "ba"]
    docs = [" ".join(rng.choice(words, rng.integers(1, 30))) for _ in range(200)] + DOCS[:40]
    docs = [d for d in map(W.doc, docs) if d]
    D.bpe_tokenizer(docs, vocab, tmp_path / "hf.json")
    W.train_tokenizer_tern(docs, vocab, tmp_path / "tern.json")
    assert json.load(open(tmp_path / "tern.json")) == json.load(open(tmp_path / "hf.json"))


@pytest.mark.skipif(not W.native_ok(), reason="the tern compiler targets ARM64 macOS")
def test_tern_trainer_specials_match_hf(tmp_path):
    """Special tokens after <|endoftext|> (train_tokenizer.tern's 6th argument) are ids 1, 2, ... and count toward
    the vocabulary, as HF's BpeTrainer(special_tokens=[...]) does; the encoder splits them out whole."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    specials = ["<|user|>", "<|end|>", "<|reserved_0|>"]
    docs = [d for d in map(W.doc, DOCS[:120]) if d]
    hf = Tokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    hf.decoder = decoders.ByteLevel()
    hf.train_from_iterator(docs, trainer=trainers.BpeTrainer(
        vocab_size=350, special_tokens=[D.EOT, *specials], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    hf.save(str(tmp_path / "hf.json"))
    txt = tmp_path / "t.txt"
    txt.write_text("".join(d + D.EOT for d in docs))
    W.run_tern("train_tokenizer", txt, tmp_path / "tern.json", 350, 2, 0, ",".join(specials))
    tern = json.load(open(tmp_path / "tern.json"))
    assert tern == json.load(open(tmp_path / "hf.json"))
    assert [t["id"] for t in tern["added_tokens"]] == [0, 1, 2, 3] and len(tern["model"]["vocab"]) == 350
    assert hf.encode("<|user|>the river<|end|>").ids[0] == 1
    # examples/tokenize.tern: special tokens inside a document are their ids, the text between them ordinary text
    chats = ["<|user|>the river<|end|><|assistant|> flows, 3 miles<|end|>", "a <|reserved_0|>< |end|><|user|",
             "<|end|>", "  <|user|>x  <|end|>\n", "<<|user|>|>"] + docs[:5]
    txt.write_text("".join(d + D.EOT for d in chats))
    W.run_tern("tokenize", tmp_path / "tern.json", txt, tmp_path / "t.bin", 2)
    want = [i for e in hf.encode_batch([c.strip() for c in chats]) for i in (*e.ids, 0)]
    assert np.fromfile(tmp_path / "t.bin", dtype=np.uint16).tolist() == want
    assert want[0] == 1 and want.count(1) == 3 and want.count(3) == 1      # <|user|> and <|reserved_0|> whole


@pytest.mark.skipif(not W.native_ok(), reason="the tern compiler targets ARM64 macOS")
def test_tern_trainer_interpreted_equals_compiled(tmp_path):
    """The interpreter (the reference semantics) writes the same tokenizer.json as the compiled trainer."""
    import subprocess
    import sys
    txt = tmp_path / "t.txt"
    txt.write_text("".join(d + D.EOT for d in DOCS[:60]))
    r = subprocess.run([sys.executable, "-m", "tern", str(W.PROGRAMS["train_tokenizer"][0]), str(txt),
                        str(tmp_path / "i.json"), "330", "2"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    W.run_tern("train_tokenizer", txt, tmp_path / "c.json", 330, 2)
    assert (tmp_path / "i.json").read_bytes() == (tmp_path / "c.json").read_bytes()
