"""Training corpora (phase0/data.py corpus_dir / set_corpus, phase0/web_data.py build): a corpus directory from
document batches, without the network (the download and parquet reading are the only untested parts)."""

import numpy as np
import pytest

import phase0.data as D
from phase0 import web_data as W

DOCS = [f"Document {i}: the {w} river flows {i % 7} miles to the sea, past {i * 3} houses."
        for i, w in enumerate(["long", "wide", "cold", "slow"] * 60)]


def batches(docs, size=16):
    return lambda: iter([docs[i:i + size] for i in range(0, len(docs), size)])


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "DATA_DIR", tmp_path)
    monkeypatch.setattr(D, "CORPUS", "tinystories")
    monkeypatch.delenv("TERN_CORPUS", raising=False)
    return tmp_path


def test_count():
    assert [W.count(s) for s in ("300M", "2.5B", "4k", "100000")] == [300_000_000, 2_500_000_000, 4000, 100_000]


def test_build_corpus(data_dir):
    out = data_dir / "web"
    n_train, n_valid = W.build(out, batches(DOCS[:200]), batches(DOCS[200:]), vocab_size=400, tokens=3000,
                               valid_tokens=10 ** 6, tokenizer_bytes=4000)
    tok = D.Tokenizer.from_file(str(out / "tokenizer.json"))
    assert tok.get_vocab_size() == 400 and tok.token_to_id(D.EOT) == 0
    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    valid = np.fromfile(out / "valid.bin", dtype=np.uint16)
    assert (len(train), len(valid)) == (n_train, n_valid) and n_train == 3000   # cut at --tokens
    want = [i for d in DOCS[200:] for i in (*tok.encode(d).ids, 0)]
    assert valid.tolist() == want                                               # all of it: docs, <|endoftext|>
    assert tok.decode(train[:len(tok.encode(DOCS[0]).ids)].tolist()) == DOCS[0]

    assert D.set_corpus("web") == "web" and D.CORPUS == "web"
    assert D.vocab_size() == 400 and D.tokenizer_path() == out / "tokenizer.json"
    assert D.TokenStream("valid").tokens.tolist() == want
    x, y = D.TokenStream("train").sample(np.random.default_rng(0), 4, 32)
    assert x.shape == y.shape == (4, 32) and int(x.max()) < 400


def test_reuse_tokenizer(data_dir):
    W.build(data_dir / "a", batches(DOCS), batches(DOCS[:10]), vocab_size=300, tokens=500, tokenizer_bytes=4000)
    W.build(data_dir / "b", batches(DOCS[::-1]), batches(DOCS[:10]), tokens=500, tokenizer=data_dir / "a" / "tokenizer.json")
    assert (data_dir / "a" / "tokenizer.json").read_text() == (data_dir / "b" / "tokenizer.json").read_text()
    assert (data_dir / "a" / "valid.bin").read_bytes() == (data_dir / "b" / "valid.bin").read_bytes()


def test_vocab_limit(data_dir):
    with pytest.raises(SystemExit, match="uint16"):
        W.build(data_dir / "x", batches(DOCS), batches(DOCS), vocab_size=70000)


def test_missing_corpus(data_dir):
    with pytest.raises(SystemExit, match=r"'nope': tokenizer.json, train.bin, valid.bin missing .*phase0.web_data nope"):
        D.set_corpus("nope")
    assert D.CORPUS == "tinystories" and D.corpus_dir() == data_dir and D.corpus_dir("web") == data_dir / "web"


@pytest.mark.skipif(not W.native_ok(), reason="the tern compiler targets ARM64 macOS")
def test_tern_encoder_matches_python(data_dir, monkeypatch):
    """encoder="tern" (examples/tokenize.tern, compiled) writes the same files as HF tokenizers, also when the text
    goes to tern in several pieces and the token budget ends inside one; documents are normalized by doc()."""
    docs = DOCS + [W.doc("  Ünïcödé — “quotes”, emoji 🙂, tabs\t and <|endoftext|> inside.\n\n")] * 3
    monkeypatch.setattr(W, "PIECE_BYTES", 3000)
    W.build(data_dir / "py", batches(docs), batches(docs[:50]), vocab_size=400, tokens=4100, tokenizer_bytes=6000)
    W.build(data_dir / "tern", batches(docs), batches(docs[:50]), tokens=4100, encoder="tern",
            tokenizer=data_dir / "py" / "tokenizer.json")
    for f in ("train.bin", "valid.bin"):
        assert (data_dir / "py" / f).read_bytes() == (data_dir / "tern" / f).read_bytes(), f
    assert len((data_dir / "tern" / "train.bin").read_bytes()) == 2 * 4100
    assert "<|endoftext|>" not in docs[-1] and docs[-1].startswith("Ünïcödé")
