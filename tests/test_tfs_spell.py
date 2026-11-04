"""The speller (docs/tfs_spell.md): the compiled net examples/wire/spell_net.tern against its spec tfs/spell.py on random
sessions and edge cases (at every position it forces exactly the spec's token or is silent, every attention read
exact, the incremental decoder equal to the forward), the letter table from tokenizers of three kinds, and the speller
merged beside the filesystem (the base logits where every tool is silent, the composite spec's token elsewhere)."""

import json

import numpy as np
import pytest

from tfs import circuit as CI
from tfs import spell as SP
from tfs import tools as TL

WORDS = ["strawberry", "banana", "mississippi", "a", "i", "cat", "straw", "berry", "Paris", "it's", "x9", "filesystem",
         "bookkeeper", "q", "zz", "rhythm", "ok", "you", "the", "tokyo"]
TEXTS = [None] * 5 + ["!", ",", ".", "?"] + WORDS + [f"w{i}" for i in range(70 - 9 - len(WORDS))]
V0 = len(TEXTS)


def word_id(w):
    return TEXTS.index(w)


@pytest.fixture(scope="module")
def spell(tmp_path_factory):
    d = tmp_path_factory.mktemp("spell_net")
    lay = SP.Layout(V0, TEXTS)
    out = SP.export(d, lay, V0 + SP.S)
    assert "spell net" in out
    return CI.Circuit(d, SP.features(lay), V0 + SP.S), lay


def check(net, lay, toks, want=None):
    want = want if want is not None else SP.forced(lay, toks)
    f = net.forward(toks)
    fired = 0
    for p, w in enumerate(want):
        code, fire = f["code"][p], int(f["fire"][p])
        if w is None:
            assert fire == 0 and not code.any(), f"position {p}: the net is not silent"
            assert f["notfire"][p] == net.nb
        else:
            assert fire == 1 and np.all(np.abs(code) == 1), f"position {p}: no forced token (want {w})"
            assert net.decode_code(code) == w, f"position {p}: {net.decode_code(code)} != {w}"
            fired += 1
    for h in net.heads:                    # every head's target is at or before the position: every read is exact
        assert f["exact"][h.name].all(), f"head {h.name}: an inexact read"
    return fired, len(toks) - fired


def answer(lay, call):
    toks = [0, 5, *call]
    sp = SP.Spec(lay)
    nxt = None
    for t in toks:
        nxt = sp.feed(t)
    out = []
    while nxt is not None:
        out.append(nxt)
        toks.append(nxt)
        nxt = sp.feed(nxt)
    return toks, out


def text(lay, out):
    names = {lay.DONE: "$", lay.ERR: "E", **{t: str(v) for v, t in enumerate(lay.digits)},
             **{t: SP.ABC[i] for i, t in enumerate(lay.letters)}}
    return "".join(names[t] for t in out)


def test_table():
    lay = SP.Layout(V0, TEXTS)
    assert lay.K == 11 and lay.lets[word_id("Paris")] == [16, 1, 18, 9, 19]
    assert word_id("it's") not in lay.lets and word_id("x9") not in lay.lets and 5 not in lay.lets
    assert lay.letters[0] == word_id("a") and lay.letters[8] == word_id("i") and lay.letters[16] == word_id("q")
    assert lay.letters[1] == lay.own_letters[1] and lay.digits == lay.own_digits
    assert lay.letter[word_id("a")] == 1 and word_id("cat") not in lay.letter


def test_spec_examples(spell):
    net, lay = spell
    W = lambda *ws: [word_id(w) for w in ws]  # noqa: E731
    cases = [
        (lay.call("count", W("strawberry"), lay.own_letters[17]), "3$"),                 # r
        (lay.call("count", W("straw", "berry"), lay.own_letters[17]), "3$"),             # two tokens
        (lay.call("count", W("mississippi"), lay.own_letters[18]), "4$"),
        (lay.call("count", W("mississippi"), word_id("i")), "4$"),                        # X a base token
        (lay.call("count", W("rhythm"), word_id("a")), "0$"),
        (lay.call("spell", W("strawberry")), "strawberry$"),
        (lay.call("spell", W("Paris")), "paris$"),
        (lay.call("rev", W("straw", "berry")), "yrrebwarts$"),
        (lay.call("len", W("mississippi")), "11$"),
        (lay.call("len", W("filesystem", "bookkeeper", "filesystem", "bookkeeper", "filesystem", "bookkeeper",
                           "filesystem", "mississippi")), "81$"),
        (lay.call("at", W("strawberry"), 3), "r$"),
        (lay.call("at", W("strawberry"), 10), "y$"),
        (lay.call("at", W("strawberry"), 11), "E"),
        (lay.call("at", W("strawberry"), 0), "E"),
        (lay.call("at", W("bookkeeper", "bookkeeper"), 12), "o$"),
        (lay.call("spell", lay.word("ok") + W("cat")), "okcat$"),                        # the tool's letters
        (lay.call("spell", W("it's")), "E"),
        (lay.call("count", W("cat"), word_id("cat")), "E"),                              # X not one letter
    ]
    toks = [0]
    for call, want in cases:
        t, out = answer(lay, call)
        assert text(lay, out) == want, (call, text(lay, out))
        toks += t[1:]
    fired, _ = check(net, lay, toks)
    assert fired == sum(len(w) for _, w in cases)


def test_malformed(spell):
    net, lay = spell
    w, d, x = word_id("cat"), lay.own_digits, lay.own_letters
    bad = [[lay.SPELL, lay.EQ], [lay.EQ], [lay.SPELL, lay.IN, w, lay.EQ], [lay.COUNT, w, lay.EQ],
           [lay.COUNT, lay.IN, w, lay.EQ], [lay.COUNT, x[0], x[1], lay.IN, w, lay.EQ], [lay.AT, lay.IN, w, lay.EQ],
           [lay.AT, d[1], d[2], d[3], lay.IN, w, lay.EQ], [lay.AT, d[1], x[0], lay.IN, w, lay.EQ],
           [lay.SPELL, *[w] * (SP.M + 1), lay.EQ], [lay.SPELL, w, 5, lay.EQ], [lay.SPELL, w, lay.DONE, lay.EQ],
           [lay.REV, w, lay.EQ, w, lay.EQ], [lay.IN, w, lay.EQ], [lay.LEN, w, lay.SPELL, lay.EQ],
           [lay.COUNT, x[0], lay.IN, lay.IN, w, lay.EQ]]
    toks = [0]
    for b in bad:
        toks += [3, *b]
        want = SP.forced(lay, toks)
        assert want[-1] == lay.ERR, b
        toks.append(lay.ERR)
    check(net, lay, toks)
    # an answer the transcript does not follow: the rest of it at the same offsets, then silence
    toks2 = [0, *lay.call("spell", [word_id("banana")]), 5, 6, 7, 8, 9, 10, 11, 12, 13]
    want = SP.forced(lay, toks2)
    assert text(lay, [t for t in want if t is not None]) == "banana$"
    check(net, lay, toks2, want)


def test_sessions(spell):
    net, lay = spell
    rng = np.random.default_rng(0)
    fired = silent = 0
    for _ in range(12):
        toks = SP.session(lay, rng, n_calls=int(rng.integers(4, 12)))
        a, b = check(net, lay, toks)
        fired, silent = fired + a, silent + b
    assert fired > 300 and silent > 500


def test_every_word(spell):
    """Every word token of the table, every call kind, every index and letter."""
    net, lay = spell
    toks = [0]
    for t in sorted(lay.lets):
        if t >= V0:
            continue
        n = len(lay.lets[t])
        calls = [lay.call(k, [t]) for k in ("spell", "rev", "len")]
        calls += [lay.call("at", [t], k) for k in range(1, n + 1)]
        calls += [lay.call("count", [t], lay.own_letters[v - 1]) for v in sorted(set(lay.lets[t]))[:3]]
        for c in calls:
            toks += answer(lay, c)[0][1:]
    check(net, lay, toks)


def test_base_answer_tokens(tmp_path):
    """Letters and digits mapped to base-vocabulary tokens (a tokenizer with "0".."9" and every letter)."""
    texts = [None] + [str(v) for v in range(10)] + list(SP.ABC) + ["hello", "Ġworld", "llo"]
    lay = SP.Layout(len(texts), texts)
    assert lay.digits == list(range(1, 11)) and lay.letters == list(range(11, 37))
    SP.export(tmp_path, lay, lay.lo + SP.S)
    net = CI.Circuit(tmp_path, SP.features(lay), lay.lo + SP.S)
    t, out = answer(lay, lay.call("count", [37, 39, 38], 22))           # l in hello llo world
    assert out == [lay.digits[5], lay.DONE]
    t2, out2 = answer(lay, lay.call("spell", [38]))
    assert out2 == [lay.letters[i] for i in (22, 14, 17, 11, 3)] + [lay.DONE]
    check(net, lay, t + t2[1:])
    check(net, lay, SP.session(lay, np.random.default_rng(4), n_calls=8))


def test_decoder(spell):
    net, lay = spell
    toks = SP.session(lay, np.random.default_rng(1), n_calls=6)
    f = net.forward(toks)
    d = net.decoder()
    for p, t in enumerate(toks):
        code, fire, notfire = d.step(t)
        assert np.array_equal(code, f["code"][p]) and fire == f["fire"][p] and notfire == f["notfire"][p]


def test_token_texts(tmp_path):
    """The letter table from tokenizer.json files of three kinds: word-level, byte-level BPE, WordPiece."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    corpus = ["the strawberry is red", "spell banana backwards", "hello world"] * 20
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk.save(str(tmp_path / "bpe.json"))
    texts = SP.token_texts(tmp_path / "bpe.json")
    assert texts[0] is None
    lay = SP.Layout(len(texts), texts)
    ids = tk.encode("strawberry").ids
    assert [SP.ABC[v - 1] for t in ids for v in lay.lets[t]] == list("strawberry")
    assert any(s == " strawberry" for s in texts if s)
    wl = tmp_path / "wl.json"
    wl.write_text(json.dumps({"model": {"type": "WordLevel", "vocab": {"<|end|>": 0, "cat": 1, "##s": 2}},
                              "added_tokens": [{"id": 0, "content": "<|end|>", "special": True}]}))
    t2 = SP.token_texts(wl)
    assert t2[0] is None and SP.letters_of(t2[2]) == [19]


def small_step(d):
    """A tiny hybrid checkpoint of vocabulary V0, trained one step (tests/test_tfs_tools.py's configuration)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tests.test_tfs_tools import SMALL
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    V, D, NL, H, F = SMALL[:5]
    assert V == V0
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    w = rng.integers(0, V, (c.N + 1,))
    tr.step(w[:-1], w[1:])
    G.save_trainer(tr, d)
    return d


def followed(ts, toks):
    """toks with every forced token of the composite spec inserted where it is due."""
    specs = [t.spec() for t in ts.tools]
    out, nxt = [], None

    def put(x):
        nonlocal nxt
        out.append(x)
        nxt = next((g for g in [s.feed(x) for s in specs] if g is not None), None)
    for x in toks:
        while nxt is not None:
            put(nxt)
        put(x)
    while nxt is not None:
        put(nxt)
    return out


def test_merged(tmp_path):
    """The speller added to a filesystem-merged step (blocks: fs, spell; the filesystem's ids unchanged): the old
    tokens' logits bit for bit; where every tool is silent the base logits on every token a model writes and B nb
    lower on the reserved ones; elsewhere the composite spec's token is the argmax. A file whose text holds a speller
    call is quoted when read back (the filesystem has priority)."""
    from tern import intref as R
    from tfs import merge as MG
    from tfs import model as FM
    from tfs import ref
    src = small_step(tmp_path / "run" / "step_00001")
    mid, out = tmp_path / "fs" / "step_00001", tmp_path / "sp" / "step_00001"
    MG.merge(src, mid, log=lambda s: None)
    MG.merge(mid, out, log=lambda s: None, tools=["spell"], configs={"spell": {"texts": TEXTS}})
    assert MG.check(mid, out, k=3) > 0
    m = FM.ToolModel(out)
    ts = m.tools
    assert [(t.kind, t.lo) for t in ts.tools] == [("fs", V0), ("spell", V0 + ref.S)]
    sp, fs = ts.get("spell").lay, ts.get("fs").lay
    W = [word_id("straw"), word_id("berry")]
    quoted = sp.call("count", W, sp.own_letters[17])
    toks = followed(ts, [0, 7, *sp.call("spell", W), 3, *sp.call("at", W, 4), 8, fs.WRITE, 9, fs.TEXT, *quoted,
                         fs.END, fs.READ, 9, fs.END, *sp.call("rev", W[:1]), 6])
    want = ts.forced(toks)
    d = m.decoder(tmax=len(toks))
    res = ts.M == -1
    n = {"fs": 0, "spell": 0}
    both = 0
    for p, t in enumerate(toks):
        lg = d.step(t)
        base = d.last[0]
        if want[p] is None:
            assert all(f == 0 for _, f in d.outs.values())
            assert np.array_equal(lg[~res], base[~res])
            assert np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32))
        else:
            assert int(np.argmax(lg)) == want[p]
            assert np.sort(lg)[-1] - np.sort(lg)[-2] > TL.B
            n[next(k for k, (_, f) in d.outs.items() if f)] += 1
            both += int(all(f for _, f in d.outs.values()))
    # spell (10 letters, done), at, the call written into the file (answered while written), rev; the quoted eq read
    # back with its answer: both fire at the eq and the digit (the filesystem has priority)
    assert n["spell"] == 11 + 2 + 2 + 6 and n["fs"] > len(quoted) and both == 2
