"""tfs: a filesystem compiled into exact ternary-weight layers (docs/tfs.md). The net (examples/wire/fs_net.tern) is
checked against the spec (tfs/ref.py) on random sessions: at every position it forces exactly the spec's token or is
silent (output code and fire bit exactly 0); every read it depends on is an exact hard read through the integer
softmax; the incremental decoder is the teacher-forced forward; the 32-file limit; mounted files paged in from a disk
image. Then the merged model (tfs/merge.py, tfs/model.py): a hybrid checkpoint grown by the special tokens has the
source's logits bit for bit, and with the net beside it the logits are the base's wherever the net is silent."""

import numpy as np
import pytest

from tfs import net as N
from tfs import ref

V0 = 70


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    d = tmp_path_factory.mktemp("tfs_net")
    out = N.export(d, V0)
    assert "19 attention heads" in out
    return N.Net(d)


def check(net, toks, want=None, virtual=None, disk=None):
    """The net against the spec on one transcript: (forced positions, silent positions)."""
    want = want if want is not None else ref.forced(net.lay, toks, disk)
    f = net.forward(toks, virtual=virtual)
    fired = 0
    for p, w in enumerate(want):
        code, fire = f["code"][p], int(f["fire"][p])
        if w is None:
            assert fire == 0 and not code.any(), f"position {p}: the net is not silent"
            assert f["notfire"][p] == net.nb
        else:
            assert fire == 1 and np.all(np.abs(code) == 1), f"position {p}: no forced token"
            assert net.decode_code(code) == w, f"position {p}: {net.decode_code(code)} != {w}"
            fired += 1
    for h in net.heads:                              # every read the cases depend on is exact
        e = f["exact"][h.name]
        used = np.ones(len(toks), bool) if h.tgt is None else net.target(h, f["vals"]) <= np.arange(len(toks))
        if h.name == "copy" and virtual:
            used |= net.target(h, f["vals"]) >= net.VB
        assert e[used].all(), f"head {h.name}: an inexact read"
    return fired, len(toks) - fired


def test_sessions(net):
    rng = np.random.default_rng(0)
    fired = silent = 0
    for s in range(12):
        vocab = range(1, 12) if s % 2 else None      # small vocabularies: paths and texts collide often
        toks = ref.session(net.lay, rng, n_calls=int(rng.integers(5, 30)), vocab=vocab)
        a, b = check(net, toks)
        fired, silent = fired + a, silent + b
    assert fired > 300 and silent > 1000


def test_spec_examples(net):
    lay = net.lay
    p, q = [5, 6], [7]
    toks = [0, 9, lay.WRITE, *p, lay.TEXT, 11, 12, lay.END, lay.new(0), 3, lay.READ, *p, lay.END, lay.DATA, 11, 12,
            lay.DONE, lay.READ, *q, lay.END, lay.NONE, lay.WRITE, *q, lay.TEXT, lay.END, lay.new(1),
            lay.WRITE, *p, lay.TEXT, 13, lay.END, lay.ok(0), lay.LIST, lay.END, lay.item(0), *p, lay.item(1), *q,
            lay.DONE, lay.READ, *p, lay.END, lay.DATA, 13, lay.DONE, lay.READ, *q, lay.END, lay.DATA, lay.DONE,
            lay.END, lay.ERR, lay.WRITE, lay.TEXT, 4, lay.END, lay.ERR, lay.LIST, 4, lay.END, lay.ERR]
    want = ref.forced(lay, toks)
    assert all(toks[p + 1] == w for p, w in enumerate(want[:-1]) if w is not None)
    assert sum(w is not None for w in want) == 22
    check(net, toks, want)


def test_decoder(net):
    toks = ref.session(net.lay, np.random.default_rng(1), n_calls=15)
    f = net.forward(toks)
    d = net.decoder()
    for p, t in enumerate(toks):
        code, fire, notfire = d.step(t)
        assert np.array_equal(code, f["code"][p]) and fire == f["fire"][p] and notfire == f["notfire"][p]
    assert np.array_equal(np.stack(d.cols, 1), f["vals"])


def test_full(net):
    lay = net.lay
    rng = np.random.default_rng(2)
    paths = [tuple(int(x) for x in rng.choice(np.arange(1, V0), 8 if i % 4 == 0 else 2, replace=False))
             for i in range(34)]
    sp, toks = ref.Spec(lay), [0]
    sp.feed(0)

    def put(ts):
        for t in ts:
            toks.append(t)
            sp.feed(t)
            while sp.queue:
                toks.append(sp.queue[0])
                sp.feed(sp.queue[0])

    for i, p in enumerate(paths):
        put([lay.WRITE, *p, lay.TEXT, 7, i % 50 + 1, lay.END])
    put([lay.LIST, lay.END])
    put([lay.READ, *paths[33], lay.END])
    put([lay.WRITE, *paths[5], lay.TEXT, 9, lay.END])
    put([lay.READ, *paths[5], lay.END])
    assert len(sp.files) == ref.NF and toks.count(lay.ERR) == 2 and lay.NONE in toks
    check(net, toks)


def test_mount(net):
    """Files mounted from an image (tfs/disk.py): stubs in the context, the text paged into the copy head's keys."""
    from tfs import disk
    lay = net.lay
    files = [((5, 6), (11, 12, 13)), ((7,), ()), ((8, 9, 10), tuple(range(20, 60)))]
    pre = disk.mount_prefix(lay, files)
    virtual = disk.virtual_entries(net, files)
    toks = [0, *pre, 3, lay.READ, 8, 9, 10, lay.END]
    sp = ref.Spec(lay, disk=dict(files))
    want = [sp.feed(t) for t in toks]
    while sp.queue:
        toks.append(sp.queue[0])
        want.append(sp.feed(sp.queue[0]))
    for extra in ([lay.WRITE, 7, lay.TEXT, 33, lay.END], [lay.READ, 7, lay.END], [lay.READ, 5, 6, lay.END],
                  [lay.LIST, lay.END]):
        for t in extra:
            toks.append(t)
            want.append(sp.feed(t))
            while sp.queue:
                toks.append(sp.queue[0])
                want.append(sp.feed(sp.queue[0]))
    assert toks[toks.index(lay.DATA) + 1:toks.index(lay.DATA) + 41] == list(range(20, 60))
    check(net, toks, want, virtual=virtual)
    d = N.Decoder(net, virtual)                      # paged in incrementally as well
    f = net.forward(toks, virtual=virtual)
    for p, t in enumerate(toks):
        code, fire, _ = d.step(t)
        assert np.array_equal(code, f["code"][p]) and fire == f["fire"][p]


# ------------------------------------------------------------------ the merged model

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("tfs_merge")
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    V, D, NL, H, F = SMALL[:5]
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    for _ in range(2):
        w = rng.integers(0, V, (c.N + 1,))
        tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00002"
    G.save_trainer(tr, src)
    out = d / "fs" / "step_00002"
    M.merge(src, out, log=lambda s: None)
    return src, out


def test_merge_exact(merged):
    from tfs import merge as M
    src, out = merged
    assert M.check(src, out, k=4) > 0
    from grow import core as G
    E, E2 = np.load(src / "E.npy"), np.load(out / "E.npy")
    assert E2.shape[0] == V0 + ref.S and np.array_equal(E2[:V0], E) and np.abs(E2[V0:]).max() > 0


def test_merged_silent_and_forced(merged):
    """The merged decoder on a session: where the net is silent, every token the model may write has the base logit
    (the reserved ones B nb lower); where it fires, the forced token is the argmax by a margin of ~2B."""
    from tfs import model as FM
    _, out = merged
    m = FM.FSModel(out)
    lay = m.lay
    toks = ref.session(lay, np.random.default_rng(3), n_calls=6, max_text=3)[:200]
    want = ref.forced(lay, toks)
    d = m.decoder(tmax=len(toks))
    em = lay.v0 + ref.EMIT
    for p, t in enumerate(toks):
        lg = d.step(t)
        base, fire, _ = d.last
        if want[p] is None:
            assert fire == 0 and np.array_equal(lg[:em], base[:em])
            assert np.array_equal(lg[em:], R_sat(base[em:] - N.B * m.net.nb))
        else:
            assert int(np.argmax(lg)) == want[p]
            assert np.sort(lg)[-1] - np.sort(lg)[-2] > N.B


def R_sat(x):
    from tern import intref as R
    return R.sat(x, 32)


def test_chat_backend(merged, tmp_path):
    """tfs/chat.py: a conversation with a mounted image; the panel's state is the files decoded from the net, and
    Save writes them back."""
    from chat.engine import open_backend
    from chat.sampling import Params
    from tfs import disk
    _, out = merged
    img = tmp_path / "a.tfs"
    disk.save(img, V0, [((5, 6), (11, 12)), ((7,), (13,))])
    b = open_backend("ref", str(out), str(img))
    assert b.info["fs"]
    lay = b.m.lay
    prompt = [0, 3, lay.READ, 5, 6, lay.END]                 # the prompt itself makes a read: forced DATA ...
    evs = list(b.generate(prompt, Params(max_new=4, temp=0.0, top_k=0, stop=())))
    got = [e["id"] for e in evs if e["type"] == "token"]
    assert got == [lay.DATA, 11, 12, lay.DONE]               # ... and the paged text, copied
    st = b.state()
    assert [(f["path"], f["tokens"], f["paged"]) for f in st["files"]] == [(str((5, 6)), 2, True), (str((7,)), 1, False)]
    assert st["disk_reads"] == 1                             # file 1 was never read from disk
    assert b.save(tmp_path / "b.tfs")["files"] == 2 and disk.load(tmp_path / "b.tfs") == disk.load(img)


def test_chat_persist(merged, tmp_path):
    """--fs-persist with --fs-dir (tfs/chat.py): one image per user, written back atomically after every reply; a new
    conversation mounts what the last one wrote, a continued one keeps its snapshot (its history holds its writes)."""
    from chat.engine import open_backend
    from chat.sampling import Params
    from tfs import chat as TC
    from tfs import disk
    _, out = merged
    d = tmp_path / "users"
    b = open_backend("ref", str(out), fs_persist=True, fs_dir=str(d))
    lay = b.m.lay
    P = lambda n: Params(max_new=n, temp=0.0, top_k=0, stop=())          # noqa: E731 - n: the forced tokens only

    def run(prompt, n, user, session):
        b.bind(user, session)
        return [e["id"] for e in b.generate(prompt, P(n)) if e["type"] == "token"]

    w1 = [0, 3, lay.WRITE, 5, 6, lay.TEXT, 11, 12, lay.END]
    assert run(w1, 1, "alice", "c1") == [lay.new(0)]
    assert disk.load(d / "alice.tfs") == (V0, [((5, 6), (11, 12))])
    assert not (d / "bob.tfs").exists()
    # conversation 2 mounts alice's image: the read is answered from disk
    r = [0, 3, lay.READ, 5, 6, lay.END]
    assert run(r, 4, "alice", "c2") == [lay.DATA, 11, 12, lay.DONE]
    assert TC.load_reads(d / "alice.tfs") == {(5, 6): 1}
    st = b.state("alice")
    assert st["persist"] and st["files"][0]["reads"] == 1 and st["disk_reads"] == 1
    # bob has his own (empty) filesystem
    assert run(r, 1, "bob", "c3") == [lay.NONE] and disk.load(d / "bob.tfs") == (V0, [])
    # conversation 2 continues: an overwrite of file 0, then a read; the snapshot is kept (no second stub)
    h = r + [lay.DATA, 11, 12, lay.DONE]
    old = disk.Image(d / "alice.tfs")
    w2 = h + [3, lay.WRITE, 5, 6, lay.TEXT, 13, lay.END]
    assert run(w2, 1, "alice", "c2") == [lay.ok(0)]
    assert disk.load(d / "alice.tfs") == (V0, [((5, 6), (13,))])
    assert old.text(0) == (11, 12)                           # an image open before the save still reads its version
    assert run(w2 + [lay.ok(0), 3, *r[2:]], 3, "alice", "c2") == [lay.DATA, 13, lay.DONE]
    assert len(b.state("alice")["files"]) == 1
    # a closed generator (the server stops at a stop token) still writes back
    g = (b.bind("alice", "c4"), b.generate([0, 3, lay.WRITE, 7, lay.TEXT, 14, lay.END], P(5)))[1]
    assert next(g)["type"] == "prefill" and next(g)["id"] == lay.new(1)
    g.close()
    assert disk.load(d / "alice.tfs") == (V0, [((5, 6), (13,)), ((7,), (14,))])
    with pytest.raises(ValueError):
        b.bind("../x")


def test_chat_continuation_by_text(merged, tmp_path):
    """Without a session id, a prompt that continues the last conversation's ids continues it; any other starts a new
    conversation on a fresh snapshot."""
    from chat.engine import open_backend
    from chat.sampling import Params
    from tfs import disk
    _, out = merged
    img = tmp_path / "n.tfs"
    b = open_backend("ref", str(out), str(img), fs_persist=True)
    lay = b.m.lay
    P = Params(max_new=1, temp=0.0, top_k=0, stop=())
    w = [0, 3, lay.WRITE, 5, lay.TEXT, 11, lay.END]
    assert [e["id"] for e in b.generate(w, P) if e["type"] == "token"] == [lay.new(0)]
    w2 = w + [lay.new(0), 3, lay.WRITE, 6, lay.TEXT, 12, lay.END]       # continues: file 1, not a duplicate of 0
    assert [e["id"] for e in b.generate(w2, P) if e["type"] == "token"] == [lay.new(1)]
    assert [p for p, _ in disk.load(img)[1]] == [(5,), (6,)]
    new = [0, 3, lay.WRITE, 7, lay.TEXT, 13, lay.END]                    # a new conversation: mounts both
    assert [e["id"] for e in b.generate(new, P) if e["type"] == "token"] == [lay.new(2)]
    assert [p for p, _ in disk.load(img)[1]] == [(5,), (6,), (7,)]


def test_sleep_data(tmp_path):
    """tfs/sleep.py: the hot files are the most read ones; in the user's sleep sessions a question about a hot file is
    answered from the weights (no read call, a trained answer with the image's text), one about a cold file or a hot
    file overwritten in the session goes through the filesystem."""
    from tfs import chat as TC
    from tfs import disk
    from tfs import merge as M
    from tfs import sleep as SL
    from tfs import toy
    v0 = toy.toy_tokenizer(tmp_path / "base.json")
    M.extend_tokenizer(tmp_path / "base.json", tmp_path / "tok.json", v0)
    tok = SL.Tok(tmp_path / "tok.json")
    img = tmp_path / "u.tfs"
    files = SL.user_image(tok, img, n=6)
    assert disk.load(img) == (v0, files)
    paths = [p for p, _ in files]
    TC.add_reads(img, [paths[3]] * 3 + [paths[1]] * 2 + [paths[5]])
    assert SL.hot_files(img, 2) == [paths[3], paths[1]]
    hot = set(SL.hot_files(img, 2))
    lay = ref.Layout(v0)
    rng = np.random.default_rng(0)
    U, A = tok.tm["user"], tok.tm["assistant"]
    seen = {"hot": 0, "cold": 0, "stale": 0}
    for _ in range(60):
        ids, mask = SL.user_session(rng, tok, lay, files, hot, stale=0.5)
        assert len(ids) == len(mask)
        written = set()
        for i, t in enumerate(ids):
            if t == lay.WRITE and ids[i - 1] == A:
                written.add(tuple(ids[i + 1:ids.index(lay.TEXT, i)]))
            if t != U or tok.dec(ids[i + 1:i + 3]).split()[:2] != ["what", "is"]:
                continue
            a = ids.index(A, i) + 1                       # the reply's first token
            q = tok.dec(ids[i + 3:a - 2]).split()[:-1]    # how the question names the file
            p = next((p for p in paths if SL.say_of(tok, p).split() == q), None)
            if p is None:
                continue
            if p in hot and p not in written:
                assert lay.kind(ids[a]) is None and mask[a] == 1            # answered from the weights ...
                text = list(dict(files)[p])
                assert any(ids[j:j + len(text)] == text and all(mask[j:j + len(text)]) for j in range(a, a + 12))
                seen["hot"] += 1
            else:
                assert ids[a] == lay.READ and mask[a] == 1                  # ... or read
                seen["stale" if p in hot else "cold"] += 1
    assert min(seen.values()) > 0, seen
    st = SL.build(tmp_path / "tok.json", img, sorted(hot), tmp_path / "data", 40, replay=0.5, valid=10)
    assert 0 < st["train"]["user"] < 40
    n = st["train"]["tokens"]
    assert np.fromfile(tmp_path / "data" / "train.bin", np.uint16).size == n
    assert np.fromfile(tmp_path / "data" / "train.mask.bin", np.uint8).size == n
