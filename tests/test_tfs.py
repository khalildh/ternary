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
    assert "51 attention heads" in out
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


def follow(lay, calls, disk=None, pre=()):
    """A transcript from BOS, `pre` and the calls, every forced response followed: (tokens, the spec's forced, spec)."""
    sp = ref.Spec(lay, disk=disk)
    toks, want = [], []
    for t in [0, *pre, *[t for c in calls for t in c]]:
        toks.append(t)
        want.append(sp.feed(t))
        while sp.queue:
            toks.append(sp.queue[0])
            want.append(sp.feed(sp.queue[0]))
    return toks, want, sp


def responses(lay, toks, disk=None):
    """The forced response after each <|fs_end|> (special tokens by name), from the spec."""
    want = ref.forced(lay, toks, disk)
    out = []
    for p, t in enumerate(toks):
        if t == lay.END:
            q, r = p + 1, []
            while q < len(toks) and want[q - 1] is not None:
                r.append(lay.name(toks[q]) or toks[q])
                q += 1
            out.append(r)
    return out


def test_delete_examples(net):
    lay = net.lay
    a, b, c = [5, 6], [7], [8, 9]
    W = lambda p, *x: [lay.WRITE, *p, lay.TEXT, *x, lay.END]   # noqa: E731
    calls = [W(a, 11), W(b, 12), [lay.DELETE, *a, lay.END], [lay.READ, *a, lay.END], [lay.LIST, lay.END],
             [lay.DELETE, *a, lay.END], [lay.DELETE, *c, lay.END], [lay.DELETE, lay.END],
             [lay.DELETE, *range(1, 10), lay.END], [lay.DELETE, 3, lay.TEXT, 4, lay.END], W(a, 13, 14),
             [lay.READ, *a, lay.END], [lay.LIST, lay.END], [lay.DELETE, *b, lay.END], [lay.DELETE, *a, lay.END],
             [lay.LIST, lay.END], [lay.READ, *b, lay.END], W(c, 15), [lay.LIST, lay.END], W(b), [lay.LIST, lay.END]]
    toks, want, sp = follow(lay, calls)
    got = responses(lay, toks)
    assert got == [["<|fs_new_0|>"], ["<|fs_new_1|>"], ["<|fs_del_0|>"], ["<|fs_none|>"],
                   ["<|fs_item_1|>", 7, "<|fs_done|>"], ["<|fs_none|>"], ["<|fs_none|>"], ["<|fs_err|>"],
                   ["<|fs_err|>"], ["<|fs_err|>"], ["<|fs_ok_0|>"], ["<|fs_data|>", 13, 14, "<|fs_done|>"],
                   ["<|fs_item_0|>", 5, 6, "<|fs_item_1|>", 7, "<|fs_done|>"], ["<|fs_del_1|>"], ["<|fs_del_0|>"],
                   ["<|fs_done|>"], ["<|fs_none|>"], ["<|fs_new_2|>"], ["<|fs_item_2|>", 8, 9, "<|fs_done|>"],
                   ["<|fs_ok_1|>"], ["<|fs_item_1|>", 7, "<|fs_item_2|>", 8, 9, "<|fs_done|>"]]
    assert [(k, p) for k, p, _ in sp.live_files()] == [(1, (7,)), (2, (8, 9))]
    check(net, toks, want)


def tally(lay, toks, seen):
    """Counts of what a transcript exercises: deletes, re-creates, not-found, listed items, writes refused at the cap."""
    sp, dead = ref.Spec(lay), set()
    for t in toks:
        nxt = sp.feed(t)
        k = lay.kind(t)
        seen["dels"] += k == "del"
        seen["items"] += k == "item"
        seen["none"] += k == "none"
        if k == "del":
            dead.add(lay.kidx(t))
        if k == "ok" and lay.kidx(t) in dead:
            seen["recreate"] += 1
            dead.discard(lay.kidx(t))
        full = len(sp.files) == ref.NF and sp.text and sp.text[0] > sp.call and sp.text[2] and sp.text[1] not in sp.index
        seen["err_full"] += bool(nxt == lay.ERR and t == lay.END and full)
    seen["positions"] += len(toks)


def test_fuzz_deletes(net):
    """Random sessions heavy in deletes and re-creates (a fifth of the calls malformed), some on small vocabularies."""
    lay = net.lay
    rng = np.random.default_rng(7)
    seen = dict(dels=0, none=0, recreate=0, err_full=0, items=0, positions=0)
    for s in range(10):
        vocab = list(range(1, 12)) if s % 2 else None
        toks = ref.session(lay, rng, n_calls=int(rng.integers(10, 50)), vocab=vocab, delete=0.3, max_text=6)
        check(net, toks)
        tally(lay, toks, seen)
    assert seen["dels"] > 30 and seen["recreate"] > 10 and seen["none"] > 30 and seen["items"] > 30, seen


def test_fuzz_cap(net):
    """Random calls on 40 paths: the 32 indices fill up, deletes do not free them, re-creates take their own back."""
    lay = net.lay
    rng = np.random.default_rng(8)
    paths = [tuple(int(x) for x in rng.choice(np.arange(1, V0), int(rng.integers(1, 3)), replace=False))
             for _ in range(40)]
    paths = list(dict.fromkeys(paths))
    calls = []
    for i in range(150):
        p, r = paths[int(rng.integers(len(paths)))], rng.random()
        if i < 60 or r < 0.4:
            calls.append([lay.WRITE, *p, lay.TEXT, *[int(x) for x in rng.integers(1, V0, int(rng.integers(0, 3)))],
                          lay.END])
        elif r < 0.6:
            calls.append([lay.READ, *p, lay.END])
        elif r < 0.9:
            calls.append([lay.DELETE, *p, lay.END])
        else:
            calls.append([lay.LIST, lay.END])
    toks, want, _ = follow(lay, calls)
    check(net, toks, want)
    seen = dict(dels=0, none=0, recreate=0, err_full=0, items=0, positions=0)
    tally(lay, toks, seen)
    assert seen["err_full"] > 3 and seen["recreate"] > 5 and seen["dels"] > 10, seen


def test_full_with_deletes(net):
    """Deleting keeps the 32 indices taken (a 33rd path is refused); re-creating a deleted path gives its index back;
    the listing skips deleted files, also when the first or the last are deleted."""
    lay = net.lay
    rng = np.random.default_rng(4)
    paths = [tuple(int(x) for x in rng.choice(np.arange(1, V0), 2, replace=False)) for _ in range(33)]
    W = lambda p, *x: [lay.WRITE, *p, lay.TEXT, *x, lay.END]   # noqa: E731
    calls = [W(p, i % 50 + 1) for i, p in enumerate(paths[:32])]
    calls += [[lay.DELETE, *paths[i], lay.END] for i in (0, 1, 7, 30, 31)]
    calls += [W(paths[32], 3), [lay.LIST, lay.END], W(paths[7], 9), [lay.READ, *paths[7], lay.END],
              [lay.READ, *paths[0], lay.END], [lay.LIST, lay.END]]
    calls += [[lay.DELETE, *p, lay.END] for p in paths[:32]] + [[lay.LIST, lay.END], W(paths[31], 4),
                                                                 [lay.LIST, lay.END]]
    toks, want, sp = follow(lay, calls)
    got = responses(lay, toks)
    assert got[37] == ["<|fs_err|>"]                                 # the cap counts deleted files
    assert [x for x in got[38] if isinstance(x, str)][:2] == ["<|fs_item_2|>", "<|fs_item_3|>"]
    assert sum(isinstance(x, str) for x in got[38]) == 28            # 27 live + done
    assert got[39] == ["<|fs_ok_7|>"] and got[42][0] == "<|fs_item_2|>"
    assert got[-3] == ["<|fs_done|>"] and got[-2] == ["<|fs_ok_31|>"] and got[-1][0] == "<|fs_item_31|>"
    check(net, toks, want)


def test_mount_delete(net):
    """Deleting mounted files: a deleted one is never paged in, a re-created one reads its new text from the context."""
    from tfs import disk
    lay = net.lay
    files = [((5, 6), (11, 12, 13)), ((7,), (14,)), ((8, 9, 10), tuple(range(20, 30)))]
    pre = [t for k, (p, _) in enumerate(files) for t in [lay.WRITE, *p, lay.MOUNT, lay.END]]
    calls = [[lay.DELETE, 7, lay.END], [lay.READ, 7, lay.END], [lay.DELETE, 8, 9, 10, lay.END],
             [lay.WRITE, 8, 9, 10, lay.TEXT, 31, lay.END], [lay.READ, 8, 9, 10, lay.END], [lay.READ, 5, 6, lay.END],
             [lay.LIST, lay.END]]
    toks, want, sp = follow(lay, calls, disk=dict(files), pre=pre)
    got = responses(lay, toks, dict(files))
    assert got[3:] == [["<|fs_del_1|>"], ["<|fs_none|>"], ["<|fs_del_2|>"], ["<|fs_ok_2|>"],
                       ["<|fs_data|>", 31, "<|fs_done|>"], ["<|fs_data|>", 11, 12, 13, "<|fs_done|>"],
                       ["<|fs_item_0|>", 5, 6, "<|fs_item_2|>", 8, 9, 10, "<|fs_done|>"]]
    check(net, toks, want, virtual=disk.virtual_entries(net, files))


def test_save_after_delete(net, tmp_path):
    """An image saved from the net's state leaves deleted files out (indices compacted); mounted again, it lists and
    reads the same, and the freed slots take new files."""
    from tfs import disk
    lay = net.lay
    img = tmp_path / "a.tfs"
    files = [((5, 6), (11, 12)), ((7,), (13,)), ((8,), (14, 15))]
    disk.save(img, V0, files)
    m = disk.Mount(img, net)
    d = N.Decoder(net)
    calls = [[lay.DELETE, 5, 6, lay.END], [lay.WRITE, 9, lay.TEXT, 16, lay.END], [lay.WRITE, 8, lay.TEXT, 17, lay.END],
             [lay.DELETE, 7, lay.END], [lay.WRITE, 7, lay.TEXT, 18, lay.END], [lay.DELETE, 9, lay.END]]
    toks, _, sp = follow(lay, calls, disk=dict(files), pre=[t for t in m.prefix if lay.kind(t) != "new"])
    for t in toks:
        code, fire, _ = d.step(t)
        m.after(d, code, fire)
    got = disk.entries_of(net, d, m)
    assert [(k, p, t) for k, p, t in got] == [(1, (7,), (18,)), (2, (8,), (17,))]
    assert [(k, p, t) for k, p, t in got] == [(k, p, tuple(t)) for k, p, t in sp.live_files()]
    disk.save(tmp_path / "b.tfs", V0, disk.files_of(net, d, m))
    assert disk.load(tmp_path / "b.tfs") == (V0, [((7,), (18,)), ((8,), (17,))])
    m2 = disk.Mount(tmp_path / "b.tfs", net)                         # mounted again: indices 0, 1
    toks2, want2, _ = follow(lay, [[lay.LIST, lay.END], [lay.READ, 8, lay.END]], disk=dict(disk.load(
        tmp_path / "b.tfs")[1]), pre=[t for t in m2.prefix if lay.kind(t) != "new"])
    assert responses(lay, toks2, dict(disk.load(tmp_path / "b.tfs")[1]))[2:] == [["<|fs_item_0|>", 7, "<|fs_item_1|>", 8, "<|fs_done|>"],
                                          ["<|fs_data|>", 17, "<|fs_done|>"]]
    check(net, toks2, want2, virtual=disk.virtual_entries(net, disk.load(tmp_path / "b.tfs")[1]))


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


def test_merge_upgrade(merged, tmp_path, monkeypatch):
    """A checkpoint merged with the 106 tokens before delete grows by the 33 appended since: its own tokens' logits
    (the old filesystem tokens' too) are kept bit for bit, and the tokenizer gets the new tokens at their ids."""
    import shutil
    from tokenizers import Tokenizer, models
    from tfs import merge as M
    src, _ = merged
    run = tmp_path / "run"
    shutil.copytree(src.parent, run)
    Tokenizer(models.WordLevel({f"w{i}": i for i in range(V0)}, unk_token="w0")).save(str(run / "tokenizer.json"))
    with monkeypatch.context() as mp:                                  # the old layout: S = 106
        mp.setattr(ref, "S", M.OLD_S)
        M.merge(run / src.name, tmp_path / "old" / src.name, log=lambda s: None)
    old, new = tmp_path / "old" / src.name, tmp_path / "new" / src.name
    assert M.fs_base(old) == (V0, M.OLD_S)
    M.merge(old, new, log=lambda s: None)
    assert M.check(old, new, k=3) > 0
    E1, E2 = np.load(old / "E.npy"), np.load(new / "E.npy")
    assert E1.shape[0] == V0 + M.OLD_S and E2.shape[0] == V0 + ref.S and np.array_equal(E2[:len(E1)], E1)
    tk = Tokenizer.from_file(str(tmp_path / "new" / "tokenizer.json"))
    lay = ref.Layout(V0)
    assert tk.token_to_id("<|fs_delete|>") == lay.DELETE and tk.token_to_id("<|fs_del_31|>") == lay.V - 1
    with pytest.raises(ValueError):
        M.fs_base(new)                                                  # already current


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
    res = np.array([lay.reserved(t) for t in range(lay.V)])          # the model writes the others (delete too)
    assert res.sum() == ref.S - ref.EMIT - 1 and not res[lay.DELETE]
    for p, t in enumerate(toks):
        lg = d.step(t)
        base, fire, _ = d.last
        if want[p] is None:
            assert fire == 0 and np.array_equal(lg[~res], base[~res])
            assert np.array_equal(lg[res], R_sat(base[res] - N.B * m.net.nb))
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


def test_chat_delete(merged, tmp_path):
    """The panel's delete (POST /api/fs/delete): the call is appended to the conversation's context and the net forces
    <|fs_del_k|>; the file leaves the panel and the saved image; the next turn, on the longer context, reads none."""
    import json
    import threading
    import types
    import urllib.request
    from chat.engine import open_backend
    from chat.sampling import Params
    from chat.server import Chat, serve
    from tfs import disk
    _, out = merged
    img = tmp_path / "a.tfs"
    disk.save(img, V0, [((5, 6), (11, 12)), ((7,), (13,))])
    b = open_backend("ref", str(out), str(img))
    lay = b.m.lay
    prompt = [0, 3, lay.WRITE, 8, lay.TEXT, 14, lay.END]                 # a write in the prompt: file 2
    list(b.generate(prompt, Params(max_new=3, temp=0.0, top_k=0, stop=())))
    assert [f["index"] for f in b.state()["files"]] == [0, 1, 2]
    httpd = serve(Chat(b, types.SimpleNamespace(vocab=V0, path=None)), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        def post(path, body):
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        code, r = post("/api/fs/delete", {"index": 0})
        assert code == 200 and r["ids"] == [lay.DELETE, 5, 6, lay.END, lay.dele(0)]
        assert [f["index"] for f in r["state"]["files"]] == [1, 2]
        assert post("/api/fs/delete", {"index": 0})[0] == 400            # not live any more
    finally:
        httpd.shutdown()
    assert b.ctx[-5:] == r["ids"]
    b.save(tmp_path / "b.tfs")
    assert disk.load(tmp_path / "b.tfs") == (V0, [((7,), (13,)), ((8,), (14,))])
    b.save()                                                         # the shared image: a merge with the deletion
    assert disk.load(img) == (V0, [((7,), (13,)), ((8,), (14,))])
    nxt = list(b.ctx) + [lay.READ, 5, 6, lay.END]                        # the next turn: the file is gone
    got = [e["id"] for e in b.generate(nxt, Params(max_new=1, temp=0.0, top_k=0, stop=())) if e["type"] == "token"]
    assert got == [lay.NONE] and [f["index"] for f in b.state()["files"]] == [1, 2]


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
