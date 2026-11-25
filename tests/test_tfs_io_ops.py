"""In-forward I/O ops (docs/tfs_io_ops.md, tfs/io_ops.py): the filesystem's mounted-file reads through a DiskRead
port on the copy head give exactly the token-level path's forced tokens (tfs/disk.py paging) with no virtual KV
entries; the capability's bounds; inert without capabilities; the I/O log's chain and replay (no I/O, identical
run); the training guard; the merged decoder (logits bit for bit); and fetch v2's pipe as an in-forward network op,
to a local server only (the tests' loopback mapping: every connection here is to 127.0.0.1)."""

import json

import numpy as np
import pytest

from tfs import disk as DK
from tfs import io_ops as IO
from tfs import net as N
from tfs import ref

V0 = 70
FILES = [((5, 6), tuple(range(11, 51))), ((7,), ()), ((8, 9, 10), tuple(range(20, 60)) * 3), ((12,), (3, 4, 5))]


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    d = tmp_path_factory.mktemp("tfs_io_net")
    N.export(d, V0)
    return N.Net(d)


@pytest.fixture()
def img(tmp_path):
    p = tmp_path / "a.tfs"
    DK.save(p, V0, FILES)
    return p


def chunks(lay):
    """Model-written tokens after the stubs: reads of mounted files (one twice, one empty), an overwrite and its
    read, a delete and a read of it, a missing path, a listing."""
    return [[3, lay.READ, 8, 9, 10, lay.END], [4, lay.READ, 5, 6, lay.END], [lay.READ, 7, lay.END],
            [lay.WRITE, 12, lay.TEXT, 33, 34, lay.END], [lay.READ, 12, lay.END], [lay.READ, 8, 9, 10, lay.END],
            [lay.DELETE, 5, 6, lay.END], [lay.READ, 5, 6, lay.END], [lay.READ, 66, lay.END], [lay.LIST, lay.END], [9]]


def drive(dec, prefix, cs, after=None):
    toks, outs = [], []
    for t in [0, *prefix]:
        code, fire, _ = dec.step(t)
        toks.append(t)
        outs.append((tuple(int(x) for x in code), fire))
    for c in cs:
        q = list(c)
        while q:
            t = q.pop(0)
            code, fire, _ = dec.step(t)
            if after is not None:
                after(dec, code, fire)
            toks.append(t)
            outs.append((tuple(int(x) for x in code), fire))
            if fire == 1:
                q.insert(0, dec.net.decode_code(code))
    return toks, outs


def token_level(net, img):
    m = DK.Mount(img, net)
    d = N.Decoder(net)
    toks, outs = drive(d, m.prefix, chunks(net.lay), after=lambda dd, c, f: m.after(dd, c, f))
    return toks, outs, d, m


def in_forward(net, img, io):
    d = N.Decoder(net)
    d.ports["copy"] = IO.fs_port(net, io, len(FILES))
    toks, outs = drive(d, DK.mount_prefix(net.lay, [p for p, _ in FILES]), chunks(net.lay))
    return toks, outs, d


def test_disk_read_equals_paging(net, img, tmp_path):
    t1, o1, d1, m = token_level(net, img)
    cap = IO.DiskRead(img)
    io = IO.IO(cap, log=tmp_path / "io.jsonl")
    t2, o2, d2 = in_forward(net, img, io)
    assert t1 == t2 and o1 == o2                                  # every forced token and fire bit
    want = ref.forced(net.lay, t1, dict(FILES))
    for w, (c, f) in zip(want, o1):
        assert (w is None and f == 0) or (f == 1 and net.decode_code(c) == w)
    lay = net.lay
    data = [i for i, t in enumerate(t1) if t == lay.DATA]
    assert t1[data[0] + 1:data[0] + 121] == list(range(20, 60)) * 3
    assert len(d1.virtual) > 0 and len(d2.virtual) == 0           # no virtual KV entries in-forward
    assert cap.im.reads == m.im.reads == 3                        # files 2, 0, 1 read from disk, once each
    ok = [e for e in io.entries if e["status"] == "ok"]
    assert len(ok) == len(io.entries) == 120 + 1 + 40 + 1 + 0 + 1 + 120 + 1    # tokens and ends of the mounted reads
    assert {e["op"] for e in io.entries} == {"disk.read"} and all(e["tool"] == "fs" for e in io.entries)
    # Inexact reads: an abs head whose target is past the current position (a path slot beyond the path's length)
    # reads inexactly by design, and the cases never use that read (fs_net.tern; tests/test_tfs.py `check` counts
    # only target <= position). The port changes none of them: the same as token-level, and none of them used.
    other = [x for x in d2.inexact if x[1] != "copy"]
    assert other == [x for x in d1.inexact if x[1] != "copy"]
    heads, vals = {h.name: h for h in net.heads}, np.stack(d2.cols, axis=1)
    assert all(heads[n].tgt is not None and net.target(heads[n], vals[:, p]) > p for p, n in other)


def test_log_chain_and_replay(net, img, tmp_path):
    log = tmp_path / "io.jsonl"
    io = IO.IO(IO.DiskRead(img), log=log)
    t1, o1, _ = in_forward(net, img, io)
    assert IO.verify(log) == len(io.entries)
    ents = IO.read_log(log)
    assert ents[-1]["sha256"] == io.head and ents[0]["prev"] == IO.GENESIS
    other = tmp_path / "gone.tfs"
    img.rename(other)                                             # replay is offline: the image is not needed
    rp = IO.IO(replay=log)
    t2, o2, _ = in_forward(net, None, rp)
    assert (t2, o2) == (t1, o1) and rp.head == io.head and rp.replay_done()
    bad = [dict(e) for e in ents]                                 # a tampered result breaks the chain
    bad[5]["result"] = 7
    with pytest.raises(ValueError):
        IO.verify(bad)
    bad = [dict(e) for e in ents]
    bad[5]["result"], bad[5]["result_sha256"] = 7, IO.sha(IO.canon(7))
    with pytest.raises(ValueError):
        IO.verify(bad)
    rp = IO.IO(replay=ents[:10])                                  # a replay that runs out
    with pytest.raises(IO.ReplayMismatch):
        in_forward(net, None, rp)


def test_inert_without_capabilities(net):
    io = IO.IO(tools=("fs",))                                     # a port, no capability
    toks, outs, _ = in_forward(net, None, io)
    lay = net.lay
    i = toks.index(lay.DATA)
    assert toks[i + 1] == lay.DONE                                # the mounted file reads as empty
    assert io.entries and all(e["status"] == "denied" and e["why"] == "no capability" for e in io.entries)
    assert IO.IO().tools == set()                                 # default: no capabilities, no ports


def test_capability_bounds(img):
    cap = IO.DiskRead(img, files=[0], max_tokens=3)
    assert cap.run("disk.read", [0, 0]) == 11 and cap.run("disk.read", [0, 40]) == IO.END
    with pytest.raises(IO.Denied):
        cap.run("disk.read", [2, 0])                              # not in files
    with pytest.raises(IO.Denied):
        cap.run("disk.read", [0, 41])                             # past the end
    with pytest.raises(IO.Denied):
        cap.run("disk.read", [9, 0])                              # no such file
    cap.run("disk.read", [0, 1])
    with pytest.raises(IO.Denied):
        cap.run("disk.read", [0, 2])                              # the budget
    io = IO.IO(IO.DiskRead(img, files=[0]))
    assert io.call(0, "fs", "disk.read", [2, 0]) is None and io.entries[-1]["status"] == "denied"
    with pytest.raises(ValueError):
        IO.NetPipe([])                                            # the network needs an explicit allowlist


def test_training_guard(net, img, tmp_path, monkeypatch):
    log = tmp_path / "io.jsonl"
    in_forward(net, img, IO.IO(IO.DiskRead(img), log=log))
    with IO.training():
        assert IO.in_training()
        io = IO.IO(IO.DiskRead(img))
        with pytest.raises(IO.IOGuardError):
            io.check_guard()
        with pytest.raises(IO.IOGuardError):
            in_forward(net, img, io)
        in_forward(net, None, IO.IO(replay=log))                  # replay does no I/O: allowed
    assert not IO.in_training()
    monkeypatch.setenv("TFS_IO_TRAINING", "1")                    # the subprocesses' form
    with pytest.raises(IO.IOGuardError):
        IO.IO(IO.DiskRead(img)).call(0, "fs", "disk.read", [0, 0])
    monkeypatch.delenv("TFS_IO_TRAINING")

    @IO.guarded
    def builder():
        return IO.in_training()
    assert builder() and not IO.in_training()
    assert IO.guard_env({})["TFS_IO_TRAINING"] == "1"


def test_training_entry_points_guarded():
    from tfs import sft, sleep
    for f in (sft.build, sleep.build):
        assert f.__wrapped__ is not None                          # IO.guarded


# ------------------------------------------------------------------ the merged model

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T (tests/test_tfs.py)


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("tfs_io_merge")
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
    return out


def test_merged_decoder(merged, img, tmp_path):
    from tfs.model import FSModel
    m = FSModel(merged)
    lay = m.lay

    def run(dec, prefix):
        toks, lgs = [], []
        for t in [0, *prefix]:
            lgs.append(dec.step(t).copy())
            toks.append(t)
        for c in chunks(lay)[:3]:
            q = list(c)
            while q:
                t = q.pop(0)
                lgs.append(dec.step(t).copy())
                toks.append(t)
                _, fire, code = dec.last
                if fire == 1:
                    q.insert(0, m.net.decode_code(code))
        return toks, lgs

    d0 = m.decoder(mount=img, tmax=1024)
    assert d0.io is None and d0.ports == {} and d0.fs.ports == {}     # default: token-level
    t1, l1 = run(d0, d0.mount.prefix)
    log = tmp_path / "io.jsonl"
    d1 = m.decoder(mount=img, tmax=1024, io=IO.IO(IO.DiskRead(img), log=log))
    assert set(d1.ports) == {"fs"}
    t2, l2 = run(d1, d1.mount.prefix)
    assert t1 == t2 and all(np.array_equal(a, b) for a, b in zip(l1, l2))
    assert d0.paged and not d1.paged and not d1.fs.virtual
    d2 = m.decoder(mount=img, tmax=1024, io=IO.IO(replay=log))
    t3, l3 = run(d2, d2.mount.prefix)
    assert t3 == t2 and all(np.array_equal(a, b) for a, b in zip(l2, l3))
    with IO.training():
        with pytest.raises(IO.IOGuardError):
            m.decoder(mount=img, io=IO.IO(IO.DiskRead(img)))


# ------------------------------------------------------------------ fetch v2's pipe as an in-forward network op


@pytest.fixture(scope="module")
def fetch2(tmp_path_factory):
    from tfs import fetch2 as F2
    from tfs import fetch2_fuzz as FZ
    d = tmp_path_factory.mktemp("tfs_io_fetch2")
    lay = F2.Layout(449, 395, [(w, 100 + i) for i, w in enumerate(FZ.WORDS)])
    F2.export(d, lay, 511, FZ.LIVE_ALLOW)
    return F2.Fetch2Net(d, lay, 511), lay


def fetch_drive(net, lay, url, pipe=None, io=None):
    from tfs import fetch2 as F2
    from tfs import fetch2_rt as FR2
    dec = net.decoder()
    if io is not None:
        dec.ports["copy"] = IO.fetch2_port(net, io)
    q, toks = [0, 7, *lay.f.call(url)], []
    while q and len(toks) < 4000:
        t = q.pop(0)
        code, fire, _ = dec.step(t)
        toks.append(t)
        if fire == 1:
            f = net.decode_code(code)
            if f == lay.SEND and pipe is not None:                # the token-level runtime
                body, term, _ = pipe.send(*FR2.parse_block(lay, dec.tokens))
                net.page(dec, body[:F2.PMAX] + [term])
            q.insert(0, f)
    return toks


def test_fetch2_net_op(fetch2, tmp_path):
    from tfs import fetch2_fuzz as FZ
    from tfs import fetch2_rt as FR2
    net, lay = fetch2
    srv = FZ.Server()
    page = b"HTTP/1.1 200 OK\r\nContent-Length: 18\r\n\r\noslo is rainy now."
    try:
        res = {"wx.test:443": ("127.0.0.1", srv.port)}
        srv.queue.append(page)
        t1 = fetch_drive(net, lay, "https://wx.test/w", pipe=FR2.Pipe(FZ.LIVE_ALLOW, allow_private=True, resolve=res))
        srv.queue.append(page)
        log = tmp_path / "net.jsonl"
        io = IO.IO(IO.NetPipe(FZ.LIVE_ALLOW, loopback={"wx.test:443": srv.port}), log=log)
        t2 = fetch_drive(net, lay, "https://wx.test/w", io=io)
        assert t1 == t2 and lay.f.DONE in t2
        assert srv.requests[0] == srv.requests[1]
        assert [e["op"] for e in io.entries] == ["net.send"] and io.entries[0]["result"]["term"] == 256
        n = len(srv.requests)
        t3 = fetch_drive(net, lay, "https://wx.test/w", io=IO.IO(replay=log))   # offline: no connection
        assert t3 == t2 and len(srv.requests) == n
        t4 = fetch_drive(net, lay, "https://wx.test/w", io=IO.IO(tools=("fetch2",)))   # no capability: refused
        assert lay.f.FAIL in t4 and len(srv.requests) == n
    finally:
        srv.close()
    p = IO.NetPipe(["http://127.0.0.1:8000"])                     # no loopback: private addresses refused
    with pytest.raises(IO.Failed) as x:
        p.run("net.send", ["http", "127.0.0.1:8000", b"GET / HTTP/1.1\r\n\r\n".hex()])
    assert x.value.status == "refused" and "non-public" in str(x.value)
    assert json.loads(log.read_text().splitlines()[0])["tool"] == "fetch2"


def test_net_statuses(fetch2, tmp_path):
    """Network-layer outcomes get real statuses in the pipe's records and the I/O log: refused (a check: a private
    address, off the allowlist), error (a refused connection), timeout (no byte in time), cut (a cap), ok; through the
    port a failure reads as a refused connection (<|fetch_fail|>), and the log says why."""
    import socket
    from tfs import fetch2_fuzz as FZ
    from tfs import fetch2_rt as FR2
    net, lay = fetch2
    dead = socket.socket()
    dead.bind(("127.0.0.1", 0))
    dead_port = dead.getsockname()[1]
    dead.close()                                                  # nothing listens: connection refused
    mute = socket.socket()
    mute.bind(("127.0.0.1", 0))
    mute.listen(1)                                                # accepts, never answers: a timeout
    srv = FZ.Server()
    try:
        req = b"GET / HTTP/1.1\r\n\r\n"
        pipe = FR2.Pipe(FZ.LIVE_ALLOW, allow_private=True, timeout=0.5, max_bytes=10,
                        resolve={"wx.test:443": ("127.0.0.1", srv.port), "dead.test:80": ("127.0.0.1", dead_port),
                                 "127.0.0.1:8000": ("127.0.0.1", mute.getsockname()[1])})
        srv.queue.append(b"HTTP/1.1 200 OK\r\n\r\n" + b"x" * 50)
        assert pipe.send("https", "wx.test:443", req)[2]["status"] == "cut"
        srv.queue.append(b"HTTP/1.1 200 OK\r\n\r\nx")
        assert pipe.send("https", "wx.test:443", req)[2]["status"] == "ok"
        assert pipe.send("http", "dead.test:80", req)[2]["status"] == "error"
        assert pipe.send("http", "127.0.0.1:8000", req)[1:] == (F2_CFAIL, pipe.records[-1])
        assert pipe.records[-1]["status"] == "timeout"
        assert pipe.send("https", "evil.test:443", req)[2]["status"] == "refused"
        assert FR2.Pipe(["http://127.0.0.1:8000"]).send("http", "127.0.0.1:8000", req)[2]["status"] == "refused"
        log = tmp_path / "io.jsonl"
        io = IO.IO(IO.NetPipe(FZ.LIVE_ALLOW, loopback={"dead.test:80": dead_port}, timeout=0.5), log=log)
        toks = fetch_drive(net, lay, "http://dead.test/a", io=io)
        assert lay.f.FAIL in toks and io.entries[-1]["status"] == "error" and io.entries[-1]["result"] is None
        assert IO.verify(log) == len(io.entries)
        rp = IO.IO(replay=log)
        assert fetch_drive(net, lay, "http://dead.test/a", io=rp) == toks and rp.head == io.head
    finally:
        srv.close()
        mute.close()


F2_CFAIL = 258


def test_hash_only_export(net, img, tmp_path):
    """export_hashes drops every raw arg and result, keeps their SHA-256s, the statuses and the chain: verify accepts
    it with the same chain head, a changed hash fails it; logs from before args_sha256 still verify."""
    log = tmp_path / "io.jsonl"
    io = IO.IO(IO.DiskRead(img), log=log)
    in_forward(net, img, io)
    out = tmp_path / "io.hashes.jsonl"
    assert IO.export_hashes(log, out) == len(io.entries) == IO.verify(out)
    ents = IO.read_log(out)
    assert all("result" not in e and "args" not in e and len(e["result_sha256"]) == 64 for e in ents)
    assert ents[-1]["sha256"] == io.head and ents[0]["status"] == "ok"
    bad = [dict(e) for e in ents]
    bad[3]["result_sha256"] = IO.sha("x")
    with pytest.raises(ValueError):
        IO.verify(bad)
    bad = [dict(e) for e in IO.read_log(log)]
    bad[3]["args"] = [9, 9]                                       # raw args no longer match their hash
    with pytest.raises(ValueError):
        IO.verify(bad)
    old, prev = [], IO.GENESIS                                    # the format before: the chain over raw values
    for i, e in enumerate(IO.read_log(log)[:5]):
        o = {k: v for k, v in e.items() if k not in ("args_sha256", "sha256")}
        o["prev"] = prev
        o["sha256"] = prev = IO.sha(prev + IO.canon(o))
        old.append(o)
    assert IO.verify(old) == 5
    with pytest.raises(ValueError):
        IO.export_hashes(old, tmp_path / "old.jsonl")
