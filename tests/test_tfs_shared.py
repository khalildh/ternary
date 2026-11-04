"""Shared tfs images (docs/tfs.md "Shared images"): the image tools in tern (examples/tfsimg.tern, the command line
examples/tfs_image.tern) against tfs/disk.py, and saves from concurrent conversations (tfs/shared.py, tfs/chat.py).

- tests/tfsimg_test.tern (format, limits, diff, the three-way merge's cases) passes interpreted and compiled;
- images written by tfs/disk.py decode and encode again to the same bytes, and images the tool writes load in
  disk.py, in both implementations; `ls` / `diff` / `merge` print the same and write the same bytes in both;
- random three-way merges keep every write: each side's new files, each side's text as a subsequence of the merged
  text, both appends of a shared note; merging a side with the base gives that side;
- concurrent commits (threads, each with its own lock handle) of one image from a common base lose nothing;
- the chat backend: two backends (two servers) on one image, each conversation pinned to the snapshot it mounted,
  saves merged, and a new conversation reads (pages in) a note the other backend saved.
"""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from test_tfs import V0 as NET_V0
from test_tfs import merged  # noqa: F401 - the fixture: a small merged checkpoint

from tern import target
from tern.compiler import build
from ternary.paths import ROOT
from tfs import disk
from tfs import shared as SH

EX = ROOT / "examples"
V0 = 60
needs_compiled = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled programs")


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    exe = tmp_path_factory.mktemp("tfs_image") / "tfs_image"
    build((EX / "tfs_image.tern").read_text(), str(exe), str(EX / "tfs_image.tern"))
    return [str(exe)]


INTERP = [sys.executable, "-m", "tern", str(EX / "tfs_image.tern")]


def run(cmd, *args, ok=True):
    r = subprocess.run([*cmd, *map(str, args)], capture_output=True, text=True, cwd=ROOT, timeout=600, check=False)
    if ok:
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r


@pytest.mark.parametrize("mode", [None, "--compiled"])
def test_tern_tests(mode):
    if mode and not target.RUNS_COMPILED:
        pytest.skip("needs a target that runs compiled programs")
    r = subprocess.run([sys.executable, "-m", "tern.test", *filter(None, [mode]), "tests/tfsimg_test.tern"],
                       capture_output=True, text=True, cwd=ROOT, timeout=600,
                       env={**os.environ, "TERN_PATH": str(EX)}, check=False)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "9 passed, 0 failed" in r.stdout


def rand_files(rng, n, v0=V0):
    out, seen = [], set()
    for _ in range(n):
        p = tuple(int(x) for x in rng.integers(0, v0, int(rng.integers(1, 9))))
        if p in seen:
            continue
        seen.add(p)
        out.append((p, tuple(int(x) for x in rng.integers(0, v0, int(rng.integers(0, 40))))))
    return out


@needs_compiled
def test_format_vs_disk(tmp_path, tool):
    rng = np.random.default_rng(1)
    for i in range(4):
        files = rand_files(rng, int(rng.integers(0, 10)))
        if i == 3:
            files.append(((V0 - 1,) * 8, (16777215 % V0,) * 510))   # the longest path and mounted text
        a = tmp_path / f"a{i}.tfs"
        disk.save(a, V0, files)
        for name, cmd in (("i", INTERP), ("c", tool)):
            b = tmp_path / f"b{i}{name}.tfs"
            run(cmd, "copy", a, b)
            assert b.read_bytes() == a.read_bytes()
        assert run(INTERP, "ls", a).stdout == run(tool, "ls", a).stdout
        assert run(tool, "check", a).stdout == "ok\n"
    # written by the tool, read by disk.py
    for name, cmd in (("i", INTERP), ("c", tool)):
        e, f, g = (tmp_path / f"{x}{name}.tfs" for x in "efg")
        run(cmd, "new", e, 300)
        run(cmd, "put", e, f, "ids:5,6", "ids:1,2,3")
        run(cmd, "put", f, g, "ids:7", "ids:")
        run(cmd, "put", g, g, "ids:5,6", "ids:4")
        assert disk.load(g) == (300, [((5, 6), (4,)), ((7,), ())])
        assert run(cmd, "cat", g, "ids:5,6").stdout == "ids:4\n"
        assert run(cmd, "diff", e, g).stdout == "+ 5.6 (1 tokens)\n+ 7 (0 tokens)\n"
        run(cmd, "rm", g, g, "ids:5,6")
        assert disk.load(g) == (300, [((7,), ())])
    bad = tmp_path / "bad.tfs"
    disk.save(bad, V0, [((1,), (2,) * 511)])
    r = run(tool, "check", bad, ok=False)
    assert r.returncode == 1 and "511 tokens (at most 510)" in r.stdout


def derive(rng, base, tag):
    """A side derived from base: appends, overwrites, deletions and new files (some at the same paths as the other
    side's, from a small pool)."""
    files = [list(f) for f in base]
    out = []
    for p, t in files:
        r = rng.random()
        if r < 0.15:
            continue                                                     # deleted
        if r < 0.5:
            t = tuple(t) + tuple(int(x) for x in rng.integers(0, V0, int(rng.integers(1, 4))))  # appended
        elif r < 0.65:
            t = tuple(int(x) for x in rng.integers(0, V0, int(rng.integers(0, 6))))        # overwritten
        out.append((p, tuple(t)))
    have = {p for p, _ in out} | {p for p, _ in base}
    for _ in range(int(rng.integers(0, 3))):
        p = (int(rng.integers(50, 54)),)
        if p not in have:
            have.add(p)
            out.append((p, (tag, int(rng.integers(0, V0)))))
    return out


def subseq(a, b):
    it = iter(b)
    return all(x in it for x in a)


def edit(base, x):
    """What x inserts in place of a part of base: x without the prefix and suffix it shares with base."""
    p = 0
    while p < min(len(base), len(x)) and base[p] == x[p]:
        p += 1
    s = 0
    while s < min(len(base), len(x)) - p and base[-1 - s] == x[-1 - s]:
        s += 1
    return x[p:len(x) - s]


def merge(cmd, tmp, b, o, t, rule="both", tag=""):
    paths = [tmp / f"{n}{tag}.tfs" for n in ("b", "o", "t", "m")]
    for p, f in zip(paths, (b, o, t)):
        disk.save(p, V0, f)
    r = run(cmd, "merge", *paths, f"rule={rule}", ok=False)
    return r, (disk.load(paths[3])[1] if r.returncode == 0 else None), paths[3]


@needs_compiled
def test_merge_random(tmp_path, tool):
    rng = np.random.default_rng(2)
    n_conf = 0
    for i in range(30):
        base = rand_files(rng, int(rng.integers(0, 8)))
        o, t = derive(rng, base, 1), derive(rng, base, 2)
        r, m, out = merge(tool, tmp_path, base, o, t, tag=str(i))
        assert r.returncode == 0, r.stdout
        n_conf += r.stdout.count("conflict ")
        md, od, td, bd = dict(m), dict(o), dict(t), dict(base)
        for side in (od, td):
            for p, x in side.items():
                if bd.get(p) != x:                                       # a write of that side: its edit is kept
                    assert p in md and subseq(edit(bd.get(p, ()), x), md[p]), (p, x, md.get(p))
        for p, x in bd.items():                                          # appends on both sides: both kept, ours first
            if p in od and p in td and od[p][:len(x)] == x and td[p][:len(x)] == x and len(od[p]) > len(x) < len(td[p]):
                assert md[p] == od[p] + td[p][len(x):]
        assert [p for p, _ in m] == [p for p, _ in base if p in md] + [p for p, _ in o if p not in bd] + \
            [p for p, _ in t if p not in bd and p not in od]
        if i < 4:                                                         # the interpreter writes the same bytes
            ri, _, outi = merge(INTERP, tmp_path, base, o, t, tag=f"i{i}")
            assert ri.stdout == r.stdout and outi.read_bytes() == out.read_bytes()
        for x in (o, t):                                                  # one side unchanged: the other side
            assert merge(tool, tmp_path, base, base, x, tag="u")[1] == x
            assert merge(tool, tmp_path, base, x, base, tag="u")[1] == x
    assert n_conf > 0                                                     # (the draws do make conflicts)


@needs_compiled
def test_merge_rules_and_limits(tmp_path, tool):
    base = [((1,), (5, 6))]
    o, t = [((1,), (7,))], [((1,), (8,))]
    r, m, _ = merge(tool, tmp_path, base, o, t, "both")
    assert "conflict edit/edit 1" in r.stdout and m == [((1,), (7, 8))]
    assert merge(tool, tmp_path, base, o, t, "ours")[1] == o
    assert merge(tool, tmp_path, base, o, t, "theirs")[1] == t
    r, m, out = merge(tool, tmp_path, base, o, t, "fail", tag="f")
    assert r.returncode == 1 and m is None and not out.exists()
    many = [((k,), ()) for k in range(20)]
    r, m, _ = merge(tool, tmp_path, [], many, [((k + 30,), ()) for k in range(20)], tag="l")
    assert r.returncode == 1 and "40 files (at most 32)" in r.stdout


@needs_compiled
def test_concurrent_commits(tmp_path, monkeypatch, tool):
    """Eight writers save one image at once, all from the same base: each appends its token to the shared log and
    adds its own file. The lock serializes them and each save merges with the ones before: nothing is lost."""
    monkeypatch.setattr(SH, "tool_cmd", lambda: tool)
    img = tmp_path / "s.tfs"
    sh = SH.SharedImage(img, v0=V0)
    log = (9,)
    sh.commit(sh.read(), V0, [(log, (1, 2))])
    base = sh.read()
    n = 8
    go = threading.Barrier(n)
    reps = [None] * n

    def writer(i):
        me = SH.SharedImage(img)                                          # its own handle, as another process would
        files = [(log, (1, 2, 10 + i)), ((20 + i,), (30 + i,))]
        go.wait()
        reps[i] = me.commit(base, V0, files)[0]

    ts = [threading.Thread(target=writer, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    v0, files = disk.load(img)
    d = dict(files)
    assert v0 == V0 and len(files) == n + 1
    assert all(d[(20 + i,)] == (30 + i,) for i in range(n))
    assert d[log][:2] == (1, 2) and sorted(d[log][2:]) == [10 + i for i in range(n)]
    assert sum(r["merged"] for r in reps) == n - 1 and all(r["conflicts"] == [] for r in reps)
    # a conflicting save with rule fail (writer 0's file, added at the same time with another text): refused, the
    # image unchanged
    before = img.read_bytes()
    with pytest.raises(SH.MergeError):
        sh.commit(base, V0, [(log, (1, 2)), ((20,), (3,))], rule="fail")
    assert img.read_bytes() == before


@needs_compiled
def test_chat_shared(merged, tmp_path, monkeypatch, tool):  # noqa: F811
    """Two chat backends (two servers) on one image. Conversations are pinned to the snapshot they mounted; saves
    merge; a new conversation reads a file the other backend saved, paged in from the image."""
    from chat.engine import open_backend
    from chat.sampling import Params
    monkeypatch.setattr(SH, "tool_cmd", lambda: tool)
    _, ckpt = merged
    img = tmp_path / "shared.tfs"
    disk.save(img, NET_V0, [((5,), (11,))])
    a, b = open_backend("ref", str(ckpt), str(img)), open_backend("ref", str(ckpt), str(img))
    lay = a.m.lay

    def gen(be, prompt, n=1):
        evs = list(be.generate(prompt, Params(max_new=n, temp=0.0, top_k=0, seed=0, stop=())))
        return [e["id"] for e in evs if e["type"] == "token"]

    def feed(be, prompt):        # the prompt only (every token a stop token): its last token is stepped too
        assert gen_stop(be, prompt) == []

    def gen_stop(be, prompt):
        evs = list(be.generate(prompt, Params(max_new=1, temp=0.0, top_k=0, seed=0, stop=tuple(range(lay.V)))))
        return [e["id"] for e in evs if e["type"] == "token"]

    pa = [0, 3, lay.WRITE, 6, 7, lay.TEXT, 12, 13, lay.END]              # A writes 6.7, B writes 8 and appends to 5
    pb = [0, 3, lay.WRITE, 8, lay.TEXT, 14, lay.END]
    assert gen(a, pa) == [lay.new(1)]
    feed(a, pa + [lay.new(1)])
    assert gen(b, pb) == [lay.new(1)]
    feed(b, pb + [lay.new(1)])
    pb2 = pb + [lay.new(1), lay.WRITE, 5, lay.TEXT, 11, 15, lay.END]
    assert gen(b, pb2) == [lay.ok(0)]                                    # the same conversation (pinned): file 0
    feed(b, pb2 + [lay.ok(0)])
    ra = a.save()
    assert ra["merged"] is False and ra["files"] == 2
    assert b.state()["shared"]["behind"]
    rb = b.save()
    assert rb["merged"] is True and rb["conflicts"] == []
    assert disk.load(img)[1] == [((5,), (11, 15)), ((6, 7), (12, 13)), ((8,), (14,))]
    # B's old conversation still sees its snapshot: 6.7 is not there
    pb3 = pb2 + [lay.ok(0), lay.READ, 6, 7, lay.END]
    assert gen(b, pb3) == [lay.NONE]
    # a new conversation on B mounts the merged image and reads A's file (paged in)
    got = gen(b, [0, 3, lay.READ, 6, 7, lay.END], 4)
    assert got == [lay.DATA, 12, 13, lay.DONE]
    st = b.state()
    assert st["disk_reads"] == 1 and not st["shared"]["behind"] and len(st["files"]) == 3
    # A saves again from its conversation (base: what it saved): B's files stay
    pa2 = pa + [lay.new(1), lay.WRITE, 6, 7, lay.TEXT, 12, 13, 16, lay.END]
    assert gen(a, pa2) == [lay.ok(1)]
    feed(a, pa2 + [lay.ok(1)])
    ra2 = a.save()
    assert ra2["merged"] is True and ra2["conflicts"] == []
    assert disk.load(img)[1] == [((5,), (11, 15)), ((6, 7), (12, 13, 16)), ((8,), (14,))]


@needs_compiled
def test_chat_persist(merged, tmp_path, monkeypatch, tool):  # noqa: F811
    """--fs-persist with --fs-dir (tfs/chat.py): one shared image per user, committed after every reply; a new
    conversation mounts what the last one wrote, a continued one keeps its snapshot (its history holds its writes)."""
    from chat.engine import open_backend
    from chat.sampling import Params
    from tfs import chat as TC
    monkeypatch.setattr(SH, "tool_cmd", lambda: tool)
    _, out = merged
    d = tmp_path / "users"
    b = open_backend("ref", str(out), fs_persist=True, fs_dir=str(d))
    lay = b.m.lay
    P = lambda n: Params(max_new=n, temp=0.0, top_k=0, stop=())          # noqa: E731 - n: the forced tokens only

    def run(prompt, n, user, session):
        b.bind(user, session)
        return [e["id"] for e in b.generate(prompt, P(n)) if e["type"] == "token"]

    w1 = [0, 3, lay.WRITE, 5, 6, lay.TEXT, 11, 12, lay.END]
    assert run(w1, 1, "alice", "c1") == [lay.new(0)]                     # (the ack: stepped before the save)
    assert disk.load(d / "alice.tfs") == (NET_V0, [((5, 6), (11, 12))])
    assert not (d / "bob.tfs").exists()
    # conversation 2 mounts alice's image: the read is answered from disk
    r = [0, 3, lay.READ, 5, 6, lay.END]
    assert run(r, 4, "alice", "c2") == [lay.DATA, 11, 12, lay.DONE]
    assert TC.load_reads(d / "alice.tfs") == {(5, 6): 1}
    st = b.state("alice")
    assert st["persist"] and st["files"][0]["reads"] == 1 and st["disk_reads"] == 1
    # bob has his own (empty) filesystem
    assert run(r, 1, "bob", "c3") == [lay.NONE] and disk.load(d / "bob.tfs") == (NET_V0, [])
    # conversation 2 continues: an overwrite of file 0, then a read; the snapshot is kept (no second stub)
    h = r + [lay.DATA, 11, 12, lay.DONE]
    w2 = h + [3, lay.WRITE, 5, 6, lay.TEXT, 13, lay.END]
    assert run(w2, 1, "alice", "c2") == [lay.ok(0)]
    assert disk.load(d / "alice.tfs") == (NET_V0, [((5, 6), (13,))])
    assert run(w2 + [lay.ok(0), 3, *r[2:]], 3, "alice", "c2") == [lay.DATA, 13, lay.DONE]
    assert len(b.state("alice")["files"]) == 1
    # the same session id with a prompt that does not extend the context (a turn regenerated): still its snapshot;
    # the turns after it, the overwrite among them, are gone from the conversation, and so from the image
    assert run(r, 4, "alice", "c2") == [lay.DATA, 11, 12, lay.DONE]
    assert disk.load(d / "alice.tfs") == (NET_V0, [((5, 6), (11, 12))])
    # a closed generator (the server stops at a stop token) still writes back
    b.bind("alice", "c4")
    g = b.generate([0, 3, lay.WRITE, 7, lay.TEXT, 14, lay.END], P(5))
    assert next(g)["type"] == "prefill" and next(g)["id"] == lay.new(1)
    g.close()
    assert disk.load(d / "alice.tfs") == (NET_V0, [((5, 6), (11, 12)), ((7,), (14,))])
    # the panel's delete, in alice's last conversation, is saved at once too
    assert b.delete(1, user="alice")["ids"] == [lay.DELETE, 7, lay.END, lay.dele(1)]
    assert disk.load(d / "alice.tfs") == (NET_V0, [((5, 6), (11, 12))])
    with pytest.raises(ValueError):
        b.bind("../x")


@needs_compiled
def test_chat_persist_by_text(merged, tmp_path, monkeypatch, tool):  # noqa: F811
    """Without session ids, a prompt that continues a conversation's ids continues it; any other starts a new
    conversation on a fresh snapshot of the image as the last reply left it."""
    from chat.engine import open_backend
    from chat.sampling import Params
    monkeypatch.setattr(SH, "tool_cmd", lambda: tool)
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
