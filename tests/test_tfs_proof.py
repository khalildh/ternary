"""tfs retrieval proofs (docs/tfs_proofs.md): examples/tfs_proof.tern commits a disk image, writes a certificate for
a transcript and verifies it. Its semantics (an implementation independent of tfs/ref.py) force the same tokens as
the spec; honest transcripts with mounted, overwritten and missing files are accepted; a changed forced token, a
fabricated data block, a different image, a changed opening, a missing opening, a changed stub path, a mount after
the stubs and a dropped ack are rejected. The prover / verifier runs compiled (one test compares it with the
interpreter)."""

import subprocess
import sys

import numpy as np
import pytest

from tern import compiler
from ternary.paths import ROOT
from tfs import disk as DK
from tfs import ref

SRC = ROOT / "examples" / "tfs_proof.tern"
V0 = 70


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    exe = tmp_path_factory.mktemp("tfs_proof") / "tfs_proof"
    compiler.build(SRC.read_text(), exe, str(SRC))
    return exe


def run(exe, *args, ok=True):
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *map(str, args)], capture_output=True,
                       text=True, timeout=180)
    if ok is not None:
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


def mounted_session(lay, rng, files, n_calls, vocab, extra_paths=()):
    """A transcript with the image's stubs after BOS, then chat and calls (reads of mounted and written files,
    overwrites, new files, deletes, listings, missing paths); every forced response followed (the spec, with the
    image)."""
    sp = ref.Spec(lay, {p: t for p, t in files})
    toks = []

    def put(ts):
        for t in ts:
            while sp.queue:
                toks.append(sp.queue[0])
                sp.feed(sp.queue[0])
            toks.append(t)
            sp.feed(t)

    def flush():
        while sp.queue:
            toks.append(sp.queue[0])
            sp.feed(sp.queue[0])

    put([0])
    for p, _ in files:
        put([lay.WRITE, *p, lay.MOUNT, lay.END])
        flush()
    paths = [p for p, _ in files] + list(extra_paths)
    for _ in range(n_calls):
        put([int(x) for x in rng.choice(vocab, int(rng.integers(0, 4)))])
        r = rng.random()
        p = list(paths[int(rng.integers(len(paths)))])
        if r < 0.55:
            put([lay.READ, *p, lay.END])
        elif r < 0.75:
            put([lay.WRITE, *p, lay.TEXT, *[int(x) for x in rng.choice(vocab, int(rng.integers(0, 6)))], lay.END])
        elif r < 0.82:
            put([lay.DELETE, *p, lay.END])
        elif r < 0.9:
            put([lay.LIST, lay.END])
        else:
            put([lay.READ, *[int(x) for x in rng.choice(vocab, 2)], lay.END])
        flush()
    return toks


def random_files(rng, n, vocab):
    seen, out = set(), []
    while len(out) < n:
        p = tuple(int(x) for x in rng.choice(vocab, int(rng.integers(1, 4))))
        if p not in seen:
            seen.add(p)
            out.append((p, tuple(int(x) for x in rng.choice(vocab, int(rng.integers(0, 20))))))
    return out


def write(path, toks):
    path.write_text(" ".join(map(str, toks)) + "\n")
    return path


def root_of(exe, img, *seed):
    out = run(exe, "commit", img, *seed)
    return out.split()[1]


def setup(exe, tmp_path, files, toks, seed=None):
    img = tmp_path / "img.tfs"
    DK.save(img, V0, files)
    extra = [seed] if seed else []
    root = root_of(exe, img, *extra)
    t = write(tmp_path / "t.ids", toks)
    cert = tmp_path / "c.cert"
    run(exe, "prove", img, t, cert, *extra)
    return root, t, cert


def test_forced_matches_spec(tool, tmp_path):
    lay = ref.Layout(V0)
    rng = np.random.default_rng(0)
    n = 0
    for s in range(8):
        vocab = range(1, 12) if s % 2 else None
        toks = ref.session(lay, rng, n_calls=int(rng.integers(5, 40)), vocab=vocab)
        want = [-1 if w is None else w for w in ref.forced(lay, toks)]
        got = [int(x) for x in run(tool, "forced", V0, write(tmp_path / f"s{s}.ids", toks)).split()]
        assert got == want, s
        n += sum(w >= 0 for w in want)
    assert n > 200


def test_accept(tool, tmp_path):
    lay = ref.Layout(V0)
    rng = np.random.default_rng(1)
    vocab = list(range(1, 12))
    total_reads = 0
    for s in range(4):
        files = random_files(rng, int(rng.integers(1, 7)), vocab)
        toks = mounted_session(lay, rng, files, 30, vocab, extra_paths=[(3, 4)])
        d = tmp_path / f"s{s}"
        d.mkdir()
        root, t, cert = setup(tool, d, files, toks)
        out = run(tool, "verify", root, t, cert)
        assert "ACCEPT" in out
        reads = [line for line in out.splitlines() if line.startswith("read at")]
        want = sum(1 for i, x in enumerate(toks) if x == lay.DATA)
        assert len(reads) == want
        total_reads += len(reads)
        # the certificate opens exactly the image files some response copied from the image
        opened = {int(line.split()[1]) for line in cert.read_text().splitlines() if line.startswith("open")}
        from_image = {int(line.split("image file ")[1].split(")")[0]) for line in reads if "image file" in line}
        assert opened == from_image
    assert total_reads > 30


def test_compiled_is_interpreted(tool, tmp_path):
    lay = ref.Layout(V0)
    rng = np.random.default_rng(2)
    vocab = list(range(1, 12))
    files = random_files(rng, 3, vocab)
    toks = mounted_session(lay, rng, files, 10, vocab)
    root, t, cert = setup(tool, tmp_path, files, toks)
    a = run(tool, "verify", root, t, cert)
    r = subprocess.run([sys.executable, "-m", "tern", str(SRC), "verify", root, str(t), str(cert)],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0 and r.stdout == a


def fixed(lay):
    files = [((5, 6), (11, 12, 13)), ((7,), (20, 21)), ((8, 9, 10), (30,))]
    toks = [0] + DK.mount_prefix(lay, [p for p, _ in files])
    toks += [3, lay.READ, 5, 6, lay.END, lay.DATA, 11, 12, 13, lay.DONE, 4, lay.READ, 9, lay.END, lay.NONE,
             lay.WRITE, 7, lay.TEXT, 40, 41, lay.END, lay.ok(1), lay.READ, 7, lay.END, lay.DATA, 40, 41, lay.DONE,
             lay.LIST, lay.END, lay.item(0), 5, 6, lay.item(1), 7, lay.item(2), 8, 9, 10, lay.DONE, 2]
    return files, toks


def test_fixed_session(tool, tmp_path):
    lay = ref.Layout(V0)
    files, toks = fixed(lay)
    root, t, cert = setup(tool, tmp_path, files, toks)
    out = run(tool, "verify", root, t, cert)
    assert "read at 23: path [5,6] -> file 0 (image file 0), 5 tokens forced at 24..28" in out
    assert "read at 43: path [7] -> file 1 (written at 36), 4 tokens forced at 44..47" in out
    assert "ACCEPT: 61 positions, 24 forced tokens, 2 reads, 1 image files opened" in out
    c = cert.read_text().splitlines()
    assert c[3].startswith("open 0 ") and c[4].startswith("digest 1 ") and c[5].startswith("digest 2 ")


def test_tampered(tool, tmp_path):
    lay = ref.Layout(V0)
    files, toks = fixed(lay)
    root, t, cert = setup(tool, tmp_path, files, toks)
    i = toks.index(lay.DATA)

    def rejects(toks2=None, cert_text=None, root2=None):
        t2 = write(tmp_path / "t2.ids", toks2 if toks2 is not None else toks)
        c2 = tmp_path / "c2.cert"
        c2.write_text(cert_text if cert_text is not None else cert.read_text())
        out = run(tool, "verify", root2 or root, t2, c2, ok=False)
        assert "REJECT" in out
        return out

    # a copied token changed (the model, or a server, made it up)
    bad = list(toks)
    bad[i + 2] = 14
    assert "forces 12, the transcript has 14" in rejects(bad)
    # a data block where nothing was read: reserved tokens the filesystem does not force
    bad = toks[:-1] + [lay.DATA, 11, lay.DONE]
    assert "reserved token" in rejects(bad)
    # a response cut short is a different transcript: the next token is not the forced one
    bad = toks[:i + 2] + toks[i + 3:]
    assert "forces" in rejects(bad)
    # a dropped ack after a write
    j = toks.index(lay.ok(1))
    assert "forces" in rejects(toks[:j] + toks[j + 1:])
    # another image (one text token changed): its root
    img2 = tmp_path / "img2.tfs"
    DK.save(img2, V0, [files[0], ((7,), (20, 22)), files[2]])
    assert "not " + root_of(tool, img2) in rejects(root2=root_of(tool, img2))
    # the opening changed: the root differs
    c = cert.read_text().replace("open 0 " + "0" * 64 + " 3 11 12 13", "open 0 " + "0" * 64 + " 3 11 14 13")
    assert "commit to" in rejects(cert_text=c)
    # a stub path changed: the root differs
    bad = list(toks)
    bad[2] = 9
    assert "commit to" in rejects(bad)
    # the opening replaced by its (correct) digest: the read cannot be checked
    lines = cert.read_text().splitlines()
    img1 = tmp_path / "one.tfs"
    DK.save(img1, V0, [files[0]])
    other = tmp_path / "other.ids"
    write(other, [0] + DK.mount_prefix(lay, [files[0][0]]))
    c1 = tmp_path / "one.cert"
    run(tool, "prove", img1, other, c1)          # nothing read: the digest of file 0
    d0 = next(x for x in c1.read_text().splitlines() if x.startswith("digest 0"))
    lines[3] = d0
    assert "does not open" in rejects(cert_text="\n".join(lines) + "\n")
    # a deleted file read back: the filesystem forces <|fs_none|>
    bad = toks + [lay.DELETE, 5, 6, lay.END, lay.dele(0), lay.READ, 5, 6, lay.END, lay.DATA, 11, 12, 13, lay.DONE]
    assert f"forces {lay.NONE}, the transcript has {lay.DATA}" in rejects(bad)
    # a mount after the stubs
    bad = toks + [lay.WRITE, 9, lay.MOUNT, lay.END]
    assert "REJECT" in rejects(bad)
    # a certificate for fewer files than the stubs
    assert "REJECT" in rejects(toks[:1] + toks[11:])


def test_salted(tool, tmp_path):
    lay = ref.Layout(V0)
    files, toks = fixed(lay)
    seed = tmp_path / "seed"
    seed.write_bytes(bytes(range(32)))
    root, t, cert = setup(tool, tmp_path, files, toks, seed=seed)
    img = tmp_path / "img.tfs"
    assert root != root_of(tool, img)
    out = run(tool, "verify", root, t, cert)
    assert "ACCEPT" in out
    assert "0" * 64 not in cert.read_text()
