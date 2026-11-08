"""Filesystem images: a session's files saved to disk, and mounted into a fresh session with their text paged in only
when a read needs it (docs/tfs.md "Disk images").

The image holds each file's path and its latest text as token ids, 3 bytes each (ids < 2^24):

    b"TFS1"  u32 V0  u32 n     then per file:  u8 path length, path ids, u32 text length, text ids

Saving decodes the files from the net's own state (`files_of`: the new-file records' paths, read from the wires of
the decoder, the latest write of each, located through the net's last_write head, and which files are live, from the
live heads at the last position), not from a separate copy. Deleted files are left out, so the image holds the live
files only, renumbered 0.. in index order: mounting it gives them back their slots of the 32.

Mounting (`Mount`): the context gets a stub per file, `<|fs_write|> PATH <|fs_mount|> <|fs_end|>` (the net forces
`<|fs_new_k|>` after it, as for a write), so path lookups, listings and overwrites work as for written files. A stub's
text marker points the copy head at a virtual block of positions VB + VSTRIDE k + 1 .. (fs_net.tern). The text is not
in the context: when the net forces `<|fs_data|>` for a mounted file k (its r_k wire), the runtime reads the file's
ids from the image and pages them into the copy head's keys / values at those positions; the net then copies them
token by token as it copies written text. Nothing else reads the text, so nothing else needs it.
"""

import os
import struct
import tempfile
from pathlib import Path

from . import ref

MAGIC = b"TFS1"


def _ids(b, n):
    return tuple(int.from_bytes(b[3 * i:3 * i + 3], "little") for i in range(n))


def _bytes(ids):
    assert all(0 <= t < 1 << 24 for t in ids)
    return b"".join(int(t).to_bytes(3, "little") for t in ids)


def save(path, v0, files, *, path_slots=ref.NS):
    """files: [(path ids, text ids)] in file-index order. Atomic: written to a temporary file in the same directory, then
    renamed over the image, so a reader sees the old image or the new one, never a part."""
    if type(path_slots) is not int or not 1 <= path_slots <= 64:
        raise ValueError("filesystem path_slots must be1..64")
    out = [MAGIC, struct.pack("<II", v0, len(files))]
    for p, text in files:
        assert 1 <= len(p) <= path_slots
        out += [struct.pack("<B", len(p)), _bytes(p), struct.pack("<I", len(text)), _bytes(text)]
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(b"".join(out))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Image:
    """An image opened for mounting: paths read at once, each text read from the file only when paged."""

    def __init__(self, path):
        self.path = Path(path)
        b = self.path.read_bytes()[:12]
        assert b[:4] == MAGIC, f"{path}: not a tfs image"
        self.v0, n = struct.unpack("<II", b[4:12])
        self.paths, self.where = [], []
        with open(self.path, "rb") as f:
            f.seek(12)
            for _ in range(n):
                pl = f.read(1)[0]
                self.paths.append(_ids(f.read(3 * pl), pl))
                (tl,) = struct.unpack("<I", f.read(4))
                self.where.append((f.tell(), tl))
                f.seek(3 * tl, 1)
        self.reads = 0                            # texts read from disk so far (paging)

    def text(self, k, count=True):
        off, n = self.where[k]
        self.reads += int(count)
        with open(self.path, "rb") as f:
            f.seek(off)
            return _ids(f.read(3 * n), n)

    def files(self):
        return [(p, self.text(k)) for k, p in enumerate(self.paths)]


def load(path):
    im = Image(path)
    return im.v0, im.files()


def mount_prefix(lay, files):
    """The context's stubs for mounted files (paths only), with the acks the net forces after them."""
    out = []
    for k, f in enumerate(files):
        p = f[0] if isinstance(f, tuple) and isinstance(f[0], tuple) else f
        out += [lay.WRITE, *p, lay.MOUNT, lay.END, lay.new(k)]
    return out


def virtual_block(net, k, text):
    """The copy head's entries for mounted file k: (position, token) for its text, then <|fs_end|>."""
    assert len(text) <= net.VSTRIDE - 2, f"a mounted file holds at most {net.VSTRIDE - 2} tokens"
    base = net.VB + net.VSTRIDE * k + 1
    return [(base + i, int(t)) for i, t in enumerate(text)] + [(base + len(text), net.lay.END)]


def virtual_entries(net, files):
    out = []
    for k, (_, text) in enumerate(files):
        out += virtual_block(net, k, text)
    return out


class Mount:
    """A mounted image on a net decoder: feed `prefix` into the context first, then call `after(dec, tok)` after
    every step; it pages a file in when the net has just forced <|fs_data|> for it."""

    def __init__(self, image, net):
        self.im = image if isinstance(image, Image) else Image(image)
        assert self.im.v0 == net.v0, f"image for base vocabulary {self.im.v0}, net {net.v0}"
        self.net = net
        self.prefix = mount_prefix(net.lay, self.im.paths)
        self.paged = set()

    def after(self, dec, code, fire):
        if fire != 1 or self.net.decode_code(code) != self.net.lay.DATA:
            return None
        k = dec.wire("r_k")
        if k < len(self.im.paths) and k not in self.paged and self.mounted_source(dec, k):
            dec.add_virtual(virtual_block(self.net, k, self.im.text(k)))
            self.paged.add(k)
            return k
        return None

    def mounted_source(self, dec, k):
        """The latest write of file k is still the mounted stub (not overwritten in the session)."""
        return dec.wire("x_src") >= self.net.VB if "x_src" in self.net.names else True


def entries_of(net, dec, mount=None):
    """The filesystem decoded from a net decoder's state: [(k, path ids, text ids)] of the live files, by index k.
    Paths: the new-file records' path slots (the last_text head's outputs at the ack); texts: from each file's latest
    write, located by the x_val wire at its latest ack: the context's tokens after that text marker up to its
    <|fs_end|>, or for a mounted stub the image's text (mount); live: the live_k wires at the last position (the
    latest event of file k is an ack, not a delete)."""
    lay = net.lay
    toks = dec.tokens
    if not toks:
        return []
    files, latest = [], {}
    for a, t in enumerate(toks):
        k = lay.kind(t)
        if k in ("new", "ok"):
            if k == "new":
                files.append([path_at(net, dec, a), None])
            latest[lay.kidx(t)] = int(dec.cols[a][net.names["x_val"]])
    for i, xv in latest.items():
        if xv >= net.VB:
            files[i][1] = mount.im.text((xv - net.VB) // net.VSTRIDE, count=False)
        else:
            e = toks.index(lay.END, xv + 1)
            files[i][1] = tuple(toks[xv + 1:e])
    return [(k, p, t) for k, (p, t) in enumerate(files) if dec.wire(f"live{k}") == 1]


def files_of(net, dec, mount=None):
    """The live files as [(path ids, text ids)] in index order (what an image saves)."""
    return [(p, t) for _, p, t in entries_of(net, dec, mount)]


def path_at(net, dec, a):
    """The path of the record at position a (the last_text head's path slots there), as token ids."""
    col = dec.cols[a]
    h = next(h for h in net.heads if h.name == "last_text")
    nb = net.nb
    out = []
    for i in range(net.NS):
        bits = [int(col[w]) for w in h.o[i * nb:(i + 1) * nb]]
        if not any(bits):
            break
        out.append(sum(1 << b for b in range(nb) if bits[b] > 0))
    return tuple(out)
