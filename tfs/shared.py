"""Shared images (docs/tfs.md "Shared images"): one disk image mounted by several conversations, users or agents, with
saves that never lose a write.

- **Pinned snapshots.** A conversation mounts the image as it was when the conversation started: its bytes are copied
  to a content-addressed snapshot (`<image>.snap/<sha>.tfs`), and the conversation's stubs and its page-ins read that
  copy for its whole life. Its file indices (the k of `<|fs_new_k|>` in its context) therefore never shift under it,
  however often others save.
- **Merge on save** (optimistic versioning). A save names its base, the bytes the conversation last mounted or saved.
  Under an exclusive lock on `<image>.lock` (fcntl, so separate processes coordinate too), the image on disk is read;
  the tool merges base, disk ("ours": what others saved first) and the conversation's files ("theirs") three ways
  (examples/tfsimg.tern merge3; rule "both" by default: no write lost, conflicts reported), and the result replaces
  the image atomically (a temporary file and os.replace). The conversation's next base is the files it saved.

The merge itself is tern: examples/tfs_image.tern `merge`, compiled once into build/tfs_image (interpreted where
compiled programs don't run here). Python because it spawns that process and takes the file lock (tern has neither).
"""

import fcntl
import hashlib
import os
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from ternary.paths import BUILD, ROOT

from . import disk as DK

TOOL = ROOT / "examples" / "tfs_image.tern"
SOURCES = [TOOL, ROOT / "examples" / "tfsimg.tern", ROOT / "tern" / "std" / "json.tern"]
_build_lock = threading.Lock()


class MergeError(Exception):
    def __init__(self, msg, conflicts=(), errors=()):
        super().__init__(msg)
        self.conflicts, self.errors = list(conflicts), list(errors)


def tool_cmd():
    """The command that runs examples/tfs_image.tern: its compiled binary where compiled programs run, else the
    interpreter (the same output: tests/test_tfs_shared.py)."""
    from tern import target
    if os.environ.get("TFS_TOOL") == "interp" or not target.RUNS_COMPILED:
        return [sys.executable, "-m", "tern", str(TOOL)]
    exe = BUILD / "tfs_image" / "tfs_image"
    with _build_lock:
        if not exe.exists() or exe.stat().st_mtime < max(p.stat().st_mtime for p in SOURCES):
            from tern.compiler import build
            exe.parent.mkdir(parents=True, exist_ok=True)
            with _flock(exe.parent / ".build.lock"):
                if not exe.exists() or exe.stat().st_mtime < max(p.stat().st_mtime for p in SOURCES):
                    tmp = exe.with_name(f".tfs_image.{os.getpid()}")
                    build(TOOL.read_text(), str(tmp), str(TOOL))
                    os.replace(tmp, exe)
    return [str(exe)]


def run_tool(*args, cmd=None):
    r = subprocess.run([*(cmd or tool_cmd()), *map(str, args)], capture_output=True, text=True, cwd=ROOT, check=False)
    return r.returncode, r.stdout, r.stderr


@contextmanager
def _flock(path, shared=False):
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def version(b):
    return hashlib.sha256(b).hexdigest()[:16]


def encode(v0, files):
    """An image's bytes (tfs/disk.py save)."""
    with tempfile.TemporaryDirectory() as d:
        DK.save(Path(d) / "x.tfs", v0, files)
        return (Path(d) / "x.tfs").read_bytes()


def _write_atomic(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Snapshot:
    """An image's bytes at one version, with a pinned copy on disk to mount (Mount pages texts from its path)."""

    def __init__(self, data, path):
        self.data, self.path, self.version = data, Path(path), version(data)


class SharedImage:
    def __init__(self, path, v0=None, rule="both"):
        self.path = Path(path)
        self.rule = rule
        self.lock = self.path.with_name(self.path.name + ".lock")
        self.snaps = self.path.with_name(self.path.name + ".snap")
        if not self.path.exists():
            if v0 is None:
                raise FileNotFoundError(f"{path}: no image (give v0 to create an empty one)")
            with _flock(self.lock):
                if not self.path.exists():
                    _write_atomic(self.path, encode(v0, []))

    def read(self):
        with _flock(self.lock, shared=True):
            return self.path.read_bytes()

    def pin(self, data):
        """A content-addressed copy of these bytes, to mount."""
        self.snaps.mkdir(exist_ok=True)
        p = self.snaps / f"{version(data)}.tfs"
        if not p.exists():
            _write_atomic(p, data)
        return Snapshot(data, p)

    def snapshot(self):
        return self.pin(self.read())

    def commit(self, base, v0, files, rule=None):
        """Save files (the conversation's [(path ids, text ids)]) over base (bytes): merged with whatever was saved
        since, under the lock. Returns {version, files, merged, conflicts, base, data}; MergeError on a limit or
        on conflicts with rule "fail" (nothing written). Returns (report, mine): mine is the bytes of files, the
        next base of the conversation that saved them."""
        mine = encode(v0, files)
        rule = rule or self.rule
        with _flock(self.lock):
            cur = self.path.read_bytes()
            with tempfile.TemporaryDirectory() as d:
                b, o, t, out = (Path(d) / n for n in ("base.tfs", "ours.tfs", "theirs.tfs", "out.tfs"))
                b.write_bytes(base)
                o.write_bytes(cur)
                t.write_bytes(mine)
                code, so, se = run_tool("merge", b, o, t, out, f"rule={rule}")
                lines = so.splitlines()
                conflicts = [ln[len("conflict "):] for ln in lines if ln.startswith("conflict ")]
                errors = [ln[len("error "):] for ln in lines if ln.startswith("error ")]
                if code != 0 or not out.exists():
                    raise MergeError(f"{self.path}: merge failed: {'; '.join(errors) or se.strip()[-500:]}",
                                     conflicts, errors)
                data = out.read_bytes()
            if data != cur:
                _write_atomic(self.path, data)
        return {"saved": str(self.path), "version": version(data), "files": len(decode(data)[1]),
                "merged": cur != base, "conflicts": conflicts, "base": version(base)}, mine


def decode(data):
    """(v0, files) of an image's bytes (tfs/disk.py load)."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.tfs"
        p.write_bytes(data)
        return DK.load(p)


class Conversation:
    """One conversation on a shared image: the snapshot it mounted (pinned for its life), its merge base (the bytes
    it last mounted or saved), its context ids, its last decoder, and the client's id for it (or None)."""

    def __init__(self, snap, session=None):
        self.snap, self.session = snap, session
        self.base = snap.data
        self.ctx = []
        self.dec = None


class Conversations:
    """The conversations a backend serves, told apart by their text: a prompt continues the conversation whose
    context (decoded) it starts with, the longest such; anything else starts a new one, on a fresh snapshot."""

    def __init__(self, shared, decode=None, keep=64):
        self.shared, self.decode, self.keep = shared, decode, keep
        self.convs = []
        self.lock = threading.Lock()

    def _text(self, ids):
        return self.decode(list(ids)) if self.decode else tuple(ids)

    def find(self, prompt, session=None):
        """The conversation prompt continues. With a session id (the client's, one per conversation): the
        conversation of that id, whatever the text (a regenerated or edited turn stays on its snapshot)."""
        new = self._text(prompt)
        with self.lock:
            best = None
            for c in self.convs:
                if session is not None or c.session is not None:
                    if c.session == session:
                        best = c
                    continue
                old = self._text(c.ctx)
                if c.ctx and len(new) >= len(old) and new[:len(old)] == old and (best is None or len(c.ctx) > len(best.ctx)):
                    best = c
            if best is None:
                best = Conversation(self.shared.snapshot(), session)
                self.convs.append(best)
                del self.convs[:-self.keep]
            else:                                        # most recent last
                self.convs.remove(best)
                self.convs.append(best)
            return best

    def latest(self):
        with self.lock:
            return self.convs[-1] if self.convs else None
