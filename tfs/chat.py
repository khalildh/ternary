"""The chat harness's backend for a merged checkpoint (docs/tfs.md "Chat"): chat/engine.py HybridRefBackend's decoding
and sampler on tfs/model.py's merged decoder, with an optional disk image mounted at the start of every conversation
and the filesystem panel's state (GET /api/fs, POST /api/fs/save in chat/server.py).

    uv run python -m chat --model RUN/step_NNNNN --backend ref [--fs-image notes.tfs | --fs-dir DIR] [--fs-persist]

The state shown is decoded from the net's wires (tfs/disk.py files_of), not kept on the side. Forced tokens need no
special sampling: they lead every other logit by more than 2^24 in Q16 (256 nats), so any temperature picks them.

Persistent memory (docs/tfs.md "Persistent memory"). --fs-dir DIR keeps one image per user, DIR/USER.tfs (the client
sends `fs_user`; "default" without). A conversation mounts a snapshot of its user's image as it was when the
conversation began (the client sends `fs_session`, a new id per conversation; without one, a prompt that does not
continue the last conversation's text starts a new one) and keeps that snapshot for all its turns, since its history
already holds what it wrote. With --fs-persist, after every reply the files decoded from the net's state are written
back to the image (atomically: tfs/disk.py save), so the next conversation mounts what the last one wrote; the reads
of each file are counted beside it in USER.tfs.reads.json (what tfs/sleep.py consolidates).
"""

import json
import re
import sys
import threading
import time
from pathlib import Path

from chat.engine import hybrid_info, hybrid_seed
from chat.sampling import Params

from . import disk as DK
from .model import FSModel

USER = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,63}")


class Conv:
    """A user's current conversation: its id, the image snapshot it mounts, its own token ids, its last decoder."""

    def __init__(self, session, image):
        self.session, self.im = session, image
        self.ctx, self.dec = [], None


def reads_in(lay, toks, start=0):
    """The paths of the reads in toks that found a file (a <|fs_read|> PATH <|fs_end|> answered by <|fs_data|>), the
    answer at start or later (the reply's)."""
    out = []
    for i, t in enumerate(toks):
        if t == lay.READ and lay.END in toks[i + 1:]:
            e = toks.index(lay.END, i + 1)
            if start <= e + 1 < len(toks) and toks[e + 1] == lay.DATA:
                out.append(tuple(toks[i + 1:e]))
    return out


def stats_path(image):
    return Path(str(image) + ".reads.json")


def load_reads(image):
    """{path ids: reads} from an image's reads file (empty without one)."""
    p = stats_path(image)
    if not p.exists():
        return {}
    return {tuple(int(x) for x in k.split(",")): int(v) for k, v in json.loads(p.read_text())["reads"].items()}


def add_reads(image, paths):
    if not paths:
        return
    r = load_reads(image)
    for p in paths:
        r[p] = r.get(p, 0) + 1
    tmp = stats_path(image).with_suffix(".tmp")
    tmp.write_text(json.dumps({"reads": {",".join(map(str, k)): v for k, v in sorted(r.items(), key=lambda kv: -kv[1])}}))
    tmp.replace(stats_path(image))


class TfsBackend:
    name = "reference-numpy-hybrid+tfs"
    steers = False

    def __init__(self, ckpt, image=None, persist=False, image_dir=None):
        from tern import intref_hybrid_decode as HD
        assert not (image and image_dir), "--fs-image or --fs-dir, not both"
        assert not persist or image or image_dir, "--fs-persist needs --fs-image or --fs-dir"
        self.HD = HD
        self.m = FSModel(ckpt)
        self.image, self.image_dir, self.persist = image, image_dir, bool(persist)
        self.info = {**hybrid_info(str(ckpt)), "fs": True, "fs_image": str(image) if image else None,
                     "fs_dir": str(image_dir) if image_dir else None, "fs_persist": self.persist}
        self.info["model"] += " + tfs"
        self.lock = threading.Lock()
        self.convs = {}                 # user -> Conv (the panel reads its decoder)
        self.user, self.session = "default", None   # bound for the next generate (bind)
        self.tok = None
        tj = next((p for p in (Path(ckpt) / "tokenizer.json", Path(ckpt).parent / "tokenizer.json") if p.exists()), None)
        if tj is not None:
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(tj))

    # ---- users and conversations
    def check_user(self, user):
        user = user or "default"
        if not USER.fullmatch(user):
            raise ValueError(f"bad user name {user!r} (letters, digits, . _ -, at most 64)")
        return user

    def image_path(self, user=None):
        if self.image_dir:
            return Path(self.image_dir) / f"{self.check_user(user)}.tfs"
        return Path(self.image) if self.image else None

    def bind(self, user=None, session=None):
        """The user and conversation of the next generate (chat/server.py sets them from the request)."""
        self.user = self.check_user(user)
        self.session = str(session) if session else None

    @property
    def dec(self):                      # (the default user's last decoder)
        c = self.convs.get(self.user)
        return c.dec if c else None

    def open_image(self, user):
        path = self.image_path(user)
        if path is None:
            return None
        if not path.exists() and (self.persist or self.image_dir):
            return None                 # a user's first conversation: no files yet (persist creates the image)
        return DK.Image(path)

    def begin(self, prompt):
        """(the conversation, the prompt with kept ids) for a generate: the bound user's conversation if the prompt
        continues it, else a new one on a fresh snapshot of the user's image."""
        user, session = self.user, self.session
        c = self.convs.get(user)
        ids, cont = self.keep_ids(prompt, c.ctx if c else [])
        if c is None or (c.session != session if session or c.session else not cont):
            c = Conv(session, self.open_image(user))
            ids = list(prompt)
            with self.lock:
                self.convs[user] = c
        return c, ids

    def with_mount(self, prompt, im=None):
        """The prompt with the image's stubs after BOS (the conversation's first files)."""
        if im is None:
            return list(prompt), None
        mount = DK.Mount(im, self.m.net)
        p = list(prompt)
        head = p[:1] if p and p[0] == 0 else []
        return head + mount.prefix + p[len(head):], mount

    def keep_ids(self, prompt, ctx):
        """(the prompt with the last conversation's own token ids for the part it shares with it, whether it continues
        it): the client sends text, and a BPE tokenizer may encode an earlier call's path or text differently the
        second time, which the net (it matches token ids) would see as another file."""
        if not ctx:
            return list(prompt), False
        if list(prompt[:len(ctx)]) == list(ctx):
            return list(prompt), True
        if self.tok is None:
            return list(prompt), False
        dec = lambda ids: self.tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
        old, new = dec(ctx), dec(prompt)
        if not new.startswith(old) or new == old:
            return list(prompt), False
        return list(ctx) + self.tok.encode(new[len(old):], add_special_tokens=False).ids, True

    # ---- generation
    def generate(self, prompt, params: Params, cancel=None, steer=None):
        HD = self.HD
        conv, prompt = self.begin(prompt)
        own = list(prompt)
        ids, mount = self.with_mount(prompt, conv.im)
        T = 1 << 14
        tq = HD.q16(f"{float(params.temp):.6f}")
        seed = hybrid_seed(params)
        dec = self.m.decoder(mount=mount, tmax=min(T, len(ids) + params.max_new + 1))
        with self.lock:
            conv.dec = dec              # (set first: the server closes the generator at a stop token)
        try:
            t0 = time.perf_counter()
            logits = dec.feed(ids)
            yield {"type": "prefill", "tokens": len(ids), "ms": int((time.perf_counter() - t0) * 1000)}
            t1 = time.perf_counter()
            n, reason = 0, "max"
            while n < params.max_new:
                if cancel is not None and cancel.is_set():
                    yield {"type": "end", "reason": "cancelled", "tokens": n, "ms": None}
                    break
                tok = HD.sample(logits, tq, params.top_k, seed, dec.pos)
                if tok in params.stop:
                    reason = "stop"
                    break
                own.append(tok)
                with self.lock:
                    conv.ctx = list(own)
                yield {"type": "token", "id": tok}
                n += 1
                if n == params.max_new or dec.pos >= dec.base.tmax:
                    reason = "length" if n < params.max_new else "max"
                    break
                logits = dec.step(tok)
            yield {"type": "end", "reason": reason, "tokens": n, "ms": int((time.perf_counter() - t1) * 1000)}
        finally:                        # (also when the server closes the generator at a stop)
            with self.lock:
                conv.ctx = list(own)
            # the reply's last token is not in the decoder yet (sampled, never stepped); when it is a forced ack, it
            # is what makes a write count (disk.files_of), so step it before the panel or the image decodes the files
            if dec.pos >= len(ids):
                for t in own[len(prompt) + dec.pos - len(ids):]:
                    if dec.pos < dec.base.tmax:
                        dec.step(t)
            if self.persist and dec.pos >= len(ids):
                try:
                    self.write_back(dec, own, len(prompt))
                except Exception as e:  # noqa: BLE001 - the reply stands; the image keeps its last version
                    print(f"tfs: could not write the image back: {e}", file=sys.stderr)

    def write_back(self, dec, toks, start):
        """After a reply: the files decoded from the net's state written to the user's image (atomically), and the
        reply's reads counted beside it."""
        path = self.image_path(self.user)
        path.parent.mkdir(parents=True, exist_ok=True)
        DK.save(path, self.m.lay.v0, dec.files())
        add_reads(path, reads_in(self.m.lay, list(toks), start))

    # ---- the panel
    def state(self, user=None):
        """The filesystem panel: files decoded from the net's state after the user's last reply."""
        user = self.check_user(user or self.user)
        img = self.image_path(user)
        with self.lock:
            c = self.convs.get(user)
            dec = c.dec if c else None
        head = {"image": str(img) if img else None, "user": user, "persist": self.persist}
        if dec is None:
            return {"files": [], "positions": 0, **head}
        lay = self.m.lay
        pieces = (lambda ids: self.tok.decode(list(ids), skip_special_tokens=False)) if self.tok else str
        reads = load_reads(img) if img and self.persist else {}
        files = []
        for k, (p, t) in enumerate(dec.files()):
            files.append({"index": k, "path": pieces(p), "text": pieces(t), "tokens": len(t),
                          "paged": any(f == k for _, f in dec.paged), "reads": reads.get(tuple(p), 0)})
        calls = [{"pos": i, "token": lay.name(t)} for i, t in enumerate(dec.fs.tokens) if lay.kind(t) in
                 ("write", "read", "list")]
        return {"files": files, "calls": calls, "positions": dec.pos, **head,
                "inexact": len(dec.fs.inexact), "paged": [k for _, k in dec.paged],
                "disk_reads": dec.mount.im.reads if dec.mount else 0}

    def save(self, path=None, user=None):
        """Write the current files as an image (default: the user's image)."""
        user = self.check_user(user or self.user)
        path = path or self.image_path(user)
        if not path:
            raise ValueError("no image path (start the chat with --fs-image or --fs-dir, or pass path)")
        with self.lock:
            c = self.convs.get(user)
            dec = c.dec if c else None
        files = dec.files() if dec else []
        DK.save(path, self.m.lay.v0, files)
        return {"saved": str(path), "files": len(files)}
