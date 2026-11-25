"""The chat harness's backend for a merged checkpoint (docs/tfs.md "Chat"): chat/engine.py HybridRefBackend's decoding
and sampler on tfs/model.py's merged decoder, with an optional disk image mounted at the start of every conversation
and the filesystem panel's state (GET /api/fs, POST /api/fs/save in chat/server.py).

    uv run python -m chat --model RUN/step_NNNNN --backend ref [--fs-image notes.tfs | --fs-dir DIR] [--fs-persist]

The state shown is decoded from the net's wires (tfs/disk.py files_of), not kept on the side. Forced tokens need no
special sampling: they lead every other logit by more than 2^24 in Q16 (256 nats), so any temperature picks them.

The panel's delete button (POST /api/fs/delete) deletes a file the way the model would: it appends the call
`<|fs_delete|> PATH <|fs_end|>` to the last conversation's context and runs it through the decoder, where the net
forces `<|fs_del_k|>`. The client appends the call's text to the last reply, so the next prompt carries the call at
the same place (keep_ids keeps its ids) and the model sees that the file was deleted. Nothing outside the transcript
changes: regenerating that reply drops the call with it, and the image on disk changes only with Save (or, with
--fs-persist, at once).

An image is shared (tfs/shared.py, docs/tfs.md "Shared images"): each conversation mounts a pinned snapshot of it, and
a save merges with what other conversations saved since. Persistent memory (docs/tfs.md "Persistent memory"):
--fs-dir DIR keeps one image per user, DIR/USER.tfs (the client sends `fs_user`; "default" without), and the client's
`fs_session` names the conversation (without one, a prompt continues the conversation whose text it extends). With
--fs-persist, every reply ends with that save, so the next conversation mounts what the last one wrote; the reads of
each file are counted beside the image in USER.tfs.reads.json (what tfs/sleep.py consolidates).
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
from . import ref
from . import shared as SH
from .model import FSModel

USER = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,63}")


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

    def __init__(self, ckpt, image=None, rule="both", persist=False, image_dir=None, fetch=None, ask=None, msg=None):
        from tern import intref_hybrid_decode as HD
        assert not (image and image_dir), "--fs-image or --fs-dir, not both"
        assert not persist or image or image_dir, "--fs-persist needs --fs-image or --fs-dir"
        self.HD = HD
        self.m = FSModel(ckpt)
        self.image, self.image_dir, self.persist = image, image_dir, bool(persist)
        self.rule = rule
        self.info = {**hybrid_info(str(ckpt)), "fs": True, "fs_image": str(image) if image else None,
                     "fs_dir": str(image_dir) if image_dir else None, "fs_persist": self.persist}
        self.info["model"] += " + tfs"
        self.info["tools"] = [t.kind for t in self.m.tools.tools]
        self.calc_in_weights = "calc" in self.info["tools"]   # the server's text calculator stays off (docs/tfs_tools.md)
        self.lock = threading.Lock()
        self.dec = None                 # the last conversation's decoder (the panel reads it)
        self.ctx = []
        self.tok = None
        tj = next((p for p in (Path(ckpt) / "tokenizer.json", Path(ckpt).parent / "tokenizer.json") if p.exists()), None)
        if tj is not None:
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(tj))
        self.decode = (lambda ids: self.tok.decode(list(ids), skip_special_tokens=False)) if self.tok else None
        # the fetch tool (docs/tfs_fetch.md): off (every call denied) unless fetch = {"allow": origins, ...}
        from . import fetch_rt
        self.pager, self.info["fetch_allow"] = fetch_rt.for_chat(self.m, self.tok, **(fetch or {}))
        # the self-call tool (docs/tfs_ask.md): off (every call answered <|ask_fail|>, nothing run) unless ask = {"calls":
        # N, "tokens": N, ...}, the per-conversation budget the runtime enforces
        from . import ask_rt
        self.asker = ask_rt.for_chat(self.m, self.tok, **(ask or {}))
        self.info["ask"] = None if self.asker is None else {"calls": self.asker.budget.max_calls,
                                                             "tokens": self.asker.budget.max_tokens,
                                                             "depth": self.asker.lay.D}
        # agent messaging (docs/tfs_msg.md): off (the net rebuilt with an empty allowlist: every message denied, nothing
        # sent) unless msg = {"me", "allow", "spool", "keys", ...}; "serve": answer peers' messages in a thread
        from . import msg_rt
        msg = dict(msg or {})
        serve = msg.pop("serve", False)
        self.msger = msg_rt.for_chat(self.m, self.tok, **msg)
        self.info["msg"] = None if self.msger is None else {"agent": self.msger.me, "allow": self.msger.allow,
                                                             "calls": self.msger.budget[0],
                                                             "tokens": self.msger.budget[1]}
        if self.msger is not None and serve:
            threading.Thread(target=self.msger.serve_forever, daemon=True).start()
        # a shared image per user (docs/tfs.md "Shared images"): each conversation mounts a pinned snapshot, saves merge
        self.stores = {}                # image path -> (SharedImage, Conversations)
        self.last = {}                  # user -> the user's last conversation (the panel and Save use it)
        self.user, self.session = "default", None   # bound for the next generate (bind)
        if image:
            self.store("default")

    # ---- users and their images
    def check_user(self, user):
        user = user or "default"
        if not USER.fullmatch(user):
            raise ValueError(f"bad user name {user!r} (letters, digits, . _ -, at most 64)")
        return user

    def image_path(self, user=None):
        if self.image_dir:
            return Path(self.image_dir) / f"{self.check_user(user)}.tfs"
        return Path(self.image) if self.image else None

    def store(self, user):
        """(the user's shared image, its conversations), opened on first use (an empty image created for a new
        user)."""
        path = self.image_path(user)
        if path is None:
            return None, None
        key = str(path)
        with self.lock:
            if key not in self.stores:
                path.parent.mkdir(parents=True, exist_ok=True)
                sh = SH.SharedImage(path, v0=self.m.lay.v0, rule=self.rule)
                self.stores[key] = (sh, SH.Conversations(sh, self.decode))
            return self.stores[key]

    @property
    def shared(self):                   # (the bound user's image)
        return self.store(self.user)[0]

    @property
    def conv(self):                     # (the bound user's last conversation)
        return self.last.get(self.user)

    def bind(self, user=None, session=None):
        """The user and conversation of the next generate (chat/server.py sets them from the request)."""
        self.user = self.check_user(user)
        self.session = str(session) if session else None

    def with_mount(self, prompt, conv=None):
        """The prompt with the image's stubs after BOS (the conversation's first files): the conversation's pinned
        snapshot of the shared image."""
        if conv is None:
            return list(prompt), None
        mount = DK.Mount(conv.snap.path, self.m.net)
        p = list(prompt)
        head = p[:1] if p and p[0] == 0 else []
        return head + mount.prefix + p[len(head):], mount

    def keep_ids(self, prompt, ctx=None):
        """The prompt with the last conversation's own token ids for the part it shares with it: the client sends
        text, and a BPE tokenizer may encode an earlier call's path or text differently the second time, which the net
        (it matches token ids) would see as another file."""
        ctx = self.ctx if ctx is None else ctx
        if self.tok is None or not ctx:
            return list(prompt)
        old, new = self.decode(ctx), self.decode(prompt)
        if not new.startswith(old) or new == old:
            return list(prompt)
        return list(ctx) + self.tok.encode(new[len(old):], add_special_tokens=False).ids

    # ---- generation
    def generate(self, prompt, params: Params, cancel=None, steer=None):
        HD = self.HD
        user = self.user
        sh, convs = self.store(user)
        conv = convs.find(prompt, self.session) if convs else None
        prompt = self.keep_ids(prompt, conv.ctx if conv else None)
        own = list(prompt)
        ids, mount = self.with_mount(prompt, conv)
        T = 1 << 14
        tq = HD.q16(f"{float(params.temp):.6f}")
        seed = hybrid_seed(params)
        dec = self.m.decoder(mount=mount, tmax=min(T, len(ids) + params.max_new + 1 + 64))   # 64: room for deletes
        dec.fetch = self.pager
        if self.asker is not None:      # this conversation's calls: the budget less what its context already used
            from . import ask_rt
            dec.ask = ask_rt.for_conversation(self.asker, own, ids, HD.sample, tq, params.top_k, seed, self.pager)
        if self.msger is not None:      # this conversation's messages: the budget less what its context already used
            from . import msg_rt
            used = sum(1 for t in own if t == self.msger.lay.ANS)
            dec.msg = self.msger.pager(0, msg_rt.Budget(self.msger.budget[0] - used, self.msger.budget[1]),
                                       known=list(ids))
        with self.lock:
            self.dec = dec              # (set first: the server closes the generator at a stop token)
            if conv is not None:
                self.last[user] = conv
                conv.dec, conv.ctx = dec, list(own)
        try:
            t0 = time.perf_counter()
            logits = dec.feed(ids)
            if dec.ask is not None:
                dec.ask.known = None     # past the prefill: new calls are run
            if dec.msg is not None:
                dec.msg.known = None     # past the prefill: new messages are sent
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
                    self.ctx = list(own)
                    if conv is not None:
                        conv.ctx = list(own)
                yield {"type": "token", "id": tok}
                n += 1
                if n == params.max_new or dec.pos >= dec.base.tmax:
                    reason = "length" if n < params.max_new else "max"
                    break
                logits = dec.step(tok)
            yield {"type": "end", "reason": reason, "tokens": n, "ms": int((time.perf_counter() - t1) * 1000)}
        finally:                        # (also when the server closes the generator at a stop)
            # the reply's last token is not in the decoder yet (sampled, never stepped); when it is a forced ack, it
            # is what makes a write count (disk.files_of), so step it before the panel or a save decodes the files
            if dec.pos >= len(ids):
                for t in own[len(prompt) + dec.pos - len(ids):]:
                    if dec.pos < dec.base.tmax:
                        dec.step(t)
                if self.persist and conv is not None:
                    try:
                        self.write_back(sh, conv, dec, own, len(prompt))
                    except Exception as e:  # noqa: BLE001 - the reply stands; the image keeps its last version
                        print(f"tfs: could not write the image back: {e}", file=sys.stderr)

    def write_back(self, sh, conv, dec, toks, start):
        """After a reply: the files decoded from the net's state saved to the user's image, merged with what other
        conversations saved (tfs/shared.py commit), and the reply's reads counted beside it."""
        rep, conv.base = sh.commit(conv.base, self.m.lay.v0, dec.files())
        add_reads(sh.path, reads_in(self.m.lay, list(toks), start))
        return rep

    # ---- the panel
    def state(self, user=None):
        """The filesystem panel: files decoded from the net's state after the user's last reply."""
        user = self.check_user(user or self.user)
        sh, _ = self.store(user)
        with self.lock:
            conv = self.last.get(user)
            dec = conv.dec if conv else None if sh else self.dec
        head = {"image": str(sh.path) if sh else None, "user": user, "persist": self.persist}
        if dec is None:
            return {"files": [], "positions": 0, **head}
        lay = self.m.lay
        pieces = self.decode or str
        reads = load_reads(sh.path) if sh else {}
        files = []
        for k, p, t in dec.entries():
            files.append({"index": k, "path": pieces(p), "text": pieces(t), "tokens": len(t),
                          "paged": any(f == k for _, f in dec.paged), "reads": reads.get(tuple(p), 0)})
        calls = [{"pos": i, "token": lay.name(t)} for i, t in enumerate(dec.fs.tokens) if lay.kind(t) in ref.CALLS]
        out = {"files": files, "calls": calls, "positions": dec.pos, **head,
               "inexact": len(dec.fs.inexact), "paged": [k for _, k in dec.paged],
               "disk_reads": dec.mount.im.reads if dec.mount else 0,
               "fetched": [{k: r.get(k) for k in ("pos", "url", "final", "status", "tokens", "sha256", "cached", "error")}
                           for r in dec.fetched],
               "asked": [{k: r.get(k) for k in ("pos", "depth", "tokens", "generated", "calls", "cut", "error",
                                                 "from_context", "sha256")} for r in dec.asked],
               "msgs": [{k: r.get(k) for k in ("pos", "to", "kind", "depth", "status", "tokens", "error",
                                                "from_context", "sha256")} for r in dec.msgs]}
        if conv is not None:            # the shared image: the snapshot mounted, and whether others saved since
            disk = SH.version(sh.read())
            out["shared"] = {"mounted": conv.snap.version, "base": SH.version(conv.base), "disk": disk,
                             "behind": disk != SH.version(conv.base)}
        return out

    def delete(self, index, user=None):
        """Delete live file `index` exactly: the call appended to the user's last conversation's context and fed to
        its decoder (the net forces <|fs_del_k|>). Returns the call's ids and text (to append to the last reply) and
        the new state. With --fs-persist the deletion is saved at once, as a reply's writes are."""
        lay = self.m.lay
        user = self.check_user(user or self.user)
        sh, _ = self.store(user)
        with self.lock:
            conv = self.last.get(user)
            dec, ctx = (conv.dec, list(conv.ctx)) if conv else (self.dec, list(self.ctx))
            if dec is None:
                raise ValueError("no conversation yet: the files are shown after the first reply")
            paths = {k: p for k, p, _ in dec.entries()}
            if index not in paths:
                raise ValueError(f"no live file {index}")
            pre = len(dec.mount.prefix) if dec.mount else 0
            missing = ctx[len(dec.fs.tokens) - pre:]      # the reply's last tokens, if generation stopped before them
            call = [lay.DELETE, *paths[index], lay.END]
            need = len(missing) + len(call) + 1
            if dec.pos + need > dec.base.tmax:            # no room left in the decoder: the context again, longer
                ids, mount = self.with_mount(ctx, conv)
                dec = self.m.decoder(mount=mount, tmax=min(1 << 14, len(ids) + need + 64))
                dec.feed(ids)
                self.dec, missing = dec, []
            for t in missing:
                dec.step(t)
            for t in call:
                logits = dec.step(t)
            ack = int(logits.argmax())                    # forced by the net: <|fs_del_k|>
            assert dec.last[1] == 1 and ack == lay.dele(index), (dec.last[1], ack)
            dec.step(ack)
            call.append(ack)
            self.ctx = ctx + call
            if conv is not None:                          # the shared image's conversation: its context and decoder
                conv.ctx, conv.dec = list(self.ctx), dec
        if self.persist and conv is not None:
            self.write_back(sh, conv, dec, [], 0)
        text = None
        if self.tok is not None:
            dec_ = lambda ids: self.tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
            old, new = dec_(ctx), dec_(ctx + call)
            text = new[len(old):] if new.startswith(old) else dec_(call)
        return {"deleted": index, "ids": call, "text": text, "state": self.state(user)}

    def save(self, path=None, rule=None, user=None):
        """Write the current files as an image. To the user's image (the default): merged with what other
        conversations saved since this one mounted or last saved (tfs/shared.py commit; the report lists any
        conflicts). To another path: the files as they are."""
        user = self.check_user(user or self.user)
        sh, _ = self.store(user)
        path = path or (sh.path if sh else None)
        if not path:
            raise ValueError("no image path (start the chat with --fs-image or --fs-dir, or pass path)")
        with self.lock:
            conv = self.last.get(user)
            dec = conv.dec if conv else None if sh else self.dec
        files = dec.files() if dec else []
        if sh is not None and Path(path).resolve() == sh.path.resolve():
            if conv is None:
                return {"saved": str(path), "files": len(SH.decode(sh.read())[1]), "merged": False,
                        "conflicts": []}
            try:
                rep, mine = sh.commit(conv.base, self.m.lay.v0, files, rule)
            except SH.MergeError as e:
                raise ValueError(str(e)) from e
            conv.base = mine
            return rep
        DK.save(path, self.m.lay.v0, files)
        return {"saved": str(path), "files": len(files)}
