"""The chat harness's backend for a merged checkpoint (docs/tfs.md "Chat"): chat/engine.py HybridRefBackend's decoding
and sampler on tfs/model.py's merged decoder, with an optional disk image mounted at the start of every conversation
and the filesystem panel's state (GET /api/fs, POST /api/fs/save in chat/server.py).

    uv run python -m chat --model RUN/step_NNNNN --backend ref [--fs-image notes.tfs]

The state shown is decoded from the net's wires (tfs/disk.py files_of), not kept on the side. Forced tokens need no
special sampling: they lead every other logit by more than 2^24 in Q16 (256 nats), so any temperature picks them.

The panel's delete button (POST /api/fs/delete) deletes a file the way the model would: it appends the call
`<|fs_delete|> PATH <|fs_end|>` to the last conversation's context and runs it through the decoder, where the net
forces `<|fs_del_k|>`. The client appends the call's text to the last reply, so the next prompt carries the call at
the same place (keep_ids keeps its ids) and the model sees that the file was deleted. Nothing outside the transcript
changes: regenerating that reply drops the call with it, and the image on disk changes only with Save.
"""

import threading
import time
from pathlib import Path

from chat.engine import hybrid_info, hybrid_seed
from chat.sampling import Params

from . import disk as DK
from . import ref
from . import shared as SH
from .model import FSModel


class TfsBackend:
    name = "reference-numpy-hybrid+tfs"
    steers = False

    def __init__(self, ckpt, image=None, rule="both"):
        from tern import intref_hybrid_decode as HD
        self.HD = HD
        self.m = FSModel(ckpt)
        self.image = image
        self.rule = rule
        self.info = {**hybrid_info(str(ckpt)), "fs": True, "fs_image": str(image) if image else None}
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
        # a shared image (docs/tfs.md "Shared images"): each conversation mounts a pinned snapshot, saves merge
        self.shared = SH.SharedImage(image, v0=self.m.lay.v0, rule=rule) if image else None
        decode = (lambda ids: self.tok.decode(list(ids), skip_special_tokens=False)) if self.tok else None
        self.convs = SH.Conversations(self.shared, decode) if image else None
        self.conv = None                # the last conversation (the panel and Save use it)

    def with_mount(self, prompt, conv=None):
        """The prompt with the image's stubs after BOS (the conversation's first files): the conversation's pinned
        snapshot of the shared image."""
        if not self.image:
            return list(prompt), None
        mount = DK.Mount(conv.snap.path if conv else self.image, self.m.net)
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
        dec = lambda ids: self.tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
        old, new = dec(ctx), dec(prompt)
        if not new.startswith(old) or new == old:
            return list(prompt)
        return list(ctx) + self.tok.encode(new[len(old):], add_special_tokens=False).ids

    def generate(self, prompt, params: Params, cancel=None, steer=None):
        HD = self.HD
        conv = self.convs.find(prompt) if self.convs else None
        prompt = self.keep_ids(prompt, conv.ctx if conv else None)
        own = list(prompt)
        ids, mount = self.with_mount(prompt, conv)
        T = 1 << 14
        tq = HD.q16(f"{float(params.temp):.6f}")
        seed = hybrid_seed(params)
        dec = self.m.decoder(mount=mount, tmax=min(T, len(ids) + params.max_new + 1 + 64))   # 64: room for deletes
        with self.lock:
            self.dec = dec              # (set first: the server closes the generator at a stop token)
            self.conv = conv
            if conv is not None:
                conv.dec, conv.ctx = dec, list(own)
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
            yield {"type": "token", "id": tok}
            own.append(tok)
            with self.lock:
                self.ctx = list(own)
                if conv is not None:
                    conv.ctx = list(own)
            n += 1
            if n == params.max_new or dec.pos >= dec.base.tmax:
                reason = "length" if n < params.max_new else "max"
                break
            logits = dec.step(tok)
        yield {"type": "end", "reason": reason, "tokens": n, "ms": int((time.perf_counter() - t1) * 1000)}

    def state(self):
        """The filesystem panel: files decoded from the net's state after the last reply."""
        with self.lock:
            dec = self.dec
        if dec is None:
            return {"files": [], "image": self.info["fs_image"], "positions": 0}
        lay = self.m.lay
        pieces = (lambda ids: self.tok.decode(list(ids), skip_special_tokens=False)) if self.tok else str
        files = []
        for k, p, t in dec.entries():
            files.append({"index": k, "path": pieces(p), "text": pieces(t), "tokens": len(t),
                          "paged": any(f == k for _, f in dec.paged)})
        calls = [{"pos": i, "token": lay.name(t)} for i, t in enumerate(dec.fs.tokens) if lay.kind(t) in ref.CALLS]
        out = {"files": files, "calls": calls, "image": self.info["fs_image"], "positions": dec.pos,
               "inexact": len(dec.fs.inexact), "paged": [k for _, k in dec.paged],
               "disk_reads": dec.mount.im.reads if dec.mount else 0}
        conv = self.conv
        if conv is not None:            # the shared image: the snapshot mounted, and whether others saved since
            disk = SH.version(self.shared.read())
            out["shared"] = {"mounted": conv.snap.version, "base": SH.version(conv.base), "disk": disk,
                             "behind": disk != SH.version(conv.base)}
        return out

    def delete(self, index):
        """Delete live file `index` exactly: the call appended to the last conversation's context and fed to its
        decoder (the net forces <|fs_del_k|>). Returns the call's ids and text (to append to the last reply) and the
        new state."""
        lay = self.m.lay
        with self.lock:
            dec, ctx, conv = self.dec, list(self.ctx), self.conv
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
        text = None
        if self.tok is not None:
            dec_ = lambda ids: self.tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
            old, new = dec_(ctx), dec_(ctx + call)
            text = new[len(old):] if new.startswith(old) else dec_(call)
        return {"deleted": index, "ids": call, "text": text, "state": self.state()}

    def save(self, path=None, rule=None):
        """Write the current files as an image. To the mounted image (the default): merged with what other
        conversations saved since this one mounted or last saved (tfs/shared.py commit; the report lists any
        conflicts). To another path: the files as they are."""
        path = path or self.image
        if not path:
            raise ValueError("no image path (start the chat with --fs-image, or pass path)")
        with self.lock:
            dec, conv = self.dec, self.conv
        files = dec.files() if dec else []
        if self.shared is not None and Path(path).resolve() == self.shared.path.resolve():
            if conv is None:
                return {"saved": str(path), "files": len(SH.decode(self.shared.read())[1]), "merged": False,
                        "conflicts": []}
            try:
                rep, mine = self.shared.commit(conv.base, self.m.lay.v0, files, rule)
            except SH.MergeError as e:
                raise ValueError(str(e)) from e
            conv.base = mine
            return rep
        DK.save(path, self.m.lay.v0, files)
        return {"saved": str(path), "files": len(files)}
