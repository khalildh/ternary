"""I/O ops inside the forward pass (docs/tfs_io_ops.md): the second I/O option for compiled tools, beside the
token-level I/O of docs/tfs.md (mounting, paging), docs/tfs_fetch2.md (the pipe) and the other runtimes.

Token-level I/O: the net forces a token (<|fs_data|>, <|h_send|>), the runtime acts between two positions and pages
the result into the net's copy head (virtual KV entries) before the next position reads it. In-forward I/O (this
module): an abs head of a tool net is a **port**, memory-mapped style. Its address is the head's target position (the
digit wires the net already computes); an address in the port's region, with the port's trigger wire at 1, is not
looked up in the KV cache: the op reads its arguments from the address (file k, offset i; the tape of the latest
send), performs the read through a **capability**, and writes the result into the head's output wires in the same
forward pass (latency 0: the position that addresses a byte gets it). No virtual KV entries, no page-in step.

    io = IO(DiskRead("notes.tfs"), log="io.jsonl")       # the capabilities; default IO() holds none: the op is inert
    d = model.decoder(mount="notes.tfs", io=io)          # tfs/model.py: the fs port on the net's "copy" head
    ...
    io = IO(replay="io.jsonl")                           # replay: the logged results re-fed, no I/O at all
    verify("io.jsonl")                                   # the SHA-256 chain

The safety boundary is the capability, not the net: `DiskRead` reads the tokens of one image's files (read-only,
bounded by a token budget, no other file and no write); `NetPipe` is fetch v2's pipe (tfs/fetch2_rt.py: allowlist,
public addresses only, byte and time caps), and the loopback mapping exists for tests only. An op whose capability
is absent is denied: it is logged and its result is the device's "nothing" (a file reads as empty, a tape as a
refused connection), so a net with ports but no capabilities is inert.

Every invocation is logged (position, tool, op, args and their SHA-256, status: ok / denied / refused / timeout / error,
result and its SHA-256, and a SHA-256 chain over the entries): there are no request / response tokens in the
transcript to audit. `IO(replay=log)` re-feeds the logged results in order (each call must match the log's position,
op and args, or ReplayMismatch), so a run is bit-reproducible offline. A raw log holds what servers sent (the
client's public IP echoed back, cookies): keep it private; `export_hashes` writes a copy without the raw args and
results that `verify` still accepts.

Never during training: `with training():` (and TFS_IO_TRAINING=1 in the environment, for subprocesses) makes every
live capability refuse (IOGuardError) and refuses to attach one; only replay works there. The teacher-forced
`Net.forward` has no ports at all.

Python because it is glue to tfs/net.py's decoders (the nets themselves are tern's); measurements:
scripts/research_tfs_io/measure.py.
"""

import contextlib
import functools
import hashlib
import json
import os
from pathlib import Path

from . import disk as DK

GENESIS = "0" * 64
END = -1                     # DiskRead's result past a file's last token (the port maps it to <|fs_end|>)


class IOGuardError(RuntimeError):
    """A live capability was used (or attached) while the training guard is on."""


class ReplayMismatch(RuntimeError):
    """A replayed run asked for an op the log does not have at that point."""


class Denied(Exception):
    """A capability refused an op (outside what it allows). Logged with status "denied"."""
    status = "denied"


class Failed(Denied):
    """An op that did not happen for a reason of the outside world or the capability's own checks: logged with its
    status (NetPipe: "refused" (the allowlist, a non-public address), "timeout", "error" (DNS, a refused or reset
    connection, TLS)), its result None (the device's "nothing": a tape [CFAIL])."""

    def __init__(self, status, why):
        super().__init__(why)
        self.status = status


STATUSES = ("ok", "denied", "refused", "timeout", "error")


# ---- the training guard -------------------------------------------------------------------------------------------

_TRAINING = [0]


@contextlib.contextmanager
def training():
    """Training forward passes inside: no live capability may run (replay still may)."""
    _TRAINING[0] += 1
    try:
        yield
    finally:
        _TRAINING[0] -= 1


def guarded(fn):
    """A decorator: fn runs under training() (training-data builders, trainers' drivers)."""
    @functools.wraps(fn)
    def run(*a, **k):
        with training():
            return fn(*a, **k)
    return run


def in_training():
    return _TRAINING[0] > 0 or os.environ.get("TFS_IO_TRAINING") == "1"


def guard_env(env=None):
    """An environment for a training subprocess: TFS_IO_TRAINING=1 (the guard, inherited)."""
    return {**(os.environ if env is None else env), "TFS_IO_TRAINING": "1"}


# ---- capabilities -------------------------------------------------------------------------------------------------

class Capability:
    ops = ()
    live = True

    def run(self, op, args):
        raise NotImplementedError

    def describe(self):
        return {"kind": type(self).__name__}


class DiskRead(Capability):
    """Read-only, bounded: token `off` of mounted file `k` of one image (tfs/disk.py), END just past its last token.
    Nothing else: no other file, no write, no offset past the end, at most `max_tokens` tokens served, only the files
    in `files` (None: all of the image's). A file's text is read from disk once, on its first token (the image's
    `reads` counts it, as the token-level path's page-in does)."""
    ops = ("disk.read",)

    def __init__(self, image, files=None, max_tokens=1 << 20):
        self.im = image if isinstance(image, DK.Image) else DK.Image(image)
        self.files = None if files is None else {int(k) for k in files}
        self.max_tokens = int(max_tokens)
        self.served = 0
        self._text = {}

    def run(self, op, args):
        k, off = (int(x) for x in args)
        if not 0 <= k < len(self.im.paths) or (self.files is not None and k not in self.files):
            raise Denied(f"file {k} not readable")
        if self.served >= self.max_tokens:
            raise Denied("token budget spent")
        t = self._text.get(k)
        if t is None:
            t = self._text[k] = self.im.text(k)
        if not 0 <= off <= len(t):
            raise Denied(f"offset {off} outside file {k} ({len(t)} tokens)")
        self.served += 1
        return int(t[off]) if off < len(t) else END

    def describe(self):
        return {"kind": "DiskRead", "image": str(self.im.path), "files": sorted(self.files) if self.files else None,
                "max_tokens": self.max_tokens}


class NetPipe(Capability):
    """Fetch v2's pipe (tfs/fetch2_rt.py Pipe) as a capability: an exchange (scheme, HOST:PORT, request bytes) ->
    (response bytes, terminator), with the pipe's checks: the target's origin on `allow` (required, non-empty), every
    address public, max_bytes, timeout. `loopback` ({target: port}) maps targets to 127.0.0.1 ports and lifts the
    public-address check: the tests' local server, never the chat."""
    ops = ("net.send",)

    def __init__(self, allow, max_bytes=8192, timeout=10.0, loopback=None, cache=None, log=None, max_head=8192):
        from . import fetch as F
        from . import fetch2_rt as FR2
        allow = F.parse_allow(allow)
        if not allow:
            raise ValueError("NetPipe: an explicit, non-empty allowlist is required")
        resolve = {t: ("127.0.0.1", int(p)) for t, p in (loopback or {}).items()}
        self.allow = allow
        self.pipe = FR2.Pipe(allow, cache=cache, log=log, max_bytes=max_bytes, timeout=timeout,
                             allow_private=bool(loopback), resolve=resolve, max_head=max_head)

    def run(self, op, args):
        """The response {body, term, status: ok | cut}; an exchange that did not happen raises Failed (refused /
        timeout / error: the log's status says which, not "ok")."""
        scheme, target, req = args
        body, term, rec = self.pipe.send(scheme, target, bytes.fromhex(req))
        if rec.get("status") in ("refused", "timeout", "error"):
            raise Failed(rec["status"], rec.get("error") or rec["status"])
        return {"body": bytes(body).hex(), "term": int(term), "status": rec.get("status", "ok")}

    def describe(self):
        return {"kind": "NetPipe", "allow": self.allow, "max_bytes": self.pipe.max_bytes,
                "max_head": self.pipe.max_head, "timeout": self.pipe.timeout,
                "loopback": bool(self.pipe.resolve)}


# ---- the log ------------------------------------------------------------------------------------------------------

def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def sha(s):
    return hashlib.sha256(s.encode() if isinstance(s, str) else bytes(s)).hexdigest()


def entry_hash(prev, e):
    """The chain hash of an entry. Since the hash-only export, it covers the args and the result through their
    SHA-256s (args_sha256, result_sha256), not their raw values, so an entry without them still verifies. An entry of
    an older log (no args_sha256) is hashed whole, as it was written."""
    drop = ("sha256", "args", "result") if "args_sha256" in e else ("sha256",)
    return sha(prev + canon({k: v for k, v in e.items() if k not in drop}))


def read_log(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def verify(log):
    """Check a log's chain (a path or a list of entries): every entry's prev is the one before's sha256, and its
    sha256 and result_sha256 are recomputed. Returns the number of entries; raises ValueError on a break."""
    ents = read_log(log) if isinstance(log, (str, Path)) else log
    prev = GENESIS
    for i, e in enumerate(ents):
        if e.get("i") != i or e.get("prev") != prev:
            raise ValueError(f"io log: entry {i} out of the chain")
        new = "args_sha256" in e
        if (not new or "result" in e) and e.get("result_sha256") != sha(canon(e.get("result"))):
            raise ValueError(f"io log: entry {i}: result hash")
        if new and "args" in e and e["args_sha256"] != sha(canon(e["args"])):
            raise ValueError(f"io log: entry {i}: args hash")
        if not new and ("args" not in e or "result" not in e):
            raise ValueError(f"io log: entry {i}: an old-format entry without its raw args / result")
        if e.get("sha256") != entry_hash(prev, e):
            raise ValueError(f"io log: entry {i}: chain hash")
        prev = e["sha256"]
    return len(ents)


def export_hashes(log, out):
    """A hash-only copy of an I/O log: every entry with its args and result dropped, their SHA-256s, the statuses and
    the chain kept. `verify` accepts it (and gives the same chain head); it cannot be replayed. A raw log holds
    whatever the servers sent (cookies, request ids, the client's public IP echoed back) and what was asked: keep raw
    logs private, share this. Returns the number of entries."""
    ents = read_log(log) if isinstance(log, (str, Path)) else list(log)
    if any("args_sha256" not in e for e in ents):
        raise ValueError("io log: an old-format log (before args_sha256): its chain covers the raw values")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(canon({k: v for k, v in e.items() if k not in ("args", "result")}) + "\n" for e in ents))
    verify(out)
    return len(ents)


class IO:
    """The capabilities of one run, its log, or a replay. tools: the tools whose ports are installed (default: the
    tools the capabilities serve; give e.g. tools=("fs",) with no capability for an inert port)."""

    TOOLS = {"disk.read": "fs", "net.send": "fetch2",
             "msg.held": "echo"}           # TTL replies held for the echo's port (tfs/ttl_port.py, docs/ttl_port.md)

    def __init__(self, *caps, log=None, replay=None, tools=None):
        self.caps = {}
        for c in caps:
            for op in c.ops:
                assert op not in self.caps, f"two capabilities for {op}"
                self.caps[op] = c
        self.log_path = Path(log) if log else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("")
        self.entries = []
        self.head = GENESIS
        self.replay = None
        if replay is not None:
            assert not caps, "a replay holds no capabilities: it does no I/O"
            self.replay = read_log(replay) if isinstance(replay, (str, Path)) else list(replay)
            verify(self.replay)
            self.ri = 0
            ts = {e["tool"] for e in self.replay}
        else:
            ts = {self.TOOLS[op] for op in self.caps if op in self.TOOLS}
        self.tools = set(tools) if tools is not None else ts

    @property
    def live(self):
        return self.replay is None and any(c.live for c in self.caps.values())

    def check_guard(self):
        if self.live and in_training():
            raise IOGuardError("tfs io: a live capability in a training forward (only replay is allowed there)")

    def call(self, pos, tool, op, args):
        """Run op(args) through its capability (or the replay); log it. The result, or None if denied."""
        args = list(args)
        if self.replay is not None:
            if self.ri >= len(self.replay):
                raise ReplayMismatch(f"replay: no entry for {op}{args} at position {pos}")
            e = self.replay[self.ri]
            if (e["pos"], e["tool"], e["op"], e["args"]) != (pos, tool, op, args):
                raise ReplayMismatch(f"replay entry {self.ri}: logged {e['op']}{e['args']} at {e['pos']}, "
                                     f"asked {op}{args} at {pos}")
            self.ri += 1
            status, result, why = e["status"], e["result"], e.get("why")
        else:
            cap = self.caps.get(op)
            why = None
            if cap is None:
                status, result, why = "denied", None, "no capability"
            else:
                if in_training():
                    raise IOGuardError(f"tfs io: {op} in a training forward (only replay is allowed there)")
                try:
                    status, result = "ok", cap.run(op, args)
                except Denied as x:
                    status, result, why = x.status, None, str(x)
        e = {"i": len(self.entries), "pos": int(pos), "tool": tool, "op": op, "args": args,
             "args_sha256": sha(canon(args)), "status": status, "result": result, "result_sha256": sha(canon(result)),
             "prev": self.head}
        if why:
            e["why"] = why
        e["sha256"] = entry_hash(self.head, e)
        self.head = e["sha256"]
        self.entries.append(e)
        if self.log_path is not None:
            with open(self.log_path, "a") as f:
                f.write(canon(e) + "\n")
        return result if status == "ok" else None

    def replay_done(self):
        return self.replay is None or self.ri == len(self.replay)


# ---- ports: an abs head as a memory-mapped device ----------------------------------------------------------------

class Port:
    """An in-forward op on an abs head of a net decoder (tfs/net.py Decoder.ports[head]). At each position: if the
    trigger wire (None: always) is 1 and the head's target address is in [lo, hi), `device(dec, addr, t, tok)` gives
    the entry's payload (what a virtual KV entry at addr would hold: a token, a tape window) and the head's output is
    that entry's value, exactly what a hard read of it returns; None: the head reads the context as usual."""

    def __init__(self, net, head, lo, hi, device, trigger=None):
        self.net, self.lo, self.hi, self.device, self.trigger = net, lo, hi, device, trigger
        self.h = next(h for h in net.heads if h.name == head)
        assert self.h.tgt is not None, f"{head}: not an abs head (no address wires)"
        self.served = 0

    def serve(self, dec, h, v, t, tok):
        if self.trigger is not None and int(v[self.trigger, 0]) != 1:
            return None
        a, b, c = (int(v[w, 0]) for w in h.tgt)
        addr = 1024 * a + 32 * b + c
        if not self.lo <= addr < self.hi:
            return None
        payload = self.device(dec, addr, t, tok)
        if payload is None:
            return None
        self.served += 1
        return self.net.virtual_kv(h, [(addr, payload)])[1][0]


def fs_port(net, io, nfiles):
    """The filesystem's read port: the copy head (fs_net.tern), its region the mounted files' virtual blocks
    VB + VSTRIDE k + 1 + i, its trigger the latest marker being <|fs_data|> (last_mark's DATA output: a read is being
    answered). Address -> disk.read(k, i) -> that token, or <|fs_end|> past the text (and for a denied read: the file
    reads as empty)."""
    lm = next(h for h in net.heads if h.name == "last_mark")
    cp = next(h for h in net.heads if h.name == "copy")
    assert lm.depth < cp.depth, "the trigger must be computed before the port's head"
    lay = net.lay

    def device(dec, addr, t, tok):
        k, r = divmod(addr - net.VB, net.VSTRIDE)
        if r < 1:
            return None
        res = io.call(t, "fs", "disk.read", [k, r - 1])
        return lay.END if res is None or res == END else int(res)

    return Port(net, "copy", net.VB, net.VB + net.VSTRIDE * nfiles, device, trigger=int(lm.o[4]))


def fetch2_port(net, io):
    """Fetch v2's tape port: the copy head (fetch2_net.tern: address VB + pos - d, d the latest <|h_send|>). The first
    position that addresses a new send's tape (the <|h_send|> token's own position) runs net.send on the request block
    before it (the context's tokens, as the token-level runtime reads them); the tape is the response's bytes and its
    terminator. A denied or refused exchange: the tape [CFAIL]."""
    from . import fetch2 as F2
    from . import fetch2_rt as FR2
    lay = net.lay
    st = {"d": None, "ents": None}

    def device(dec, addr, t, tok):
        d = t - (addr - F2.VB)
        if d <= 0:
            return None
        if st["d"] != d:
            sent = tok if d == t else dec.tokens[d]
            if sent != lay.SEND:
                return None
            blk = FR2.parse_block(lay, dec.tokens[:d])
            res = io.call(t, "fetch2", "net.send", [blk[0], blk[1], blk[2].hex()]) if blk else None
            body, term = ((list(bytes.fromhex(res["body"])), int(res["term"])) if res else ([], F2.CFAIL))
            st["d"], st["ents"] = d, F2.tape_entries(body[:F2.PMAX] + [term])
        i = addr - F2.VB
        return st["ents"][i][1] if i < len(st["ents"]) else None

    return Port(net, "copy", F2.VB, F2.VB + F2.PMAX + 2, device)


def attach(fdec, io):
    """Install io's ports on a merged decoder (tfs/model.py FSDecoder): the filesystem's (with a mount) and fetch
    v2's, for the tools io serves. Returns the installed {tool: Port}."""
    io.check_guard()
    out = {}
    if "fs" in io.tools and fdec.fs is not None and fdec.mount is not None:
        out["fs"] = fdec.fs.ports["copy"] = fs_port(fdec.net, io, len(fdec.mount.im.paths))
    if "fetch2" in io.tools:
        d = fdec.dec("fetch2")
        if d is not None:
            out["fetch2"] = d.ports["copy"] = fetch2_port(d.net, io)
    if "echo" in io.tools:               # the echo's port: TTL replies held by MsgHeld (docs/ttl_port.md)
        from . import ttl_port as TP
        p = TP.attach(fdec, io)
        if p is not None:
            out["echo"] = p
    return out
