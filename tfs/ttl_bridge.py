"""The TTL side of a bridge (docs/ttl_spec.md §8): a TTL agent with no model and no block (`block.enforcement:
"none"`), holding its own TTL identity (an Ed25519 key, a seat in the TTL agents' tables), that speaks TTL 0.1
envelopes on one side and A2A (tfs/ttl_a2a.py) or MCP (tfs/ttl_mcp.py) on the other. SDK-free: this module needs only
what tfs/msg_rt.py needs.

A `Peer` does two things:
- **asks a TTL agent** (`request`): an ask / get / list / put envelope signed with its key, sent over a msg_rt
  transport (Local, Spool), the first verified reply waited for (serving its own inbox and pumping the transport
  meanwhile, as msg_rt.Agent.wait does). The inbound side of a bridge uses it: an A2A or MCP request becomes a TTL
  request **at depth D**, the receiving agent's depth limit, so the agent answering a bridged ask may not message
  further (its block forces <|msg_deep|>), under the bridge's budget;
- **answers TTL agents** (`serve_once` / `handle`): the receiver's checks of msg_rt.Agent (fields, the signature: no
  reply at all to an envelope that does not verify; then signed refusals for version, addressee, freshness, replays,
  the accept list, the kinds, depth > its own D, its serving budget), then `handler(env)` (the far side) answers, and
  the reply is signed. The outbound side of a bridge uses it.

The bridge has no tokenizer by default: it sends `text` with `body: []` and `vocab: null`, so a TTL receiver
re-encodes the text with its own tokenizer (docs/ttl_spec.md §2.12), and whatever re-encodes into its tool blocks is
quoted by its own block. Every exchange with the far side is logged as a `bridged` record: the protocol, the
direction, the far endpoint, the TTL envelope ids, and SHA-256 hashes of the far-side request and response (their
JSON, canonical; `far_hash`). Certification stops at the bridge: those hashes say what the bridge saw, not what the far
side meant, and the far side signs nothing TTL can check.

Python: the bridged protocols' SDKs are Python, and the bridge is runtime glue (I/O, signatures), as tfs/msg_rt.py.
"""

import asyncio
import hashlib
import json
import math
import threading
import time
from pathlib import Path

from . import msg_rt as MR

ENFORCEMENT = "none"
TTL_URI = "https://ternary.dev/ttl/0.1"     # placeholder: the domain is not the project's yet (docs/ttl_spec.md §8.1)
MCP_EXT = "dev.ternary/ttl"                  # (MCP's reverse-DNS extension key; same placeholder)


def intify(x):
    """JSON with every integral float turned back into an int (protobuf Struct values are doubles: a TTL card or
    budget carried in A2A metadata comes back as 1793836800000.0); other floats are left alone."""
    if isinstance(x, float) and math.isfinite(x) and x == int(x) and abs(x) < 2 ** 53:
        return int(x)
    if isinstance(x, dict):
        return {k: intify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [intify(v) for v in x]
    return x


def far_hash(obj):
    """SHA-256 (hex) of a far-side JSON value as the bridge saw it: RFC 8785 for the integer-only JSON TTL uses
    (msg.canonical) after `intify`; a value with other floats falls back to sorted-keys JSON with Python's float
    repr (logged as is: a hash of what the bridge saw, not a signature)."""
    v = intify(obj)
    try:
        b = MR.canon(v)
    except (TypeError, ValueError):
        b = json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()
    return hashlib.sha256(b).hexdigest()


def bridge_card(keys, j, name, kinds, endpoints, description="", D=None, limits=None, budgets=None,
                lifetime_ms=30 * 86400000, extra=None):
    """The bridge's own TTL card (docs/ttl_spec.md §4.1): msg_rt's card with `block.enforcement: "none"` (no L0: the
    bridge's guarantees are its runtime's only) and no block id or vocabulary, signed again by the identity key."""
    c = {k: v for k, v in keys.card(int(j), name, None, None, kinds, endpoints, limits, budgets, lifetime_ms).items()
         if k != "sig"}
    c["block"] = {"block_id": None, "enforcement": ENFORCEMENT, **({"D": int(D)} if D is not None else {})}
    if description:
        c["description"] = description
    c.update(extra or {})
    return {**c, "sig": MR.b64u(keys.sk[int(j)].sign(MR.CARD_PREFIX + MR.canon(c)))}


class Loop:
    """A private asyncio event loop on a daemon thread, so that the synchronous TTL side can call the bridged
    protocols' async SDKs from any thread (`run(coro, timeout)`)."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name="ttl-bridge-loop")
        self.thread.start()

    def run(self, coro, timeout=None):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)


class Peer:
    """A TTL agent without a model (see the module). me: its index in `table` (index -> agent id; default the
    keyring's); keys: its keyring (`keys.only(me)`, Ed25519); transport: a msg_rt transport; D: the deepest envelope
    it serves (outbound bridges refuse depth > D); accept: the kinds it serves; accept_from: the indices it serves
    (default: everyone in the table but itself); serve: its serving budget over its life (calls, tokens); handler:
    env -> {status, text, cut, used, error, found, items_text} (the far side's answer, for serve_once); log: its JSONL
    log (msg_rt's format: one JCS object per line, a hash chain)."""

    def __init__(self, me, keys, transport, table=None, name="bridge", D=2, accept=("ask", "get", "list", "put"),
                 accept_from=None, serve=(64, 4096), handler=None, log=None, seen=None, timeout=60.0,
                 lifetime_ms=MR.LIFETIME_MS, far=None):
        self.me, self.keys, self.tr = int(me), keys, transport
        self.table = {int(j): a for j, a in (table if table is not None else keys.ids()).items()}
        self.index_of = {a: j for j, a in self.table.items()}
        self.id = self.table[self.me]
        self.name, self.D = name, int(D)
        self.accept = set(accept)
        self.accept_from = set(accept_from) if accept_from is not None else {j for j in self.table if j != self.me}
        self.serving = MR.Budget(*serve)
        self.handler = handler
        self.timeout, self.lifetime_ms = float(timeout), int(lifetime_ms)
        self.log = Path(log) if log else None
        if seen is None and self.log is not None:
            seen = self.log.with_name(self.log.name + ".seen")
        self.seen = MR.SeenSet(seen)
        self.outstanding = set()
        self.records = []
        self.lock = threading.RLock()            # one TTL exchange at a time (the SDKs' servers are concurrent)
        self._seq, self._prev = 0, "0" * 64
        if self.log is not None and self.log.exists():
            lines = [x for x in self.log.read_bytes().split(b"\n") if x.strip()]
            if lines:
                self._seq, self._prev = len(lines), hashlib.sha256(lines[-1]).hexdigest()
        if isinstance(transport, MR.Local):
            transport.agents[self.id] = self
        self._log("start", None, table={str(j): a for j, a in sorted(self.table.items())}, profile=keys.profile,
                  enforcement=ENFORCEMENT, far=far)

    # ---- the log (msg_rt.Agent's format)
    def _log(self, event, env, **extra):
        rec = {"seq": self._seq, "prev": self._prev, "event": event, "agent": self.id, "time": MR.now_ms(), **extra}
        if env is not None:
            env = MR._loggable(env)
            rec["env"], rec["env_sha256"] = env, MR.env_hash(env)
        line = MR.canon(rec)
        self._seq, self._prev = self._seq + 1, hashlib.sha256(line).hexdigest()
        self.records.append(rec)
        if self.log is not None:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log, "ab") as f:
                f.write(line + b"\n")
        return rec

    def bridged(self, protocol, direction, far, request, response, **extra):
        """Log one far-side exchange: its hashes (far_hash), never a claim about who the far side is beyond `far`
        (what the bridged protocol's own authentication established, here the endpoint)."""
        return self._log("bridged", None, protocol=protocol, direction=direction, far=far,
                         request_sha256=far_hash(request), response_sha256=far_hash(response), **extra)

    # ---- asking a TTL agent (the inbound side of a bridge)
    def request(self, to, kind, text=None, path_text=None, depth=None, budget=(0, 0), lifetime_ms=None):
        """(reply envelope or None, error code or None): a request to the agent at index `to`, `depth` (default its
        D, from the caller: the receiving agent's limit), `budget` (calls, tokens) offered. text: the question (ask),
        the path (get), the put's text; path_text: the put's path. The reply is the first one that verifies, from
        `to`, to this peer, with this id; until `exp`."""
        with self.lock:
            peer = self.table.get(int(to))
            if peer is None or not self.keys.knows(peer):
                return None, "peer_unknown"
            depth = self.D if depth is None else int(depth)
            if not 1 <= depth <= 8:
                return None, "depth_exceeded"
            if kind == "put":
                fields = {"body": [], "text": text or "", "path": [], "put_text": [], "path_text": path_text or ""}
            elif kind == "list":
                fields = {"body": [], "text": ""}
            else:
                fields = {"body": [], "text": text or ""}
            life = min(self.lifetime_ms if lifetime_ms is None else int(lifetime_ms), int(self.timeout * 1000))
            env = MR.envelope(self.id, peer, kind, depth=depth, budget={"calls": int(budget[0]),
                                                                         "tokens": int(budget[1])},
                              vocab=None, lifetime_ms=life, **fields)
            env = self.keys.sign(env)
            self.tr.send(env)
            self._log("sent", env)
            reply, bad = self.wait(env)
            if reply is None:
                self._log("failed", None, to=int(to), kind=kind, error="bad_reply" if bad else "timeout")
                return None, "bad_reply" if bad else "timeout"
            self._log("received", reply)
            return reply, None

    def _bad_reply(self, r, env):
        if not self.keys.verify(r):
            return "bad_signature"
        if MR.check_fields(r) is not None:
            return "bad_body"
        if r["kind"] != "answer" or r["from"] != env["to"] or r["to"] != self.id or r["reply_to"] != env["id"]:
            return "bad_reply"
        t = MR.now_ms()
        if r["exp"] < t or r["ts"] > t + MR.SKEW_MS:
            return "stale"
        return None

    def wait(self, env):
        mid = env["id"]
        t_end = min(time.time() + self.timeout, env["exp"] / 1000)
        is_reply = lambda e: isinstance(e, dict) and e.get("kind") == "answer" and e.get("reply_to") == mid
        self.outstanding.add(mid)
        bad = 0
        try:
            while time.time() < t_end:
                r = self.tr.take(self.id, is_reply)
                if r is not None:
                    why = self._bad_reply(r, env)
                    if why is None:
                        return r, bad
                    bad += 1
                    self._log("rejected", r, error=why)
                    continue
                if self.serve_once():
                    continue
                if not self.tr.pump():
                    time.sleep(0.01)
        finally:
            self.outstanding.discard(mid)
        return None, bad

    # ---- answering TTL agents (the outbound side of a bridge)
    def serve_once(self):
        """Serve one envelope of the inbox, if any. A peer busy in another thread (a bridged call in flight) is
        skipped, not waited for: a Local transport's pump from another thread must not block on it."""
        if not self.lock.acquire(blocking=False):
            return False
        try:
            stray = self.tr.take(self.id, lambda e: isinstance(e, dict) and e.get("kind") == "answer" and
                                 e.get("reply_to") not in self.outstanding)
            if stray is not None:
                self._log("expired", stray)
                return True
            env = self.tr.take(self.id, lambda e: not isinstance(e, dict) or e.get("kind") != "answer")
            if env is None:
                return False
            self.handle(env)
            return True
        finally:
            self.lock.release()

    def serve_forever(self, idle=None, stop=None):
        t0 = time.time()
        while (idle is None or time.time() - t0 < idle) and not (stop is not None and stop.is_set()):
            if self.serve_once():
                t0 = time.time()
            else:
                time.sleep(0.02)

    def refusal(self, env):
        """msg_rt.Agent.refusal's checks, with this peer's D as the depth limit."""
        t = MR.now_ms()
        if MR.check_fields(env) is not None:
            return "bad_body"
        if env["ttl"] != MR.TTL:
            return "version_unsupported"
        if env["to"] != self.id:
            return "not_addressed"
        if env["exp"] < t or env["ts"] > t + MR.SKEW_MS or env["exp"] - env["ts"] > MR.LIFETIME_MS:
            return "stale"
        if env["id"] in self.seen:
            return "replayed"
        self.seen.add(env["id"], env["exp"])
        if self.index_of.get(env["from"]) not in self.accept_from:
            return "sender_not_accepted"
        if env["kind"] not in self.accept:
            return "kind_not_accepted"
        if not 1 <= env["depth"] <= self.D:
            return "depth_exceeded"
        if not self.serving.take_call():
            return "serving_budget_exhausted"
        return None

    def handle(self, env):
        """Answer one received envelope: None for one that does not verify (nothing signed for a forger), else the
        signed reply (the handler's answer, or a refusal)."""
        if not isinstance(env, dict) or not self.keys.verify(env):
            self._log("rejected", env if isinstance(env, dict) else {"unparsable": True}, error="bad_signature")
            return None
        why = self.refusal(env)
        self._log("delivered", env, accepted=why is None, error=why)
        res = {}
        if why is None:
            if self.handler is None:
                why = "kind_not_accepted"
            else:
                try:
                    res = self.handler(env) or {}
                except Exception as e:  # noqa: BLE001 - a failure is a fail reply, never a crash of the bridge
                    self._log("error", None, error=f"{type(e).__name__}: {e}"[:400])
                    res = {"status": "fail", "error": "internal"}
                if res.get("status") != "ok":
                    why = res.get("error") or "internal"
        ok = why is None
        used = res.get("used") or {"calls": 0, "tokens": 0}
        used = {"calls": max(0, int(used.get("calls", 0))), "tokens": max(0, int(used.get("tokens", 0)))}
        for _ in range(min(used["tokens"], self.serving.tokens)):
            self.serving.take_token()
        extra = {"error": why}
        if ok:
            extra = {}
            if env["kind"] == "get":
                extra["found"] = bool(res.get("found"))
            if env["kind"] == "list":
                items = [str(x) for x in res.get("items_text") or []]
                extra["items"], extra["items_text"] = [[] for _ in items], items
        text = (res.get("text") or "") if ok else None
        if ok and env["kind"] in ("list", "put"):
            text = ""
        reply = self.keys.sign(MR.envelope(self.id, env["from"], "answer", [], text=text, vocab=None,
                                           reply_to=env["id"], status="ok" if ok else "fail",
                                           cut=bool(res.get("cut")) and ok, used=used, **extra))
        self.tr.send(reply)
        self._log("replied", reply)
        return reply

    def card(self, kinds, endpoints, description="", **kw):
        return bridge_card(self.keys, self.me, self.name, kinds, endpoints, description, D=self.D, **kw)


def measure(text, tok=None):
    """The bridge's measurement of a far-side reply (the far side reports no `used`): calls 1, tokens = its length in
    the receiver's tokens with `tok`, else in whitespace-separated words."""
    n = len(tok.encode(text, add_special_tokens=False).ids) if tok is not None else len(text.split())
    return {"calls": 1, "tokens": n}


def clip(text, max_answer=128, tok=None):
    """(text, cut): a far-side reply truncated to `max_answer` tokens of `tok` (else words)."""
    if tok is not None:
        enc = tok.encode(text, add_special_tokens=False)
        if len(enc.ids) <= max_answer:
            return text, False
        end = enc.offsets[max_answer - 1][1] if max_answer > 0 else 0
        return text[:end], True
    w = text.split()
    if len(w) <= max_answer:
        return text, False
    return " ".join(w[:max_answer]), True
