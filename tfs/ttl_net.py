"""TTL's network bindings (docs/ttl_spec.md §5.2 HTTP, §5.3 sockets) for the agent runtime (tfs/msg_rt.py `Agent`):
the same four operations as the spool (`send`, `take`, `card`, `publish_card`, plus `take_wait`), over TLS 1.3.

    tr = HttpTransport(Directory("peers.json"))           # listens on 127.0.0.1, a free port
    a = msg_rt.Agent(model, me=2, allow=[3, 4], transport=tr, keys=keys.only(2), ...)   # attaches itself
    a.start(workers=2)                                     # serve concurrently (or a.serve_forever())

**Keys on the channel.** Python's `ssl` has no RFC 7250 raw public keys, so each signing key of a card carries a
self-signed X.509 certificate (`x509` in the card's key entry, `msg_rt.make_cert`). The certificate is a carrier only:
a peer checks that the TLS key is one of the card's signing keys valid now, never names, dates or a CA. The TLS 1.3
handshake proves possession of that key. A client checks the server's key after the handshake (the context does not
verify, the pin does); a socket server verifies client certificates against the pinned peers' card certificates, and
then maps the key to the peer. `ssl` loads keys only from files: the current signing key is written to a private
temporary directory (0700, the file 0600) for as long as the transport runs.

**HTTP** (`HttpTransport`): `GET /.well-known/ttl-card.json` (the card); `POST /ttl/v0.1/inbox` (an envelope:
202 queued; 200 with the reply if the client sent `Prefer: wait=N` and the reply came within N s; 400 malformed, 401 a
signature that does not verify, 413 too large, 429 the inbox full (per sender or in all) with `Retry-After`: none of
them signed); `GET /ttl/v0.1/replies/{id}` (200 the reply, 202 pending, 404 unknown; `Prefer: wait=N` long-polls);
`GET /ttl/v0.1/replies/{id}/events` (SSE: `progress` events, queued / serving, then `reply`). Replies reach the
sender by polling (`reply="poll"`, the default) or are POSTed to its own inbox (`reply="push"`; its card says which).
Server authentication only (every envelope is signed).

**Sockets** (`SocketTransport`): TCP + TLS 1.3, ALPN `ttl/0.1`, both sides authenticated by their card keys;
frames of a 4-byte big-endian length (at most the card's max_envelope) and the JCS bytes of an envelope. Each TLS
connection is written by one side only (its client): replies come back on the receiver's own connection to the
sender's listener, so no TLS object is used by two threads. An envelope on a connection must be from the agent the
channel authenticated (else: disconnected), as must a frame that does not parse. A full inbox stops the reader
(TCP back-pressure). Cards: an unauthenticated connection may send `{"ttl_card_get": "0.1"}` and gets the card.

Peers are found by their cards' endpoints, or, before a card is held, by a `Directory` (agent id -> endpoints: the
person's pinned configuration, a JSON file). All the demos listen on 127.0.0.1 only.

Python because tern has no TLS, sockets or threads; this is glue around the standard library (`ssl`, `http.server`,
`http.client`, `socket`) and `cryptography` (already a dependency), nothing new.
"""

import http.client
import http.server
import json
import os
import select
import shutil
import socket
import ssl
import struct
import tempfile
import threading
import time
from pathlib import Path

from cryptography.hazmat.primitives import serialization as S
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from . import msg_rt as MR

ALPN = "ttl/0.1"
MEDIA = "application/ttl+json"
BASE = "/ttl/v0.1/"
WELL_KNOWN = "/.well-known/ttl-card.json"
CARD_GET = {"ttl_card_get": MR.TTL}


class Directory:
    """Where peers listen before their cards are held: {agent id: [endpoint, ...]} in a JSON file (or in memory).
    The person running an agent writes it (the demos register each agent as it starts). Trust is not here: an
    endpoint is only where to connect; who answers is checked against the pinned agent id's card."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.mem = {}
        self.lock = threading.Lock()

    def _read(self):
        if self.path is not None and self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except ValueError:
                return {}
        return dict(self.mem)

    def register(self, agent_id, endpoints):
        with self.lock:
            d = self._read()
            d[agent_id] = endpoints
            if self.path is not None:
                MR._write_atomic(self.path, json.dumps(d, indent=1))
            else:
                self.mem = d

    def endpoints(self, agent_id):
        return self._read().get(agent_id, [])


def _endpoint(agent, agent_id, binding):
    """The peer's endpoint of this binding: from its card if held, else the directory."""
    keys = agent.keys
    j = keys.index_of.get(agent_id)
    card = keys.cards.get(j) if j is not None else None
    eps = (card or {}).get("endpoints") or []
    if not any(e.get("binding") == binding for e in eps):
        eps = agent.tr.directory.endpoints(agent_id) if agent.tr.directory is not None else []
    return next((e for e in eps if e.get("binding") == binding), None)


class Inbox:
    """The envelopes a binding received for its agent: thread safe, bounded in all (`max_queue`) and per sender
    (`per_sender`); take / take_wait as the runtime's transports."""

    def __init__(self, max_queue=256, per_sender=64):
        self.q, self.n_from = [], {}
        self.cv = threading.Condition()
        self.max_queue, self.per_sender = int(max_queue), int(per_sender)
        self.on_take = None

    def put(self, env, block=False, timeout=None):
        """Queue env; False if the inbox is full (block: wait for room up to timeout seconds)."""
        s = env.get("from")
        t_end = None if timeout is None else time.time() + timeout
        with self.cv:
            while len(self.q) >= self.max_queue or self.n_from.get(s, 0) >= self.per_sender:
                if not block or (t_end is not None and time.time() >= t_end):
                    return False
                self.cv.wait(0.1 if t_end is None else max(0.0, min(0.1, t_end - time.time())))
            self.q.append(env)
            self.n_from[s] = self.n_from.get(s, 0) + 1
            self.cv.notify_all()
            return True

    def take(self, pred=lambda e: True):
        with self.cv:
            for i, e in enumerate(self.q):
                if pred(e):
                    self.q.pop(i)
                    s = e.get("from")
                    self.n_from[s] -= 1
                    if not self.n_from[s]:
                        del self.n_from[s]
                    self.cv.notify_all()
                    break
            else:
                return None
        if self.on_take is not None:
            self.on_take(e)
        return e

    def take_wait(self, pred=lambda e: True, timeout=0.0):
        t_end = time.time() + timeout
        with self.cv:
            while True:
                e = self.take(pred)
                if e is not None or time.time() >= t_end:
                    return e
                self.cv.wait(max(0.0, min(t_end - time.time(), 0.05)))

    def __len__(self):
        return len(self.q)


class Tls:
    """TLS 1.3 contexts from an agent's keys: its current signing key's certificate as its own, the pinned peers'
    card keys as the only keys it accepts (see the module)."""

    def __init__(self, agent):
        self.agent = agent
        self.dir = Path(tempfile.mkdtemp(prefix="ttl_tls_"))
        os.chmod(self.dir, 0o700)
        self.lock = threading.Lock()
        self._files, self._srv, self._cli = {}, {}, {}

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def own(self):
        """(kid, cert file, key file) of the agent's current signing key."""
        keys, me = self.agent.keys, self.agent.me
        kid = keys.current_kid(me)
        with self.lock:
            if kid not in self._files:
                der = keys.ensure_cert(me, kid)
                _, sk = keys.signing_key(me, kid)
                cf, kf = self.dir / f"{kid}.crt", self.dir / f"{kid}.key"
                fd = os.open(kf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(sk.private_bytes(S.Encoding.PEM, S.PrivateFormat.PKCS8, S.NoEncryption()))
                cf.write_bytes(ssl.DER_cert_to_PEM_cert(der).encode())
                self._files[kid] = (str(cf), str(kf))
        return (kid, *self._files[kid])

    def _peer_certs(self):
        a = self.agent
        out = []
        for j in sorted(a.table):
            if j != a.me:
                out += a.keys.certs(j)
        return out

    def server(self, client_auth):
        """A server context: the own key; with client_auth, client certificates verified against the pinned peers'
        card certificates (CERT_OPTIONAL: a client without one may only fetch the card)."""
        kid, cf, kf = self.own()
        certs = self._peer_certs() if client_auth else []
        key = (kid, client_auth, tuple(certs))
        with self.lock:
            ctx = self._srv.get(key)
            if ctx is None:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_3
                ctx.load_cert_chain(cf, kf)
                ctx.num_tickets = 0
                if client_auth:
                    ctx.set_alpn_protocols([ALPN])
                    ctx.verify_mode = ssl.CERT_OPTIONAL
                    for der in certs:
                        ctx.load_verify_locations(cadata=der)
                self._srv = {key: ctx}
        return ctx

    def client(self, with_cert, alpn=False):
        """A client context: the server's key is checked after the handshake (`peer_index`), not by the context."""
        kid, cf, kf = self.own() if with_cert else (None, None, None)
        key = (kid, alpn)
        with self.lock:
            ctx = self._cli.get(key)
            if ctx is None:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_3
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE           # (the pin below is the check: the card's keys)
                if with_cert:
                    ctx.load_cert_chain(cf, kf)
                if alpn:
                    ctx.set_alpn_protocols([ALPN])
                self._cli[key] = ctx
        return ctx

    def peer_index(self, sock, expect=None):
        """The agent index whose current card key the TLS peer authenticated with (expect: only that index), or
        None. (TLS 1.3's CertificateVerify proves the key; the pin says whose it is.)"""
        der = sock.getpeercert(binary_form=True)
        pub = MR.cert_key(der) if der else None
        if pub is None:
            return None
        keys = self.agent.keys
        for j in ([expect] if expect is not None else sorted(self.agent.table)):
            if j != self.agent.me and pub in keys.tls_keys(j):
                return j
        return None


def _prefer_wait(h):
    """Seconds of a `Prefer: wait=N` header (RFC 7240), or None."""
    for part in (h or "").split(","):
        k, _, v = part.strip().partition("=")
        if k.strip().lower() == "wait":
            try:
                return max(0.0, min(float(v.strip()), 60.0))
            except ValueError:
                return None
    return None


class _Base:
    """What the bindings share: the inbox, the replies they served (HTTP), the card, the agent."""

    def __init__(self, directory=None, max_queue=256, per_sender=64):
        self.directory = directory if directory is not None else Directory()
        self.inbox = Inbox(max_queue, per_sender)
        self.agent = None
        self.tls = None
        self.my_card = None
        self.cards_seen = {}
        self.errors = []
        self.stats = {"sent": 0, "received": 0, "refused_4xx": 0, "rate_limited_429": 0, "retries": 0,
                      "reconnects": 0, "handshake_failures": 0, "pin_failures": 0, "bytes_out": 0, "bytes_in": 0}
        self._closed = threading.Event()
        self._slock = threading.Lock()

    def _stat(self, k, n=1):
        with self._slock:
            self.stats[k] += n

    def _err(self, what):
        with self._slock:
            self.errors.append([MR.now_ms(), what[:300]])
            del self.errors[:-200]

    def attach(self, agent):
        self.agent = agent
        self.tls = Tls(agent)
        self.tls.own()                          # (its certificate made now, so that the card carries it)
        self._start()

    def take(self, agent, pred=lambda e: True):
        return self.inbox.take(pred)

    def take_wait(self, agent, pred=lambda e: True, timeout=0.0):
        return self.inbox.take_wait(pred, timeout)

    def publish_card(self, card):
        self.my_card = card
        self.directory.register(card["agent_id"], card.get("endpoints") or self.endpoints())

    def pump(self):
        return False

    def close(self):
        self._closed.set()
        if self.tls is not None:
            self.tls.close()

    def _verify(self, env):
        """The agent's signature check (a card fetched if the envelope names a kid not held)."""
        return self.agent is not None and self.agent.keys.verify(env)


# ---- HTTP ---------------------------------------------------------------------------------------------------------

class _HttpServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def finish_request(self, request, client_address):          # (in the request's thread: the TLS handshake too)
        tr = self.ttl
        try:
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # (headers and body are two writes)
            request = tr.tls.server(False).wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError) as e:
            tr._stat("handshake_failures")
            tr._err(f"http handshake: {e}")
            return
        self.RequestHandlerClass(request, client_address, self)


class _HttpHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ttl/0.1"
    timeout = 120

    def log_message(self, *a):
        pass

    def _send(self, code, obj=None, headers=None, media=MEDIA):
        body = b"" if obj is None else (MR.canon(obj) if media == MEDIA else json.dumps(obj).encode())
        self.send_response(code)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)
        self.server.ttl._stat("bytes_out", len(body))

    def _plain(self, code, error, headers=None):
        """An unsigned refusal (docs/ttl_spec.md §5.2: nothing is signed for an envelope that does not verify)."""
        self.server.ttl._stat("refused_4xx")
        self._send(code, {"error": error}, headers, media="application/json")

    def do_GET(self):
        tr = self.server.ttl
        path = self.path.split("?")[0]
        if path == WELL_KNOWN:
            if tr.my_card is None:
                return self._plain(404, "no card")
            ttl = int(tr.my_card.get("refresh_ms", MR.REFRESH_MS)) // 1000
            return self._send(200, tr.my_card, {"Cache-Control": f"max-age={max(ttl, 0)}"}, media="application/json")
        if path.startswith(BASE + "replies/"):
            rest = path[len(BASE + "replies/"):]
            mid, _, tail = rest.partition("/")
            if tail == "events":
                return self._events(mid)
            if tail:
                return self._plain(404, "not found")
            r = tr.reply_for(mid, _prefer_wait(self.headers.get("Prefer")))
            if r is None:
                return self._plain(404, "unknown id")
            if r == "pending":
                return self._send(202, {"id": mid, "state": tr.state.get(mid, {}).get("state")})
            return self._send(200, r)
        return self._plain(404, "not found")

    def _events(self, mid):
        tr = self.server.ttl
        if mid not in tr.state:
            return self._plain(404, "unknown id")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        last = None
        t_end = min(time.time() + 120, tr.state[mid].get("exp", 0) / 1000 + 1)
        while time.time() < t_end:
            with tr.cv:                                 # (read under the lock, written outside it)
                st = tr.state.get(mid, {}).get("state")
                rep = tr.replies.get(mid)
                if st == last and rep is None:
                    tr.cv.wait(0.2)
                    continue
            if st != last and st != "replied":
                self.wfile.write(f"event: progress\ndata: {json.dumps({'id': mid, 'state': st})}\n\n".encode())
                self.wfile.flush()
            if rep is not None:
                self.wfile.write(b"event: reply\ndata: " + MR.canon(rep) + b"\n\n")
                self.wfile.flush()
                return None
            last = st
        return None

    def do_POST(self):
        tr = self.server.ttl
        if self.path.split("?")[0] != BASE + "inbox":
            return self._plain(404, "not found")
        try:
            n = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            n = -1
        if n < 0:
            self.close_connection = True
            return self._plain(411, "length required")
        if n > MR.MAX_ENVELOPE:
            self.close_connection = True
            return self._plain(413, "envelope too large")
        raw = self.rfile.read(n)
        tr._stat("bytes_in", len(raw))
        try:
            env = json.loads(raw)
        except ValueError:
            return self._plain(400, "malformed JSON")
        if MR.check_fields(env) is not None:
            return self._plain(400, "missing or mistyped fields")
        if not tr._verify(env):
            return self._plain(401, "signature does not verify")
        if not tr.inbox.put(env):
            tr._stat("rate_limited_429")
            return self._plain(429, "inbox full", {"Retry-After": "1"})
        tr._stat("received")
        mid = env["id"]
        if env["kind"] != "answer":
            tr.queued(env)
            w = _prefer_wait(self.headers.get("Prefer"))
            if w:
                r = tr.reply_for(mid, min(w, max(0.0, env["exp"] / 1000 - time.time())))
                if isinstance(r, dict):
                    return self._send(200, r, {"Preference-Applied": f"wait={w:g}"})
        return self._send(202, {"id": mid})


class HttpTransport(_Base):
    """The HTTP binding (see the module). host must be a local address in the demos (127.0.0.1). reply: how replies
    reach this agent ("poll": it polls the receiver; "push": the receiver POSTs them here). wait: the Prefer: wait
    seconds of each POST (0: none)."""

    def __init__(self, directory=None, host="127.0.0.1", port=0, reply="poll", wait=10.0, max_queue=256,
                 per_sender=64, max_outstanding=64):
        super().__init__(directory, max_queue, per_sender)
        self.host, self.reply_mode, self.wait = host, reply, float(wait)
        self.srv = _HttpServer((host, port), _HttpHandler, bind_and_activate=True)
        self.srv.ttl = self
        self.port = self.srv.server_address[1]
        self.replies, self.state = {}, {}
        self.cv = threading.Condition()
        self.inbox.on_take = self._taken
        self._pool, self._plock = {}, threading.Lock()
        self._slots = threading.BoundedSemaphore(int(max_outstanding))
        self._thread = None

    def endpoints(self):
        return [{"binding": "http", "url": f"https://{self.host}:{self.port}{BASE}", "reply": self.reply_mode}]

    def _start(self):
        self._thread = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True,
                                        name="ttl-http")
        self._thread.start()

    def close(self):
        super().close()
        self.srv.shutdown()
        self.srv.server_close()
        with self._plock:
            for conns in self._pool.values():
                for c in conns:
                    c.close()
            self._pool.clear()

    # ---- the receiver's side: replies it served
    def queued(self, env):
        with self.cv:
            self.state.setdefault(env["id"], {"state": "queued", "exp": env["exp"], "from": env["from"]})
            self.cv.notify_all()

    def _taken(self, env):
        if env.get("kind") != "answer":
            with self.cv:
                if env.get("id") in self.state:
                    self.state[env["id"]]["state"] = "serving"
                    self.cv.notify_all()

    def reply_for(self, mid, wait=None):
        """The reply this agent sent to request mid, "pending", or None (unknown); waiting up to `wait` s."""
        t_end = time.time() + (wait or 0)
        with self.cv:
            while True:
                if mid in self.replies:
                    return self.replies[mid]
                if mid not in self.state:
                    return None
                if time.time() >= t_end:
                    return "pending"
                self.cv.wait(max(0.0, min(0.2, t_end - time.time())))

    def _prune(self):
        t = MR.now_ms() - MR.SKEW_MS
        with self.cv:
            for k in [k for k, s in self.state.items() if s.get("exp", 0) < t]:
                self.state.pop(k, None)
                self.replies.pop(k, None)

    def send(self, env):
        self._stat("sent")
        if env.get("kind") == "answer":                  # a reply: kept for polling (the first one per id)
            with self.cv:
                self.replies.setdefault(env["reply_to"], env)
                self.state.setdefault(env["reply_to"], {"exp": env["exp"]})["state"] = "replied"
                self.cv.notify_all()
            self._prune()
            ep = _endpoint(self.agent, env["to"], "http")
            if ep and ep.get("reply") == "push":
                threading.Thread(target=self._post_reply, args=(env, ep), daemon=True).start()
            return
        threading.Thread(target=self._deliver, args=(env,), daemon=True, name="ttl-http-send").start()

    # ---- the client side
    def _conn(self, url, peer_j, pin=True):
        """(connection, (host, port)) to url's server, its TLS key pinned to peer_j's card keys (a pooled one when
        free)."""
        hp = url.split("//", 1)[1].split("/", 1)[0]
        host, _, port = hp.rpartition(":")
        key = (host, int(port), pin)
        with self._plock:
            free = self._pool.get(key) or []
            c = free.pop() if free else None
        if c is not None and (not pin or self.tls.peer_index(c.sock, peer_j) is not None):
            return c, key                                   # (pooled: still one of the card's keys)
        if c is not None:
            c.close()
        c = http.client.HTTPSConnection(host, int(port), context=self.tls.client(False), timeout=30)
        c.connect()
        c.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if pin and self.tls.peer_index(c.sock, peer_j) is None:
            self.agent.keys.refresh(peer_j, unknown=True)        # rotated? the card says which keys are its own
            if self.tls.peer_index(c.sock, peer_j) is None:
                c.close()
                self._stat("pin_failures")
                raise ssl.SSLError("the server's TLS key is not one of the pinned card's keys")
        return c, key

    def _put_back(self, c, key):
        with self._plock:
            self._pool.setdefault(key, []).append(c)

    def _request(self, url, peer_j, method, path, body=None, headers=None, pin=True):
        """(status, headers, body bytes); one retry on a stale pooled connection."""
        for attempt in range(2):
            c, key = self._conn(url, peer_j, pin)
            try:
                c.request(method, path, body=body, headers={"Content-Type": MEDIA, **(headers or {})})
                r = c.getresponse()
                data = r.read()
                hd = {k.lower(): v for k, v in r.getheaders()}
                if r.will_close:
                    c.close()
                else:
                    self._put_back(c, key)
                self._stat("bytes_in", len(data))
                return r.status, hd, data
            except (http.client.HTTPException, OSError):
                c.close()
                if attempt:
                    raise
                self._stat("reconnects")
        raise OSError("unreachable")

    def _base(self, agent_id):
        ep = _endpoint(self.agent, agent_id, "http")
        if ep is None:
            raise OSError(f"no http endpoint for {agent_id[:20]}")
        url = ep["url"]
        return url, "/" + url.split("//", 1)[1].split("/", 1)[1]

    def _deliver(self, env):
        """POST a request to its addressee's inbox and bring the reply back into this agent's inbox: the POST's
        200 (Prefer: wait), or by polling replies/{id}, or (push) by the peer's own POST. Until env's exp."""
        with self._slots:
            j = self.agent.keys.index_of.get(env["to"])
            t_end = env["exp"] / 1000
            body = MR.canon(env)
            self._stat("bytes_out", len(body))
            while time.time() < t_end and not self._closed.is_set():
                try:
                    url, base = self._base(env["to"])
                    w = max(0.0, min(self.wait, t_end - time.time()))
                    hd = {"Prefer": f"wait={w:.1f}"} if w >= 0.1 else {}
                    st, h, data = self._request(url, j, "POST", base + "inbox", body, hd)
                    if st == 200:
                        self._incoming(data)
                        return
                    if st == 202:
                        if self.reply_mode == "push":
                            return
                        return self._poll(env, url, base, j, t_end)
                    if st == 429:
                        self._stat("retries")
                        time.sleep(min(float(h.get("retry-after", "1") or 1), max(0.0, t_end - time.time())))
                        continue
                    self._err(f"POST inbox {st}: {data[:120]!r}")
                    return
                except (OSError, ssl.SSLError, http.client.HTTPException) as e:
                    self._err(f"POST inbox: {type(e).__name__}: {e}")
                    self._stat("retries")
                    time.sleep(0.2)

    def _poll(self, env, url, base, j, t_end):
        while time.time() < t_end and not self._closed.is_set():
            w = max(0.0, min(20.0, t_end - time.time()))
            try:
                st, _h, data = self._request(url, j, "GET", f"{base}replies/{env['id']}",
                                             headers={"Prefer": f"wait={w:.1f}"})
            except (OSError, ssl.SSLError, http.client.HTTPException) as e:
                self._err(f"GET reply: {type(e).__name__}: {e}")
                time.sleep(0.2)
                continue
            if st == 200:
                self._incoming(data)
                return
            if st != 202:
                self._err(f"GET reply {st}")
                return

    def _incoming(self, data):
        try:
            r = json.loads(data)
        except ValueError:
            self._err("a reply that does not parse")
            return
        if isinstance(r, dict):
            self.inbox.put(r, block=True, timeout=5)        # (the runtime verifies it: the first verified wins)

    def _post_reply(self, env, ep):
        url = ep["url"]
        base = "/" + url.split("//", 1)[1].split("/", 1)[1]
        j = self.agent.keys.index_of.get(env["to"])
        for _ in range(3):
            try:
                st, _h, _d = self._request(url, j, "POST", base + "inbox", MR.canon(env))
                if st in (200, 202):
                    return
                if st != 429:
                    self._err(f"push reply {st}")
                    return
            except (OSError, ssl.SSLError, http.client.HTTPException) as e:
                self._err(f"push reply: {e}")
            time.sleep(0.3)

    def card(self, agent_id):
        """A peer's card from its /.well-known/ttl-card.json (TLS not pinned: the card is signed by the pinned
        identity key, which the runtime checks)."""
        if self.my_card is not None and agent_id == self.my_card["agent_id"]:
            return self.my_card
        ep = _endpoint(self.agent, agent_id, "http")
        if ep is None:
            return None
        url = ep["url"]
        st, _h, data = self._request(url, None, "GET", WELL_KNOWN, pin=False)
        if st != 200:
            return None
        c = json.loads(data)
        return c if isinstance(c, dict) and c.get("agent_id") == agent_id else None

    def events(self, agent_id, mid, timeout=30.0):
        """[(event, data)] of a request's SSE stream at its receiver (replies/{id}/events), until the reply."""
        url, base = self._base(agent_id)
        hp = url.split("//", 1)[1].split("/", 1)[0]
        host, _, port = hp.rpartition(":")
        c = http.client.HTTPSConnection(host, int(port), context=self.tls.client(False), timeout=timeout)
        c.connect()
        if self.tls.peer_index(c.sock, self.agent.keys.index_of.get(agent_id)) is None:
            c.close()
            raise ssl.SSLError("pin")
        c.request("GET", f"{base}replies/{mid}/events", headers={"Accept": "text/event-stream"})
        r = c.getresponse()
        out, ev = [], None
        for line in r:
            line = line.decode().rstrip("\n")
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                out.append((ev, json.loads(line[6:])))
                if ev == "reply":
                    break
        c.close()
        return out

    def raw_post(self, agent_id, body, headers=None):
        """(status, body) of a raw POST to a peer's inbox (tests and demos: malformed or forged requests)."""
        url, base = self._base(agent_id)
        st, _h, data = self._request(url, self.agent.keys.index_of.get(agent_id), "POST", base + "inbox", body,
                                     headers)
        return st, data


# ---- sockets ------------------------------------------------------------------------------------------------------

def _read_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        b = sock.recv(n - len(buf))
        if not b:
            raise ConnectionError("closed")
        buf += b
    return bytes(buf)


def read_frame(sock, limit=MR.MAX_ENVELOPE):
    """One frame: a 4-byte big-endian length (at most `limit`), then that many bytes of JSON. ValueError if it is
    too long or does not parse (the connection is then closed)."""
    (n,) = struct.unpack(">I", _read_exact(sock, 4))
    if n > limit:
        raise ValueError(f"frame of {n} bytes")
    obj = json.loads(_read_exact(sock, n))
    if not isinstance(obj, dict):
        raise ValueError("not an object")  # noqa: TRY004 - a bad frame, as one that does not parse
    return obj, n + 4


def frame(obj):
    b = MR.canon(obj)
    return struct.pack(">I", len(b)) + b


class _Out:
    """An outgoing authenticated connection to one peer: written by this side only, under a lock."""

    def __init__(self, sock, j):
        self.sock, self.j, self.lock = sock, j, threading.Lock()
        self.dead = False


class SocketTransport(_Base):
    """The socket binding (see the module): listens on host:port (127.0.0.1 in the demos); envelopes to a peer go on
    one outgoing TLS connection per peer, authenticated both ways by card keys."""

    def __init__(self, directory=None, host="127.0.0.1", port=0, max_queue=256, per_sender=64):
        super().__init__(directory, max_queue, per_sender)
        self.host = host
        self.lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.lsock.bind((host, port))
        self.lsock.listen(64)
        self.port = self.lsock.getsockname()[1]
        self.out, self._olock = {}, threading.Lock()
        self.inbound = []
        self._last_refresh = 0.0

    def endpoints(self):
        return [{"binding": "socket", "host": self.host, "port": self.port}]

    def _start(self):
        threading.Thread(target=self._accept, daemon=True, name="ttl-sock-accept").start()

    def close(self):
        super().close()
        try:
            self.lsock.close()
        except OSError:
            pass
        with self._olock:
            for o in self.out.values():
                o.sock.close()
            self.out.clear()
        for s in list(self.inbound):
            try:
                s.close()
            except OSError:
                pass

    # ---- the listening side
    def _accept(self):
        while not self._closed.is_set():
            try:
                raw, _ = self.lsock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve_conn, args=(raw,), daemon=True, name="ttl-sock-in").start()

    def _refresh_peers(self):
        """After a handshake that failed (a peer's new key not held yet): refetch the peers' cards, once a second."""
        if time.time() - self._last_refresh < 1.0:
            return
        self._last_refresh = time.time()
        try:
            self.agent.refresh_cards(force=True)
        except Exception as e:  # noqa: BLE001 - unreachable peers keep their cards
            self._err(f"card refresh: {e}")

    def _serve_conn(self, raw):
        raw.settimeout(30)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            s = self.tls.server(True).wrap_socket(raw, server_side=True)
        except (ssl.SSLError, OSError) as e:
            self._stat("handshake_failures")
            self._err(f"socket handshake: {e}")
            raw.close()
            if "certificate" in str(e).lower() or "unknown ca" in str(e).lower():
                self._refresh_peers()
            return
        self.inbound.append(s)
        try:
            if s.selected_alpn_protocol() != ALPN:
                raise ValueError("ALPN is not ttl/0.1")
            j = self.tls.peer_index(s)
            der = s.getpeercert(binary_form=True)
            if der and j is None:
                self._stat("pin_failures")
                raise ValueError("a client key that is no pinned peer's")
            peer = self.agent.table.get(j) if j is not None else None
            pub = MR.cert_key(der) if der else None
            s.sendall(frame({"ttl_ready": MR.TTL, "agent": self.agent.id}))   # (TLS 1.3: the client learns here
            s.settimeout(None)                                                 #  that its certificate was taken)
            while not self._closed.is_set():
                obj, n = read_frame(s)
                self._stat("bytes_in", n)
                if obj == CARD_GET:
                    s.sendall(frame(self.my_card or {"error": "no card"}))
                    continue
                if peer is None:
                    raise ValueError("an envelope on an unauthenticated connection")
                if pub not in self.agent.keys.tls_keys(j):
                    raise ValueError("the channel's key is no longer valid")
                if obj.get("from") != peer:
                    raise ValueError("an envelope from another agent than the channel's")
                if MR.check_fields(obj) is not None or not self._verify(obj):
                    self._err("an envelope that does not verify (dropped, nothing signed)")
                    continue
                self.inbox.put(obj, block=True)            # a full inbox stops this reader: TCP back-pressure
                self._stat("received")
        except (ConnectionError, ssl.SSLError, OSError, ValueError, struct.error) as e:
            if not isinstance(e, ConnectionError):
                self._err(f"socket in: {type(e).__name__}: {e}")
        finally:
            try:
                s.close()
            except OSError:
                pass
            if s in self.inbound:
                self.inbound.remove(s)

    # ---- the connecting side
    def _connect(self, agent_id, j, with_cert=True):
        ep = _endpoint(self.agent, agent_id, "socket")
        if ep is None:
            raise OSError(f"no socket endpoint for {agent_id[:20]}")
        raw = socket.create_connection((ep["host"], int(ep["port"])), timeout=10)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s = self.tls.client(with_cert, alpn=True).wrap_socket(raw)
        if s.selected_alpn_protocol() != ALPN:
            s.close()
            raise ssl.SSLError("ALPN is not ttl/0.1")
        if j is not None and self.tls.peer_index(s, j) is None:
            self.agent.keys.refresh(j, unknown=True)
            if self.tls.peer_index(s, j) is None:
                s.close()
                self._stat("pin_failures")
                raise ssl.SSLError("the server's TLS key is not one of the pinned card's keys")
        try:
            ready, _ = read_frame(s)                       # the server took this side's key (or closed)
        except (ValueError, ConnectionError, OSError) as e:
            s.close()
            raise ssl.SSLError(f"no ready frame: {e}") from e
        if ready.get("ttl_ready") != MR.TTL or ready.get("agent") != agent_id:
            s.close()
            raise ssl.SSLError("not the agent's listener")
        return s

    def _out(self, agent_id):
        j = self.agent.keys.index_of.get(agent_id)
        kid = self.agent.keys.current_kid(self.agent.me)
        with self._olock:
            o = self.out.get(agent_id)
            if o is not None and not o.dead and o.kid == kid and not select.select([o.sock], [], [], 0)[0]:
                return o                                    # (readable: the peer closed it; it never writes)
            if o is not None:
                o.sock.close()
        s = self._connect(agent_id, j)
        s.settimeout(30)
        o = _Out(s, j)
        o.kid = kid
        with self._olock:
            self.out[agent_id] = o
        return o

    def send(self, env):
        self._stat("sent")
        data = frame(env)
        if not self._try_send(env["to"], data):
            threading.Thread(target=self._send_retry, args=(env, data), daemon=True, name="ttl-sock-send").start()

    def _try_send(self, agent_id, data):
        try:
            o = self._out(agent_id)
            with o.lock:
                o.sock.sendall(data)
            self._stat("bytes_out", len(data))
            return True
        except (OSError, ssl.SSLError) as e:
            self._err(f"socket out: {type(e).__name__}: {e}")
            with self._olock:
                o = self.out.pop(agent_id, None)
            if o is not None:
                o.dead = True
                o.sock.close()
            return False

    def _send_retry(self, env, data):
        """Retry a send that failed (a peer restarting, or not holding this agent's new key yet: it refetches the
        cards when a handshake fails) until the envelope's exp."""
        delay = 0.2
        while time.time() < env["exp"] / 1000 and not self._closed.is_set():
            time.sleep(delay)
            self._stat("retries")
            if self._try_send(env["to"], data):
                return
            delay = min(delay * 2, 2.0)

    def card(self, agent_id):
        """A peer's card over an unauthenticated connection ({"ttl_card_get": "0.1"}; the card is self-signed by
        the pinned identity key, which the runtime checks)."""
        if self.my_card is not None and agent_id == self.my_card["agent_id"]:
            return self.my_card
        s = self._connect(agent_id, None, with_cert=False)
        try:
            s.sendall(frame(CARD_GET))
            c, _ = read_frame(s)
        finally:
            s.close()
        return c if c.get("agent_id") == agent_id else None

    def raw_connect(self, agent_id, with_cert=True, sk=None):
        """A raw TLS connection to a peer's listener (tests and demos: wrong keys, bad frames). sk: present this
        Ed25519 private key's certificate instead of the agent's own."""
        if sk is None:
            return self._connect(agent_id, self.agent.keys.index_of.get(agent_id), with_cert)
        ep = _endpoint(self.agent, agent_id, "socket")
        d = Path(tempfile.mkdtemp(prefix="ttl_raw_"))
        try:
            (d / "c.pem").write_bytes(ssl.DER_cert_to_PEM_cert(MR.make_cert(sk, "raw")).encode())
            (d / "k.pem").write_bytes(sk.private_bytes(S.Encoding.PEM, S.PrivateFormat.PKCS8, S.NoEncryption()))
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_3
            ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
            ctx.load_cert_chain(str(d / "c.pem"), str(d / "k.pem"))
            ctx.set_alpn_protocols([ALPN])
            return ctx.wrap_socket(socket.create_connection((ep["host"], int(ep["port"])), timeout=10))
        finally:
            shutil.rmtree(d, ignore_errors=True)


def new_key():
    """A fresh Ed25519 private key (tests and demos: a key no card lists)."""
    return Ed25519PrivateKey.generate()
