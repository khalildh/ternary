"""The TTL <-> A2A bridge (docs/ttl_spec.md §8.1), on the official A2A Python SDK (`a2a-sdk` 1.x, A2A protocol 1.0;
`uv sync --extra bridge`). Both directions sit on a tfs/ttl_bridge.py `Peer`: a TTL identity with no model and no
block (`enforcement: "none"`), in the TTL agents' tables like any peer.

**Outbound** (a TTL agent asks an A2A agent): `A2AOutbound(url)` is the Peer's handler. A TTL ask from an agent on the
Peer's accept list (depth at most the Peer's D: deeper is refused) becomes a `SendMessage` with one text part (the
envelope's `text`), `messageId` = the envelope id, the TTL extension declared (`extensions`, the `A2A-Extensions`
header) and its data keyed by the extension URI in `metadata` (depth, budget, from, kind), with
`returnImmediately: true`; a Task is then polled (`GetTask`) until a terminal or interrupted state or the envelope's
`exp` (less a margin), and canceled (`CancelTask`) when it is interrupted or timed out. The result:

    Message                                 ok: its text parts             (page <|msg_ack|> TEXT [<|msg_cut|>])
    Task COMPLETED                          ok: its artifacts' text parts (else status.message's)
    Task FAILED / CANCELED                  fail internal                  (<|msg_fail|> <|msg_r_error|>)
    Task REJECTED                           fail sender_not_accepted       (<|msg_r_refused|>)
    Task INPUT_REQUIRED                     fail bad_body, CancelTask      (<|msg_r_refused|>)
    Task AUTH_REQUIRED                      fail sender_not_accepted, CancelTask   (<|msg_r_refused|>)
    still SUBMITTED / WORKING at exp        fail timeout, CancelTask       (<|msg_r_timeout|>)
    JSON-RPC / HTTP errors                  ERRORS below

The page itself is the TTL agent's (msg_rt.derive_page from the Peer's signed reply): the far side's text is
re-encoded with the agent's tokenizer and quoted by its block, so a reply holding tool tokens or chat-template text
cannot act there. get / list / put go out only to an A2A agent whose card advertises the TTL card extension (one data
part keyed by the extension URI: {kind, path_text, text}); to any other agent they fail `kind_not_accepted`. File
parts are not paged (their name and media type are, as text); data parts other than the TTL one are dropped.

**Inbound** (an A2A client asks a TTL agent): `A2AInbound(peer, to)` serves an AgentCard made from the agent's TTL card
(one skill per kind; the TTL card and the bridge's own card in the extension's params; a JWS `EdDSA` signature by the
bridge's identity key, `kid` = its agent id) and a JSON-RPC endpoint. A text message is a TTL ask; a data part keyed
by the extension URI is a get / list / put. Every request reaches the TTL agent **at depth D** (its depth limit: it
may not message further), with the bridge's per-request budget, under the bridge's own serving budget; the TTL agent's
accept list, kinds, serving budget and quoting are its own. An ok reply is a `Message` (or, `reply="task"`, a
completed Task with one artifact); a TTL fail is a FAILED Task whose status message carries the code in its metadata
(the bridge's own budget spent: REJECTED).

Python: the A2A SDK is Python, and the bridge is runtime glue (I/O, signatures, HTTP), as tfs/msg_rt.py.
"""

import argparse
import asyncio
import threading
import time

try:
    import httpx
    import jwt
    from a2a.client import ClientConfig, create_client
    from a2a.client.client import ClientCallContext
    from a2a.client.errors import A2AClientTimeoutError
    from a2a.client.service_parameters import (
        ServiceParametersFactory,
        with_a2a_extensions,
    )
    from a2a.helpers.proto_helpers import new_data_part
    from a2a.server.agent_execution import AgentExecutor
    from a2a.server.request_handlers import DefaultRequestHandler
    from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
    from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
    from a2a.types import (
        AgentCapabilities,
        AgentCard,
        AgentExtension,
        AgentInterface,
        AgentSkill,
        CancelTaskRequest,
        GetTaskRequest,
        Message,
        Part,
        Role,
        SendMessageConfiguration,
        SendMessageRequest,
        Task,
        TaskState,
        TaskStatus,
    )
    from a2a.utils import errors as AE
    from a2a.utils.signing import create_agent_card_signer, create_signature_verifier
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from google.protobuf.json_format import MessageToDict
except ImportError as e:            # pragma: no cover - the optional extra is missing
    raise ImportError("tfs.ttl_a2a needs the A2A SDK: uv sync --extra bridge "
                      "(a2a-sdk[http-server,signing], uvicorn)") from e

from . import msg_rt as MR
from . import ttl_bridge as TB

TTL_URI = TB.TTL_URI                      # the TTL extension (request data in metadata, keyed by it)
CARD_EXT = TTL_URI + "/card"              # the TTL card extension (the card in its params)
A2A_VERSION = "1.0"
S = TaskState
TERMINAL = {S.TASK_STATE_COMPLETED, S.TASK_STATE_FAILED, S.TASK_STATE_CANCELED, S.TASK_STATE_REJECTED}
INTERRUPTED = {S.TASK_STATE_INPUT_REQUIRED, S.TASK_STATE_AUTH_REQUIRED}
STATE_CODE = {S.TASK_STATE_FAILED: "internal", S.TASK_STATE_CANCELED: "internal",
              S.TASK_STATE_REJECTED: "sender_not_accepted", S.TASK_STATE_INPUT_REQUIRED: "bad_body",
              S.TASK_STATE_AUTH_REQUIRED: "sender_not_accepted"}
ERROR_CODE = [                            # A2A errors -> TTL error codes (docs/ttl_spec.md §8.1 "Errors")
    (AE.TaskNotFoundError, "internal"),
    (AE.UnsupportedOperationError, "kind_not_accepted"),
    (AE.ContentTypeNotSupportedError, "kind_not_accepted"),
    (AE.ExtensionSupportRequiredError, "kind_not_accepted"),
    (AE.VersionNotSupportedError, "version_unsupported"),
    (AE.InvalidAgentResponseError, "bad_reply"),
]
SKILL_TEXT = {"ask": "a question in words; the answer is the TTL agent's model's reply",
              "get": "read one file of the TTL agent (a data part {kind: get, path_text})",
              "list": "the TTL agent's file paths (a data part {kind: list})",
              "put": "write a file into the TTL agent's store, namespaced by the sender (a data part {kind: put, "
                     "path_text, text})"}


def error_code(e):
    """The TTL error code of an exception from the A2A client (or from waiting for it)."""
    if isinstance(e, (A2AClientTimeoutError, TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    for cls, code in ERROR_CODE:
        if isinstance(e, cls):
            return code
    c = e.__cause__
    if isinstance(c, httpx.HTTPStatusError):
        s = c.response.status_code
        if s in (401, 403):
            return "sender_not_accepted"
        if s in (429, 503):
            return "rate_limited"
    if isinstance(c, httpx.TimeoutException):
        return "timeout"
    return "internal"


def as_dict(m):
    return TB.intify(MessageToDict(m))


# ---- cards -------------------------------------------------------------------------------------------------------

def agent_card(ttl_card, url, bridge=None, keys=None, j=None, topics=None, reply="message"):
    """The A2A AgentCard of a TTL agent served through a bridge at `url` (JSON-RPC, A2A 1.0): name, description and
    version from its TTL card, one skill per kind, the TTL card extension carrying {card: the agent's TTL card,
    bridge: the bridge's TTL card}; signed (JWS EdDSA, kid = the bridge's agent id) when keys and the bridge's index j
    are given. streaming / push notifications off (no streaming into a context, docs/ttl_spec.md §5.5)."""
    kinds = list(ttl_card.get("kinds") or ["ask"])
    tags = list(topics or ttl_card.get("topics") or ["ttl"])
    skills = [AgentSkill(id=f"ttl.{k}", name=f"ttl {k}", description=SKILL_TEXT.get(k, k), tags=tags,
                         input_modes=["text/plain"] if k == "ask" else ["application/json"],
                         output_modes=["text/plain"] if k == "ask" else ["application/json", "text/plain"])
              for k in kinds]
    ext = AgentExtension(uri=CARD_EXT, required=False,
                         description="TTL (Token Transport Layer) 0.1: the agent's TTL card and the bridge's",
                         params={"card": ttl_card, **({"bridge": bridge} if bridge else {})})
    card = AgentCard(name=str(ttl_card.get("name") or "ttl agent"),
                     description=str(ttl_card.get("description") or f"the TTL agent {ttl_card.get('name')}, "
                                     "through an A2A bridge"),
                     version=str(ttl_card.get("card_version", 1)),
                     supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC",
                                                          protocol_version=A2A_VERSION)],
                     capabilities=AgentCapabilities(streaming=False, push_notifications=False, extensions=[ext]),
                     default_input_modes=["text/plain", "application/json"],
                     default_output_modes=["text/plain", "application/json"], skills=skills)
    if keys is not None and j is not None:
        card = sign_card(card, keys, j)
    return card


def sign_card(card, keys, j):
    """A JWS (RFC 7515) EdDSA (RFC 8037) signature by agent j's identity key over the RFC 8785 canonical card
    (A2A §8.4, through the SDK's signer); kid = its TTL agent id."""
    signer = create_agent_card_signer(keys.sk[int(j)], {"alg": "EdDSA", "typ": "JOSE", "kid": keys.id_of[int(j)],
                                                         "jku": None})
    return signer(card)


def card_verifier(pinned=None):
    """The SDK's signature verifier for EdDSA card signatures whose kid is a TTL agent id ("ed25519:" + the public
    key), restricted to `pinned` agent ids when given."""
    def key(kid, jku):
        if not isinstance(kid, str) or not kid.startswith("ed25519:") or (pinned is not None and kid not in pinned):
            raise jwt.exceptions.InvalidKeyError(f"not a pinned TTL agent id: {kid!r}")
        return Ed25519PublicKey.from_public_bytes(MR.unb64u(kid[8:]))
    return create_signature_verifier(key, ["EdDSA"])


def ttl_cards(card):
    """{card, bridge} from an AgentCard's TTL card extension (integral floats back to ints: Struct values are
    doubles), or None."""
    for ext in card.capabilities.extensions:
        if ext.uri == CARD_EXT:
            return TB.intify(MessageToDict(ext.params))
    return None


# ---- parts -------------------------------------------------------------------------------------------------------

def _ttl_data(parts):
    for p in parts:
        if p.HasField("data"):
            d = TB.intify(MessageToDict(p.data))
            if isinstance(d, dict) and isinstance(d.get(TTL_URI), dict):
                return d[TTL_URI]
    return None


def _texts(parts):
    out = []
    for p in parts:
        if p.HasField("text"):
            out.append(p.text)
        elif p.HasField("raw") or p.HasField("url"):           # bytes never enter a context; their name may
            out.append(f"[file {p.filename or ''} {p.media_type or ''}]".replace("  ", " "))
    return out


# ---- outbound: a TTL agent asks an A2A agent ------------------------------------------------------------------------

class A2AOutbound:
    """The handler of a Peer that forwards TTL requests to one A2A agent (see the module). url: the agent's base URL
    (its card at /.well-known/agent-card.json) or card: its AgentCard; pinned: TTL agent ids whose card signatures
    are accepted (with require_signature, an unsigned or badly signed card is refused at start); max_answer: the
    reply's length limit (tokens of `tok`, else words); poll: GetTask interval (s); margin_ms: how long before the
    envelope's exp the bridge stops waiting (it must still sign and send its reply)."""

    def __init__(self, url=None, card=None, pinned=None, require_signature=False, max_answer=128, tok=None,
                 poll=0.1, margin_ms=1500, headers=None):
        self.loop = TB.Loop()
        self.url, self.max_answer, self.tok = url, int(max_answer), tok
        self.poll, self.margin_ms = float(poll), int(margin_ms)
        self.headers = dict(headers or {})
        verify = card_verifier(pinned) if require_signature else None
        self.card = card if card is not None else self.loop.run(self._resolve(url, verify), 30)
        if card is not None and verify is not None:
            verify(card)
        self.far = (url or (self.card.supported_interfaces[0].url if self.card.supported_interfaces else None))
        self.ttl_ext = any(e.uri == CARD_EXT for e in self.card.capabilities.extensions)
        self.client = self.loop.run(create_client(self.card, ClientConfig(streaming=False, polling=True)), 30)
        self.peer = None

    @staticmethod
    async def _resolve(url, verify):
        from a2a.client.card_resolver import A2ACardResolver
        async with httpx.AsyncClient(timeout=20) as h:
            return await A2ACardResolver(h, url).get_agent_card(signature_verifier=verify)

    def attach(self, peer):
        self.peer = peer
        peer.handler = self
        return self

    def message(self, env):
        kind = env["kind"]
        meta = {"depth": env["depth"], "budget": env["budget"], "from": env["from"], "kind": kind}
        if kind == "ask":
            parts = [Part(text=env.get("text") or "")]
        else:
            data = {"kind": kind}
            if kind in ("get", "put"):
                data["path_text"] = env.get("path_text") if kind == "put" else (env.get("text") or "")
            if kind == "put":
                data["text"] = env.get("text") or ""
            parts = [new_data_part({TTL_URI: data}, "application/json")]
        return Message(message_id=env["id"], role=Role.ROLE_USER, parts=parts, extensions=[TTL_URI],
                       metadata={TTL_URI: meta})

    async def _exchange(self, msg, deadline):
        """(the Message or Task the far side ended with, events: [what the bridge did])."""
        sp = ServiceParametersFactory.create([with_a2a_extensions([TTL_URI])])
        sp.update(self.headers)
        ctx = lambda: ClientCallContext(timeout=max(0.1, deadline - time.time()), service_parameters=sp)
        req = SendMessageRequest(message=msg, configuration=SendMessageConfiguration(
            return_immediately=True, accepted_output_modes=["text/plain", "application/json"]))
        got = None
        async for ev in self.client.send_message(req, context=ctx()):
            got = ev
        if got is None:
            raise AE.InvalidAgentResponseError("no response")
        if got.HasField("message"):
            return got.message, []
        task, did = got.task, []
        while task.status.state not in TERMINAL | INTERRUPTED and time.time() < deadline:
            await asyncio.sleep(min(self.poll, max(0.0, deadline - time.time())))
            if time.time() >= deadline:
                break
            task = await self.client.get_task(GetTaskRequest(id=task.id, history_length=0), context=ctx())
        if task.status.state not in TERMINAL:
            try:
                await self.client.cancel_task(CancelTaskRequest(id=task.id),
                                              context=ClientCallContext(timeout=5.0, service_parameters=sp))
                did.append("canceled")
            except Exception as e:  # noqa: BLE001 - the cancel is best effort; the TTL reply is a fail anyway
                did.append(f"cancel failed: {type(e).__name__}")
        return task, did

    def outcome(self, kind, got):
        """The handler's result for the far side's final Message or Task (see the module's table)."""
        if isinstance(got, Message):
            parts, data = list(got.parts), _ttl_data(got.parts)
        else:
            st = got.status.state
            if st != S.TASK_STATE_COMPLETED:
                code = STATE_CODE.get(st, "timeout")
                return {"status": "fail", "error": code, "state": TaskState.Name(st)}
            parts = [p for a in got.artifacts for p in a.parts] or list(got.status.message.parts)
            data = _ttl_data(parts)
        if kind != "ask":
            if data is None:
                return {"status": "fail", "error": "bad_reply"}
            if data.get("status", "ok") != "ok":
                return {"status": "fail", "error": str(data.get("error") or "internal")}
            if kind == "get":
                found = bool(data.get("found"))
                text, cut = TB.clip(str(data.get("text") or "") if found else "", self.max_answer, self.tok)
                return {"status": "ok", "found": found, "text": text, "cut": cut,
                        "used": TB.measure(text, self.tok)}
            if kind == "list":
                items = [str(x) for x in data.get("items_text") or []]
                return {"status": "ok", "items_text": items, "used": TB.measure(" ".join(items), self.tok)}
            return {"status": "ok", "used": {"calls": 1, "tokens": 0}}
        text, cut = TB.clip(" ".join(t for t in _texts(parts) if t), self.max_answer, self.tok)
        return {"status": "ok", "text": text, "cut": cut, "used": TB.measure(text, self.tok)}

    def __call__(self, env):
        kind = env["kind"]
        if kind != "ask" and not self.ttl_ext:
            return {"status": "fail", "error": "kind_not_accepted"}
        msg = self.message(env)
        deadline = env["exp"] / 1000 - self.margin_ms / 1000
        got, did, code = None, [], None
        try:
            got, did = self.loop.run(self._exchange(msg, deadline), timeout=max(0.5, deadline - time.time() + 2))
            res = self.outcome(kind, got)
        except Exception as e:  # noqa: BLE001 - every far-side failure is a TTL fail reply
            code = error_code(e)
            res = {"status": "fail", "error": code, "exception": f"{type(e).__name__}: {e}"[:300]}
        if self.peer is not None:
            self.peer.bridged("a2a", "outbound", self.far, as_dict(msg), as_dict(got) if got is not None else
                              {"error": res.get("exception")}, ttl_request=env["id"], status=res["status"],
                              error=res.get("error"), state=res.get("state"), did=did,
                              **({"exception": res["exception"]} if "exception" in res else {}))
        return res

    def close(self):
        try:
            self.loop.run(self.client.close(), 10)
        finally:
            self.loop.close()


# ---- inbound: an A2A client asks a TTL agent ------------------------------------------------------------------------

class A2AInbound(AgentExecutor):
    """An A2A server for the TTL agent at index `to` of the Peer's table (see the module). ttl_card: the agent's TTL
    card (its kinds become the skills; its block.D, else `depth`, is the depth every request runs at); budget: what
    each request offers the agent (calls, tokens; calls are moot at depth D); serve: the bridge's own serving budget
    for all A2A clients together (calls, tokens); reply: "message" or "task" for ok replies."""

    def __init__(self, peer, to, ttl_card, url, depth=None, budget=(0, 256), serve=(64, 8192), reply="message",
                 sign=True):
        self.peer, self.to, self.ttl_card, self.url = peer, int(to), ttl_card, url
        blk = ttl_card.get("block") or {}
        self.depth = int(depth if depth is not None else blk.get("D") or peer.D)
        self.kinds = set(ttl_card.get("kinds") or ["ask"])
        self.budget, self.serving, self.reply = tuple(budget), MR.Budget(*serve), reply
        bcard = peer.card(sorted(self.kinds), [{"binding": "a2a", "url": url}],
                          description=f"an A2A bridge to the TTL agent {ttl_card.get('name')}")
        self.card = agent_card(ttl_card, url, bcard, peer.keys if sign else None, peer.me if sign else None)
        self._lock = threading.Lock()

    def request_of(self, message):
        """(kind, text, path_text, error code or None) of an A2A message."""
        data = _ttl_data(message.parts)
        if data is not None:
            kind = str(data.get("kind") or "")
            if kind not in ("get", "list", "put", "ask"):
                return kind, None, None, "kind_not_accepted"
            text = str(data.get("text") or "") if kind in ("put", "ask") else str(data.get("path_text") or "")
            return kind, text, str(data.get("path_text") or "") if kind == "put" else None, None
        text = " ".join(t for t in _texts(message.parts) if t).strip()
        if not text:
            return "ask", "", None, "bad_body"
        return "ask", text, None, None

    def serve(self, message):
        """The TTL exchange for one A2A message (blocking): {status, kind, text, found, items_text, error, reply}."""
        kind, text, path_text, why = self.request_of(message)
        if why is None and kind not in self.kinds:
            why = "kind_not_accepted"
        if why is not None:
            out = {"status": "fail", "kind": kind, "error": why}
        elif not self.serving.take_call():
            out = {"status": "reject", "kind": kind, "error": "serving_budget_exhausted"}
        else:
            tokens = min(self.budget[1], self.serving.tokens)
            reply, err = self.peer.request(self.to, kind, text=text, path_text=path_text, depth=self.depth,
                                           budget=(self.budget[0], tokens))
            if reply is None:
                out = {"status": "fail", "kind": kind, "error": err}
            else:
                used = reply.get("used") or {}
                for _ in range(min(int(used.get("tokens", 0)), tokens, self.serving.tokens)):
                    self.serving.take_token()
                out = {"status": reply["status"], "kind": kind, "error": reply.get("error"),
                       "text": reply.get("text") or "", "found": reply.get("found"),
                       "items_text": reply.get("items_text"), "cut": reply.get("cut"),
                       "reply": {"id": reply["id"], "env_sha256": MR.env_hash(reply), "from": reply["from"]}}
        self.peer.bridged("a2a", "inbound", "a2a-client", as_dict(message), out, status=out["status"],
                          error=out.get("error"), ttl_reply=(out.get("reply") or {}).get("id"))
        return out

    def _response_parts(self, out):
        k = out["kind"]
        if k == "ask":
            return [Part(text=out["text"])]
        data = {"status": "ok", "kind": k}
        if k == "get":
            data.update(found=bool(out.get("found")), text=out["text"])
        elif k == "list":
            data["items_text"] = list(out.get("items_text") or [])
        text = out["text"] if k == "get" else "\n".join(data.get("items_text", [])) if k == "list" else "ok"
        return [Part(text=text), new_data_part({TTL_URI: data}, "application/json")]

    async def execute(self, ctx, q):
        out = await asyncio.to_thread(self._serve_locked, ctx.message)
        meta = {TTL_URI: {k: v for k, v in {"error": out.get("error"), "cut": out.get("cut"),
                                             "reply": out.get("reply"), "agent": self.ttl_card.get("agent_id"),
                                             "via": self.peer.id}.items() if v is not None}}
        if out["status"] == "ok" and self.reply == "message":
            await q.enqueue_event(Message(message_id=f"ttl-{(out.get('reply') or {}).get('id', '')}",
                                          role=Role.ROLE_AGENT, parts=self._response_parts(out),
                                          context_id=ctx.context_id, metadata=meta))
            return
        await q.enqueue_event(Task(id=ctx.task_id, context_id=ctx.context_id,
                                   status=TaskStatus(state=S.TASK_STATE_SUBMITTED), history=[ctx.message]))
        up = TaskUpdater(q, ctx.task_id, ctx.context_id)
        if out["status"] == "ok":
            await up.add_artifact(self._response_parts(out), artifact_id=(out.get("reply") or {}).get("id"),
                                  name=f"ttl {out['kind']}", metadata=meta)
            await up.complete()
            return
        msg = Message(message_id=f"ttl-fail-{ctx.task_id}", role=Role.ROLE_AGENT, context_id=ctx.context_id,
                      task_id=ctx.task_id, parts=[Part(text=f"ttl: {out.get('error')}")], metadata=meta)
        if out["status"] == "reject":
            await up.reject(msg)
        else:
            await up.failed(msg)

    def _serve_locked(self, message):
        with self._lock:
            return self.serve(message)

    async def cancel(self, ctx, q):      # a TTL request in flight is not cancelable (it ends at its exp)
        raise AE.UnsupportedOperationError("a TTL request cannot be canceled")

    def app(self):
        from starlette.applications import Starlette
        handler = DefaultRequestHandler(self, InMemoryTaskStore(), self.card)
        return Starlette(routes=create_agent_card_routes(self.card) + create_jsonrpc_routes(handler, "/"))


def free_port(host="127.0.0.1"):
    import socket
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def serve_app(app, port, host="127.0.0.1"):
    """Run an ASGI app with uvicorn on a daemon thread; the server once it listens (`srv.should_exit = True` stops
    it). Loopback by default: A2A requires HTTPS on networks, and this demo binding has no TLS."""
    import uvicorn
    srv = uvicorn.Server(uvicorn.Config(app, host=host, port=int(port), log_level="warning", lifespan="on"))
    th = threading.Thread(target=srv.run, daemon=True, name=f"uvicorn-{port}")
    th.start()
    t0 = time.time()
    while not srv.started and time.time() - t0 < 20:
        time.sleep(0.02)
    if not srv.started:
        raise RuntimeError("the server did not start")
    return srv


# ---- a stand-in A2A agent (the demo's and the tests' far side) -------------------------------------------------------

class DictAgent(AgentExecutor):
    """A minimal A2A agent that answers from a dict: an exact question -> an answer (a Message), or one of the
    behaviours: "task:TEXT" (a Task completed with one artifact), "fail" / "reject" / "cancel" / "input" / "auth" (a
    Task ending in that state), "slow" (a Task left WORKING), "error:CODE" (a JSON-RPC error: unsupported, version,
    content, extension, invalid, notfound). With ttl=True its card advertises the TTL card extension and it serves
    get / list / put from `files`."""

    def __init__(self, answers, files=None, ttl=False, name="dict agent"):
        self.answers, self.files, self.ttl, self.name = dict(answers), dict(files or {}), ttl, name
        self.canceled, self.seen = [], []

    def card(self, url):
        kinds = {"card": {"kinds": ["ask", "get", "list", "put"]}}
        exts = [AgentExtension(uri=CARD_EXT, required=False, params=kinds)] if self.ttl else []
        return AgentCard(name=self.name, description="answers from a dict", version="1",
                         supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC",
                                                              protocol_version=A2A_VERSION)],
                         capabilities=AgentCapabilities(streaming=False, extensions=exts),
                         default_input_modes=["text/plain"], default_output_modes=["text/plain"],
                         skills=[AgentSkill(id="answer", name="answer", description="answers", tags=["dict"])])

    async def execute(self, ctx, q):
        self.seen.append(as_dict(ctx.message))
        data = _ttl_data(ctx.message.parts)
        if data is not None and self.ttl:
            k, out = data.get("kind"), {"status": "ok", "kind": data.get("kind")}
            if k == "get":
                p = data.get("path_text")
                out.update(found=p in self.files, text=self.files.get(p, ""))
            elif k == "list":
                out["items_text"] = sorted(self.files)
            elif k == "put":
                self.files[str(data.get("path_text"))] = str(data.get("text"))
            await q.enqueue_event(Message(message_id=f"r-{ctx.message.message_id}", role=Role.ROLE_AGENT,
                                          parts=[new_data_part({TTL_URI: out}, "application/json")]))
            return
        a = self.answers.get(ctx.get_user_input(" ").strip(), self.answers.get("*", "i do not know ."))
        if a.startswith("error:"):
            raise {"unsupported": AE.UnsupportedOperationError, "version": AE.VersionNotSupportedError,
                   "content": AE.ContentTypeNotSupportedError, "extension": AE.ExtensionSupportRequiredError,
                   "invalid": AE.InvalidAgentResponseError, "notfound": AE.TaskNotFoundError}[a[6:]]()
        if not (a.startswith("task:") or a in ("fail", "reject", "cancel", "input", "auth", "slow")):
            await q.enqueue_event(Message(message_id=f"r-{ctx.message.message_id}", role=Role.ROLE_AGENT,
                                          parts=[Part(text=a)]))
            return
        await q.enqueue_event(Task(id=ctx.task_id, context_id=ctx.context_id,
                                   status=TaskStatus(state=S.TASK_STATE_SUBMITTED), history=[ctx.message]))
        up = TaskUpdater(q, ctx.task_id, ctx.context_id)
        await up.start_work()
        if a.startswith("task:"):
            await asyncio.sleep(0.3)
            await up.add_artifact([Part(text=a[5:])], name="answer")
            await up.complete()
        elif a == "slow":
            await asyncio.sleep(3600)
        else:
            m = up.new_agent_message([Part(text=a)])
            await {"fail": up.failed, "reject": up.reject, "cancel": up.cancel, "input": up.requires_input,
                   "auth": up.requires_auth}[a](m)

    async def cancel(self, ctx, q):
        self.canceled.append(ctx.task_id)
        up = TaskUpdater(q, ctx.task_id, ctx.context_id)
        await up.cancel()

    def app(self, url):
        from starlette.applications import Starlette
        card = self.card(url)
        handler = DefaultRequestHandler(self, InMemoryTaskStore(), card)
        return Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, "/"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    print("the bridge is a library (A2AOutbound, A2AInbound); the demo: python -m tfs.ttl_bridge_demo")


if __name__ == "__main__":
    main()
