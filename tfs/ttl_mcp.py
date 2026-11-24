"""The TTL <-> MCP bridge (docs/ttl_spec.md §8.2), on the official MCP Python SDK (`mcp` 2.x; protocol 2026-07-28,
stateless, and the 2025-11-25 handshake for older clients; `uv sync --extra bridge`). Both directions sit on a
tfs/ttl_bridge.py `Peer` (a TTL identity, `enforcement: "none"`).

**Server** (an MCP host's model reaches a TTL agent): `MCPInbound(peer, to, ttl_card)` is an MCP server whose

    resources/list                  TTL list   each path -> {uri: ttl://<agent fingerprint>/<path, %-encoded>,
                                               name: path, mimeType: text/plain}
    resources/read {uri}            TTL get    found: contents[0].text; not found: error -32602 "Resource not found"
    tools/call ttl_ask {question}   TTL ask    content [{type: text, text: the reply}]; a TTL fail: isError true
    tools/call ttl_put {path, text} TTL put    (only if the agent's card serves put)

with the TTL card (and the bridge's own) advertised under `capabilities.extensions["dev.ternary/ttl"]`
(`server/discover` in 2026-07-28; `initialize` before). As for A2A, every request reaches the TTL agent **at depth D** (it may not message
further) under the bridge's per-request budget and its own serving budget; the TTL agent's accept list, kinds and
budgets are its own. The fingerprint in the URI is the first 16 hex of SHA-256(agent id) (msg_rt.spool_name): an
"ed25519:..." id cannot be a URI authority (the colon would read as a port). Long asks: MCP's tasks extension
(`io.modelcontextprotocol/tasks`) is not served (the SDK has no implementation of it); a `ttl_ask` is bounded by the
bridge's timeout and fails with `timeout`.

**Client** (a TTL agent reads an MCP server): `MCPOutbound(url)` is a Peer's handler: a TTL list is
`resources/list` (the resources' names), a get is `resources/read` of the resource of that name (a name not listed, or
-32602 / -32002 from the server: found false, the page <|msg_ack|> <|msg_none|>); ask and put are not bridged to MCP
tools (kind_not_accepted). The contents are text from a server: the TTL agent re-encodes and quotes them.

Python: the MCP SDK is Python, and the bridge is runtime glue, as tfs/msg_rt.py.
"""

import time
from urllib.parse import quote, unquote, urlsplit

try:
    import anyio
    import mcp_types as T
    from mcp import Client
    from mcp.server.lowlevel import Server
    from mcp.shared.exceptions import MCPError
except ImportError as e:            # pragma: no cover - the optional extra is missing
    raise ImportError("tfs.ttl_mcp needs the MCP SDK: uv sync --extra bridge (mcp, uvicorn)") from e

from . import msg_rt as MR
from . import ttl_bridge as TB

MCP_EXT = TB.MCP_EXT
NOT_FOUND = (-32602, -32002)      # resource not found: 2026-07-28, and the code before it (clients accept both)
UNSUPPORTED_VERSION = -32022


def resource_uri(agent_id, path_text):
    return f"ttl://{MR.spool_name(agent_id)}/{quote(path_text, safe='')}"


def path_of(agent_id, uri):
    """The path of a ttl:// resource URI of this agent, else None."""
    u = urlsplit(str(uri))
    if u.scheme != "ttl" or u.netloc != MR.spool_name(agent_id) or not u.path.startswith("/"):
        return None
    return unquote(u.path[1:])


def error_code(e):
    """The TTL error code of an exception from the MCP client."""
    if isinstance(e, MCPError):
        return "version_unsupported" if e.error.code == UNSUPPORTED_VERSION else "internal"
    if isinstance(e, TimeoutError):
        return "timeout"
    todo, seen = [e], set()
    while todo:                                    # an HTTP status error anywhere in the chain or the groups
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        s = getattr(getattr(x, "response", None), "status_code", None)
        if s in (401, 403):
            return "sender_not_accepted"
        if s in (429, 503):
            return "rate_limited"
        if isinstance(x, MCPError) and x.error.code == UNSUPPORTED_VERSION:
            return "version_unsupported"
        todo += [x.__cause__, x.__context__, *getattr(x, "exceptions", ())]
    return "internal"


def _dump(m):
    return m.model_dump(mode="json", by_alias=True, exclude_none=True) if hasattr(m, "model_dump") else m


# ---- server: an MCP host reaches a TTL agent -------------------------------------------------------------------

class MCPInbound:
    """An MCP server for the TTL agent at index `to` of the Peer's table (see the module). ttl_card: the agent's TTL
    card (its kinds decide the tools; its block.D, else `depth`, the depth every request runs at); budget: what each
    request offers (calls, tokens); serve: the bridge's serving budget for all MCP clients together."""

    def __init__(self, peer, to, ttl_card, depth=None, budget=(0, 256), serve=(64, 8192)):
        self.peer, self.to, self.ttl_card = peer, int(to), ttl_card
        self.agent = ttl_card["agent_id"]
        blk = ttl_card.get("block") or {}
        self.depth = int(depth if depth is not None else blk.get("D") or peer.D)
        self.kinds = set(ttl_card.get("kinds") or ["ask"])
        self.budget, self.serving = tuple(budget), MR.Budget(*serve)
        self.bcard = peer.card(sorted(self.kinds), [{"binding": "mcp"}],
                               description=f"an MCP bridge to the TTL agent {ttl_card.get('name')}")
        self.server = Server(f"ttl-{ttl_card.get('name', 'agent')}", version=str(ttl_card.get("card_version", 1)),
                             description=f"the TTL agent {ttl_card.get('name')} through a TTL bridge",
                             on_list_resources=self._list, on_read_resource=self._read, on_list_tools=self._tools,
                             on_call_tool=self._call)
        self.server.extensions[MCP_EXT] = {"card": ttl_card, "bridge": self.bcard}

    # the TTL side (blocking: run in a worker thread)
    def ttl(self, method, params, kind, text=None, path_text=None):
        """(reply envelope or None, error code or None), logged as a bridged exchange."""
        if kind not in self.kinds:
            reply, err = None, "kind_not_accepted"
        elif not self.serving.take_call():
            reply, err = None, "serving_budget_exhausted"
        else:
            tokens = min(self.budget[1], self.serving.tokens)
            reply, err = self.peer.request(self.to, kind, text=text, path_text=path_text, depth=self.depth,
                                           budget=(self.budget[0], tokens))
            if reply is not None:
                for _ in range(min(int((reply.get("used") or {}).get("tokens", 0)), tokens, self.serving.tokens)):
                    self.serving.take_token()
                if reply["status"] != "ok":
                    err = reply.get("error") or "internal"
        out = {"status": "ok" if err is None else "fail", "error": err}
        if reply is not None:
            out.update(text=reply.get("text"), found=reply.get("found"), items_text=reply.get("items_text"),
                       reply_id=reply["id"], reply_sha256=MR.env_hash(reply))
        self.peer.bridged("mcp", "inbound", "mcp-client", {"method": method, "params": params}, out,
                          status=out["status"], error=err, ttl_reply=out.get("reply_id"))
        return reply, err

    async def _ttl(self, *a, **kw):
        return await anyio.to_thread.run_sync(lambda: self.ttl(*a, **kw))

    def _fail(self, err):
        return MCPError(-32603, f"ttl: {err}", {MCP_EXT: {"error": err}})

    async def _list(self, ctx, params):
        reply, err = await self._ttl("resources/list", {}, "list")
        if err is not None:
            raise self._fail(err)
        return T.ListResourcesResult(resources=[T.Resource(uri=resource_uri(self.agent, p), name=p,
                                                           mime_type="text/plain")
                                                for p in reply.get("items_text") or []])

    async def _read(self, ctx, params):
        uri = str(params.uri)
        p = path_of(self.agent, uri)
        if p is None:
            raise MCPError(-32602, "Resource not found", {"uri": uri})
        reply, err = await self._ttl("resources/read", {"uri": uri}, "get", text=p)
        if err is not None:
            raise self._fail(err)
        if not reply.get("found"):
            raise MCPError(-32602, "Resource not found", {"uri": uri})
        return T.ReadResourceResult(contents=[T.TextResourceContents(uri=uri, text=reply.get("text") or "",
                                                                     mime_type="text/plain")])

    async def _tools(self, ctx, params):
        name = self.ttl_card.get("name")
        tools = [T.Tool(name="ttl_ask", description=f"ask the TTL agent {name} a question (its model answers; it "
                        "cannot message other agents from here)",
                        input_schema={"type": "object", "properties": {"question": {"type": "string"}},
                                      "required": ["question"]})] if "ask" in self.kinds else []
        if "put" in self.kinds:
            tools.append(T.Tool(name="ttl_put", description=f"write a file into the TTL agent {name}'s store "
                                "(namespaced by the bridge: it cannot overwrite the agent's own files)",
                                input_schema={"type": "object", "properties": {"path": {"type": "string"},
                                                                               "text": {"type": "string"}},
                                              "required": ["path", "text"]}))
        return T.ListToolsResult(tools=tools)

    async def _call(self, ctx, params):
        a = params.arguments or {}
        if params.name == "ttl_ask" and "ask" in self.kinds:
            reply, err = await self._ttl("tools/call", {"name": "ttl_ask", "arguments": a}, "ask",
                                         text=str(a.get("question", "")))
        elif params.name == "ttl_put" and "put" in self.kinds:
            reply, err = await self._ttl("tools/call", {"name": "ttl_put", "arguments": a}, "put",
                                         text=str(a.get("text", "")), path_text=str(a.get("path", "")))
        else:
            raise MCPError(-32602, f"Unknown tool: {params.name}")
        if err is not None:
            return T.CallToolResult(content=[T.TextContent(text=f"ttl: {err}")], is_error=True,
                                    structured_content={"error": err})
        text = (reply.get("text") or "") if params.name == "ttl_ask" else "ok"
        return T.CallToolResult(content=[T.TextContent(text=text)])

    def app(self, path="/mcp"):
        return self.server.streamable_http_app(streamable_http_path=path, json_response=True, stateless_http=True)


# ---- client: a TTL agent reads an MCP server -------------------------------------------------------------------

class MCPOutbound:
    """The handler of a Peer that answers TTL get / list from one MCP server's resources (see the module). mode: the
    MCP client's connect mode ("auto": server/discover, falling back to initialize)."""

    def __init__(self, url, mode="auto", max_answer=128, tok=None, timeout=20.0):
        self.url, self.mode, self.max_answer, self.tok, self.timeout = url, mode, int(max_answer), tok, float(timeout)
        self.loop = TB.Loop()
        self.peer = None

    def attach(self, peer):
        self.peer = peer
        peer.handler = self
        return self

    async def _resources(self, c):
        out, cur = [], None
        for _ in range(100):
            r = await c.list_resources(cursor=cur) if cur else await c.list_resources()
            out += r.resources
            cur = r.next_cursor
            if not cur:
                break
        return out

    async def _exchange(self, kind, path):
        async with Client(self.url, mode=self.mode, read_timeout_seconds=self.timeout) as c:
            res = await self._resources(c)
            if kind == "list":
                return {"method": "resources/list"}, [_dump(r) for r in res], {"items_text": [r.name for r in res]}
            hit = next((r for r in res if r.name == path), None)
            uri = str(hit.uri) if hit is not None else (path if "://" in path else None)
            if uri is None:
                return {"method": "resources/list"}, [_dump(r) for r in res], {"found": False}
            req = {"method": "resources/read", "params": {"uri": uri}}
            try:
                r = await c.read_resource(uri)
            except MCPError as e:
                if e.error.code in NOT_FOUND:
                    return req, {"error": {"code": e.error.code, "message": e.error.message}}, {"found": False}
                raise
            text = "\n".join(getattr(x, "text", None) or f"[blob {x.mime_type or ''}]" for x in r.contents)
            return req, _dump(r), {"found": True, "text": text}

    def __call__(self, env):
        kind = env["kind"]
        if kind not in ("get", "list"):
            return {"status": "fail", "error": "kind_not_accepted"}
        wait = max(0.5, env["exp"] / 1000 - time.time() - 1.5)
        req, resp = {"kind": kind}, None
        try:
            req, resp, got = self.loop.run(self._exchange(kind, env.get("text") or ""), timeout=wait)
            if kind == "list":
                items = got["items_text"]
                res = {"status": "ok", "items_text": items, "used": TB.measure(" ".join(items), self.tok)}
            elif not got["found"]:
                res = {"status": "ok", "found": False, "used": {"calls": 1, "tokens": 0}}
            else:
                text, cut = TB.clip(got["text"], self.max_answer, self.tok)
                res = {"status": "ok", "found": True, "text": text, "cut": cut, "used": TB.measure(text, self.tok)}
        except Exception as e:  # noqa: BLE001 - every far-side failure is a TTL fail reply
            res = {"status": "fail", "error": error_code(e)}
            resp = {"exception": f"{type(e).__name__}: {e}"[:300]}
        if self.peer is not None:
            self.peer.bridged("mcp", "outbound", self.url, req, resp, ttl_request=env["id"], status=res["status"],
                              error=res.get("error"))
        return res

    def close(self):
        self.loop.close()
