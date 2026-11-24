"""The host runtime of the action protocol (tfs/act.py, docs/tfs_act.md): a tool registry with listing and one call
interface, actors that share one model's weights with a private context / cache / inbox each, a round-robin scheduler
under global limits, and decoder adapters for the integer hybrid (the numpy reference decoder, and the compiled
decoder's `serve=1` process: CPU, or the GPU with TERN_DEVICE=gpu).

Boundaries (stated, not hidden):
- Tools called through `<|act_call|>` run on the HOST (Python), whatever their kind. The compiled tool nets of
  tfs/tools.py (calc, fs, fetch3, ...) are NOT run by this runtime, and nothing here claims their in-weights logic runs
  on the GPU. The `calc` adapter reuses the calculator spec's operators (tfs/calc.py OPS, ND), the `browse` adapter
  fetches through an injected, allowlisted transport (tests: fetch3_sft's offline toy site; no network).
- The model's computation is the decoder adapter's: RefPolicy (numpy, the spec) or ServePolicy (hybrid_int_gen
  serve=1; its device is the process's TERN_DEVICE). Model math and host I/O are separate.
- `<|act_think|>` (reason_more) is a latent update of the actor's hidden state with the same weights and no external
  tokens (docs/latent_reason.md: z += lin(inorm(h)); the last committed slot re-encoded with z steering the residual;
  no position, no cache slot, no context token). The scheduler intercepts a chosen think BEFORE it is committed and
  asks the policy for a latent step: the next choice comes from the step's new logits (the same action head; no
  halt gate). Policies offer it only with a checkpoint's STEP/latent/ parameters (RefPolicy: tern/intref_latent.py;
  ServePolicy: the compiled decoder's `reason`, when its `latent` query reports them loaded). Without them (old
  checkpoints, older binaries) `latent = False`: think is masked where the policy can mask, else committed and answered
  `<|act_err|> unsupported_latent`. A step past kmax (per commit), the actor's total, or the run's max_latent_steps is
  committed and answered `<|act_err|> latent_budget`. Every step counts against max_model_tokens (a forward pass) and
  is in the trace; it leaves no token in the actor's context (SFT documents do not hold latent steps).
"""

import atexit
import hashlib
import html.parser
import json
import os
import signal
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

import numpy as np

from . import act as A

I64 = np.int64
NEG = -(1 << 31)


class Unsupported(Exception):
    pass


class LatentBudgetError(Exception):
    pass


# ---- tools ---------------------------------------------------------------------------------------------------------


@dataclass
class ToolSpec:
    name: str
    description: str
    params: dict                    # name -> "int" | "str" | "enum:a|b"; a leading "?" makes it optional
    returns: str
    fn: object                      # fn(**args) -> str (raise ToolError for a reported failure)
    where: str = "host"             # "host" (Python) | "compiled-net:numpy" (an exported wire net on tfs/circuit.py)
    max_result: int = 512           # characters of a result at most (longer: the error result_too_long)


class ToolError(Exception):
    pass


JSON_TYPES = {"int": "integer", "str": "string"}


def json_schema(params):
    """The params as a JSON Schema object (types integer / string, enums, required)."""
    props, req = {}, []
    for k, ty in params.items():
        if not ty.startswith("?"):
            req.append(k)
        ty = ty.lstrip("?")
        props[k] = {"type": "string", "enum": ty[5:].split("|")} if ty.startswith("enum:") else {"type": JSON_TYPES[ty]}
    return {"type": "object", "properties": props, "required": req, "additionalProperties": False}


def tool_id(t):
    """A stable id: the first 12 hex of SHA-256 over the definition's canonical JSON (name, description, schema,
    returns). Renaming or redescribing a tool changes its id; the same definition has the same id everywhere."""
    d = {"name": t.name, "description": t.description, "input_schema": json_schema(t.params), "returns": t.returns}
    return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


class Registry:
    """The caller's tools; `allow` (names) is the dispatcher's allowlist: a tool not on it is not listed and not
    callable. Every tool has a stable id (tool_id), a description and a JSON Schema of its arguments; the listing is
    machine-readable JSON. Dispatch is generic: a call names a tool (by name or id) and gives its arguments as a JSON
    object, validated against the schema; nothing routes by task. `order`: a listing order (e.g. shuffled by a
    trace generator); default by name."""

    def __init__(self, tools, allow=None, order=None):
        self.tools = {t.name: t for t in tools}
        if len(self.tools) != len(tools):
            raise ValueError("duplicate tool names")
        self.allow = set(self.tools) if allow is None else set(allow) & set(self.tools)
        self.ids = {tool_id(t): n for n, t in self.tools.items()}
        self.order = list(order) if order is not None else sorted(self.tools)

    def listing(self):
        return [{"id": tool_id(t), "name": t.name, "description": t.description,
                 "input_schema": json_schema(t.params), "returns": t.returns, "where": t.where}
                for t in (self.tools[n] for n in self.order) if t.name in self.allow]

    def listing_text(self):
        """What <|act_tools|> answers: the listing as compact JSON (without the host-only "where")."""
        return json.dumps([{k: v for k, v in d.items() if k != "where"} for d in self.listing()],
                          separators=(",", ":"))

    def call_json(self, text):
        """The common call form: {"tool": NAME or ID, "arguments": {...}}."""
        try:
            c = json.loads(text)
        except ValueError:
            return False, "bad_call", {"call_text": text, "error": "bad_call"}
        if not isinstance(c, dict) or set(c) != {"tool", "arguments"} or not isinstance(c["tool"], str):
            return False, "bad_call", {"call_text": text, "error": "bad_call"}
        name = self.ids.get(c["tool"], c["tool"])
        return self.call(name, json.dumps(c["arguments"]))

    def check_args(self, t, args):
        need = {k for k, ty in t.params.items() if not ty.startswith("?")}
        if not isinstance(args, dict) or not need <= set(args) <= set(t.params):
            raise ToolError("bad_args")
        out = {}
        for k, ty in t.params.items():
            if k not in args:
                continue
            v, ty = args[k], ty.lstrip("?")
            if ty == "int":
                if not isinstance(v, int) or isinstance(v, bool):
                    raise ToolError("bad_args")
            elif ty == "str":
                if not isinstance(v, str):
                    raise ToolError("bad_args")
            elif ty.startswith("enum:"):
                if v not in ty[5:].split("|"):
                    raise ToolError("bad_args")
            out[k] = v
        return out

    def call(self, name, args_text):
        """(ok, text, record): record is the structured trace entry (tool definition, args, result or error)."""
        rec = {"tool": name, "args_text": args_text}
        t = self.tools.get(name)
        if t is None or name not in self.allow:
            rec["error"] = "unknown_tool"
            return False, "unknown_tool", rec
        rec["id"] = tool_id(t)
        rec["definition"] = {"description": t.description, "input_schema": json_schema(t.params),
                             "returns": t.returns, "where": t.where}
        try:
            args = self.check_args(t, json.loads(args_text))
        except (ValueError, ToolError):
            rec["error"] = "bad_args"
            return False, "bad_args", rec
        rec["args"] = args
        try:
            res = str(t.fn(**args))
        except ToolError as e:
            rec["error"] = str(e)
            return False, rec["error"], rec
        except Exception as e:          # a backend's own failure: contained, reported by type only
            rec["error"], rec["exception"] = "tool_failed", type(e).__name__
            return False, "tool_failed", rec
        if len(res) > t.max_result:     # never silently cut: the model is told
            rec["error"], rec["result_chars"] = "result_too_long", len(res)
            return False, "result_too_long", rec
        rec["result"] = res
        return True, res, rec


def calc_tool():
    """The calculator's arithmetic (tfs/calc.py OPS and ND: 1..8 digit non-negative operands, exact division only)
    executed on the host. Not the compiled calc net."""
    from . import calc as C

    def fn(a, op, b):
        if not (0 <= a < 10 ** C.ND and 0 <= b < 10 ** C.ND):
            raise ToolError("operand_range")
        r = C.OPS[op](a, b)
        if r is None:
            raise ToolError("not_exact")
        return str(r)
    return ToolSpec("calc", "exact integer arithmetic (the calculator spec)",
                    {"a": "int", "op": "enum:" + "|".join(C.OPS), "b": "int"}, "int", fn)


class CompiledNet:
    """An exported compiled tool net (examples/wire/*_net.tern via toolnet.tern) run by tfs/circuit.py's numpy
    incremental decoder on a call in the tool's OWN token space (a sandbox stream: BOS, the call, then the tokens the
    net forces until a stop token). The answer comes from the net's forced tokens, not from the spec; the net runs
    in numpy on the host, beside the model, NOT inside the model's forward and not on the GPU."""

    def __init__(self, net, stop, max_steps=256):
        self.net, self.stop, self.max_steps = net, set(stop), max_steps

    def run(self, call):
        d = self.net.decoder()
        toks = [0] + list(call)
        for i, t in enumerate(toks):
            code, fire, _ = d.step(t)
            if fire and i < len(toks) - 1:
                raise ToolError("net_fired_inside_call")
        out = []
        while True:
            if not fire:
                raise ToolError("net_silent")
            t = int(self.net.decode_code(code))
            out.append(t)
            if t in self.stop:
                return out
            if len(out) >= self.max_steps:
                raise ToolError("net_answer_too_long")
            code, fire, _ = d.step(t)


def _export_once(module, lay, V, out_dir):
    """The net exported into out_dir (the interpreter runs the .tern file: seconds), or reused if it is there."""
    from pathlib import Path
    out = Path(out_dir)
    if not (out / "meta.npy").exists():
        module.export(out, lay, V)
    return out


def calc_net_tool(out_dir, lo=70):
    """`calc` through the compiled calculator net (examples/wire/calc_net.tern, tfs/calc.py's layout at lo; own
    digits). Operands 0 .. 10^ND - 1 (ND = 8); div only when exact (the net answers <|calc_err|> otherwise)."""
    from . import calc as C
    from . import circuit as CI
    lay = C.Layout(lo)
    V = lo + C.S
    d = _export_once(C, lay, V, out_dir)
    run = CompiledNet(CI.Circuit(d, C.features(lay), V), (lay.DONE, lay.ERR), max_steps=C.ND * 2 + 4)
    names = {lay.minus: "-", **{t: str(v) for v, t in enumerate(lay.digits)}}

    def fn(a, op, b):
        if not (0 <= a < 10 ** C.ND and 0 <= b < 10 ** C.ND):
            raise ToolError("operand_range")
        out = run.run(lay.call(a, op, b))
        if out[-1] == lay.ERR:
            raise ToolError("calc_err")
        return "".join(names[t] for t in out[:-1])
    return ToolSpec("calc", "exact integer arithmetic (the compiled calculator net)",
                    {"a": "int", "op": "enum:add|sub|mul|div", "b": "int"}, "int", fn, where="compiled-net:numpy")


def sort_net_tool(out_dir, lo=70):
    """`sort` through the compiled list net (examples/wire/sort_net.tern, tfs/sort.py): op over items "3,1,2"
    (1 .. NMAX numbers of 0 .. 999); arg: k for kth, the value for count."""
    from . import circuit as CI
    from . import sort as SO
    lay = SO.Layout(lo)
    V = lo + SO.S
    d = _export_once(SO, lay, V, out_dir)
    run = CompiledNet(CI.Circuit(d, SO.features(lay), V), (lay.DONE, lay.ERR), max_steps=SO.NMAX * (SO.ND + 1) + 2)
    names = {lay.SEP: ",", **{t: str(v) for v, t in enumerate(lay.digits)}}

    def fn(op, items, arg=None):
        try:
            xs = [int(x) for x in items.split(",")]
        except ValueError:
            raise ToolError("bad_args") from None
        if not (1 <= len(xs) <= SO.NMAX) or any(not 0 <= x < 10 ** SO.ND for x in xs):
            raise ToolError("items_range")
        if (op in SO.ARGOPS) != (arg is not None) or (arg is not None and not 0 <= arg < 10 ** SO.ND):
            raise ToolError("bad_arg")
        out = run.run(lay.call(op, xs, arg))
        if out[-1] == lay.ERR:
            raise ToolError("sort_err")
        return "".join(names[t] for t in out[:-1])
    return ToolSpec("sort", "exact list operations (the compiled sort net)",
                    {"op": "enum:" + "|".join(SO.OPS), "items": "str", "arg": "?int"}, "str", fn,
                    where="compiled-net:numpy")


class _Text(html.parser.HTMLParser):
    """Text and numbered links; entities decoded once (convert_charrefs); script / style / template text dropped."""
    HIDDEN = ("script", "style", "template", "noscript")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.links, self._href, self.hidden = [], [], None, 0

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href")
        elif tag in self.HIDDEN:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag == "a":
            self._href = None
        elif tag in self.HIDDEN and self.hidden:
            self.hidden -= 1

    def handle_data(self, d):
        d = " ".join(d.split())
        if not d or self.hidden:
            return
        if self._href is not None:
            self.links.append(self._href)
            self.out.append(f"[{len(self.links)}]{d}")
        else:
            self.out.append(d)


class SiteTransport:
    """A read-only in-process HTTP responder: fn(path) -> raw HTTP/1.1 response bytes (e.g. tfs/fetch3_sft.py
    Site.response). No sockets."""

    def __init__(self, origin, respond):
        self.origin, self.respond = origin, respond

    def get(self, url):
        u = urlsplit(url)
        if f"{u.scheme}://{u.netloc}" != self.origin:
            raise ToolError("no_route")
        raw = self.respond((u.path or "/") + ("?" + u.query if u.query else ""))
        head, _, body = raw.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        status = int(lines[0].split()[1])
        hdr = {k.strip().lower(): v.strip() for k, _, v in (ln.partition(":") for ln in lines[1:])}
        return status, hdr, body


def browse_tool(transport, allow_origins, max_bytes=65536, max_redirects=3):
    """GET a page (allowlisted origins only, redirects followed within the allowlist) and return its text with
    numbered links. Host-side text extraction (html.parser), NOT the compiled fetch3 net's parser."""
    allow = set(allow_origins)

    def ok(url):
        u = urlsplit(url)
        return u.scheme in ("http", "https") and f"{u.scheme}://{u.netloc}" in allow

    def fn(url):
        for _ in range(max_redirects + 1):
            if not ok(url):
                raise ToolError("denied")
            status, hdr, body = transport.get(url)
            if status in (301, 302, 303, 307, 308) and "location" in hdr:
                url = urljoin(url, hdr["location"])
                continue
            if status != 200:
                raise ToolError(f"http_{status}")
            p = _Text()
            p.feed(body[:max_bytes].decode("utf-8", "replace"))
            links = " ".join(f"[{i + 1}]{urljoin(url, h)}" for i, h in enumerate(p.links))
            p.close()
            return " ".join(p.out) + (" | links " + links if links else "")
        raise ToolError("too_many_redirects")
    return ToolSpec("browse", "read a web page (allowlisted origins, read-only GET)", {"url": "str"}, "str", fn,
                    max_result=1024)


# ---- limits, actors ---------------------------------------------------------------------------------------------


@dataclass
class Limits:
    max_actors: int = 8            # actors ever created in a run (root included)
    max_depth: int = 2             # a root is depth 0; a child of depth max_depth cannot spawn
    max_model_tokens: int = 4096   # forward passes, all actors: model-written tokens + latent steps (the work budget)
    max_latent_steps: int = 256    # latent reason_more steps, all actors
    max_tool_calls: int = 32
    max_inbox: int = 8
    max_field: int = 64            # tokens in one action field
    max_reply: int = 128           # runtime tokens appended per action
    max_context: int = 1024        # positions per actor (its cache)
    quantum: int = 8               # model tokens per turn before the scheduler moves on
    max_turns: int = 10000


@dataclass
class Actor:
    id: int
    parent: int
    depth: int
    task: str
    state: object = None           # the policy's private decoder state (cache)
    context: list = field(default_factory=list)  # (token, "prompt" | "model" | "runtime")
    inbox: deque = field(default_factory=deque)  # (from id, text)
    children: list = field(default_factory=list)
    status: str = "ready"          # ready | waiting | done | failed | cancelled
    answer: str = None
    parser: object = None
    pending: list = field(default_factory=list)  # tokens to feed (prompt / runtime) before the next choice
    released: bool = False
    latent_steps: int = 0


@dataclass
class RunResult:
    status: str                    # answered | budget | failed | deadlock | context
    answer: str
    actors: list
    trace: list


class Scheduler:
    """One run: a root actor on `task`, children spawned by the model. Every actor uses the same policy (one model,
    one set of weights); its context, cache, inbox and parser are its own."""

    def __init__(self, policy, registry, codec, lay, limits=None, header=None):
        self.p, self.reg, self.codec, self.lay = policy, registry, codec, lay
        self.L = limits or Limits()
        tmax = getattr(policy, "tmax", None)
        if tmax is not None and self.L.max_context > tmax:
            raise ValueError(f"max_context {self.L.max_context} > the decoder's tmax {tmax}")
        self.header = header            # fn(actor) -> prompt text (default: the task)

    # -- helpers --
    def _log(self, ev, a=None, **kw):
        e = {"ev": ev, "turn": self.turn}
        if a is not None:
            e["actor"] = a.id
        e.update(kw)
        self.trace.append(e)

    def _new(self, parent, depth, task):
        a = Actor(len(self.actors), parent, depth, task, parser=A.Parser(self.lay, self.L.max_field))
        text = self.header(a) if self.header else task
        prompt = [0] + self.codec.encode(text)          # ValueError (unencodable): no actor is created
        if len(prompt) >= self.L.max_context:
            raise ValueError("task_too_long")
        a.state = self.p.new()
        a.pending = prompt
        a.context = [(t, "prompt") for t in a.pending]
        self.actors.append(a)
        self.ready.append(a.id)
        self._log("spawn" if parent >= 0 else "start", a, parent=parent, depth=depth, task=task)
        return a

    def _frame(self, kind, body):
        """[kind] body [end] within max_reply, or an <|act_err|> saying why not (never a silent cut)."""
        if len(body) + 2 > self.L.max_reply:
            return [self.lay.ERR] + self.codec.encode(f"{kind}_too_long") + [self.lay.END]
        return [self.lay.ids[kind]] + body + [self.lay.END]

    def _enc(self, text):
        try:
            return self.codec.encode(text), None
        except ValueError:
            return None, "unencodable"

    def _reply(self, a, kind, text=""):
        body, why = self._enc(text)
        if why:
            self._log("reply_error", a, kind=kind, error=why)
            toks = [self.lay.ERR] + self.codec.encode(why) + [self.lay.END]
        else:
            toks = self._frame(kind, body)
            if toks[0] == self.lay.ERR:
                self._log("reply_error", a, kind=kind, error=f"{kind}_too_long", tokens=len(body))
        a.pending += toks
        a.context += [(t, "runtime") for t in toks]

    def _status_text(self, a):
        st = [self.actors[c].status for c in a.children]
        return (f"running={sum(s in ('ready', 'waiting') for s in st)} done={sum(s == 'done' for s in st)} "
                f"failed={sum(s in ('failed', 'cancelled') for s in st)} inbox={len(a.inbox)}")

    def _deliver(self, a):
        frm, text = a.inbox.popleft()
        tb, why = self._enc(text)
        if why:
            toks = [self.lay.ERR] + self.codec.encode(f"msg_{why}") + [self.lay.END]
        else:
            toks = self._frame("msg", self.codec.encode(str(frm)) + [self.lay.SEP] + tb)
        a.pending += toks
        a.context += [(t, "runtime") for t in toks]
        self._log("recv", a, frm=frm, text=text)

    def _release(self, a):
        """Every terminal path ends here: the policy's state (cache) released exactly once."""
        if not a.released:
            a.released = True
            self.p.release(a.state)

    def _cancel(self, a, why):
        if a.status in ("done", "failed", "cancelled"):
            return
        a.status = "cancelled"
        self._log("cancel", a, why=why)
        for c in a.children:
            self._cancel(self.actors[c], "parent_" + why)
        self._release(a)

    def _finish(self, a, answer):
        a.status, a.answer = "done", answer
        self._log("answer", a, text=answer)
        for c in a.children:
            self._cancel(self.actors[c], "parent_answered")
        self._release(a)
        if a.parent >= 0:
            par = self.actors[a.parent]
            if par.status in ("ready", "waiting"):
                if len(par.inbox) >= self.L.max_inbox:
                    self._log("inbox_full", par, frm=a.id)
                else:
                    par.inbox.append((a.id, answer))
                self._wake(par)

    def _wake(self, a):
        if a.status == "waiting":
            a.status = "ready"
            if a.inbox:
                self._deliver(a)
            else:
                self._reply(a, "status", self._status_text(a))
            self.ready.append(a.id)

    def _disallowed(self, a):
        d = set(self.lay.runtime_ids)
        if not self.p.latent:
            d.add(self.lay.THINK)
        if a.parser.inside:
            d |= self.lay.opener_ids
        return d

    def _commit(self, a):
        c = getattr(self.p, "commit", None)
        if c is not None:
            c(a.state)

    def _think(self, a):
        """A chosen <|act_think|>, before any commit: a latent step (None) or why not."""
        if not getattr(self.p, "latent", False):
            why, info = "unsupported_latent", {}
        elif self.latent_steps >= self.L.max_latent_steps:
            why, info = "latent_budget", {"limit": "max_latent_steps"}
        else:
            try:
                info = self.p.latent_step(a.state) or {}
                self.latent_steps += 1
                a.latent_steps += 1
                self._log("think", a, latent=True, **info)
                return None
            except LatentBudgetError as e:
                why, info = "latent_budget", {"detail": str(e)[:200]}
            except Unsupported as e:
                why, info = "unsupported_latent", {"detail": str(e)[:200]}
        self._log("think", a, latent=False, error=why, **info)
        return why

    # -- actions --
    def _act(self, a, act):
        k = act.kind
        if k == "malformed":
            self._log("malformed", a, error=act.error, tokens=act.tokens)
            self._reply(a, "err", act.error)
            return
        if k == "tools":
            self._log("tools", a, listing=self.reg.listing())
            self._reply(a, "ret", self.reg.listing_text())
            return
        if k == "call":
            if self.calls >= self.L.max_tool_calls:
                self._log("call", a, error="tool_budget")
                self._reply(a, "err", "tool_budget")
                return
            self.calls += 1
            if len(act.fields) == 1:                      # the common form: {"tool", "arguments"}
                ok, text, rec = self.reg.call_json(self.codec.decode(act.fields[0]))
            else:
                ok, text, rec = self.reg.call(self.codec.decode(act.fields[0]).strip(),
                                              self.codec.decode(act.fields[1]))
            self._log("call", a, **rec)
            self._reply(a, "ret" if ok else "err", text)
            return
        if k == "spawn":
            task = self.codec.decode(act.fields[0])
            why = ("depth" if a.depth >= self.L.max_depth else "actors" if len(self.actors) >= self.L.max_actors
                   else "empty" if not task.strip() else None)
            if why:
                self._log("spawn_refused", a, why=why, task=task)
                self._reply(a, "err", "spawn_" + why)
                return
            try:
                c = self._new(a.id, a.depth + 1, task)
            except ValueError as e:
                self._log("spawn_refused", a, why=str(e) if str(e) == "task_too_long" else "unencodable", task=task)
                self._reply(a, "err", "spawn_" + ("task_too_long" if str(e) == "task_too_long" else "unencodable"))
                return
            a.children.append(c.id)
            self._reply(a, "child", str(c.id))
            return
        if k in ("recv", "wait"):
            if a.inbox:
                self._deliver(a)
            elif k == "wait" and any(self.actors[c].status in ("ready", "waiting") for c in a.children):
                a.status = "waiting"
                self._log("wait", a, children=self._status_text(a))
            else:
                self._log(k, a, empty=True, status=self._status_text(a))
                self._reply(a, "status", self._status_text(a))
            return
        if k == "cancel":
            s = self.codec.decode(act.fields[0]).strip()
            cid = int(s) if s.isdigit() else -1
            if cid not in a.children:
                self._reply(a, "err", "not_a_child")
                return
            self._cancel(self.actors[cid], "by_parent")
            self._reply(a, "ret", "cancelled")
            return
        if k == "answer":
            self._finish(a, self.codec.decode(act.fields[0]))
            return
        raise AssertionError(k)

    # -- the loop --
    def run(self, task):
        self.actors, self.trace, self.ready, self.turn = [], [], deque(), 0
        self.model_tokens, self.calls, self.latent_steps = 0, 0, 0
        root = self._new(-1, 0, task)
        status = None
        while status is None:
            self.turn += 1
            if root.status == "done":
                status = "answered"
                break
            if self.turn > self.L.max_turns:
                status = "budget"
                break
            if not self.ready:
                status = "deadlock"
                break
            a = self.actors[self.ready.popleft()]
            if a.status != "ready":
                continue
            n = 0
            while a.status == "ready" and n < self.L.quantum:
                if len(a.context) >= self.L.max_context:
                    a.status = "failed"
                    self._log("context_full", a)
                    for c in a.children:
                        self._cancel(self.actors[c], "parent_failed")
                    self._release(a)
                    if a is root:
                        status = "context"
                    break
                if self.model_tokens >= self.L.max_model_tokens:
                    status = "budget"
                    break
                feed, a.pending = a.pending, []
                t = self.p.choose(a.state, feed, self._disallowed(a), a)
                self.model_tokens += 1
                n += 1
                if t == self.lay.THINK and not a.parser.inside:
                    why = self._think(a)
                    if why is None:
                        continue                 # a latent step: nothing committed, the next choice reads it
                    a.context.append((t, "model"))   # refused: the think is committed and answered
                    a.pending = [t]
                    self._commit(a)
                    self._reply(a, "err", why)
                    continue
                a.context.append((t, "model"))
                self._commit(a)
                act = a.parser.feed(t)
                a.pending = [t]              # the chosen token is fed before the next choice (then any reply)
                if act is not None:
                    self._act(a, act)
            if status:
                break
            if a.status == "ready":
                self.ready.append(a.id)
            elif a.status == "failed" and a.parent >= 0:
                par = self.actors[a.parent]
                self._wake(par)
        for a in self.actors:
            if a.status in ("ready", "waiting"):
                self._cancel(a, "run_" + status)
            self._release(a)
        self._log("end", status=status, model_tokens=self.model_tokens, tool_calls=self.calls,
                  latent_steps=self.latent_steps,
                  masks=getattr(self.p, "masks", False))
        return RunResult(status, root.answer, self.actors, self.trace)


# ---- policies (the model) ---------------------------------------------------------------------------------------


class RefPolicy:
    """The integer hybrid's numpy reference decoder (tern/intref_hybrid_decode.py). One parameter set loaded once;
    each actor's state is a decoder sharing the template's weight arrays (W8, e, g: the same objects) with its own
    K / V cache and position. Greedy (temp=0) or the integer sampler (HD.sample); mask=True: the disallowed tokens
    (runtime-owned, openers inside an action, think without a latent step) masked from the choice; mask=False: no
    mask, as ServePolicy (the parser and guards then answer a disallowed choice with <|act_err|>)."""

    def __init__(self, step, tmax=None, temp=0, top_k=0, seed=0, mask=True, latent_total=256):
        from tern import intref_hybrid_decode as HD
        from tern import intref_latent as LT
        self.HD, self.LT = HD, LT
        self.cfg, par = HD.load_params(str(step))
        from grow import core as G
        padding = G.run_file(str(step), "padding.npy")
        self.padding = np.load(padding).astype(np.int64) if padding else np.zeros(0, np.int64)
        self.lp = LT.load(str(step), self.cfg)        # None: no STEP/latent/ (think unsupported, masked)
        self.latent = self.lp is not None
        self.latent_total = latent_total
        self.template = HD.Decoder(self.cfg, par, qlevels=HD.qlevels_of(str(step)), window=HD.window_of(str(step)),
                                   tmax=tmax)
        self.temp, self.top_k, self.seed = HD.q16(str(temp)) if temp else 0, top_k, seed
        self.live = 0
        self.masks = mask               # False: the serve decoder's behaviour (no mask), for parity runs
        self.tmax = self.template.tmax

    def new(self):
        import copy
        d = copy.copy(self.template)               # shares W8 / e / g / tables
        t = self.template
        d.KT, d.VT = np.zeros_like(t.KT), np.zeros_like(t.VT)
        d.KS, d.VS = np.zeros_like(t.KS), np.zeros_like(t.VS)
        d.pos = 0
        d.steer, d.xlast, d.tlast = None, None, None
        self.live += 1
        return {"dec": d, "lg": None, "lat": self.LT.new_state(self.cfg, self.latent_total) if self.lp else None}

    def choose(self, st, feed, disallowed, actor=None):
        d = st["dec"]
        if feed:
            if d.pos + len(feed) > d.tmax:
                raise ValueError("context past tmax")
            if self.lp is not None:
                self.LT.apply(d, self.lp, st["lat"])      # this actor's z steers what it feeds
            st["lg"] = d.prefill(np.asarray(feed, I64).reshape(-1, 1))
        lg = np.asarray(st["lg"][0], I64).copy()
        lg[self.padding] = NEG
        for t in (disallowed if self.masks else ()):
            if t < len(lg):
                lg[t] = NEG
        if not self.temp:
            return int(np.argmax(lg))
        return int(self.HD.sample(lg.astype(np.int32), self.temp, self.top_k, self.seed, d.pos, 0))

    def latent_step(self, st):
        """tern/intref_latent.py reason_step on this actor's decoder and state: the pending logits replaced, no
        position or cache slot added."""
        if self.lp is None:
            raise Unsupported("this checkpoint has no latent recurrence (STEP/latent/)")
        try:
            st["lg"] = self.LT.reason_step(st["dec"], self.lp, st["lat"])
        except self.LT.LatentBudget as e:
            raise LatentBudgetError(str(e)) from None
        except self.LT.Unsupported as e:
            raise Unsupported(str(e)) from None
        return {"k": st["lat"].k, "total": st["lat"].total}

    def commit(self, st):
        if st.get("lat") is not None:
            self.LT.commit(st["lat"])

    def release(self, st):
        if st.get("dec") is not None:
            st["dec"] = None
            self.live -= 1


class ServeError(RuntimeError):
    pass


class ServePolicy:
    """examples/hybrid_int_gen.tern serve=1 as the decoder: ONE process (one copy of the weights, on the CPU or the
    GPU by TERN_DEVICE), each actor's cache kept in files and switched in with `save` / `load` (Dec.save_cache /
    load_cache) when another actor runs. Greedy only (temp=0: the sampler's counter is the serve process's position,
    not comparable across cache switches otherwise). serve has no per-step mask (masks = False): a disallowed choice
    is answered by the scheduler's parser / guards (runtime tokens: malformed `reserved`; think without the
    binary's latent parameters: unsupported_latent). Latent steps: the `latent` query at start, `reason` per think.
    `cmd`: the argv of the compiled hybrid_int_gen with the checkpoint (serve=1 is added).

    Every read has a deadline (`timeout` seconds per line; ServeError on a timeout or on the process's end, with the
    last 2000 characters of its stderr, which goes to a file so that it can never fill a pipe).

    Checked against the compiled CPU binary (tests): `gen ... n=1 stop=-1` prints one `t ID` (no id is -1) and
    `end max 1 _ K+len(ids)`: the sampled token is NOT in serve's cache, so it is fed with the next request; every
    request passes keep = the tokens this actor fed, so whatever the device's cache holds past them is truncated."""

    live = set()                     # the policies whose serve process runs: closed at exit and on SIGTERM / SIGINT

    def __init__(self, cmd, env=None, workdir=None, timeout=120.0):
        import queue
        import threading
        self.dir = workdir or tempfile.mkdtemp(prefix="act-serve-")
        self.timeout = timeout
        self.closed = False
        self.err = open(os.path.join(self.dir, "stderr.txt"), "w+b")      # noqa: SIM115 (closed in close())
        self.proc = subprocess.Popen([*cmd, "serve=1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.err, text=True,
                                     env={**os.environ, **(env or {}), "TERN_LINE_BUFFERED": "1"})
        # the serve process is not in our process group's fate: a killed parent (the memory guard's SIGTERM) left
        # orphans holding the weights; every live policy is closed at exit and by the signal handlers
        ServePolicy.live.add(self)
        install_signal_handlers()
        self.q = queue.Queue()

        def pump(f, q):
            for line in f:
                q.put(line)
            q.put(None)
        threading.Thread(target=pump, args=(self.proc.stdout, self.q), daemon=True).start()
        self.masks = False
        self.active, self.n, self.saves, self.loads = None, 0, 0, 0
        try:
            line = self._line()
            while not line.startswith("ready"):
                line = self._line()
            self.tmax = int(line.split()[1])
            self.latent, self.latent_info = self._query_latent()
        except BaseException:
            self.close()
            raise

    def _query_latent(self):
        """The `latent` request (examples/hybrid_int_gen.tern serve=1): (loaded, fields). A binary without it
        answers `error unknown request` and a checkpoint without STEP/latent/ reports 0: both mean no latent steps."""
        try:
            f = self.request("latent", ("latent",))[-1]
        except ServeError as e:
            if "unknown request" in str(e):
                return False, {"protocol": "absent"}
            raise
        keys = ("loaded", "layer", "kmax", "k", "total", "total_max", "h_valid", "version")
        info = dict(zip(keys, (int(x) for x in f[1:])))
        return info.get("loaded") == 1, info

    def stderr_tail(self, n=2000):
        self.err.flush()
        self.err.seek(0, os.SEEK_END)
        size = self.err.tell()
        self.err.seek(max(0, size - n))
        return self.err.read().decode("utf-8", "replace")

    def _line(self):
        import queue
        try:
            s = self.q.get(timeout=self.timeout)
        except queue.Empty:
            raise ServeError(f"serve: no output in {self.timeout} s; stderr: {self.stderr_tail()}") from None
        if s is None:
            self.proc.wait(timeout=5)
            raise ServeError(f"serve process ended (exit {self.proc.returncode}); stderr: {self.stderr_tail()}")
        s = s.strip()
        return s if s else self._line()

    def request(self, c, want):
        """Send one request line; every line until one whose first word is in want (an `error` line: ServeError)."""
        try:
            self.proc.stdin.write(c + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise ServeError(f"serve: write failed ({e}); stderr: {self.stderr_tail()}") from None
        out = []
        while True:
            s = self._line()
            out.append(s.split())
            if s.startswith("error"):
                raise ServeError(f"serve: {c[:80]}: {s}")
            if out[-1][0] in want:
                return out

    def new(self):
        self.n += 1
        return {"id": self.n, "cached": []}

    def _pre(self, st):
        return f"{self.dir}/a{st['id']}"

    def _switch(self, st):
        if self.active is st:
            return
        if self.active is not None and self.active["cached"]:
            self.request(f"save pre={self._pre(self.active)}", ("saved",))
            self.saves += 1
        if st["cached"]:
            self.request(f"load pre={self._pre(st)}", ("loaded",))
            self.loads += 1
        else:
            self.request("reset", ("reset",))
        self.active = st

    def choose(self, st, feed, disallowed, actor=None):
        if st.get("released"):
            raise ValueError("a released actor state")
        self._switch(st)
        if not feed:
            if st.get("pending") is None:
                raise ValueError("serve needs at least one token per choice")
            t, st["pending"] = st["pending"], None        # the greedy choice after a latent step
            return t
        st["pending"] = None
        keep = len(st["cached"])
        # stop on an id no checkpoint has (-1 is never sampled): one token per request, every token printed
        out = self.request(f"gen keep={keep} ids={','.join(str(t) for t in feed)} n=1 temp=0 topk=0 seed=1 stop=-1",
                           ("end",))
        toks = [int(f[1]) for f in out if f[0] == "t"]
        if len(toks) != 1:
            raise ServeError(f"serve returned {len(toks)} tokens: {out[-1]}")
        st["cached"] += list(feed)
        return toks[0]

    def latent_step(self, st):
        """The compiled decoder's `reason`: z updated and the last slot re-encoded in the serve process (no z from
        Python); its greedy next token is the actor's next choice. Budget errors -> LatentBudgetError."""
        if not self.latent:
            raise Unsupported("the serve process has no latent parameters (or no `latent` request)")
        self._switch(st)
        try:
            out = self.request("reason temp=0", ("end",))
        except ServeError as e:
            if "latent_budget" in str(e):
                raise LatentBudgetError(str(e)) from None
            if "error latent" in str(e):
                raise Unsupported(str(e)) from None
            raise
        toks = [int(f[1]) for f in out if f[0] == "t"]
        end = out[-1]
        if len(toks) != 1 or end[1] != "reason":
            raise ServeError(f"serve reason: {out}")
        st["pending"] = toks[0]
        return {"k": int(end[2]), "total": int(end[3]), "logit_sum": int(end[4]), "z_hash": int(end[5])}

    def release(self, st):
        """Idempotent: the actor's saved cache files are deleted."""
        if st.get("released"):
            return
        st["released"] = True
        if self.active is st:
            self.active = None
        import glob
        for f in glob.glob(self._pre(st) + "_*"):
            os.remove(f)

    def close(self, grace=3.0):
        """End the serve process: `quit`, then SIGTERM, then SIGKILL, each after `grace` seconds; idempotent."""
        import shutil
        if self.closed:
            return
        self.closed = True
        ServePolicy.live.discard(self)
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=grace)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            for sig in (signal.SIGTERM, signal.SIGKILL):
                if self.proc.poll() is not None:
                    break
                try:
                    self.proc.send_signal(sig)
                    self.proc.wait(timeout=grace)
                except (OSError, subprocess.TimeoutExpired):
                    continue
        try:
            self.err.close()
        except OSError:
            pass
        shutil.rmtree(self.dir, ignore_errors=True)


def close_all():
    """Close every live ServePolicy (atexit; the signal handlers)."""
    for p in list(ServePolicy.live):
        try:
            p.close()
        except Exception:                 # noqa: BLE001 (closing on the way out)
            pass


_handlers = {}


def install_signal_handlers():
    """SIGTERM / SIGINT close the live serve processes, then the previous handler runs (the default: exit; a
    KeyboardInterrupt for SIGINT's Python default). Main thread only (a worker thread cannot set handlers);
    installed once."""
    import threading
    if _handlers or threading.current_thread() is not threading.main_thread():
        return
    atexit.register(close_all)

    def on_signal(signum, frame):
        close_all()
        prev = _handlers.get(signum)
        if callable(prev):
            prev(signum, frame)
        elif prev == signal.SIG_IGN:
            return
        else:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            _handlers[signum] = signal.signal(signum, on_signal)
        except (ValueError, OSError):
            pass


class ScriptPolicy:
    """An expert (not a model): fn(actor, visible context) -> the next model token, for closed-loop SFT traces and
    runtime tests. The scheduler and the runtime write every runtime token, so traces carry real inbox timings."""

    latent = False

    def __init__(self, fn):
        self.fn = fn

    def new(self):
        return {}

    def choose(self, st, feed, disallowed, actor):
        t = self.fn(actor)
        return t

    def latent_step(self, st):
        raise Unsupported("script")

    def release(self, st):
        pass
