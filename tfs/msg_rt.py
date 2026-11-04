"""The agent messaging protocol's runtime (docs/tfs_msg.md): what the weights cannot do. An agent is a merged model with
the msg tool (tfs/msg.py, examples/wire/msg_net.tern), its own files (a shared image, tfs/shared.py), its own allowlist
(compiled into its net at start-up) and this runtime. After the net has forced <|msg_ans|> for an allowed, well framed
message, the runtime signs an envelope, hands it to the transport, waits for the reply (serving its own inbox while it
waits, so agents may message each other in a cycle), checks the reply and pages it into the copy part's head; the net
copies it, fully quoted, then <|msg_done|>.

    keys = Keyring.create("keys.json", agents=range(5))          # one HMAC key per pair of agents
    a = Agent(model, me=2, allow=[3, 4], transport=Spool("spool/"), keys=keys, tok=tok, image="sam.tfs",
              names=["mom", "dad", "sam", "alex", "kim"], log="sam.jsonl")
    dec = model.decoder(); dec.msg = a.pager()                   # every allowed message on dec is delivered
    a.serve_forever()                                            # (another process) answer what arrives

The envelope (JSON, `canon`: sorted keys, no spaces):

    {proto, id, from, to, kind: ask | put | get | list | answer, depth, budget: {calls, tokens}, body: [ids], text,
     vocab, reply_to, status: ok | fail, cut, used: {calls, tokens}, error, time, mac}

`mac` is HMAC-SHA256 over the rest with the key of the pair (from, to). Identity is the transport's, not the weights':
the net checks framing and the allowlist of agent *indices*; that agent j is who it claims to be is the key's
guarantee, and the person running each agent decides who holds which key.

What the runtime enforces, beside the net:
- sending: the agent is on the allowlist again, the depth below the limit again (the net forces <|msg_deep|> there and
  never <|msg_ans|>), the body is base-vocabulary text (no tool or chat-template token), the budget;
- the budget (`ask_rt.Budget`): a message takes one call, and the subtree's calls and generated tokens come back in the
  reply's `used` and are charged too; the envelope carries what is left, and the receiver runs under the smaller of
  that and its own serving budget (`serve`), so a chain of honest runtimes shares one budget, and every receiver bounds
  what anyone can make it spend, whatever its peers claim;
- receiving: the signature (a key for the pair), the addressee, the sender on this agent's accept list, the kind
  accepted, no replayed id, the depth 1..D (the depth travels in the envelope and becomes the received conversation's
  <|msg_ctx{depth}|> token, which this agent's net reads), the serving budget;
- the page: <|msg_ack|> + the reply's content (`Layout.content`: the peer's own header tokens quoted) [+ <|msg_cut|>],
  or <|msg_fail|>; the net quotes every other tool token in it;
- puts go into this agent's shared image as "SENDER 's PATH" (namespaced by the authenticated sender: a peer cannot
  overwrite this agent's own files), merged with concurrent saves (tfs/shared.py), only base-vocabulary ids.

Everything delivered is logged (JSONL, `log`): the envelope as signed, its SHA-256, and for a received reply the page
as paged in and its SHA-256 (3-byte ids, ask_rt.page_hash). `certify` checks a transcript's received pages against
such a log: each copied page is the quoted page of a logged, correctly signed reply.

Python here is glue: files, HMAC, the reference decoder (tfs/model.py) and the sampler; the decisions are the net's.
"""

import argparse
import hashlib
import hmac
import itertools
import json
import os
import secrets
import tempfile
import time
import uuid
from pathlib import Path

from . import ask_rt as AR
from . import disk as DK
from . import msg as M

PROTO = "tern-msg/1"
Budget = AR.Budget
page_hash = AR.page_hash


def canon(d):
    return json.dumps({k: v for k, v in d.items() if k != "mac"}, sort_keys=True, separators=(",", ":"))


def env_hash(env):
    return hashlib.sha256(json.dumps(env, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def vocab_id(tok):
    """A tokenizer's identity: the SHA-256 of its vocabulary (two agents with one tokenizer pass ids; otherwise text)."""
    if tok is None:
        return None
    return hashlib.sha256(json.dumps(sorted(tok.get_vocab().items())).encode()).hexdigest()[:16]


class Keyring:
    """HMAC keys per pair of agents ({"a-b": hex}, a < b). Every agent's runtime holds the keys of its own pairs (a
    file per agent in a real deployment; one file for the demo)."""

    def __init__(self, keys):
        self.keys = {k: bytes.fromhex(v) for k, v in keys.items()}

    @staticmethod
    def pair(a, b):
        a, b = sorted((int(a), int(b)))
        return f"{a}-{b}"

    @classmethod
    def create(cls, path, agents):
        ks = {cls.pair(a, b): secrets.token_hex(32) for a, b in itertools.combinations(sorted(agents), 2)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(ks, indent=1))
        os.chmod(path, 0o600)
        return cls(ks)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def only(self, me):
        """The keys of `me`'s pairs alone (what one agent's runtime should hold)."""
        return Keyring({k: v.hex() for k, v in self.keys.items() if str(me) in k.split("-")})

    def mac(self, env):
        k = self.keys.get(self.pair(env["from"], env["to"]))
        if k is None:
            return None
        return hmac.new(k, canon(env).encode(), hashlib.sha256).hexdigest()

    def sign(self, env):
        m = self.mac(env)
        if m is None:
            raise KeyError(f"no key for agents {env['from']} and {env['to']}")
        return {**env, "mac": m}

    def verify(self, env):
        m = self.mac(env)
        return m is not None and isinstance(env.get("mac"), str) and hmac.compare_digest(m, env["mac"])


def envelope(src, dst, kind, body, depth=0, budget=None, reply_to=None, status=None, text=None, vocab=None, **extra):
    return {"proto": PROTO, "id": uuid.uuid4().hex, "from": int(src), "to": int(dst), "kind": kind, "depth": int(depth),
            "budget": budget or {"calls": 0, "tokens": 0}, "body": [int(t) for t in body], "text": text,
            "vocab": vocab, "reply_to": reply_to, "status": status, "time": time.time(), **extra}


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Spool:
    """The transport: a shared directory, ROOT/<agent>/in/*.json (one file per envelope, written atomically), read in
    arrival order and moved to ROOT/<agent>/done/ (kept: the transport's own record). A dumb pipe: it neither reads nor
    signs anything; several processes on one machine share it."""

    def __init__(self, root):
        self.root = Path(root)

    def send(self, env):
        _write_atomic(self.root / str(env["to"]) / "in" / f"{time.time_ns():020d}-{env['id']}.json", json.dumps(env))

    def take(self, agent, pred=lambda e: True):
        """The first envelope in `agent`'s inbox for which pred holds (taken out of the inbox), else None."""
        d = self.root / str(agent) / "in"
        if not d.is_dir():
            return None
        for p in sorted(d.glob("*.json")):
            try:
                env = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if pred(env):
                done = self.root / str(agent) / "done"
                done.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(p, done / p.name)
                except FileNotFoundError:     # another process of the same agent took it
                    continue
                return env
        return None

    def pump(self):
        return False


class Local:
    """An in-process transport for several agents in one process (the scoring runs): the same envelopes, signatures
    and checks, but `pump` runs the other agents' inboxes inside the waiting agent's loop."""

    def __init__(self):
        self.q = {}
        self.agents = {}

    def send(self, env):
        self.q.setdefault(int(env["to"]), []).append(json.loads(json.dumps(env)))

    def take(self, agent, pred=lambda e: True):
        q = self.q.get(int(agent), [])
        for i, e in enumerate(q):
            if pred(e):
                return q.pop(i)
        return None

    def pump(self):
        did = False
        for a in list(self.agents.values()):
            did = a.serve_once() or did
        return did


class Agent:
    """One agent's runtime (see the module). model: a tfs/model.py ToolModel with the msg tool, its net rebuilt here
    for `allow`; image: this agent's shared image (TFS1; its files mounted in every received conversation, puts
    committed to it); names: the agents' names as words (for puts' paths); accept: the kinds it serves; accept_from:
    the agents it serves (default: its allowlist); budget: a user conversation's (calls, tokens); serve: the
    serving budget over the process's life; sample(logits, ctr, row) -> token (None: greedy)."""

    def __init__(self, model, me, allow, transport, keys, tok=None, image=None, names=None,
                 accept=("ask", "get", "list", "put"), accept_from=None, budget=(8, 512), serve=(64, 4096),
                 max_answer=128, timeout=120.0, log=None, sample=None, net_dir=None, tmpl=None):
        self.m, self.me = model, int(me)
        self.tool = model.tools.get("msg")
        if self.tool is None:
            raise ValueError("the model has no msg tool (tfs.merge --tools msg)")
        self.lay = self.tool.lay
        self.allow = sorted({int(j) for j in allow})
        enable(model, self.me, self.allow, net_dir)
        self.tr, self.keys, self.tok = transport, keys, tok
        if isinstance(transport, Local):
            transport.agents[self.me] = self
        self.image = None
        if image is not None:
            from . import shared as SH
            self.image = SH.SharedImage(image, v0=self.lay.v0)
        self.names = list(names) if names else None
        self.accept = set(accept)
        self.accept_from = set(self.allow if accept_from is None else accept_from)
        self.budget = tuple(budget)
        self.serving = Budget(*serve)
        self.max_answer, self.timeout = int(max_answer), float(timeout)
        self.log = Path(log) if log else None
        self.sample = sample
        self.tmpl = tmpl or AR.chat_ids(tok)
        self.vocab = vocab_id(tok)
        self.seen = set()
        self.records = []
        self.n = 0

    # ---- the log
    def _log(self, event, env, **extra):
        rec = {"event": event, "agent": self.me, "time": time.time(), "env": env, "env_sha256": env_hash(env), **extra}
        self.records.append(rec)
        if self.log is not None:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def pager(self, depth=0, budget=None, known=None):
        return Pager(self.m.tools, self, depth, Budget(*self.budget) if budget is None else budget, known)

    # ---- checks on token content
    def _base(self, ids):
        chat = {v for v in self.tmpl.values() if v is not None}
        return all(0 <= int(t) < self.lay.v0 and int(t) not in chat for t in ids)

    def _ids_of(self, env):
        """The body as this agent's ids: the ids when the sender's tokenizer is this one's, else its text re-encoded
        (the byte-level fallback between tokenizers: text is the common ground)."""
        if env.get("vocab") == self.vocab or self.tok is None or env.get("text") is None:
            return [int(t) for t in env.get("body", [])]
        return self.tok.encode(env["text"], add_special_tokens=False).ids

    def _text(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=True) if self.tok is not None else None

    # ---- sending (called by the Pager)
    def send(self, to, kind, body, depth, budget):
        """(page ids, record) for a message to agent `to` that will run at depth `depth`. Never raises."""
        lay = self.lay
        rec = {"to": to, "kind": kind, "body": list(body), "depth": depth}
        fail = lambda why: ([lay.FAIL], {**rec, "error": why, "page": [lay.FAIL], "sha256": page_hash([lay.FAIL])})
        if to not in self.allow or to == self.me:
            return fail("not on the allowlist")
        if not 1 <= depth <= lay.D:
            return fail(f"depth {depth} beyond the limit {lay.D}")
        if kind == "put":
            path, text = M.split_put(lay, body)
            if not (self._base(path) and self._base(text)):
                return fail("a put of other than base-vocabulary text")
        elif not self._base(body):
            return fail("a body of other than base-vocabulary text")
        if not budget.take_call():
            return fail("budget: no calls left")
        env = self.keys.sign(envelope(self.me, to, kind, body, depth,
                                      {"calls": budget.calls, "tokens": budget.tokens}, text=self._text(body),
                                      vocab=self.vocab))
        self.tr.send(env)
        self._log("sent", env)
        reply = self.wait(env["id"], to)
        if reply is None:
            return fail("no reply in time")
        ok = (self.keys.verify(reply) and reply.get("kind") == "answer" and reply.get("from") == to and
              reply.get("to") == self.me and reply.get("reply_to") == env["id"])
        if not ok:
            self._log("rejected", reply, error="a reply with a bad signature or fields")
            return fail("a reply with a bad signature or fields")
        used = reply.get("used") or {}
        for _ in range(min(int(used.get("calls", 0)), budget.calls)):     # the subtree's calls and tokens, charged
            budget.take_call()
        for _ in range(min(int(used.get("tokens", 0)), budget.tokens)):
            budget.take_token()
        if reply.get("status") == "ok":
            page = [lay.ACK, *lay.content(self._ids_of(reply), kind)] + ([lay.CUT] if reply.get("cut") else [])
        else:
            page = [lay.FAIL]
        page = page[:M.PAGEMAX]
        self._log("received", reply, page=page, page_sha256=page_hash(page))
        return page, {**rec, "id": env["id"], "status": reply.get("status"), "error": reply.get("error"),
                      "page": page, "tokens": len(page), "sha256": page_hash(page), "used": used}

    def wait(self, mid, peer):
        """The reply to message `mid`, serving this agent's inbox meanwhile (a peer may message it while it waits)."""
        t_end = time.time() + self.timeout
        is_reply = lambda e: e.get("kind") == "answer" and e.get("reply_to") == mid
        while time.time() < t_end:
            r = self.tr.take(self.me, is_reply)
            if r is not None:
                return r
            if self.serve_once():
                continue
            if not self.tr.pump():
                time.sleep(0.01)
        return None

    # ---- receiving
    def serve_once(self):
        env = self.tr.take(self.me, lambda e: e.get("kind") != "answer")
        if env is None:
            return False
        self.handle(env)
        return True

    def serve_forever(self, idle=None):
        t0 = time.time()
        while idle is None or time.time() - t0 < idle:
            if self.serve_once():
                t0 = time.time()
            else:
                time.sleep(0.02)

    def handle(self, env):
        """Answer one received message (a signed reply, status ok or fail). Returns the reply."""
        lay = self.lay
        why = None
        if not self.keys.verify(env):
            why = "bad signature"
        elif env.get("proto") != PROTO or env.get("to") != self.me:
            why = "not addressed to this agent"
        elif env.get("from") not in self.accept_from:
            why = "sender not accepted"
        elif env.get("kind") not in self.accept:
            why = f"kind {env.get('kind')!r} not accepted"
        elif env.get("id") in self.seen:
            why = "replayed"
        elif not 1 <= int(env.get("depth", 0)) <= lay.D:
            why = f"depth {env.get('depth')} beyond the limit {lay.D}"
        elif not self.serving.take_call():
            why = "serving budget: no calls left"
        self.seen.add(env.get("id"))
        self._log("delivered", env, accepted=why is None, error=why)
        out, cut, used = [], False, {"calls": 0, "tokens": 0}
        if why is None:
            try:
                out, cut, used, why = self._serve(env)
            except Exception as e:  # noqa: BLE001 - a failure is a fail reply, never a crash of the agent
                why = f"error: {e}"
        try:
            reply = self.keys.sign(envelope(self.me, env.get("from"), "answer", out if why is None else [],
                                            env.get("depth", 0), reply_to=env.get("id"),
                                            status="ok" if why is None else "fail", text=self._text(out),
                                            vocab=self.vocab, cut=cut, used=used, error=why))
        except KeyError:                       # no key for the pair: nobody to answer authentically
            return None
        self.tr.send(reply)
        self._log("replied", reply)
        return reply

    def _serve(self, env):
        lay, kind = self.lay, env["kind"]
        body = self._ids_of(env)
        files = self._files()
        if kind == "ask":
            if not 1 <= len(body) <= M.QMAX or not self._base(body):
                return [], False, {}, "a bad question"
            return self._answer(env, body)
        if kind == "get":
            text = {tuple(p): t for p, t in files}.get(tuple(body))
            return (list(text) if text is not None else [lay.NONE]), False, {}, None
        if kind == "list":
            out = []
            for i, (p, _) in enumerate(files):
                out += ([lay.SEP] if i else []) + list(p)
            return out, False, {}, None
        path, text = M.split_put(lay, body)
        if self.image is None or self.names is None:
            return [], False, {}, "puts: no image here"
        if not (self._base(path) and self._base(text)):
            return [], False, {}, "a put of other than base-vocabulary text"
        name = self.tok.encode(" " + self.names[env["from"]], add_special_tokens=False).ids
        key = [*name, *path]                        # "SENDER 's PATH" is the filesystem's path SENDER PATH (tfs/sft.py)
        if len(key) > 8 or len(text) > 510:
            return [], False, {}, "a put beyond the filesystem's limits"
        new = [(p, t) for p, t in files if list(p) != key] + [(key, list(text))]
        self.image.commit(self.image.read(), lay.v0, new)
        return [], False, {}, None

    def _files(self):
        if self.image is None:
            return []
        from . import shared as SH
        return [(list(p), list(t)) for p, t in SH.decode(self.image.read())[1]]

    def _answer(self, env, body):
        """Run this agent's model on a received question: a fresh conversation at the envelope's depth, its files
        mounted (a pinned snapshot), its own messages under the smaller budget. (reply ids, cut, used, error)."""
        lay, tm = self.lay, self.tmpl
        depth, src = int(env["depth"]), int(env["from"])
        b = env.get("budget") or {}
        budget = Budget(min(int(b.get("calls", 0)), self.serving.calls), min(int(b.get("tokens", 0)),
                                                                              self.serving.tokens))
        mount = None
        if self.image is not None:
            snap = self.image.snapshot()
            mount = DK.Mount(snap.path, self.m.net)
        ids = lay.head(depth, src) + (mount.prefix if mount else []) + [tm["user"], *body, tm["end"], tm["assistant"]]
        dec = self.m.decoder(mount=mount, tmax=len(ids) + self.max_answer + 2)
        dec.msg = self.pager(depth, budget)
        logits = dec.feed(ids)
        chat = {v for v in tm.values() if v is not None}
        self.n += 1
        out, cut, gen = [], False, 0
        while True:
            if len(out) >= self.max_answer:
                cut = True
                break
            tok = int(logits.argmax()) if self.sample is None else int(self.sample(logits, dec.pos, self.n))
            if tok in chat:
                cut = tok != tm["end"]
                break
            forced = any(f == 1 for _, f in dec.outs.values())
            if not forced:
                if not budget.take_token() or not self.serving.take_token():
                    cut = True
                    break
                gen += 1
            out.append(tok)
            if dec.pos >= dec.base.tmax:
                cut = True
                break
            logits = dec.step(tok)
        used = {"calls": budget.used_calls, "tokens": budget.used_tokens}
        return out, cut, used, None


class Pager:
    """The runtime beside a merged decoder (tfs/model.py FSDecoder.msg) of a depth-`depth` conversation: after a step
    at which the call part's forced <|msg_ans|> survived the arbiter, send the message (or take its page from `known`,
    the context being fed) and page the reply into the copy part's head."""

    def __init__(self, tools, agent, depth=0, budget=None, known=None):
        self.tools, self.agent, self.depth = tools, agent, depth
        self.budget = budget if budget is not None else Budget()
        self.known = known
        kinds = [t.kind for t in tools.tools]
        self.i, self.ic = kinds.index("msg"), kinds.index("msg_copy")
        self.tool, self.copy = tools.tools[self.i], tools.tools[self.ic]

    def after(self, fdec, outs):
        code, fire = self.tools.arbitrate(outs)[self.i]
        net, lay = self.tool.net, self.tool.lay
        if fire != 1 or net.decode_code(code) != lay.ANS:
            return None
        d = fdec.decs[self.i]
        e = d.pos - 1
        f = M.call_fields(lay, d.tokens)
        k = self.known
        if k is not None and len(k) > e + 1 and k[e + 1] == lay.ANS and list(k[:e + 1]) == d.tokens:
            j = e + 2
            while j < len(k) and k[j] != lay.DONE:
                j += 1
            page = list(k[e + 2:j])                 # (as copied: quoted; the copy of a quoted page is itself)
            rec = {"to": f[0] if f else None, "kind": f[1] if f else None, "page": page, "from_context": True,
                   "sha256": page_hash(page)}
        elif f is None:
            page, rec = [lay.FAIL], {"error": "malformed (unreachable through the net)"}
        else:
            page, rec = self.agent.send(f[0], f[1], f[2], self.depth + 1, self.budget)
        self.copy.net.page(fdec.decs[self.ic], M.virtual_page(lay, page))
        fdec.msgs.append({"pos": e, **rec})
        return rec


def enable(model, me, allow, net_dir=None):
    """Give a merged model's msg tool this agent's index and allowlist: its call and mask nets built again (the
    allowlist is in the weights). Two exports, a few seconds."""
    for kind in ("msg", "msg_mask"):
        t = model.tools.get(kind)
        allow = sorted({int(j) for j in allow})
        if t.allow == allow and t.net is not None and t.me == me:
            continue
        t.allow, t.me = allow, me
        d = Path(net_dir) / kind if net_dir else Path(tempfile.mkdtemp(prefix=f"tfs_{kind}_net_"))
        t.export(d)
        t.load(d)
    cp = model.tools.get("msg_copy")             # (its net does not depend on the allowlist; its spec does)
    cp.allow, cp.me = sorted({int(j) for j in allow}), me
    ts = model.tools                             # the mask's classes depend on the allowlist (the readout's Mk)
    mk = model.tools.get("msg_mask")
    ts.Mk[mk.kind] = mk.classes()
    return model


def certify(lay, toks, log, keys=None):
    """Check a transcript's received pages against an agent's log: every <|msg_ans|> .. <|msg_done|> written in the
    conversation itself (not inside a copied page) is the quoted page of a logged reply whose page hash matches and,
    with keys, whose signature verifies. Returns {pages, certified, failures: [...]}."""
    recs = [json.loads(x) for x in Path(log).read_text().splitlines() if x.strip()] if not isinstance(log, list) \
        else log
    got = [r for r in recs if r["event"] == "received"]
    pages, i = [], 0
    toks = list(toks)
    while i < len(toks):
        if toks[i] == lay.ANS and i > 0 and toks[i - 1] == lay.END:
            j = i + 1
            while j < len(toks) and toks[j] != lay.DONE:
                j += 1
            pages.append(toks[i + 1:j])
            i = j
        i += 1
    out = {"pages": len(pages), "certified": 0, "failures": []}
    used = set()
    for n, pg in enumerate(pages):
        hit = None
        for k, r in enumerate(got):
            if k in used:
                continue
            if page_hash(r["page"]) != r["page_sha256"]:
                continue
            if lay.quote(r["page"]) == list(pg) and (keys is None or keys.verify(r["env"])):
                hit = k
                break
        if hit is None:
            out["failures"].append(n)
        else:
            used.add(hit)
            out["certified"] += 1
    return out


def for_chat(model, tok, me=None, allow=None, spool=None, keys=None, image=None, names=None, log=None,
             calls=8, tokens=512, accept=("ask", "get", "list")):
    """The chat backend's messaging runtime (tfs/chat.py): an Agent, or None. Off by default: without `spool`
    and `keys` the model's msg net is rebuilt with an empty allowlist, so every message is denied by the net and
    nothing is sent."""
    if model.tools.get("msg") is None:
        if spool:
            raise ValueError("--msg-spool: the model has no msg tool (tfs.merge --tools msg)")
        return None
    if not spool or not keys or me is None:
        enable(model, model.tools.get("msg").me, [])
        return None
    return Agent(model, int(me), [int(x) for x in (allow or [])], Spool(spool), Keyring.load(keys).only(int(me)), tok,
                 image=image, names=names, log=log, budget=(calls, tokens), accept=accept)


# ---- command line: one agent serving its inbox, or one question at it ----------------------------------------------

def _load(step):
    from tokenizers import Tokenizer

    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    return ToolModel(step), Tokenizer.from_file(str(tj))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keys", help="a keyring for agents 0..N-1")
    k.add_argument("out")
    k.add_argument("--agents", type=int, default=5)
    s = sub.add_parser("serve", help="serve one agent's inbox")
    s.add_argument("--model", required=True)
    s.add_argument("--agent", type=int, required=True)
    s.add_argument("--allow", default="")
    s.add_argument("--accept", default="ask,get,list,put")
    s.add_argument("--spool", required=True)
    s.add_argument("--keys", required=True)
    s.add_argument("--image", default=None)
    s.add_argument("--names", default="mom,dad,sam,alex,kim")
    s.add_argument("--log", default=None)
    s.add_argument("--serve-calls", type=int, default=64)
    s.add_argument("--serve-tokens", type=int, default=4096)
    s.add_argument("--idle", type=float, default=None, help="stop after this many idle seconds")
    a = ap.parse_args()
    if a.cmd == "keys":
        Keyring.create(a.out, range(a.agents))
        print(f"keys for {a.agents} agents in {a.out}")
        return
    m, tok = _load(a.model)
    allow = [int(x) for x in a.allow.split(",") if x != ""]
    ag = Agent(m, a.agent, allow, Spool(a.spool), Keyring.load(a.keys).only(a.agent), tok, image=a.image,
               names=a.names.split(","), accept=a.accept.split(","), serve=(a.serve_calls, a.serve_tokens),
               log=a.log)
    print(f"agent {a.agent} serving {a.spool} (allow {allow})", flush=True)
    ag.serve_forever(a.idle)


if __name__ == "__main__":
    main()
