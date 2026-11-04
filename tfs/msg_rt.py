"""The agent messaging protocol's runtime (docs/tfs_msg.md; the protocol as a standard: docs/ttl_spec.md, TTL 0.1): what
the weights cannot do. An agent is a merged model with the msg tool (tfs/msg.py, examples/wire/msg_net.tern), its own
files (a shared image, tfs/shared.py), its own allowlist (compiled into its net at start-up) and this runtime. After the
net has forced <|msg_ans|> for an allowed, well framed message, the runtime signs an envelope, hands it to the
transport, waits for the reply (serving its own inbox while it waits, so agents may message each other in a cycle),
checks the reply and pages it into the copy part's head; the net copies it, fully quoted, then <|msg_done|>.

    keys = create_keys("keys.json", agents=range(5))             # Ed25519: one key pair per agent (the default)
    a = Agent(model, me=2, allow=[3, 4], transport=Spool("spool/"), keys=keys.only(2), tok=tok, image="sam.tfs",
              names=["mom", "dad", "sam", "alex", "kim"], log="sam.jsonl")
    dec = model.decoder(); dec.msg = a.pager()                   # every allowed message on dec is delivered
    a.serve_forever()                                            # (another process) answer what arrives

The envelope (TTL 0.1, docs/ttl_spec.md §3): a JSON object, signed over "TTL-0.1 envelope\\n" + its RFC 8785 (JCS)
serialization without `sig`:

    {ttl: "0.1", id (128 random bits, hex), from, to (agent ids), kid, kind: ask | put | get | list | answer,
     depth, budget: {calls, tokens} (requests), body: [ids], text, vocab, ts, exp (ms since the epoch),
     put: path, put_text, path_text;  answer: reply_to, status: ok | fail, cut, used: {calls, tokens}, error (a code),
     found (get), items, items_text (list);  sig}

Two signature profiles (`create_keys(..., profile=)`, `--profile`):
- `ed25519` (the default): an agent id is "ed25519:" + its public key (base64url); `sig` is its Ed25519 signature
  (the `cryptography` package). Anyone holding the public keys can verify an envelope, so a log certifies to a third
  party (`certify(..., keys.public())`).
- `hmac-pair` (optional, one-machine deployments where the operator is the auditor): one HMAC-SHA256 key per pair of
  agents, agent ids "pair:J". Both ends of a pair hold its key, so either can forge the other's envelopes, and a log
  certifies only to someone trusted with the pair keys: no third-party certification in this profile.

Identity is the transport's (and the person's), not the weights': the net checks framing and the allowlist of agent
*indices*; the agent table (index -> agent id, `table`, by default the keyring's) says who an index is, and the person
running each agent decides which keys to pin.

What the runtime enforces, beside the net:
- sending: the agent is on the allowlist again and pinned, the depth below the limit again (the net forces <|msg_deep|>
  there and never <|msg_ans|>), the body is base-vocabulary text (no tool or chat-template token), the budget;
- the budget (`ask_rt.Budget`): a message takes one call, and the subtree's calls and generated tokens come back in the
  reply's `used` and are charged too, capped at what the envelope offered (an over-report is logged); the envelope
  carries what is left, and the receiver runs under the smaller of that and its own serving budget (`serve`);
- receiving (in this order): the fields' types, the signature (an envelope that does not verify gets no reply at
  all: nothing is signed for a forger), then signed refusals for: the addressee and version, `ts` / `exp` (the
  freshness window), a replayed id (a persistent seen-set, `seen=`, kept until each id's `exp` + skew: a restart does
  not reopen it; an id is recorded only once its envelope verified), the sender on this agent's accept list, the kind
  accepted, the depth 1..max_depth (it becomes the received conversation's <|msg_ctx{depth}|> token, which this
  agent's net reads), the serving budget;
- replies: the first reply that verifies, from the addressee, to this agent, with this `reply_to`, is the one; every
  other reply is logged and ignored (a forged reply cannot make a message fail); replies to messages no longer awaited
  are moved out of the inbox (`expired`);
- the page (`derive_page`, a function of the request's kind, the signed reply and this agent's block and vocabulary):
  <|msg_ack|> + the reply's content (`Layout.content`: the peer's header tokens quoted) [+ <|msg_cut|>], a get's
  <|msg_ack|> <|msg_none|> from `found`, a list's paths joined by <|msg_sep|> from `items`, or <|msg_fail|> REASON
  (layout 2: the reason token of the error code, tfs/msg.py REASON_OF); the net quotes every other tool token in it;
- puts go into this agent's shared image as "SENDER 's PATH" (namespaced by the authenticated sender: a peer cannot
  overwrite this agent's own files), merged with concurrent saves (tfs/shared.py), only base-vocabulary ids.

Everything is logged (JSONL, one JCS object per line, `log`): a `start` record (the agent table, the block id), then the
envelope as signed with its SHA-256, and for a received reply the page as paged in and its SHA-256 (3-byte ids,
ask_rt.page_hash); each line has `seq` and `prev` (the SHA-256 of the line before: a hash chain). `certify` checks a
transcript against such a log (docs/ttl_spec.md §6.2): each copied page is the page recomputed from a logged reply
that verifies, to a logged message this agent signed with exactly the transcript's TO, KIND and BODY, and the chain is
intact.

Python here is glue: files, signatures (the `cryptography` package for Ed25519; never hand-rolled), the reference
decoder (tfs/model.py) and the sampler; the decisions are the net's.
"""

import argparse
import base64
import hashlib
import hmac
import itertools
import json
import os
import secrets
import tempfile
import time
import unicodedata
from pathlib import Path

from . import ask_rt as AR
from . import disk as DK
from . import msg as M

TTL = "0.1"
PROTO = TTL                     # (the wire version; "tern-msg/1" before TTL 0.1)
ENV_PREFIX = b"TTL-0.1 envelope\n"
CARD_PREFIX = b"TTL-0.1 card\n"
SKEW_MS = 60_000                # clock skew a receiver tolerates for `ts`
LIFETIME_MS = 120_000           # an envelope's default lifetime (exp - ts), and a receiver's maximum
FS_PATH = 8                     # the filesystem's path limit (tfs/ref.py NS): a put's "SENDER 's PATH" must fit
Budget = AR.Budget
page_hash = AR.page_hash
canon = M.canonical


def now_ms():
    return time.time_ns() // 1_000_000


def env_hash(env):
    """SHA-256 of the envelope's JCS serialization, sig included (the log's env_sha256)."""
    return hashlib.sha256(canon(env)).hexdigest()


def signing_input(env):
    return ENV_PREFIX + canon({k: v for k, v in env.items() if k != "sig"})


def b64u(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def unb64u(s):
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def vocab_id(tok, v0=None):
    """A tokenizer's identity (docs/ttl_spec.md §2.12): the first 16 bytes of SHA-256 over JCS of {"v0", "vocab":
    [[piece, id], ...]} for the ids below V0 (the base vocabulary only: adding a tool block does not change it), as hex.
    Two agents with one vocab_id pass ids; otherwise text."""
    if tok is None:
        return None
    voc = tok.get_vocab()
    v0 = len(voc) if v0 is None else int(v0)
    pieces = sorted(([p, int(i)] for p, i in voc.items() if int(i) < v0), key=lambda x: x[1])
    return hashlib.sha256(canon({"v0": v0, "vocab": pieces})).hexdigest()[:32]


def spool_name(agent_id):
    """A spool directory name for an agent id ("pair:J" -> J; otherwise 16 hex of its SHA-256)."""
    if isinstance(agent_id, str) and agent_id.startswith("pair:"):
        return agent_id[5:]
    return hashlib.sha256(str(agent_id).encode()).hexdigest()[:16]


# ---- keys: the two signature profiles ----------------------------------------------------------------------------

class Ed25519Keys:
    """Ed25519 keys (docs/ttl_spec.md §3.3, the `ed25519` profile): {index: (public key, private key or None)}. An
    agent id is "ed25519:" + base64url(public key); the identity key signs its envelopes (kid "k1") and its card.
    `only(me)` keeps one private key (what one agent's runtime holds), `public()` none (a verifier's)."""
    profile = "ed25519"

    def __init__(self, keys):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
        self.pub, self.sk = {}, {}
        for j, k in keys.items():
            j = int(j)
            self.pub[j] = Ed25519PublicKey.from_public_bytes(unb64u(k["pub"]))
            if k.get("sk"):
                self.sk[j] = Ed25519PrivateKey.from_private_bytes(unb64u(k["sk"]))
        self._raw = {int(j): dict(k) for j, k in keys.items()}
        self.id_of = {j: "ed25519:" + k["pub"] for j, k in self._raw.items()}
        self.index_of = {a: j for j, a in self.id_of.items()}

    @classmethod
    def generate(cls, agents):
        from cryptography.hazmat.primitives import serialization as S
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        out = {}
        for j in agents:
            sk = Ed25519PrivateKey.generate()
            out[int(j)] = {"pub": b64u(sk.public_key().public_bytes(S.Encoding.Raw, S.PublicFormat.Raw)),
                           "sk": b64u(sk.private_bytes(S.Encoding.Raw, S.PrivateFormat.Raw, S.NoEncryption()))}
        return cls(out)

    def data(self):
        return {"profile": self.profile, "agents": {str(j): k for j, k in sorted(self._raw.items())}}

    def ids(self):
        return dict(self.id_of)

    def knows(self, agent_id):
        return agent_id in self.index_of

    def only(self, me):
        return Ed25519Keys({j: (k if j == int(me) else {"pub": k["pub"]}) for j, k in self._raw.items()})

    def public(self):
        return Ed25519Keys({j: {"pub": k["pub"]} for j, k in self._raw.items()})

    def sign(self, env):
        j = self.index_of.get(env.get("from"))
        if j is None or j not in self.sk:
            raise KeyError(f"no private key for {env.get('from')}")
        env = {**env, "kid": "k1"}
        env.pop("sig", None)
        return {**env, "sig": b64u(self.sk[j].sign(signing_input(env)))}

    def verify(self, env):
        from cryptography.exceptions import InvalidSignature
        j = self.index_of.get(env.get("from")) if isinstance(env, dict) else None
        if j is None or env.get("kid") != "k1" or not isinstance(env.get("sig"), str):
            return False
        try:
            self.pub[j].verify(unb64u(env["sig"]), signing_input(env))
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False

    # ---- cards (docs/ttl_spec.md §4.1; a minimal card: no rotation or revocation yet)
    def card(self, j, name, block_id, vocab, kinds, endpoints, limits=None, budgets=None, lifetime_ms=30 * 86400000):
        t = now_ms()
        pub = self._raw[int(j)]["pub"]
        c = {"ttl_card": TTL, "agent_id": self.id_of[int(j)], "name": name, "card_version": 1, "issued": t,
             "expires": t + lifetime_ms, "refresh_ms": 86400000, "versions": [TTL],
             "keys": [{"kid": "k1", "alg": "Ed25519", "pub": pub}], "revoked": [], "sig_profiles": ["ed25519"],
             "block": {"block_id": block_id, "enforcement": "weights"}, "vocab_id": vocab, "kinds": sorted(kinds),
             "limits": limits or {"qmax": M.QMAX, "pmax": M.PMAX, "pagemax": M.PAGEMAX,
                                  "max_lifetime_ms": LIFETIME_MS},
             "budgets": budgets or {}, "accept_from": "allowlist", "endpoints": endpoints}
        return {**c, "sig": b64u(self.sk[int(j)].sign(CARD_PREFIX + canon(c)))}


def verify_card(card, pinned=None, now=None):
    """A card's signature under its own agent_id, its validity window, and (with `pinned`) that its agent_id is one a
    person pinned. Returns None if valid, else the reason."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    now = now_ms() if now is None else now
    aid = card.get("agent_id", "")
    if not aid.startswith("ed25519:"):
        return "not an ed25519 agent id"
    if pinned is not None and aid not in pinned:
        return "not pinned"
    try:
        Ed25519PublicKey.from_public_bytes(unb64u(aid[8:])).verify(
            unb64u(card["sig"]), CARD_PREFIX + canon({k: v for k, v in card.items() if k != "sig"}))
    except (InvalidSignature, ValueError, KeyError, TypeError):
        return "bad signature"
    if not card.get("issued", now + 1) <= now < card.get("expires", 0):
        return "expired"
    return None


class HmacKeys:
    """The optional `hmac-pair` profile: HMAC-SHA256 keys per pair of agents ({"a-b": hex}, a < b), agent ids "pair:J".
    Every agent's runtime holds the keys of its own pairs (`only`). A log signed this way certifies only to someone
    holding the pair keys (either end of a pair can forge the other's envelopes), so `public()` verifies nothing."""
    profile = "hmac-pair"

    def __init__(self, keys, agents=None):
        self.keys = {k: bytes.fromhex(v) for k, v in keys.items()}
        if agents is None:
            agents = sorted({int(x) for k in keys for x in k.split("-")})
        self.agents = sorted(int(j) for j in agents)
        self.id_of = {j: f"pair:{j}" for j in self.agents}
        self.index_of = {a: j for j, a in self.id_of.items()}

    @staticmethod
    def pair(a, b):
        a, b = sorted((int(a), int(b)))
        return f"{a}-{b}"

    @classmethod
    def generate(cls, agents):
        agents = sorted(int(j) for j in agents)
        return cls({cls.pair(a, b): secrets.token_hex(32) for a, b in itertools.combinations(agents, 2)}, agents)

    @classmethod
    def create(cls, path, agents):              # (the old Keyring API)
        k = cls.generate(agents)
        save_keys(path, k)
        return k

    @classmethod
    def load(cls, path):
        return load_keys(path)

    def data(self):
        return {"profile": self.profile, "agents": self.agents, "pairs": {k: v.hex() for k, v in self.keys.items()}}

    def ids(self):
        return dict(self.id_of)

    def knows(self, agent_id):
        return agent_id in self.index_of

    def only(self, me):
        return HmacKeys({k: v.hex() for k, v in self.keys.items() if str(int(me)) in k.split("-")}, self.agents)

    def public(self):
        return HmacKeys({}, self.agents)

    def _mac(self, env):
        a, b = self.index_of.get(env.get("from")), self.index_of.get(env.get("to"))
        k = None if a is None or b is None else self.keys.get(self.pair(a, b))
        return None if k is None else hmac.new(k, signing_input(env), hashlib.sha256).hexdigest()

    def sign(self, env):
        env = {**env, "kid": "pair"}
        env.pop("sig", None)
        m = self._mac(env)
        if m is None:
            raise KeyError(f"no key for agents {env.get('from')} and {env.get('to')}")
        return {**env, "sig": m}

    def verify(self, env):
        if not isinstance(env, dict) or env.get("kid") != "pair" or not isinstance(env.get("sig"), str):
            return False
        m = self._mac(env)
        return m is not None and hmac.compare_digest(m, env["sig"])


Keyring = HmacKeys                  # (the name before the Ed25519 profile)
PROFILES = {"ed25519": Ed25519Keys, "hmac-pair": HmacKeys}


def create_keys(path, agents, profile="ed25519"):
    k = PROFILES[profile].generate(agents)
    save_keys(path, k)
    return k


def save_keys(path, keys):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(keys.data(), indent=1))
    os.chmod(path, 0o600)


def load_keys(path):
    d = json.loads(Path(path).read_text())
    if d.get("profile") == "ed25519":
        return Ed25519Keys(d["agents"])
    if d.get("profile") == "hmac-pair":
        return HmacKeys(d["pairs"], d.get("agents"))
    return HmacKeys(d)                          # a keyring written before profiles: {"a-b": hex}


# ---- envelopes ----------------------------------------------------------------------------------------------------

def envelope(src, dst, kind, body=(), depth=None, budget=None, text=None, vocab=None, lifetime_ms=LIFETIME_MS,
             **extra):
    """An unsigned TTL 0.1 envelope from agent id `src` to `dst` (requests carry depth and budget)."""
    ts = now_ms()
    env = {"ttl": TTL, "id": secrets.token_hex(16), "from": src, "to": dst, "kind": kind,
           "body": [int(t) for t in body], "text": text, "vocab": vocab, "ts": ts, "exp": ts + int(lifetime_ms)}
    if depth is not None:
        env["depth"] = int(depth)
    if budget is not None:
        env["budget"] = {"calls": int(budget["calls"]), "tokens": int(budget["tokens"])}
    env.update(extra)
    return env


_IDS = lambda x: isinstance(x, list) and all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < 2 ** 24
                                             for t in x)
_INT = lambda x: isinstance(x, int) and not isinstance(x, bool)
_STR = lambda x: isinstance(x, str)
_OSTR = lambda x: x is None or isinstance(x, str)
_USE = lambda x: isinstance(x, dict) and set(x) == {"calls", "tokens"} and all(_INT(v) and v >= 0 for v in x.values())
FIELDS = {"ttl": _STR, "id": lambda x: isinstance(x, str) and len(x) == 32 and all(c in "0123456789abcdef" for c in x),
          "from": _STR, "to": _STR, "kid": _STR, "kind": _STR, "body": _IDS, "text": _OSTR, "vocab": _OSTR,
          "ts": _INT, "exp": _INT, "sig": _STR}
REQ = {"depth": lambda x: _INT(x) and 1 <= x <= 8, "budget": _USE}
PUT = {"path": _IDS, "put_text": _IDS, "path_text": _OSTR}
ANSWER = {"reply_to": FIELDS["id"], "status": lambda x: x in ("ok", "fail"), "cut": lambda x: isinstance(x, bool),
          "used": _USE}
ANSWER_OPT = {"error": _OSTR, "found": lambda x: isinstance(x, bool),
              "items": lambda x: isinstance(x, list) and all(_IDS(i) for i in x),
              "items_text": lambda x: isinstance(x, list) and all(_STR(i) for i in x)}


def check_fields(env):
    """None if the envelope has exactly the fields its kind needs, of the right types (unknown fields only inside
    `ext`); else "bad_body" (docs/ttl_spec.md §3.2)."""
    if not isinstance(env, dict):
        return "bad_body"
    kind = env.get("kind")
    need = dict(FIELDS)
    opt = {"ext": lambda x: isinstance(x, dict)}
    if kind in ("ask", "get", "list", "put"):
        need.update(REQ)
        if kind == "put":
            need.update(PUT)
    elif kind == "answer":
        need.update(ANSWER)
        opt.update(ANSWER_OPT)
    else:
        return "bad_body"
    if not set(need) <= set(env) or not set(env) <= set(need) | set(opt):
        return "bad_body"
    if not all(f(env[k]) for k, f in need.items()) or not all(f(env[k]) for k, f in opt.items() if k in env):
        return "bad_body"
    return None


def derive_page(lay, kind, reply, ids):
    """The page of a reply (docs/ttl_spec.md §2.6): a deterministic function of the request's kind, the signed reply,
    and the receiver's block (`lay`) and vocabulary (`ids(reply, ids_field, text_field)` -> this agent's ids for that
    field: the ids themselves with the same vocab_id, the text re-encoded otherwise). `certify` recomputes it."""
    if reply.get("status") != "ok":
        return lay.fail(reply.get("error"))
    if kind == "get":
        page = [lay.ACK, *lay.content(ids(reply, "body", "text"))] if reply.get("found") else [lay.ACK, lay.NONE]
    elif kind == "list":
        page = [lay.ACK]
        items = reply.get("items") or []
        texts = reply.get("items_text") or [None] * len(items)
        for i, (it, tx) in enumerate(zip(items, texts)):
            page += ([lay.SEP] if i else []) + lay.content(ids({"body": it, "text": tx, "vocab": reply.get("vocab")},
                                                               "body", "text"))
    elif kind == "put":
        page = [lay.ACK]
    else:
        page = [lay.ACK, *lay.content(ids(reply, "body", "text"))] + ([lay.CUT] if reply.get("cut") else [])
    if len(page) > M.PAGEMAX:                       # truncated: the model is told (<|msg_cut|> last)
        page = page[:M.PAGEMAX - 1] + [lay.CUT]
    return page


def field_ids(vocab, tok):
    """The `ids` function of derive_page for an agent with vocab_id `vocab` and tokenizer `tok`."""
    def ids(env, key, tkey):
        if env.get("vocab") == vocab or tok is None or env.get(tkey) is None:
            return [int(t) for t in env.get(key) or []]
        return tok.encode(env[tkey], add_special_tokens=False).ids
    return ids


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Spool:
    """The transport: a shared directory, ROOT/<name>/in/*.json (one file per envelope, written atomically), read in
    arrival order and moved to ROOT/<name>/done/ (kept: the transport's own record); ROOT/cards/<name>.json the
    agents' cards. <name> = spool_name(agent id). A dumb pipe: it neither reads nor signs anything; several processes
    on one machine share it."""

    def __init__(self, root):
        self.root = Path(root)

    def send(self, env):
        _write_atomic(self.root / spool_name(env.get("to")) / "in" / f"{time.time_ns():020d}-{env.get('id')}.json",
                      json.dumps(env))

    def take(self, agent, pred=lambda e: True):
        """The first envelope in `agent`'s inbox for which pred holds (taken out of the inbox), else None."""
        d = self.root / spool_name(agent) / "in"
        if not d.is_dir():
            return None
        for p in sorted(d.glob("*.json")):
            try:
                env = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if pred(env):
                done = self.root / spool_name(agent) / "done"
                done.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(p, done / p.name)
                except FileNotFoundError:     # another process of the same agent took it
                    continue
                return env
        return None

    def publish_card(self, card):
        _write_atomic(self.root / "cards" / f"{spool_name(card['agent_id'])}.json", json.dumps(card))

    def card(self, agent):
        p = self.root / "cards" / f"{spool_name(agent)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def pump(self):
        return False


class Local:
    """An in-process transport for several agents in one process (the scoring runs): the same envelopes, signatures
    and checks, but `pump` runs the other agents' inboxes inside the waiting agent's loop."""

    def __init__(self):
        self.q = {}
        self.agents = {}
        self.cards = {}

    def send(self, env):
        self.q.setdefault(env.get("to"), []).append(json.loads(json.dumps(env)))

    def take(self, agent, pred=lambda e: True):
        q = self.q.get(agent, [])
        for i, e in enumerate(q):
            if pred(e):
                return q.pop(i)
        return None

    def publish_card(self, card):
        self.cards[card["agent_id"]] = card

    def card(self, agent):
        return self.cards.get(agent)

    def pump(self):
        did = False
        for a in list(self.agents.values()):
            did = a.serve_once() or did
        return did


class SeenSet:
    """The replay window (docs/ttl_spec.md §3.4): ids of accepted envelopes with their `exp`, kept until exp + skew,
    persistent in a JSONL file (`path`; in memory without one), so a restart does not reopen the window."""

    def __init__(self, path=None, skew=SKEW_MS):
        self.path, self.skew = (Path(path) if path else None), skew
        self.ids = {}
        if self.path is not None and self.path.exists():
            for x in self.path.read_text().splitlines():
                try:
                    r = json.loads(x)
                    self.ids[r["id"]] = int(r["exp"])
                except (ValueError, KeyError, TypeError):
                    continue
        self.prune()

    def __contains__(self, mid):
        return mid in self.ids

    def add(self, mid, exp):
        self.ids[mid] = int(exp)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps({"id": mid, "exp": int(exp)}) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def prune(self, now=None):
        now = now_ms() if now is None else now
        old = [k for k, e in self.ids.items() if e + self.skew < now]
        for k in old:
            del self.ids[k]
        if old and self.path is not None:
            _write_atomic(self.path, "".join(json.dumps({"id": k, "exp": e}) + "\n" for k, e in self.ids.items()))

    def clear(self):
        self.ids.clear()
        if self.path is not None and self.path.exists():
            self.path.unlink()


def _loggable(env):
    """An envelope as a log record holds it (canonical JSON; a received file that is not becomes its hash)."""
    try:
        canon(env)
        return env
    except (TypeError, ValueError):
        return {"unparsable_sha256": hashlib.sha256(json.dumps(env, sort_keys=True, default=str).encode()).hexdigest()}


class Agent:
    """One agent's runtime (see the module). model: a tfs/model.py ToolModel with the msg tool, its net rebuilt here
    for `allow`; keys: this agent's keyring (`keys.only(me)`: its own private key, its peers' public keys; or the pair
    keys of the hmac-pair profile); table: index -> agent id (default the keyring's: the person's pinned peers);
    image: this agent's shared image (TFS1; its files mounted in every received conversation, puts committed to it);
    names: the agents' names as words, by index (puts' namespaces); accept: the kinds it serves; accept_from: the
    indices it serves (default: its allowlist); budget: a user conversation's (calls, tokens); serve: the serving
    budget over the process's life; max_depth: the deepest envelope it serves (default D); seen: the replay set's file
    (default next to the log); sample(logits, ctr, row) -> token (None: greedy)."""

    def __init__(self, model, me, allow, transport, keys, tok=None, image=None, names=None,
                 accept=("ask", "get", "list", "put"), accept_from=None, budget=(8, 512), serve=(64, 4096),
                 max_answer=128, timeout=120.0, log=None, sample=None, net_dir=None, tmpl=None, table=None,
                 max_depth=None, seen=None, lifetime_ms=LIFETIME_MS):
        self.m, self.me = model, int(me)
        self.tool = model.tools.get("msg")
        if self.tool is None:
            raise ValueError("the model has no msg tool (tfs.merge --tools msg)")
        self.lay = self.tool.lay
        self.allow = sorted({int(j) for j in allow})
        enable(model, self.me, self.allow, net_dir)
        self.tr, self.keys, self.tok = transport, keys, tok
        self.table = {int(j): a for j, a in (table if table is not None else keys.ids()).items()}
        self.index_of = {a: j for j, a in self.table.items()}
        self.id = self.table[self.me]
        if isinstance(transport, Local):
            transport.agents[self.id] = self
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
        self.max_depth = self.lay.D if max_depth is None else int(max_depth)
        self.lifetime_ms = int(lifetime_ms)
        self.log = Path(log) if log else None
        self.sample = sample
        self.tmpl = tmpl or AR.chat_ids(tok)
        self.vocab = vocab_id(tok, self.lay.v0)
        self.ids = field_ids(self.vocab, tok)
        if seen is None and self.log is not None:
            seen = self.log.with_name(self.log.name + ".seen")
        self.seen = SeenSet(seen)
        self.outstanding = set()
        self.records = []
        self.n = 0
        self._seq, self._prev = 0, "0" * 64
        if self.log is not None and self.log.exists():           # appending after a restart: continue the chain
            lines = [x for x in self.log.read_bytes().split(b"\n") if x.strip()]
            if lines:
                self._seq, self._prev = len(lines), hashlib.sha256(lines[-1]).hexdigest()
        self._log("start", None, table={str(j): a for j, a in sorted(self.table.items())},
                  block_id=self.lay.block_id(), layout=self.lay.layout, profile=keys.profile, vocab=self.vocab)
        if keys.profile == "ed25519" and hasattr(transport, "publish_card") and self.me in getattr(keys, "sk", {}):
            transport.publish_card(keys.card(self.me, (self.names or {}).get(self.me) if isinstance(self.names, dict)
                                             else (self.names[self.me] if self.names and self.me < len(self.names)
                                                   else str(self.me)),
                                             self.lay.block_id(), self.vocab, self.accept,
                                             [{"binding": type(transport).__name__.lower(),
                                               "name": spool_name(self.id)}]))

    # ---- the log: one JCS object per line, a hash chain
    def _log(self, event, env, **extra):
        rec = {"seq": self._seq, "prev": self._prev, "event": event, "agent": self.id, "time": now_ms(), **extra}
        if env is not None:
            env = _loggable(env)
            rec["env"], rec["env_sha256"] = env, env_hash(env)
        line = canon(rec)
        self._seq, self._prev = self._seq + 1, hashlib.sha256(line).hexdigest()
        self.records.append(rec)
        if self.log is not None:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log, "ab") as f:
                f.write(line + b"\n")
        return rec

    def pager(self, depth=0, budget=None, known=None):
        return Pager(self.m.tools, self, depth, Budget(*self.budget) if budget is None else budget, known)

    def reset_seen(self):
        self.seen.clear()

    # ---- checks on token content
    def _base(self, ids):
        chat = {v for v in self.tmpl.values() if v is not None}
        return all(0 <= int(t) < self.lay.v0 and int(t) not in chat for t in ids)

    def _text(self, ids):
        if self.tok is None:
            return None
        return unicodedata.normalize("NFC", self.tok.decode([int(t) for t in ids], skip_special_tokens=True))

    # ---- sending (called by the Pager)
    def send(self, to, kind, body, depth, budget):
        """(page ids, record) for a message to agent index `to` that will run at depth `depth`. Never raises."""
        lay = self.lay
        rec = {"to": to, "kind": kind, "body": list(body), "depth": depth}

        def fail(code):
            page = lay.fail(code)
            self._log("failed", None, to=int(to), kind=kind, error=code, page=page, page_sha256=page_hash(page))
            return page, {**rec, "error": code, "page": page, "sha256": page_hash(page)}
        peer = self.table.get(to)
        if to not in self.allow or to == self.me or peer is None or not self.keys.knows(peer):
            return fail("peer_unknown")
        if not 1 <= depth <= lay.D:
            return fail("depth_exceeded")
        if kind == "put":
            path, text = M.split_put(lay, body)
            if not (self._base(path) and self._base(text)):
                return fail("bad_body")
            if not 1 <= len(path) <= lay.put_pmax or len(text) > M.QMAX:
                return fail("limits")
            fields = {"body": [], "text": self._text(text), "path": path, "put_text": text,
                      "path_text": self._text(path)}
        else:
            if not self._base(body):
                return fail("bad_body")
            fields = {"body": list(body), "text": self._text(body)}
        if not budget.take_call():
            return fail("budget_exhausted")
        offered = {"calls": budget.calls, "tokens": budget.tokens}
        env = envelope(self.id, peer, kind, depth=depth, budget=offered, vocab=self.vocab,
                       lifetime_ms=min(self.lifetime_ms, int(self.timeout * 1000)), **fields)
        env = self.keys.sign(env)
        self.tr.send(env)
        self._log("sent", env)
        reply, bad = self.wait(env)
        if reply is None:
            return fail("bad_reply" if bad else "timeout")
        used = reply.get("used") or {}
        charged = {k: min(int(used.get(k, 0)), offered[k]) for k in ("calls", "tokens")}   # capped at the offer
        for _ in range(min(charged["calls"], budget.calls)):     # the subtree's calls and tokens, charged
            budget.take_call()
        for _ in range(min(charged["tokens"], budget.tokens)):
            budget.take_token()
        page = derive_page(lay, kind, reply, self.ids)
        extra = {"used_claimed": used, "overreport": True} if charged != used else {}
        self._log("received", reply, page=page, page_sha256=page_hash(page), **extra)
        return page, {**rec, "id": env["id"], "status": reply.get("status"), "error": reply.get("error"),
                      "page": page, "tokens": len(page), "sha256": page_hash(page), "used": charged}

    def _bad_reply(self, r, env):
        """None if r is the reply to env (verified, from its addressee to this agent, fresh), else why not."""
        if not self.keys.verify(r):
            return "bad_signature"
        if check_fields(r) is not None:
            return "bad_body"
        if r["kind"] != "answer" or r["from"] != env["to"] or r["to"] != self.id or r["reply_to"] != env["id"]:
            return "bad_reply"
        t = now_ms()
        if r["exp"] < t or r["ts"] > t + SKEW_MS:
            return "stale"
        return None

    def wait(self, env):
        """(the first verified reply to env or None, the number of other replies to it seen), serving this agent's
        inbox meanwhile (a peer may message it while it waits). Until env's `exp` or the timeout."""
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
                    self._log("rejected", r, error=why)       # ignored: a forged reply cannot fail the message
                    continue
                if self.serve_once():
                    continue
                if not self.tr.pump():
                    time.sleep(0.01)
        finally:
            self.outstanding.discard(mid)
        return None, bad

    # ---- receiving
    def serve_once(self):
        stray = self.tr.take(self.id, lambda e: isinstance(e, dict) and e.get("kind") == "answer" and
                             e.get("reply_to") not in self.outstanding)
        if stray is not None:              # a reply to a message no longer awaited (timed out, or a duplicate)
            self._log("expired", stray)
            return True
        env = self.tr.take(self.id, lambda e: not isinstance(e, dict) or e.get("kind") != "answer")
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

    def refusal(self, env):
        """The error code a verified envelope is refused with, or None (the checks after the signature)."""
        lay = self.lay
        t = now_ms()
        if check_fields(env) is not None:
            return "bad_body"
        if env["ttl"] != TTL:
            return "version_unsupported"
        if env["to"] != self.id:
            return "not_addressed"
        if env["exp"] < t or env["ts"] > t + SKEW_MS or env["exp"] - env["ts"] > LIFETIME_MS:
            return "stale"
        if env["id"] in self.seen:
            return "replayed"
        self.seen.add(env["id"], env["exp"])         # recorded only once verified, fresh and addressed here
        if self.index_of.get(env["from"]) not in self.accept_from:
            return "sender_not_accepted"
        if env["kind"] not in self.accept:
            return "kind_not_accepted"
        if not 1 <= env["depth"] <= min(self.max_depth, lay.D):
            return "depth_exceeded"
        if not self.serving.take_call():
            return "serving_budget_exhausted"
        return None

    def handle(self, env):
        """Answer one received message: a signed reply (status ok or fail) if it verifies; None (no reply, nothing
        signed: docs/ttl_spec.md §7.4) for an envelope that does not."""
        if not isinstance(env, dict) or not self.keys.verify(env):
            self._log("rejected", env if isinstance(env, dict) else {"unparsable": True}, error="bad_signature")
            return None
        why = self.refusal(env)
        self._log("delivered", env, accepted=why is None, error=why)
        out, cut, used, fields = [], False, {"calls": 0, "tokens": 0}, {}
        if why is None:
            try:
                out, cut, used, fields, why = self._serve(env)
            except Exception as e:  # noqa: BLE001 - a failure is a fail reply, never a crash of the agent
                why = "internal"
                self._log("error", None, error=f"{type(e).__name__}: {e}"[:400])
        ok = why is None
        extra = {"error": why} if not ok else fields
        try:
            reply = self.keys.sign(envelope(self.id, env["from"], "answer", out if ok else [], text=self._text(out)
                                            if ok else None, vocab=self.vocab, reply_to=env["id"],
                                            status="ok" if ok else "fail", cut=bool(cut and ok),
                                            used={"calls": int(used.get("calls", 0)),
                                                  "tokens": int(used.get("tokens", 0))}, **extra))
        except KeyError:                       # no key for the pair: nobody to answer authentically
            return None
        self.tr.send(reply)
        self._log("replied", reply)
        return reply

    def _serve(self, env):
        """(reply ids, cut, used, structured fields, error code)."""
        lay, kind = self.lay, env["kind"]
        files = self._files()
        if kind == "ask":
            body = self.ids(env, "body", "text")
            if not 1 <= len(body) <= M.QMAX or not self._base(body):
                return [], False, {}, {}, "bad_body"
            out, cut, used = self._answer(env, body)
            return out, cut, used, {}, None
        if kind == "get":
            path = self.ids(env, "body", "text")
            text = {tuple(p): t for p, t in files}.get(tuple(path))
            return (list(text) if text is not None else []), False, {}, {"found": text is not None}, None
        if kind == "list":
            items = [list(p) for p, _ in files]
            return [], False, {}, {"items": items, "items_text": [self._text(p) or "" for p in items]
                                   if self.tok is not None else []}, None
        path, text = self.ids(env, "path", "path_text"), self.ids(env, "put_text", "text")
        sender = self.index_of.get(env["from"])
        if self.image is None or self.names is None or self.tok is None:
            return [], False, {}, {}, "not_found_store"
        if not (self._base(path) and self._base(text)) or not path:
            return [], False, {}, {}, "bad_body"
        if sender is None or sender >= len(self.names):
            return [], False, {}, {}, "sender_not_accepted"
        name = self.tok.encode(" " + self.names[sender], add_special_tokens=False).ids
        key = [*name, *path]                        # "SENDER 's PATH" is the filesystem's path SENDER PATH (tfs/sft.py)
        if len(key) > FS_PATH or len(text) > 510:
            return [], False, {}, {}, "limits"
        new = [(p, t) for p, t in files if list(p) != key] + [(key, list(text))]
        self.image.commit(self.image.read(), lay.v0, new)
        return [], False, {}, {}, None

    def _files(self):
        if self.image is None:
            return []
        from . import shared as SH
        return [(list(p), list(t)) for p, t in SH.decode(self.image.read())[1]]

    def _answer(self, env, body):
        """Run this agent's model on a received question: a fresh conversation at the envelope's depth, its files
        mounted (a pinned snapshot), its own messages under the smaller budget. (reply ids, cut, used)."""
        lay, tm = self.lay, self.tmpl
        depth, src = int(env["depth"]), self.index_of.get(env["from"])     # (no FROM token for an unknown index)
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
        return out, cut, used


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
            page = lay.fail("internal")
            rec = {"error": "internal", "page": page}       # (malformed: unreachable through the net)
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


# ---- certification (docs/ttl_spec.md §6) -------------------------------------------------------------------------

def read_log(log):
    if isinstance(log, list):
        return log
    return [json.loads(x) for x in Path(log).read_text().splitlines() if x.strip()]


def check_chain(recs):
    """None if the records form an intact hash chain (seq 0, 1, ... from the first record's; each prev the SHA-256 of
    the line before, as JCS), else the index of the first break."""
    for i, r in enumerate(recs):
        if not isinstance(r, dict) or "seq" not in r or "prev" not in r:
            return i
        if i and (r["seq"] != recs[i - 1]["seq"] + 1 or r["prev"] != hashlib.sha256(canon(recs[i - 1])).hexdigest()):
            return i
        if i == 0 and r["seq"] == 0 and r["prev"] != "0" * 64:
            return 0
    return None


def rechain(recs):
    """The records with seq / prev recomputed (what someone who writes a log can always do: the chain alone proves
    only that nothing was removed or changed after a head that was anchored elsewhere)."""
    out, prev = [], "0" * 64
    for i, r in enumerate(recs):
        r = {**r, "seq": i, "prev": prev}
        prev = hashlib.sha256(canon(r)).hexdigest()
        out.append(r)
    return out


def transcript_pages(lay, toks):
    """[(position of <|msg_ans|>, the copied page)] of every <|msg_ans|> right after a <|msg_end|> (outside pages)."""
    pages, i = [], 0
    toks = list(toks)
    while i < len(toks):
        if toks[i] == lay.ANS and i > 0 and toks[i - 1] == lay.END:
            j = i + 1
            while j < len(toks) and toks[j] != lay.DONE:
                j += 1
            pages.append((i, toks[i + 1:j]))
            i = j
        i += 1
    return pages


def certify(lay, toks, log, keys=None, tok=None, anchor=None):
    """Check a transcript's received pages against an agent's log (docs/ttl_spec.md §6.2). For every page (an
    <|msg_ans|> right after a <|msg_end|>, outside any copied page, up to the next <|msg_done|>), a `received` record,
    used for no other page, such that
      1. its page hashes to its page_sha256 and quote(page) is the transcript's page;
      2. its reply envelope verifies under `keys` (Ed25519: public keys suffice; hmac-pair: the pair keys);
      3. the page is derive_page(the sent kind, the reply, this block, this vocabulary) recomputed;
      4. a `sent` record, signed by this agent, has id = the reply's reply_to, and its TO (through the start record's
         agent table), KIND and BODY are the message just before the <|msg_ans|>; the reply is from its addressee;
      5. the log's hash chain is intact (and with `anchor`, a (seq, line hash) published elsewhere, the chain
         reaches it).
    keys=None skips the signature checks (2 and 4's). Returns {pages, certified, failures: [[page, reason]], chain}."""
    recs = read_log(log)
    brk = check_chain(recs)
    if anchor is not None and brk is None:
        seq, h = anchor
        hit = [r for r in recs if r.get("seq") == seq]
        if not hit or hashlib.sha256(canon(hit[0])).hexdigest() != h:
            brk = len(recs)
    start = next((r for r in recs if r.get("event") == "start"), None)
    me = start["agent"] if start else None
    table = {a: int(j) for j, a in (start or {}).get("table", {}).items()}
    ids = field_ids((start or {}).get("vocab"), tok)
    sent = {r["env"]["id"]: r for r in recs if r.get("event") == "sent" and isinstance(r.get("env"), dict)}
    got = [r for r in recs if r.get("event") == "received"]
    failed = [r for r in recs if r.get("event") == "failed"]
    pages = transcript_pages(lay, toks)
    out = {"pages": len(pages), "certified": 0, "failures": [], "chain": "intact" if brk is None else f"broken at {brk}"}
    used = set()
    for n, (pos, pg) in enumerate(pages):
        f = M.call_fields(lay, list(toks[:pos]))
        best, hit = "no received record with this page", None
        for k, r in enumerate(got):
            if k in used:
                continue
            env, page = r.get("env") or {}, r.get("page") or []
            if page_hash(page) != r.get("page_sha256") or lay.quote(page) != list(pg):
                continue
            if keys is not None and not keys.verify(env):
                best = "the reply does not verify"
                continue
            s = sent.get(env.get("reply_to"))
            if s is None:
                best = "no sent message for the reply"
                continue
            se = s["env"]
            if derive_page(lay, se.get("kind"), env, ids) != page:
                best = "the page is not the reply's page"
                continue
            if keys is not None and not keys.verify(se):
                best = "the sent message does not verify"
                continue
            body = (list(se.get("path", [])) + [lay.TEXT] + list(se.get("put_text", []))) if se.get("kind") == "put" \
                else list(se.get("body", []))
            if (f is None or se.get("from") != me or env.get("from") != se.get("to") or env.get("to") != me or
                    table.get(se.get("to")) != f[0] or se.get("kind") != f[1] or body != list(f[2])):
                best = "the sent message is not the transcript's"
                continue
            hit = k
            break
        if hit is None and best == "no received record with this page":
            loc = [r for r in failed if lay.quote(r.get("page") or []) == list(pg)]
            if loc:
                best = f"no signed reply (a local failure: {loc[0].get('error')})"
        if hit is None or brk is not None:
            out["failures"].append([n, best if hit is None else "the log's hash chain is broken"])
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
    return Agent(model, int(me), [int(x) for x in (allow or [])], Spool(spool), load_keys(keys).only(int(me)), tok,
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
    k = sub.add_parser("keys", help="keys for agents 0..N-1 (Ed25519 key pairs, or HMAC pair keys)")
    k.add_argument("out")
    k.add_argument("--agents", type=int, default=5)
    k.add_argument("--profile", default="ed25519", choices=sorted(PROFILES))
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
        create_keys(a.out, range(a.agents), a.profile)
        print(f"{a.profile} keys for {a.agents} agents in {a.out}")
        return
    m, tok = _load(a.model)
    allow = [int(x) for x in a.allow.split(",") if x != ""]
    ag = Agent(m, a.agent, allow, Spool(a.spool), load_keys(a.keys).only(a.agent), tok, image=a.image,
               names=a.names.split(","), accept=a.accept.split(","), serve=(a.serve_calls, a.serve_tokens),
               log=a.log)
    print(f"agent {a.agent} ({ag.id[:24]}...) serving {a.spool} (allow {allow})", flush=True)
    ag.serve_forever(a.idle)


if __name__ == "__main__":
    main()
