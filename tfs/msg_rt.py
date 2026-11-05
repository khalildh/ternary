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

Added since #248 (all backwards compatible; docs/ttl_spec.md §5): key rotation and revocation (`Ed25519Keys.rotate`,
`revoke`, `sign_card`, `card_body`, `update_card`, `refresh`, `verify_history`, `from_cards`, `create_keys(...,
signing=True)`, `only(me, identity=False)`; `Agent.rotate_key`, `revoke_key`, `reload_keys`, `set_card`,
`refresh_cards`; the operator's `keys rotate | revoke | card | runtime`), senders reading the peer card's limits
(`Agent.peer_limits`), concurrency (`Agent.start` / `stop`: serving threads with per-sender and global bounds, a signed
`rate_limited` with `retry_after_ms` that senders retry; every method thread safe), the network bindings in
tfs/ttl_net.py (`serve --transport http | socket`).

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
import threading
import time
import unicodedata
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization as S
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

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

INF = 2 ** 62                   # (an unbounded validity window's end, in ms)
REFRESH_MS = 86_400_000         # a card's default refresh period
UNKNOWN_KID_MS = 1_000          # at most one card fetch per peer per second for envelopes naming an unknown kid


def _sk_bytes(sk):
    return sk.private_bytes(S.Encoding.Raw, S.PrivateFormat.Raw, S.NoEncryption())


def _pk_bytes(pk):
    return pk.public_bytes(S.Encoding.Raw, S.PublicFormat.Raw)


def _valid_at(e, t):
    return int(e.get("not_before", -INF)) <= t <= int(e.get("not_after", INF))


def make_cert(sk, cn):
    """A self-signed X.509 certificate (DER) for an Ed25519 signing key, the key TLS 1.3 authenticates a channel with
    (docs/ttl_spec.md §5.3: Python's ssl has no RFC 7250 raw public keys, so the certificate is only a carrier: peers
    pin its public key to the card, never its names or dates). Not CA, valid 2000..9999 (the card's window governs)."""
    import datetime

    from cryptography import x509
    from cryptography.x509.oid import NameOID
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn[:64])])
    pub = _pk_bytes(sk.public_key())
    c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(sk.public_key())
         .serial_number(int.from_bytes(hashlib.sha256(pub).digest()[:16], "big") >> 1)
         .not_valid_before(datetime.datetime(2000, 1, 1, tzinfo=datetime.UTC))
         .not_valid_after(datetime.datetime(9999, 12, 31, tzinfo=datetime.UTC))
         .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True))
    return c.sign(sk, None).public_bytes(S.Encoding.DER)


def cert_key(der):
    """The raw Ed25519 public key (32 bytes) a DER certificate carries, or None."""
    from cryptography import x509
    try:
        pk = x509.load_der_x509_certificate(der).public_key()
    except (ValueError, TypeError):
        return None
    return _pk_bytes(pk) if isinstance(pk, Ed25519PublicKey) else None


class Ed25519Keys:
    """Ed25519 keys (docs/ttl_spec.md §3.3 the `ed25519` profile, §5.4 rotation): per agent index, an **identity key**
    (the agent id is "ed25519:" + base64url(its public key); it signs the agent's cards only and may be kept offline)
    and **signing keys** (`kid`, public key, optional validity window `not_before` .. `not_after` in ms, optional
    self-signed `x509` certificate for TLS), plus `revoked` entries (a signing key's public part, `at`: the time from
    which its signatures are void, `reason`: retired | expired | compromised). A key file written before rotation has
    no signing keys: the identity key then signs envelopes as kid "k1" (the repo's earlier behaviour).

    `only(me, identity=True)` keeps one agent's private keys (identity=False: its signing keys only, what a runtime
    holds when the identity key is offline), `public()` none (a verifier's). `rotate` / `revoke` change one agent's
    keys (`sign_card` then publishes them); `update_card` takes a peer's newer card (its signature under the pinned
    agent id, a higher card_version; revocations are never undone); `fetch` (agent id -> card or None, set by the
    runtime from its transport) is called when an envelope names a kid this keyring does not know (at most once a
    second per peer) and when a peer's card is older than its refresh_ms."""
    profile = "ed25519"

    def __init__(self, keys):
        self.lock = threading.RLock()
        self.pub, self.sk = {}, {}                  # identity keys
        self.signing, self.ssk, self.revoked = {}, {}, {}
        self.cards, self._fetched, self._pk = {}, {}, {}
        self.fetch = None
        for j, k in keys.items():
            j = int(j)
            self.pub[j] = Ed25519PublicKey.from_public_bytes(unb64u(k["pub"]))
            if k.get("sk"):
                self.sk[j] = Ed25519PrivateKey.from_private_bytes(unb64u(k["sk"]))
            sl = k.get("keys") or [{"kid": "k1", "pub": k["pub"], **({"sk": k["sk"]} if k.get("sk") else {})}]
            self.signing[j] = {e["kid"]: {x: v for x, v in e.items() if x != "sk"} for e in sl}
            self.ssk[j] = {e["kid"]: e["sk"] for e in sl if e.get("sk")}
            self.revoked[j] = {r["kid"]: r for r in (_revoked_entry(x) for x in k.get("revoked", []))}
            if k.get("card"):
                self.cards[j] = k["card"]
        self.id_of = {j: "ed25519:" + b64u(_pk_bytes(p)) for j, p in self.pub.items()}
        self.index_of = {a: j for j, a in self.id_of.items()}

    @classmethod
    def generate(cls, agents, signing=False):
        """Key pairs for agents. signing=True: each agent also gets a separate signing key k1 (the identity key then
        signs cards only, and can be kept offline: `only(me, identity=False)`); False: the identity key signs
        envelopes too, as kid k1 (the key files written before rotation)."""
        out = {}
        for j in agents:
            sk = Ed25519PrivateKey.generate()
            out[int(j)] = {"pub": b64u(_pk_bytes(sk.public_key())), "sk": b64u(_sk_bytes(sk))}
            if signing:
                s1 = Ed25519PrivateKey.generate()
                out[int(j)]["keys"] = [{"kid": "k1", "alg": "Ed25519", "pub": b64u(_pk_bytes(s1.public_key())),
                                        "sk": b64u(_sk_bytes(s1)), "not_before": now_ms() - SKEW_MS}]
        return cls(out)

    @classmethod
    def from_cards(cls, cards, table=None):
        """A verifier's keyring from agents' cards alone (public keys only): each card's signature under its own agent
        id (its validity window not checked: an old transcript is certified with the cards of its time, or later
        ones, whose `revoked` entries keep retired keys' public parts). table: agent id -> index (default: in order)."""
        out = cls({})
        for n, c in enumerate(cards):
            if verify_card(c, now=c.get("issued")) is not None:
                raise ValueError(f"card {n}: {verify_card(c, now=c.get('issued'))}")
            j = int(table[c["agent_id"]]) if table else n
            out.pub[j] = Ed25519PublicKey.from_public_bytes(unb64u(c["agent_id"][8:]))
            out.id_of[j], out.index_of[c["agent_id"]] = c["agent_id"], j
            out.signing[j], out.ssk[j], out.revoked[j] = {}, {}, {}
            out._take_card(j, c)
        return out

    # ---- the key file
    def _agent_data(self, j, identity=True, private=True):
        d = {"pub": b64u(_pk_bytes(self.pub[j]))}
        if identity and private and j in self.sk:
            d["sk"] = b64u(_sk_bytes(self.sk[j]))
        sl = [{**e, **({"sk": self.ssk[j][k]} if private and k in self.ssk.get(j, {}) else {})}
              for k, e in self.signing[j].items()]
        legacy = (len(sl) == 1 and sl[0]["kid"] == "k1" and sl[0]["pub"] == d["pub"] and set(sl[0]) <= {"kid", "pub", "sk"}
                  and not self.revoked.get(j) and j not in self.cards and (sl[0].get("sk") is None) == ("sk" not in d))
        if not legacy:
            d["keys"] = sl
            if self.revoked.get(j):
                d["revoked"] = list(self.revoked[j].values())
            if j in self.cards:
                d["card"] = self.cards[j]
        return d

    def data(self):
        with self.lock:
            return {"profile": self.profile, "agents": {str(j): self._agent_data(j) for j in sorted(self.pub)}}

    def ids(self):
        return dict(self.id_of)

    def knows(self, agent_id):
        return agent_id in self.index_of

    def _copy(self, keep):
        with self.lock:
            out = Ed25519Keys({str(j): self._agent_data(j, identity=keep(j) != "signing", private=bool(keep(j)))
                               for j in sorted(self.pub)})
        out.fetch = None
        return out

    def only(self, me, identity=True):
        """This agent's private keys (identity=False: not the identity key), its peers' public keys."""
        me = int(me)
        return self._copy(lambda j: (True if identity else "signing") if j == me else False)

    def public(self):
        return self._copy(lambda j: False)

    # ---- which key signs, and which verify
    def _pubkey(self, b64):
        pk = self._pk.get(b64)
        if pk is None:
            pk = self._pk[b64] = Ed25519PublicKey.from_public_bytes(unb64u(b64))
        return pk

    def current_kid(self, j, now=None):
        """The kid this agent signs with now: of its signing keys it holds, valid now, the newest (by not_before)."""
        now = now_ms() if now is None else now
        c = [(int(e.get("not_before", 0)), k) for k, e in self.signing.get(int(j), {}).items()
             if k in self.ssk.get(int(j), {}) and _valid_at(e, now)]
        return max(c)[1] if c else None

    def signing_key(self, j, kid=None):
        """(kid, Ed25519PrivateKey) of agent j's current signing key (or of `kid`)."""
        kid = kid or self.current_kid(j)
        if kid is None or kid not in self.ssk.get(int(j), {}):
            raise KeyError(f"no private signing key for agent {j}")
        return kid, Ed25519PrivateKey.from_private_bytes(unb64u(self.ssk[int(j)][kid]))

    def sign(self, env):
        j = self.index_of.get(env.get("from"))
        if j is None:
            raise KeyError(f"no private key for {env.get('from')}")
        env = {k: v for k, v in env.items() if k != "sig"}
        kid, sk = self.signing_key(j, self.current_kid(j, env.get("ts", now_ms())))
        env["kid"] = kid
        return {**env, "sig": b64u(sk.sign(signing_input(env)))}

    def key_entry(self, j, kid, history=False):
        """The signing key `kid` of agent j: an active one; with history, also a revoked one."""
        e = self.signing.get(j, {}).get(kid)
        if e is None and history:
            e = self.revoked.get(j, {}).get(kid)
        return e

    def verify(self, env, history=False):
        """Whether env's signature verifies under its sender's key `kid`: an active key of that agent (not revoked),
        whose validity window holds the envelope's `ts`. history=True (certification, docs/ttl_spec.md §6.2): a
        revoked key also counts for envelopes with `ts` before its `at`, so old transcripts verify across a rotation."""
        if not isinstance(env, dict):
            return False
        j = self.index_of.get(env.get("from"))
        kid, ts, sig = env.get("kid"), env.get("ts"), env.get("sig")
        if j is None or not isinstance(kid, str) or not isinstance(sig, str) or not isinstance(ts, int):
            return False
        if not history:
            self.refresh(j)                                  # (only when the peer's card is due)
        e = self.key_entry(j, kid, history)
        if e is None and not history and kid not in self.revoked.get(j, {}):
            self.refresh(j, unknown=True)
            e = self.key_entry(j, kid)
        if e is None or not _valid_at(e, ts):
            return False
        if history and kid in self.revoked.get(j, {}) and ts >= int(self.revoked[j][kid].get("at", -INF)):
            return False
        try:
            self._pubkey(e["pub"]).verify(unb64u(sig), signing_input(env))
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False

    def verify_history(self, env):
        return self.verify(env, history=True)

    def tls_keys(self, j, now=None):
        """{raw public key: kid} of agent j's signing keys valid now (what a TLS peer's certificate key must be)."""
        now = now_ms() if now is None else now
        return {unb64u(e["pub"]): k for k, e in self.signing.get(int(j), {}).items() if _valid_at(e, now)}

    def certs(self, j):
        """[DER certificate] of agent j's active signing keys that carry one (TLS trust anchors for its channels)."""
        return [unb64u(e["x509"]) for e in self.signing.get(int(j), {}).values() if e.get("x509")]

    def ensure_cert(self, j, kid):
        """Agent j's certificate for its signing key kid (made and kept in the key entry if missing)."""
        with self.lock:
            e = self.signing[int(j)][kid]
            if not e.get("x509"):
                _, sk = self.signing_key(j, kid)
                self.signing[int(j)] = {**self.signing[int(j)],
                                        kid: {**e, "x509": b64u(make_cert(sk, f"ttl {kid} {self.id_of[int(j)][8:24]}"))}}
            return unb64u(self.signing[int(j)][kid]["x509"])

    # ---- rotation and revocation (docs/ttl_spec.md §5.4)
    def rotate(self, j, overlap_ms=None, now=None, cert=True):
        """A new signing key for agent j (valid from now); every older active key's window ends overlap_ms from now
        (default: the card's refresh_ms plus the longest lifetime, so every peer refetches the card before the old key
        stops verifying). Returns the new kid. The identity key is not needed for this, only to sign the new card."""
        j, now = int(j), now_ms() if now is None else now
        with self.lock:
            card = self.cards.get(j) or {}
            if overlap_ms is None:
                overlap_ms = int(card.get("refresh_ms", REFRESH_MS)) + int(
                    (card.get("limits") or {}).get("max_lifetime_ms", LIFETIME_MS))
            used = set(self.signing[j]) | set(self.revoked.get(j, {}))
            n = 1 + max([int(k[1:]) for k in used if k[:1] == "k" and k[1:].isdigit()] or [0])
            kid = f"k{n}"
            sk = Ed25519PrivateKey.generate()
            new = {"kid": kid, "alg": "Ed25519", "pub": b64u(_pk_bytes(sk.public_key())), "not_before": now}
            if cert:
                new["x509"] = b64u(make_cert(sk, f"ttl {kid} {self.id_of[j][8:24]}"))
            sig = {}
            for k, e in self.signing[j].items():
                end = int(e.get("not_after", INF))
                sig[k] = {**e, "not_after": min(end, now + int(overlap_ms))} if end > now else e
            sig[kid] = new
            self.signing[j] = sig
            self.ssk[j] = {**self.ssk.get(j, {}), kid: b64u(_sk_bytes(sk))}
        return kid

    def revoke(self, j, kid, at=None, reason="compromised", now=None):
        """Revoke agent j's signing key `kid`: receivers reject its envelopes from the next card on; certification
        accepts its signatures only on envelopes with ts < at (default now: for a compromised key, set `at` to the
        last time it was known safe). Revocation is permanent: a later card cannot list the kid as active again."""
        j, now = int(j), now_ms() if now is None else now
        with self.lock:
            e = self.signing[j].get(kid) or self.revoked.get(j, {}).get(kid)
            if e is None:
                raise KeyError(f"agent {j} has no key {kid}")
            old = self.revoked.get(j, {}).get(kid, {})
            at = int(now if at is None else at)
            r = {k: v for k, v in e.items() if k in ("kid", "alg", "pub", "not_before", "not_after")}
            r.update({"at": min(at, int(old.get("at", INF))), "reason": reason})
            self.revoked[j] = {**self.revoked.get(j, {}), kid: r}
            self.signing[j] = {k: v for k, v in self.signing[j].items() if k != kid}
            self.ssk[j] = {k: v for k, v in self.ssk.get(j, {}).items() if k != kid}
        return r

    def expire(self, j, now=None):
        """Move agent j's keys whose window has ended into `revoked` (reason "expired", at = not_after + 1)."""
        now = now_ms() if now is None else now
        for k, e in list(self.signing.get(int(j), {}).items()):
            if int(e.get("not_after", INF)) < now:
                self.revoke(j, k, at=int(e["not_after"]) + 1, reason="expired", now=now)

    def adopt(self, other, j):
        """Take agent j's keys, private signing keys and card from another keyring of the same agent (a runtime
        reloading the key file its operator rotated)."""
        j = int(j)
        if other.id_of.get(j) != self.id_of.get(j):
            raise ValueError("not the same agent")
        with self.lock:
            self.signing[j], self.ssk[j] = dict(other.signing[j]), dict(other.ssk.get(j, {}))
            self.revoked[j] = {**self.revoked.get(j, {}), **other.revoked.get(j, {})}
            if j in other.cards:
                self.cards[j] = other.cards[j]
            if j in other.sk:
                self.sk[j] = other.sk[j]

    # ---- cards (docs/ttl_spec.md §4.1)
    def card_body(self, j, name, block_id, vocab, kinds, endpoints, limits=None, budgets=None, refresh_ms=REFRESH_MS):
        """An unsigned card for agent j (sign_card signs it with the identity key)."""
        return {"ttl_card": TTL, "agent_id": self.id_of[int(j)], "name": name, "refresh_ms": int(refresh_ms),
                "versions": [TTL], "sig_profiles": ["ed25519"],
                "block": {"block_id": block_id, "enforcement": "weights"}, "vocab_id": vocab, "kinds": sorted(kinds),
                "limits": limits or {"qmax": M.QMAX, "pmax": M.PMAX, "pagemax": M.PAGEMAX,
                                     "max_lifetime_ms": LIFETIME_MS},
                "budgets": budgets or {}, "accept_from": "allowlist", "endpoints": endpoints}

    def sign_card(self, j, body, lifetime_ms=30 * 86400000, now=None):
        """Sign agent j's card with its identity key (KeyError without it): the current signing keys and revocations
        filled in (keys past their window moved to revoked), card_version = max(now, the last + 1) (increasing), the
        validity window from now. The card is kept (`cards[j]`) and returned."""
        j, now = int(j), now_ms() if now is None else now
        if j not in self.sk:
            raise KeyError(f"agent {j}'s identity key is not here (sign the card where it is kept)")
        with self.lock:
            self.expire(j, now)
            for k in self.signing[j]:
                if k in self.ssk.get(j, {}):
                    self.ensure_cert(j, k)                  # (a TLS certificate for every key held here)
            prev = int((self.cards.get(j) or {}).get("card_version", 0))
            keys = [{"kid": k, "alg": "Ed25519", **{x: v for x, v in e.items() if x not in ("kid", "alg")}}
                    for k, e in sorted(self.signing[j].items())]
            c = {**{k: v for k, v in body.items() if k != "sig"}, "card_version": max(now, prev + 1), "issued": now,
                 "expires": now + int(lifetime_ms), "keys": keys,
                 "revoked": [self.revoked[j][k] for k in sorted(self.revoked.get(j, {}))]}
            c = {**c, "sig": b64u(self.sk[j].sign(CARD_PREFIX + canon(c)))}
            self.cards[j] = c
        return c

    def card(self, j, name, block_id, vocab, kinds, endpoints, limits=None, budgets=None, lifetime_ms=30 * 86400000,
             refresh_ms=REFRESH_MS):
        return self.sign_card(j, self.card_body(j, name, block_id, vocab, kinds, endpoints, limits, budgets,
                                                refresh_ms), lifetime_ms)

    def _take_card(self, j, card):
        revoked = {**self.revoked.get(j, {})}
        for r in card.get("revoked", []):
            r = _revoked_entry(r)
            if r["kid"] in revoked and "pub" not in r:
                continue
            revoked[r["kid"]] = {**r, "at": min(int(r.get("at", -INF)), int(revoked.get(r["kid"], {}).get("at", INF)))}
        self.revoked[j] = revoked
        self.signing[j] = {e["kid"]: {k: v for k, v in e.items() if k != "sk"} for e in card.get("keys", [])
                           if e["kid"] not in revoked}
        self.cards[j] = card

    def update_card(self, card, now=None):
        """Take a peer's card: None if taken (or already held), else why not. Its signature must verify under the
        pinned agent id, it must be valid now, and its card_version higher than the card held (docs/ttl_spec.md §4.1:
        a lower or equal version never replaces a cached card)."""
        aid = card.get("agent_id") if isinstance(card, dict) else None
        j = self.index_of.get(aid)
        if j is None:
            return "not pinned"
        if self.ssk.get(j):
            return "own card"
        why = verify_card(card, pinned={aid}, now=now)
        if why is not None:
            return why
        with self.lock:
            old = self.cards.get(j)
            if old is not None and int(card.get("card_version", 0)) <= int(old.get("card_version", 0)):
                return None if old.get("sig") == card.get("sig") else "card_version not newer"
            self._take_card(j, card)
        return None

    def refresh(self, j, unknown=False, force=False):
        """Refetch peer j's card through `fetch` if it is due (its refresh_ms since the last fetch; `unknown`: an
        envelope named a kid not held, at most once a second; `force`: now). Returns the update's result, or None."""
        if self.fetch is None or j not in self.id_of or self.ssk.get(j):
            return None
        t = now_ms()
        card = self.cards.get(j)
        if unknown:
            last = self._fetched.get(("kid", j))
            if not force and last is not None and t - last < UNKNOWN_KID_MS:
                return None
            self._fetched[("kid", j)] = t
        else:
            last = self._fetched.get(j)
            due = int(card.get("refresh_ms", REFRESH_MS)) if card else UNKNOWN_KID_MS
            if last is None and card is not None:
                last = int(card.get("issued", 0))       # (a card held from the key file or published: as fetched)
            if not force and last is not None and t - last < due:
                return None
        self._fetched[j] = t
        try:
            c = self.fetch(self.id_of[j])
        except Exception:  # noqa: BLE001 - an unreachable peer keeps its cached card
            return "fetch failed"
        return "no card" if c is None else self.update_card(c)


def _revoked_entry(x):
    """A `revoked` entry as an object (a bare kid, the draft's form: void from the start)."""
    return {"kid": x, "at": -INF, "reason": "revoked"} if isinstance(x, str) else dict(x)


def verify_card(card, pinned=None, now=None):
    """A card's signature under its own agent_id, its validity window, its key list (unique kids, none both active and
    revoked), and (with `pinned`) that its agent_id is one a person pinned. Returns None if valid, else the reason."""
    now = now_ms() if now is None else now
    if not isinstance(card, dict):
        return "not a card"
    aid = card.get("agent_id", "")
    if not isinstance(aid, str) or not aid.startswith("ed25519:"):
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
    try:
        kids = [e["kid"] for e in card.get("keys", [])]
        rk = {_revoked_entry(r)["kid"] for r in card.get("revoked", [])}
        for e in card.get("keys", []):
            Ed25519PublicKey.from_public_bytes(unb64u(e["pub"]))
    except (KeyError, TypeError, ValueError):
        return "bad keys"
    if not kids or len(set(kids)) != len(kids) or set(kids) & rk or not isinstance(card.get("card_version"), int):
        return "bad keys"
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

    verify_history = verify             # (no rotation in this profile)
    fetch = None

    @property
    def cards(self):
        return {}

    def refresh(self, j, unknown=False, force=False):
        return None


Keyring = HmacKeys                  # (the name before the Ed25519 profile)
PROFILES = {"ed25519": Ed25519Keys, "hmac-pair": HmacKeys}


def create_keys(path, agents, profile="ed25519", signing=False):
    k = PROFILES[profile].generate(agents, signing=True) if signing and profile == "ed25519" else \
        PROFILES[profile].generate(agents)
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
              "items_text": lambda x: isinstance(x, list) and all(_STR(i) for i in x),
              "retry_after_ms": lambda x: _INT(x) and 0 <= x <= 3_600_000}
MAX_ENVELOPE = 1 << 20          # an envelope's serialized size limit (docs/ttl_spec.md §2.11)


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
        self.cv = threading.Condition()

    def send(self, env):
        env = json.loads(json.dumps(env))
        with self.cv:
            self.q.setdefault(env.get("to"), []).append(env)
            self.cv.notify_all()

    def take(self, agent, pred=lambda e: True):
        with self.cv:
            q = self.q.get(agent, [])
            for i, e in enumerate(q):
                if pred(e):
                    return q.pop(i)
        return None

    def take_wait(self, agent, pred=lambda e: True, timeout=0.0):
        """take, waiting up to `timeout` seconds for a matching envelope."""
        t_end = time.time() + timeout
        with self.cv:
            while True:
                e = self.take(agent, pred)
                if e is not None or time.time() >= t_end:
                    return e
                self.cv.wait(max(0.0, min(t_end - time.time(), 0.05)))

    def publish_card(self, card):
        self.cards[card["agent_id"]] = card

    def card(self, agent):
        return self.cards.get(agent)

    def pump(self):
        did = False
        for a in list(self.agents.values()):
            if not getattr(a, "pooled", lambda: False)():   # (an agent with serving threads serves itself)
                did = a.serve_once() or did
        return did


class SeenSet:
    """The replay window (docs/ttl_spec.md §3.4): ids of accepted envelopes with their `exp`, kept until exp + skew,
    persistent in a JSONL file (`path`; in memory without one), so a restart does not reopen the window."""

    def __init__(self, path=None, skew=SKEW_MS):
        self.path, self.skew = (Path(path) if path else None), skew
        self.ids = {}
        self.lock = threading.Lock()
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

    def add_new(self, mid, exp):
        """Record mid unless it is there already: whether it was new (atomic: two threads serving one envelope at
        once cannot both see it new)."""
        with self.lock:
            if mid in self.ids:
                return False
            self._add(mid, exp)
            return True

    def add(self, mid, exp):
        with self.lock:
            self._add(mid, exp)

    def _add(self, mid, exp):
        self.ids[mid] = int(exp)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps({"id": mid, "exp": int(exp)}) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def prune(self, now=None):
        now = now_ms() if now is None else now
        with self.lock:
            old = [k for k, e in self.ids.items() if e + self.skew < now]
            for k in old:
                del self.ids[k]
            if old and self.path is not None:
                _write_atomic(self.path, "".join(json.dumps({"id": k, "exp": e}) + "\n" for k, e in self.ids.items()))

    def clear(self):
        with self.lock:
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
    (default next to the log); sample(logits, ctr, row) -> token (None: greedy); card_refresh_ms: the refresh period
    its card announces (peers refetch it that often: how fast a revocation reaches them); publish: sign and publish
    its card now (with the identity key; without it, `set_card` publishes one its operator signed).

    Concurrency (docs/ttl_spec.md §2.10): every method may be called from several threads (the log's hash chain, the
    seen-set, the serving budget and the outstanding set are under locks); several conversations may each have a
    message outstanding (replies are matched by id: each waiting thread takes only replies to its own message, the
    first verified one wins). `start(workers, per_sender, queue)` serves the inbox with worker threads under a global
    and a per-sender bound (beyond them: a signed `rate_limited` refusal with `retry_after_ms`, which the sender
    retries with a fresh envelope until its deadline); `stop()` ends them."""

    def __init__(self, model, me, allow, transport, keys, tok=None, image=None, names=None,
                 accept=("ask", "get", "list", "put"), accept_from=None, budget=(8, 512), serve=(64, 4096),
                 max_answer=128, timeout=120.0, log=None, sample=None, net_dir=None, tmpl=None, table=None,
                 max_depth=None, seen=None, lifetime_ms=LIFETIME_MS, card_refresh_ms=REFRESH_MS, publish=True,
                 port=False):
        self.m, self.me = model, int(me)
        self.tool = model.tools.get("msg")
        if self.tool is None:
            raise ValueError("the model has no msg tool (tfs.merge --tools msg)")
        self.lay = self.tool.lay
        # port mode (docs/ttl_port.md): replies held at the echo's port, only an arrival marker paged; off by default
        self.port = bool(port)
        ec = model.tools.get("echo")
        if self.port and (ec is None or ec.lay.HELD is None):
            raise ValueError("port mode needs an echo with <|result_held|> (tfs.merge --tools echo --echo-port)")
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
        self.served = []                            # per answered ask: its depth, prompt and reply lengths, messages
        self.n = 0
        self._seq, self._prev = 0, "0" * 64
        self._loglock = threading.Lock()            # the hash chain: one writer at a time
        self._lock = threading.RLock()              # the serving budget, outstanding, counters
        self._pool = None
        self.card_refresh_ms = int(card_refresh_ms)
        self.card = None
        self.cards_published = []                   # every card this runtime published (its key history)
        if self.log is not None and self.log.exists():           # appending after a restart: continue the chain
            lines = [x for x in self.log.read_bytes().split(b"\n") if x.strip()]
            if lines:
                self._seq, self._prev = len(lines), hashlib.sha256(lines[-1]).hexdigest()
        self._log("start", None, table={str(j): a for j, a in sorted(self.table.items())},
                  block_id=self.lay.block_id(), layout=self.lay.layout, profile=keys.profile, vocab=self.vocab)
        if keys.profile == "ed25519" and hasattr(transport, "card"):
            keys.fetch = self._fetch_card                       # peers' cards: refreshed when due or a kid is new
        if hasattr(transport, "attach"):
            transport.attach(self)                              # (a network binding: its TLS keys, its checks)
        if publish and keys.profile == "ed25519" and hasattr(transport, "publish_card"):
            if self.me in getattr(keys, "sk", {}):
                self.set_card(keys.sign_card(self.me, self.card_body()))
            elif self.me in keys.cards:
                self.set_card(keys.cards[self.me])

    # ---- the card (docs/ttl_spec.md §4.1)
    def limits(self):
        """This agent's limits, as its card announces them (senders keep within them)."""
        ns = 1
        if self.names and self.tok is not None:
            ns = max(len(self.tok.encode(" " + n, add_special_tokens=False).ids) for n in self.names)
        return {"qmax": M.QMAX, "pmax": M.PMAX, "put_pmax": max(0, min(self.lay.put_pmax, FS_PATH - ns)),
                "pagemax": M.PAGEMAX, "max_answer": self.max_answer, "max_envelope": MAX_ENVELOPE,
                "max_lifetime_ms": LIFETIME_MS, "timeout_ms": int(self.timeout * 1000)}

    def endpoints(self):
        eps = getattr(self.tr, "endpoints", None)
        if callable(eps):
            return eps()
        return [{"binding": type(self.tr).__name__.lower(), "name": spool_name(self.id)}]

    def card_body(self):
        """This agent's card, unsigned (its operator signs it with the identity key: Ed25519Keys.sign_card)."""
        name = self.names[self.me] if self.names and self.me < len(self.names) else str(self.me)
        return self.keys.card_body(self.me, name, self.lay.block_id(), self.vocab, self.accept, self.endpoints(),
                                   limits=self.limits(),
                                   budgets={"serving_calls": self.serving.max_calls,
                                            "serving_tokens": self.serving.max_tokens,
                                            "max_per_message": {"calls": self.budget[0], "tokens": self.budget[1]}},
                                   refresh_ms=self.card_refresh_ms)

    def set_card(self, card):
        """Publish this agent's (signed) card through the transport (and serve it, on a network binding)."""
        why = verify_card(card, pinned={self.id})
        if why is not None:
            raise ValueError(f"this agent's card does not verify: {why}")
        self.card = card
        if hasattr(self.keys, "cards"):
            self.keys.cards[self.me] = card
        if hasattr(self.tr, "publish_card"):
            self.tr.publish_card(card)
        self.cards_published.append(card)
        return card

    def _fetch_card(self, agent_id):
        return self.tr.card(agent_id)

    def refresh_cards(self, force=False):
        """Refetch the pinned peers' cards that are due (force: all of them now). {index: result}."""
        return {j: self.keys.refresh(j, force=force) for j in self.table if j != self.me and hasattr(self.keys,
                                                                                                    "refresh")}

    def reload_keys(self, keys):
        """Take this agent's rotated keys (a key file its operator changed, or a keyring): its signing keys and its
        new card, which is then published. Peers learn the new key from the card (when an envelope names it)."""
        if isinstance(keys, (str, Path)):
            keys = load_keys(keys)
        card = keys.cards.get(self.me)
        self.keys.adopt(keys, self.me)
        if card is not None and card is not self.card:
            self.set_card(card)

    def rotate_key(self, overlap_ms=None):
        """Rotate this agent's signing key in place (it must hold its identity key, to sign the new card): a new key
        signs from now on, the old ones verify for overlap_ms more. Returns the new kid."""
        kid = self.keys.rotate(self.me, overlap_ms)
        self.set_card(self.keys.sign_card(self.me, self.card_body()))
        return kid

    def revoke_key(self, kid, at=None, reason="compromised"):
        """Revoke one of this agent's signing keys (identity key held here) and publish the card that says so."""
        self.keys.revoke(self.me, kid, at=at, reason=reason)
        return self.set_card(self.keys.sign_card(self.me, self.card_body()))

    def peer_limits(self, j):
        """The limits of peer j's card (fetched once if none is held yet), or {}."""
        cards = getattr(self.keys, "cards", {})
        if j not in cards and getattr(self.keys, "fetch", None) is not None:
            self.keys.refresh(j, unknown=True)
        return dict((cards.get(j) or {}).get("limits") or {})

    def pooled(self):
        return self._pool is not None

    # ---- the log: one JCS object per line, a hash chain (one writer at a time)
    def _log(self, event, env, **extra):
        if env is not None:
            env = _loggable(env)
            extra = {**extra, "env": env, "env_sha256": env_hash(env)}
        with self._loglock:
            rec = {"seq": self._seq, "prev": self._prev, "event": event, "agent": self.id, "time": now_ms(), **extra}
            line = canon(rec)
            self._seq, self._prev = self._seq + 1, hashlib.sha256(line).hexdigest()
            self.records.append(rec)
            if self.log is not None:
                self.log.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log, "ab") as f:
                    f.write(line + b"\n")
        return rec

    def pager(self, depth=0, budget=None, known=None, port=None):
        return Pager(self.m.tools, self, depth, Budget(*self.budget) if budget is None else budget, known,
                     self.port if port is None else port)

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
        """(page ids, record) for a message to agent index `to` that will run at depth `depth`. Never raises. Thread
        safe: several conversations may each have a message outstanding (each takes only its own reply)."""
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
        lim = self.peer_limits(to)                         # the receiver's card: a sender keeps within its limits
        if kind == "put":
            path, text = M.split_put(lay, body)
            if not (self._base(path) and self._base(text)):
                return fail("bad_body")
            if not 1 <= len(path) <= min(lay.put_pmax, lim.get("put_pmax", lay.put_pmax)) or \
                    len(text) > min(M.QMAX, lim.get("qmax", M.QMAX)):
                return fail("limits")
            fields = {"body": [], "text": self._text(text), "path": path, "put_text": text,
                      "path_text": self._text(path)}
        else:
            if not self._base(body):
                return fail("bad_body")
            if len(body) > lim.get("qmax" if kind == "ask" else "pmax", M.QMAX):
                return fail("limits")
            fields = {"body": list(body), "text": self._text(body)}
        if not budget.take_call():
            return fail("budget_exhausted")
        offered = {"calls": budget.calls, "tokens": budget.tokens}
        life = min(self.lifetime_ms, int(self.timeout * 1000), int(lim.get("max_lifetime_ms", LIFETIME_MS)))
        deadline = now_ms() + life
        retries = []
        while True:
            env = envelope(self.id, peer, kind, depth=depth, budget=offered, vocab=self.vocab,
                           lifetime_ms=max(1, deadline - now_ms()), **fields)
            env = self.keys.sign(env)
            if len(canon(env)) > int(lim.get("max_envelope", MAX_ENVELOPE)):
                return fail("limits")
            self.tr.send(env)
            self._log("sent", env)
            reply, bad = self.wait(env)
            if reply is None:
                return fail("bad_reply" if bad else "timeout")
            wait_ms = int(reply.get("retry_after_ms", 0) or 0) if reply.get("error") == "rate_limited" else -1
            if wait_ms < 0 or now_ms() + wait_ms + 50 >= deadline:
                break
            self._log("retry", reply, retry_after_ms=wait_ms)      # refused for load: again, with a new id
            retries.append(env["id"])
            time.sleep(min(wait_ms, 5_000) / 1000)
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
                      "page": page, "tokens": len(page), "sha256": page_hash(page), "used": charged,
                      **({"retries": len(retries)} if retries else {})}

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

    def _take(self, pred, timeout):
        tw = getattr(self.tr, "take_wait", None)
        if tw is not None:
            return tw(self.id, pred, timeout)
        return self.tr.take(self.id, pred)

    def wait(self, env):
        """(the first verified reply to env or None, the number of other replies to it seen), serving this agent's
        inbox meanwhile (a peer may message it while it waits; with serving threads, the queue they serve). Until
        env's `exp` or the timeout."""
        mid = env["id"]
        t_end = min(time.time() + self.timeout, env["exp"] / 1000)
        is_reply = lambda e: isinstance(e, dict) and e.get("kind") == "answer" and e.get("reply_to") == mid
        with self._lock:
            self.outstanding.add(mid)
        bad = 0
        try:
            while time.time() < t_end:
                r = self._take(is_reply, min(0.02, max(0.0, t_end - time.time())))
                if r is not None:
                    why = self._bad_reply(r, env)
                    if why is None:
                        return r, bad
                    bad += 1
                    self._log("rejected", r, error=why)       # ignored: a forged reply cannot fail the message
                    continue
                if self._pool is not None:
                    if self._steal():                        # every worker busy waiting too: serve one here
                        continue
                elif self.serve_once():
                    continue
                if not self.tr.pump() and getattr(self.tr, "take_wait", None) is None:
                    time.sleep(0.01)
        finally:
            with self._lock:
                self.outstanding.discard(mid)
        return None, bad

    # ---- receiving
    def _is_stray(self, e):
        with self._lock:
            return isinstance(e, dict) and e.get("kind") == "answer" and e.get("reply_to") not in self.outstanding

    def serve_once(self):
        stray = self.tr.take(self.id, self._is_stray)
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

    def refusal(self, env, admit=None):
        """The error code a verified envelope is refused with, or None (the checks after the signature). admit(env)
        -> bool: the serving threads' load bound (False: rate_limited), checked last before the serving budget."""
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
        if not self.seen.add_new(env["id"], env["exp"]):     # recorded only once verified, fresh and addressed here
            return "replayed"
        if self.index_of.get(env["from"]) not in self.accept_from:
            return "sender_not_accepted"
        if env["kind"] not in self.accept:
            return "kind_not_accepted"
        if not 1 <= env["depth"] <= min(self.max_depth, lay.D):
            return "depth_exceeded"
        if admit is not None and not admit(env):
            return "rate_limited"
        with self._lock:
            ok = self.serving.take_call()
        if not ok:
            if admit is not None:
                self._release(env)
            return "serving_budget_exhausted"
        return None

    def handle(self, env):
        """Answer one received message: a signed reply (status ok or fail) if it verifies; None (no reply, nothing
        signed: docs/ttl_spec.md §7.4) for an envelope that does not. A replayed id gets its signed refusal back
        here, but it is not sent (logged `withheld`): the first copy of that id is being answered, and a refusal
        sent to the same reply_to could reach its sender first."""
        if not self._verified(env):
            return None
        why = self.refusal(env)
        self._log("delivered", env, accepted=why is None, error=why)
        return self._respond(env, why)

    def _verified(self, env):
        if not isinstance(env, dict) or not self.keys.verify(env):
            self._log("rejected", env if isinstance(env, dict) else {"unparsable": True}, error="bad_signature")
            return False
        return True

    def _respond(self, env, why, retry_after_ms=None):
        out, cut, used, fields = [], False, {"calls": 0, "tokens": 0}, {}
        if why is None:
            try:
                out, cut, used, fields, why = self._serve(env)
            except Exception as e:  # noqa: BLE001 - a failure is a fail reply, never a crash of the agent
                why = "internal"
                self._log("error", None, error=f"{type(e).__name__}: {e}"[:400])
        ok = why is None
        extra = {"error": why} if not ok else fields
        if why == "rate_limited" and retry_after_ms is not None:
            extra["retry_after_ms"] = int(retry_after_ms)
        try:
            reply = self.keys.sign(envelope(self.id, env["from"], "answer", out if ok else [], text=self._text(out)
                                            if ok else None, vocab=self.vocab, reply_to=env["id"],
                                            status="ok" if ok else "fail", cut=bool(cut and ok),
                                            used={"calls": int(used.get("calls", 0)),
                                                  "tokens": int(used.get("tokens", 0))}, **extra))
        except KeyError:                       # no key for the pair: nobody to answer authentically
            return None
        if why == "replayed":
            self._log("withheld", reply)
            return reply
        self.tr.send(reply)
        self._log("replied", reply)
        return reply

    # ---- serving threads (docs/ttl_spec.md §2.10, §7.3)
    def start(self, workers=2, per_sender=2, queue=8, retry_after_ms=250):
        """Serve the inbox with `workers` threads: at most `queue` messages queued or being served at once, at most
        `per_sender` of them from one sender; beyond that a signed `rate_limited` refusal with retry_after_ms (the
        sender retries). A dispatcher thread verifies and admits; replies to messages no longer awaited are logged
        `expired`. Returns self."""
        if self._pool is not None:
            return self
        p = self._pool = {"q": [], "busy": {}, "n": 0, "cv": threading.Condition(), "stop": False, "threads": [],
                          "workers": int(workers), "per_sender": int(per_sender), "queue": int(queue),
                          "retry_after_ms": int(retry_after_ms), "served": 0, "limited": 0, "max_load": 0}
        p["threads"].append(threading.Thread(target=self._dispatch, daemon=True, name=f"ttl-dispatch-{self.me}"))
        for i in range(int(workers)):
            p["threads"].append(threading.Thread(target=self._work, daemon=True, name=f"ttl-worker-{self.me}-{i}"))
        for t in p["threads"]:
            t.start()
        return self

    def stop(self, timeout=10.0):
        p = self._pool
        if p is None:
            return None
        with p["cv"]:
            p["stop"] = True
            p["cv"].notify_all()
        for t in p["threads"]:
            t.join(timeout)
        self._pool = None
        return {k: p[k] for k in ("served", "limited", "max_load")}

    def _admit(self, env):
        p = self._pool
        s = env.get("from")
        with p["cv"]:
            if p["n"] >= p["queue"] or p["busy"].get(s, 0) >= p["per_sender"]:
                p["limited"] += 1
                return False
            p["n"] += 1
            p["busy"][s] = p["busy"].get(s, 0) + 1
            p["max_load"] = max(p["max_load"], p["n"])
            return True

    def _release(self, env):
        p = self._pool
        if p is None:
            return
        s = env.get("from")
        with p["cv"]:
            p["n"] -= 1
            p["busy"][s] -= 1
            if not p["busy"][s]:
                del p["busy"][s]
            p["cv"].notify_all()

    def _dispatch(self):
        p = self._pool
        last_refresh = 0.0
        while not p["stop"]:
            if time.time() - last_refresh > 1.0:              # peers' cards due for a refetch
                last_refresh = time.time()
                try:
                    self.refresh_cards()
                except Exception as e:  # noqa: BLE001 - an unreachable peer keeps its cached card
                    self._log("error", None, error=f"card refresh: {type(e).__name__}: {e}"[:400])
            stray = self.tr.take(self.id, self._is_stray)
            if stray is not None:
                self._log("expired", stray)
                continue
            env = self._take(lambda e: not isinstance(e, dict) or e.get("kind") != "answer", 0.05)
            if env is None:
                if getattr(self.tr, "take_wait", None) is None:
                    time.sleep(0.01)
                continue
            if not self._verified(env):
                continue
            why = self.refusal(env, admit=self._admit)
            self._log("delivered", env, accepted=why is None, error=why)
            if why is not None:
                self._respond(env, why, retry_after_ms=p["retry_after_ms"])
                continue
            with p["cv"]:
                p["q"].append(env)
                p["cv"].notify_all()

    def _pop(self, block):
        p = self._pool
        with p["cv"]:
            while not p["q"]:
                if not block or p["stop"]:
                    return None
                p["cv"].wait(0.1)
            return p["q"].pop(0)

    def _run(self, env):
        try:
            self._respond(env, None)
        finally:
            with self._pool["cv"]:
                self._pool["served"] += 1
            self._release(env)

    def _work(self):
        while not self._pool["stop"]:
            env = self._pop(True)
            if env is not None:
                self._run(env)

    def _steal(self):
        """Serve one queued message in this (waiting) thread: a worker waiting on its own message's reply must not
        leave the queue unserved (a cycle a -> b -> a with every worker of a busy waiting)."""
        env = self._pop(False)
        if env is None:
            return False
        self._run(env)
        return True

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
        dec = self.m.decoder(mount=mount, tmax=len(ids) + self.max_answer + 2, io=self.port_io())
        dec.msg = self.pager(depth, budget)
        logits = dec.feed(ids)
        chat = {v for v in tm.values() if v is not None}
        with self._lock:
            self.n += 1
            row = self.n
        out, cut, gen = [], False, 0
        while True:
            if len(out) >= self.max_answer:
                cut = True
                break
            tok = int(logits.argmax()) if self.sample is None else int(self.sample(logits, dec.pos, row))
            if tok in chat:
                cut = tok != tm["end"]
                break
            forced = any(f == 1 for _, f in dec.outs.values())
            if not forced:
                with self._lock:
                    spent = not budget.take_token() or not self.serving.take_token()
                if spent:
                    cut = True
                    break
                gen += 1
            out.append(tok)
            if dec.pos >= dec.base.tmax:
                cut = True
                break
            logits = dec.step(tok)
        used = {"calls": budget.used_calls, "tokens": budget.used_tokens}
        self.served.append({"depth": depth, "prompt": len(ids), "reply": len(out), "msgs": len(dec.msgs),
                            "paged": sum(len(m.get("arrival", m.get("page") or [])) for m in dec.msgs),
                            "io": len(dec.io.entries) if dec.io is not None else 0})
        return out, cut, used

    def port_io(self):
        """The I/O of one conversation in port mode (docs/ttl_port.md): a fresh MsgHeld, its ops logged in memory
        (None: token-level mode)."""
        if not self.port:
            return None
        from . import io_ops as IO
        from . import ttl_port as TP
        return IO.IO(TP.MsgHeld())


class Pager:
    """The runtime beside a merged decoder (tfs/model.py FSDecoder.msg) of a depth-`depth` conversation: after a step
    at which the call part's forced <|msg_ans|> survived the arbiter, send the message (or take its page from `known`,
    the context being fed) and page the reply into the copy part's head. port (docs/ttl_port.md, tfs/ttl_port.py):
    a reply that can be held (ttl_port.hold) is put into the decoder's MsgHeld capability (its I/O, `io=`) and only
    the arrival <|result_held|> is paged; the echo's port serves the reply when the model states it."""

    def __init__(self, tools, agent, depth=0, budget=None, known=None, port=False):
        self.tools, self.agent, self.depth = tools, agent, depth
        self.port = bool(port)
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
        if self.port and not rec.get("from_context"):
            from . import ttl_port as TP
            cap = TP.capability(fdec)
            if cap is None:
                raise RuntimeError("port mode: the decoder has no MsgHeld capability (decoder(io=IO(MsgHeld())))")
            ec = self.tools.get("echo")
            h = TP.hold(lay, ec.lay, f[1] if f else None, page)
            if h is not None:
                cap.hold(e + 1, h[1])
                rec = {**rec, "arrival": h[0], "held": h[1], "held_tokens": len(h[1])}
                page = h[0]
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


def certify(lay, toks, log, keys=None, tok=None, anchor=None, held=None):
    """Check a transcript's received pages against an agent's log (docs/ttl_spec.md §6.2). For every page (an
    <|msg_ans|> right after a <|msg_end|>, outside any copied page, up to the next <|msg_done|>), a `received` record,
    used for no other page, such that
      1. its page hashes to its page_sha256 and quote(page) is the transcript's page;
      2. its reply envelope verifies under `keys` (Ed25519: public keys suffice, e.g. Ed25519Keys.from_cards; a
         key verifies for the envelopes signed inside its window and before its revocation's `at`, so transcripts
         from before a rotation still certify; hmac-pair: the pair keys);
      3. the page is derive_page(the sent kind, the reply, this block, this vocabulary) recomputed;
      4. a `sent` record, signed by this agent, has id = the reply's reply_to, and its TO (through the start record's
         agent table), KIND and BODY are the message just before the <|msg_ans|>; the reply is from its addressee;
      5. the log's hash chain is intact (and with `anchor`, a (seq, line hash) published elsewhere, the chain
         reaches it).
    keys=None skips the signature checks (2 and 4's). Returns {pages, certified, failures: [[page, reason]], chain}.
    held(kind, page, pos) -> (arrival, held reply) or None (port mode, docs/ttl_port.md; tfs/ttl_port.py certify): a page
    may also be the port-mode arrival of a record's page (1. then reads: hold(kind, page)'s arrival is the transcript's
    page), and the output's held_pages lists [(position of the arrival's <|msg_ans|>, the held reply)]."""
    recs = read_log(log)
    verify_at = getattr(keys, "verify_history", None) or (keys.verify if keys is not None else None)
    brk = check_chain(recs)
    if anchor is not None and brk is None:
        seq, h = anchor
        hit = [r for r in recs if r.get("seq") == seq]
        if not hit or hashlib.sha256(canon(hit[0])).hexdigest() != h:
            brk = len(recs)
    start = next((r for r in recs if r.get("event") == "start"), None)
    ids = field_ids((start or {}).get("vocab"), tok)
    sent, cur = {}, start                       # each sent record with the start record before it (a restart's)
    for r in recs:
        if r.get("event") == "start":
            cur = r
        elif r.get("event") == "sent" and isinstance(r.get("env"), dict):
            sent[r["env"]["id"]] = (r, cur or {})
    got = [r for r in recs if r.get("event") == "received"]
    failed = [r for r in recs if r.get("event") == "failed"]
    pages = transcript_pages(lay, toks)
    out = {"pages": len(pages), "certified": 0, "failures": [], "chain": "intact" if brk is None else f"broken at {brk}"}
    if held is not None:
        out["held_pages"] = []
    used = set()
    for n, (pos, pg) in enumerate(pages):
        f = M.call_fields(lay, list(toks[:pos]))
        best, hit, hh = "no received record with this page", None, None
        for k, r in enumerate(got):
            if k in used:
                continue
            env, page = r.get("env") or {}, r.get("page") or []
            hh = None
            plain = lay.quote(page) == list(pg)
            if page_hash(page) != r.get("page_sha256") or (not plain and held is None):
                continue
            if keys is not None and not verify_at(env):
                best = "the reply does not verify"
                continue
            s, st = sent.get(env.get("reply_to"), (None, None))
            if s is None:
                best = "no sent message for the reply"
                continue
            se = s["env"]
            me = st.get("agent")
            table = {a: int(j) for j, a in st.get("table", {}).items()}
            if not plain:                           # port mode: the arrival of this record's page, or not this page
                hh = held(se.get("kind"), page, pos)
                if hh is None or list(hh[0]) != list(pg):
                    continue
            if derive_page(lay, se.get("kind"), env, ids) != page:
                best = "the page is not the reply's page"
                continue
            if keys is not None and not verify_at(se):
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
            if hh is not None:
                out["held_pages"].append((pos, list(hh[1])))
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


def _card_template(keys, j, a):
    """The card an operator re-signs: --template FILE, else the one in the key file, else the spool's."""
    if a.template:
        return json.loads(Path(a.template).read_text())
    if j in keys.cards:
        return keys.cards[j]
    if a.spool:
        c = Spool(a.spool).card(keys.id_of[j])
        if c is not None:
            return c
    raise SystemExit("no card to re-sign: give --template CARD.json (the agent's published card) or --spool")


def _publish(keys, j, card, a):
    if a.card_out:
        _write_atomic(Path(a.card_out), json.dumps(card, indent=1))
    if a.spool:
        Spool(a.spool).publish_card(card)
    if a.runtime:
        save_keys(a.runtime, keys.only(j, identity=False))
    save_keys(a.keys, keys)


def keys_cmd(argv):
    """`keys rotate | revoke | card | runtime`: what an operator does with an agent's identity key, which signs its
    cards (docs/ttl_spec.md §5.4; the identity key may live only on the operator's machine: the runtime gets a key
    file without it, `keys runtime`, and reloads it when the operator rotates, `serve --watch-keys`)."""
    ap = argparse.ArgumentParser(prog="tfs.msg_rt keys", description=keys_cmd.__doc__)
    sub = ap.add_subparsers(dest="op", required=True)

    def common(p):
        p.add_argument("keys", help="the key file holding the agent's identity key")
        p.add_argument("--agent", type=int, required=True)
        p.add_argument("--template", default=None, help="the agent's current card (default: the key file's)")
        p.add_argument("--spool", default=None, help="publish the new card in this spool's cards/")
        p.add_argument("--card-out", default=None, help="write the new card here")
        p.add_argument("--runtime", default=None, help="write the agent's runtime key file (no identity key) here")
    r = sub.add_parser("rotate", help="a new signing key; the older ones valid for --overlap-ms more")
    common(r)
    r.add_argument("--overlap-ms", type=int, default=None,
                   help="default: the card's refresh_ms plus the longest envelope lifetime")
    v = sub.add_parser("revoke", help="revoke a signing key (its envelopes refused from the next card on)")
    common(v)
    v.add_argument("--kid", required=True)
    v.add_argument("--at", type=int, default=None, help="ms since the epoch: signatures from then on are void")
    v.add_argument("--reason", default="compromised", choices=["compromised", "retired"])
    c = sub.add_parser("card", help="sign (or with --verify, check) the agent's card")
    common(c)
    c.add_argument("--verify", default=None, help="a card file to check against the key file's agent id")
    t = sub.add_parser("runtime", help="the agent's runtime key file: its signing keys, not its identity key")
    t.add_argument("keys")
    t.add_argument("--agent", type=int, required=True)
    t.add_argument("out")
    a = ap.parse_args(argv)
    keys = load_keys(a.keys)
    if keys.profile != "ed25519":
        raise SystemExit("rotation needs the ed25519 profile")
    j = a.agent
    if a.op == "runtime":
        save_keys(a.out, keys.only(j, identity=False))
        print(f"agent {j}: runtime keys {sorted(keys.ssk.get(j, {}))} in {a.out} (no identity key)")
        return
    if a.op == "card" and a.verify:
        card = json.loads(Path(a.verify).read_text())
        print(verify_card(card, pinned={keys.id_of[j]}) or "valid")
        return
    tpl = _card_template(keys, j, a)
    if a.op == "rotate":
        kid = keys.rotate(j, a.overlap_ms)
        what = f"new signing key {kid}"
    elif a.op == "revoke":
        r = keys.revoke(j, a.kid, at=a.at, reason=a.reason)
        what = f"revoked {a.kid} ({r['reason']}, at {r['at']})"
    else:
        what = "card signed"
    card = keys.sign_card(j, tpl)
    _publish(keys, j, card, a)
    print(json.dumps({"agent": j, "what": what, "card_version": card["card_version"],
                      "keys": [[k["kid"], k.get("not_before"), k.get("not_after")] for k in card["keys"]],
                      "revoked": [[r["kid"], r.get("reason"), r.get("at")] for r in card["revoked"]]}))


def _transport(a):
    if a.transport == "spool":
        if not a.spool:
            raise SystemExit("--spool is required with --transport spool")
        return Spool(a.spool)
    from . import ttl_net as TN
    d = TN.Directory(a.directory) if a.directory else TN.Directory()
    if a.transport == "http":
        return TN.HttpTransport(d, host=a.host, port=a.port, reply=a.reply)
    return TN.SocketTransport(d, host=a.host, port=a.port)


def main():
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "keys" and sys.argv[2] in ("rotate", "revoke", "card", "runtime"):
        return keys_cmd(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keys", help="keys for agents 0..N-1 (Ed25519 key pairs, or HMAC pair keys); also "
                                    "`keys rotate | revoke | card | runtime KEYS --agent J ...`")
    k.add_argument("out")
    k.add_argument("--agents", type=int, default=5)
    k.add_argument("--profile", default="ed25519", choices=sorted(PROFILES))
    k.add_argument("--signing", action="store_true",
                   help="a signing key per agent beside its identity key (which then signs cards only)")
    s = sub.add_parser("serve", help="serve one agent's inbox")
    s.add_argument("--model", required=True)
    s.add_argument("--agent", type=int, required=True)
    s.add_argument("--allow", default="")
    s.add_argument("--accept", default="ask,get,list,put")
    s.add_argument("--port", action="store_true", help="its own messages in port mode: replies held at the echo's "
                   "in-forward port, stated by <|result|> (docs/ttl_port.md; off: token-level TTL)")
    s.add_argument("--transport", default="spool", choices=["spool", "http", "socket"])
    s.add_argument("--spool", default=None)
    s.add_argument("--directory", default=None, help="http / socket: the peers' endpoints (a JSON file)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--reply", default="poll", choices=["poll", "push"], help="http: how replies reach this agent")
    s.add_argument("--workers", type=int, default=0, help="serving threads (0: serve in this thread)")
    s.add_argument("--per-sender", type=int, default=2)
    s.add_argument("--queue", type=int, default=8)
    s.add_argument("--keys", required=True)
    s.add_argument("--watch-keys", action="store_true", help="reload the key file when its operator changes it")
    s.add_argument("--card-refresh-ms", type=int, default=REFRESH_MS)
    s.add_argument("--image", default=None)
    s.add_argument("--names", default="mom,dad,sam,alex,kim")
    s.add_argument("--log", default=None)
    s.add_argument("--serve-calls", type=int, default=64)
    s.add_argument("--serve-tokens", type=int, default=4096)
    s.add_argument("--idle", type=float, default=None, help="stop after this many idle seconds")
    a = ap.parse_args()
    if a.cmd == "keys":
        create_keys(a.out, range(a.agents), a.profile, signing=a.signing)
        print(f"{a.profile} keys for {a.agents} agents in {a.out}")
        return None
    m, tok = _load(a.model)
    allow = [int(x) for x in a.allow.split(",") if x != ""]
    keys = load_keys(a.keys)
    if keys.profile == "ed25519":
        keys = keys.only(a.agent, identity=a.agent in keys.sk)
    else:
        keys = keys.only(a.agent)
    tr = _transport(a)
    ag = Agent(m, a.agent, allow, tr, keys, tok, image=a.image, names=a.names.split(","),
               accept=a.accept.split(","), serve=(a.serve_calls, a.serve_tokens), log=a.log,
               card_refresh_ms=a.card_refresh_ms, port=a.port)
    where = a.spool if a.transport == "spool" else ag.endpoints()[0]
    print(f"agent {a.agent} ({ag.id[:24]}...) serving {where} (allow {allow})", flush=True)
    if not a.workers and not a.watch_keys:
        ag.serve_forever(a.idle)
        return None
    if a.workers:
        ag.start(a.workers, a.per_sender, a.queue)
    mtime = Path(a.keys).stat().st_mtime
    t0, n0 = time.time(), len(ag.records)
    while a.idle is None or time.time() - t0 < a.idle:
        if not a.workers:
            busy = ag.serve_once()
        else:
            busy = False
            time.sleep(0.2)
        if a.watch_keys and Path(a.keys).stat().st_mtime != mtime:
            mtime = Path(a.keys).stat().st_mtime
            ag.reload_keys(a.keys)
            print(f"agent {a.agent}: keys reloaded, signing with {ag.keys.current_kid(a.agent)}", flush=True)
        if busy or len(ag.records) != n0:
            t0, n0 = time.time(), len(ag.records)
        elif not a.workers:
            time.sleep(0.02)
    ag.stop()
    return None


if __name__ == "__main__":
    main()
