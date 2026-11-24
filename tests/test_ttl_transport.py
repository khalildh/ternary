"""TTL's key rotation, network bindings and concurrency (docs/ttl_spec.md §4.1, §5.2 - §5.4, §2.10; the runtime
tfs/msg_rt.py, the bindings tfs/ttl_net.py). Keys: a rotated signing key verifies (peers refetch the card when an
envelope names a kid they do not hold), the old one through its overlap, a revoked one never at receive time but still
in certification for envelopes signed before its `at`; cards with a bad signature, expired, or not newer are not taken;
the operator's command line (`keys rotate | revoke | card | runtime`). Then a small merged model's agents over HTTP
(202 / Prefer: wait 200 / polling / SSE; unsigned 400, 401, 413, 429 for malformed, forged, oversized requests and a
full inbox; the card endpoint) and over sockets (TLS 1.3 with card keys both ways, ALPN; a key no card lists refused,
a frame that does not parse and an envelope from another agent than the channel's end the connection); a key
rotation across a run on either binding, a revoked key's envelopes refused, and the transcripts certified with cards
only; a receiver serving several messages at once under per-sender and global bounds (rate_limited, retried by the
sender), a sender with several outstanding (each reply matched by id), the log's hash chain intact; senders keeping
within the peer card's limits. Everything listens on 127.0.0.1."""

import json
import socket
import ssl
import struct
import threading
import time

import pytest
from test_tfs_msg import (  # noqa: F401 - the fixture: a small model merged with fs + msg
    merged,
    send,
)

from tfs import msg_rt as MR
from tfs import ttl_net as TN


def env(keys, src, dst, kind="ask", body=(7,), **kw):
    ids = keys.ids()
    return MR.envelope(ids[src], ids[dst], kind, list(body), 1, {"calls": 1, "tokens": 4}, **kw)


# ------------------------------------------------------------------ keys and cards (no model)

def card_of(keys, j, **kw):
    return keys.sign_card(j, keys.card_body(j, f"a{j}", "blk", "voc", ["ask"], [{"binding": "local"}], **kw))


def test_rotation_and_revocation():
    """K1: the new key verifies (the peer refetches the card for an unknown kid), the old one during its overlap;
    revoked: refused at once (after the peer's refresh), in certification only after `at`."""
    k = MR.Ed25519Keys.generate(range(2), signing=True)
    assert 0 not in k.only(0, identity=False).sk and k.only(0, identity=False).current_kid(0) == "k1"
    op = k.only(0)                                         # agent 0's operator: identity + signing keys
    published = {}
    published[k.ids()[0]] = card_of(op, 0, refresh_ms=200)
    peer = k.only(1)
    peer.fetch = published.get
    e1 = op.sign(env(k, 0, 1))
    assert e1["kid"] == "k1" and peer.verify(e1)
    assert op.rotate(0, overlap_ms=60_000) == "k2"
    c2 = op.sign_card(0, published[k.ids()[0]])
    published[k.ids()[0]] = c2
    e2 = op.sign(env(k, 0, 1))
    assert e2["kid"] == "k2" and peer.verify(e2)           # unknown kid -> card refetched
    assert peer.verify(e1)                                 # the old key, inside its overlap
    stolen = k.only(0, identity=False)                     # a copy of k1 (it signs as k1)
    op.revoke(0, "k1", reason="compromised")
    c3 = op.sign_card(0, c2)
    published[k.ids()[0]] = c3
    assert [x["kid"] for x in c3["keys"]] == ["k2"] and c3["revoked"][0]["kid"] == "k1"
    time.sleep(0.25)                                       # past refresh_ms: the next verify refetches
    e3 = stolen.sign(env(k, 0, 1))
    assert e3["kid"] == "k1" and not peer.verify(e3)
    assert peer.verify(e2)
    # certification: the cards alone; k1 counts for envelopes signed before its revocation's `at`
    v = MR.Ed25519Keys.from_cards([c3, card_of(k.only(1), 1)])
    assert v.verify_history(e1) and v.verify_history(e2) and not v.verify_history(e3)
    assert not v.verify(e1)                                # (at receive time a revoked key never verifies)
    late = stolen.sign({**env(k, 0, 1), "ts": c3["revoked"][0]["at"] + 1})
    assert not v.verify_history(late)


def test_card_versions_and_checks():
    """K2: a card with a bad signature, expired, or with a card_version not higher than the one held is not taken;
    a revocation is never undone by a later card."""
    k = MR.Ed25519Keys.generate(range(2), signing=True)
    op, peer = k.only(0), k.only(1)
    c1 = card_of(op, 0)
    assert peer.update_card(c1) is None
    op.rotate(0, overlap_ms=0)
    c2 = op.sign_card(0, c1)
    assert c2["card_version"] > c1["card_version"]
    assert peer.update_card({**c2, "name": "mallory"}) == "bad signature"
    assert peer.update_card(c2, now=c2["expires"]) == "expired"
    assert peer.update_card(c2) is None and peer.update_card(c1) == "card_version not newer"
    assert peer.update_card(c2) is None                    # (the same card again: held)
    op.revoke(0, "k1")
    c3 = op.sign_card(0, c2)
    assert peer.update_card(c3) is None and "k1" in peer.revoked[0]
    body = {k_: v for k_, v in c3.items() if k_ != "sig"}  # a newer card listing k1 as active again (signed)
    body["keys"] = body["keys"] + [{**c1["keys"][0]}]
    body["revoked"] = []
    body["card_version"] += 1
    c4 = {**body, "sig": MR.b64u(op.sk[0].sign(MR.CARD_PREFIX + MR.canon(body)))}
    assert peer.update_card(c4) is None and "k1" not in peer.signing[0] and "k1" in peer.revoked[0]
    assert MR.Ed25519Keys(json.loads(json.dumps(op.data()))["agents"]).current_kid(0) == "k2"
    legacy = MR.Ed25519Keys.generate(range(1))             # the earlier key files: unchanged on disk
    assert set(legacy.data()["agents"]["0"]) == {"pub", "sk"}


def test_keys_cli(tmp_path, capsys):
    k = MR.create_keys(tmp_path / "keys.json", range(2), signing=True)
    (tmp_path / "tpl.json").write_text(json.dumps(k.card_body(1, "dad", "b", "v", ["ask"], [{"binding": "x"}])))
    MR.keys_cmd(["card", str(tmp_path / "keys.json"), "--agent", "1", "--template", str(tmp_path / "tpl.json"),
                 "--card-out", str(tmp_path / "c1.json"), "--spool", str(tmp_path / "spool")])
    MR.keys_cmd(["rotate", str(tmp_path / "keys.json"), "--agent", "1", "--card-out", str(tmp_path / "c2.json"),
                 "--runtime", str(tmp_path / "rt.json")])
    MR.keys_cmd(["revoke", str(tmp_path / "keys.json"), "--agent", "1", "--kid", "k1", "--card-out",
                 str(tmp_path / "c3.json")])
    MR.keys_cmd(["runtime", str(tmp_path / "keys.json"), "--agent", "1", str(tmp_path / "rt2.json")])
    c = [json.loads((tmp_path / f"c{i}.json").read_text()) for i in (1, 2, 3)]
    assert all(MR.verify_card(x, pinned={k.ids()[1]}) is None for x in c)
    assert c[0]["card_version"] < c[1]["card_version"] < c[2]["card_version"]
    assert [x["kid"] for x in c[2]["keys"]] == ["k2"] and c[2]["revoked"][0]["reason"] == "compromised"
    rt = MR.load_keys(tmp_path / "rt2.json")
    assert 1 not in rt.sk and rt.current_kid(1) == "k2" and sorted(rt.ssk[1]) == ["k2"]
    assert MR.Spool(tmp_path / "spool").card(k.ids()[1])["card_version"] == c[0]["card_version"]
    capsys.readouterr()


# ------------------------------------------------------------------ the network bindings (a small merged model)

def net_agents(step, root, binding, n=2, workers=2, **kw):
    from tfs.model import ToolModel
    keys = MR.create_keys(root / "keys.json", range(4), signing=True)
    d = TN.Directory()
    ag = {}
    for j in range(n):
        tr = TN.HttpTransport(d, reply=kw.get("reply", "poll")) if binding == "http" else TN.SocketTransport(d)
        ag[j] = MR.Agent(ToolModel(step), j, [i for i in range(n) if i != j], tr, keys.only(j), None,
                         net_dir=root / f"nets{j}", max_answer=6, budget=(8, 64), serve=(256, 4096),
                         log=root / f"agent{j}.jsonl", card_refresh_ms=kw.get("refresh_ms", 300))
    for a in ag.values():
        a.refresh_cards(force=True)
    for a in ag.values():
        a.start(workers, kw.get("per_sender", 4), kw.get("queue", 8))
    return ag, keys


def close(ag):
    for a in ag.values():
        a.stop()
        a.tr.close()


@pytest.mark.parametrize("reply", ["poll", "push"])
def test_http_binding(merged, tmp_path, reply):  # noqa: F811
    """X2: a message over HTTPS answered (polled or pushed), the card endpoint; unsigned 4xx for what does not
    verify; 202 then a poll, 200 with Prefer: wait, an SSE stream ending in the reply; 429 when the inbox is full."""
    import http.client
    ag, keys = net_agents(merged, tmp_path, "http", reply=reply)
    try:
        lay, ids, tr = ag[0].lay, keys.ids(), ag[0].tr
        dec, got = send(ag[0], lay.call(1, "ask", [7, 8]))
        assert dec.msgs[0]["status"] == "ok" and got[-1] == lay.DONE and got[1:-1] == lay.quote(dec.msgs[0]["page"])
        recs = MR.read_log(tmp_path / "agent0.jsonl")
        v = MR.Ed25519Keys.from_cards([ag[0].card, ag[1].card], table={ag[0].id: 0, ag[1].id: 1})
        assert MR.certify(lay, dec.decs[0].tokens + [got[-1]], recs, v)["certified"] == 1
        assert ag[0].card["endpoints"][0]["reply"] == reply
        # what does not verify gets a plain 4xx, never a signed reply
        assert tr.raw_post(ids[1], b"{oops")[0] == 400
        assert tr.raw_post(ids[1], MR.canon({"ttl": "0.1"}))[0] == 400
        forged = {**keys.only(2).sign(env(keys, 2, 1, "get")), "from": ids[0]}
        st, body = tr.raw_post(ids[1], MR.canon(forged))
        assert st == 401 and "sig" not in json.loads(body)
        url, base = tr._base(ids[1])
        host, port = url.split("//")[1].split("/")[0].split(":")
        c = http.client.HTTPSConnection(host, int(port), context=tr.tls.client(False), timeout=10)
        c.putrequest("POST", base + "inbox")
        c.putheader("Content-Length", str(MR.MAX_ENVELOPE + 1))
        c.endheaders()
        assert c.getresponse().status == 413
        c.close()
        # Prefer: wait -> 200 with the reply; without -> 202, the reply by polling; SSE
        e = ag[0].keys.sign(env(keys, 0, 1, "get", [20]))
        st, body = tr.raw_post(ids[1], MR.canon(e), {"Prefer": "wait=10"})
        r = json.loads(body)
        assert st == 200 and r["reply_to"] == e["id"] and keys.public().verify(r)
        e = ag[0].keys.sign(env(keys, 0, 1, "ask", [7]))
        st, body = tr.raw_post(ids[1], MR.canon(e))
        assert st == 202 and json.loads(body) == {"id": e["id"]}
        ev = tr.events(ids[1], e["id"])
        assert ev[-1][0] == "reply" and ev[-1][1]["reply_to"] == e["id"]
        st, _h, body = tr._request(url, 1, "GET", f"{base}replies/{e['id']}")
        assert st == 200 and json.loads(body)["reply_to"] == e["id"]
        assert tr._request(url, 1, "GET", f"{base}replies/{'0' * 32}")[0] == 404
        # a full inbox: 429 with Retry-After, nothing queued
        q0 = ag[1].tr.inbox.max_queue
        ag[1].tr.inbox.max_queue = 0
        try:
            st, _h, _b = tr._request(url, 1, "POST", base + "inbox", MR.canon(ag[0].keys.sign(env(keys, 0, 1, "get"))))
            assert st == 429 and "retry-after" in _h
        finally:
            ag[1].tr.inbox.max_queue = q0
        # the card at the well-known path
        c = http.client.HTTPSConnection(host, int(port), context=tr.tls.client(False), timeout=10)
        c.request("GET", TN.WELL_KNOWN)
        assert MR.verify_card(json.loads(c.getresponse().read()), pinned={ids[1]}) is None
        c.close()
    finally:
        close(ag)


def test_socket_binding(merged, tmp_path):  # noqa: F811
    """X3: TLS 1.3 with card keys both ways and ALPN ttl/0.1, length-prefixed frames; a client key no card lists is
    refused; a frame that does not parse, an envelope from another agent than the channel's, and a client without the
    ALPN end the connection."""
    ag, keys = net_agents(merged, tmp_path, "socket")
    try:
        lay, ids, tr = ag[0].lay, keys.ids(), ag[0].tr
        dec, got = send(ag[0], lay.call(1, "ask", [7, 8]))
        assert dec.msgs[0]["status"] == "ok" and got[-1] == lay.DONE
        s = tr.raw_connect(ids[1])
        assert s.version() == "TLSv1.3" and s.selected_alpn_protocol() == "ttl/0.1"
        s.close()
        with pytest.raises((ssl.SSLError, OSError, ConnectionError, ValueError)):
            s = tr.raw_connect(ids[1], sk=TN.new_key())
            TN.read_frame(s)                                # (TLS 1.3: the refusal shows on the first read)

        def closed(payload):
            s = tr.raw_connect(ids[1])
            s.sendall(payload)
            try:
                return s.recv(1) == b""
            except (ssl.SSLError, OSError):
                return True
            finally:
                s.close()
        assert closed(struct.pack(">I", 5) + b"{oops")
        assert closed(TN.frame(keys.only(2).sign(env(keys, 2, 1, "get"))))     # agent 2's envelope on 0's channel
        assert closed(struct.pack(">I", MR.MAX_ENVELOPE + 1))
        ep = ag[1].tr.endpoints()[0]
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
        s = ctx.wrap_socket(socket.create_connection((ep["host"], ep["port"])))          # no ALPN
        try:
            assert s.recv(1) == b""
        except (ssl.SSLError, OSError):
            pass
        s.close()
        assert ag[1].tr.card(ids[1]) == ag[1].card and ag[0].tr.card(ids[1])["agent_id"] == ids[1]
    finally:
        close(ag)


@pytest.mark.parametrize("binding", ["http", "socket"])
def test_rotation_over_the_network(merged, tmp_path, binding):  # noqa: F811
    """A rotation between two messages (the peer learns the new key from the card; on sockets the channel's key
    changes too), a revoked key's envelope refused, and both transcripts certified with the cards alone."""
    ag, keys = net_agents(merged, tmp_path, binding)
    try:
        lay, ids = ag[0].lay, keys.ids()
        stolen = ag[0].keys.only(0, identity=False)
        d1, g1 = send(ag[0], lay.call(1, "ask", [7]))
        assert ag[0].rotate_key(overlap_ms=60_000) == "k2"
        d2, g2 = send(ag[0], lay.call(1, "ask", [8]))
        assert d1.msgs[0]["status"] == "ok" and d2.msgs[0]["status"] == "ok"
        sent = [r["env"]["kid"] for r in MR.read_log(tmp_path / "agent0.jsonl") if r["event"] == "sent"]
        assert sent == ["k1", "k2"]
        ag[0].revoke_key("k1")
        time.sleep(0.4)                                    # past refresh_ms
        e = stolen.sign(env(keys, 0, 1, "get", [20]))
        n = len(ag[1].records)
        if binding == "http":
            assert ag[0].tr.raw_post(ids[1], MR.canon(e))[0] == 401
        else:
            ag[0].tr.send(e)
            time.sleep(0.5)
        assert not any(r.get("env", {}).get("id") == e["id"] for r in ag[1].records[n:])
        v = MR.Ed25519Keys.from_cards([ag[0].card, ag[1].card], table={ag[0].id: 0, ag[1].id: 1})
        recs = MR.read_log(tmp_path / "agent0.jsonl")
        for d, g in ((d1, g1), (d2, g2)):
            assert MR.certify(lay, d.decs[0].tokens + [g[-1]], recs, v)["certified"] == 1
    finally:
        close(ag)


def test_concurrent_messages(merged, tmp_path):  # noqa: F811
    """A receiver serving with two threads, at most two messages at once and one per sender: eight messages sent by
    eight threads of one agent are all answered (some refused for load first, rate_limited, and retried), each reply
    matched to its own message; the logs' hash chains intact."""
    from tfs.model import ToolModel
    keys = MR.create_keys(tmp_path / "keys.json", range(4))
    tr = MR.Local()
    a0 = MR.Agent(ToolModel(merged), 0, [1], tr, keys.only(0), None, net_dir=tmp_path / "n0", max_answer=6,
                  log=tmp_path / "a0.jsonl", serve=(256, 4096))
    a1 = MR.Agent(ToolModel(merged), 1, [0], tr, keys.only(1), None, net_dir=tmp_path / "n1", max_answer=6,
                  log=tmp_path / "a1.jsonl", serve=(256, 4096)).start(workers=2, per_sender=1, queue=2,
                                                                    retry_after_ms=50)
    out = {}

    def ask(i):
        out[i] = a0.send(1, "ask", [7 + i], 1, MR.Budget(4, 64))[1]
    th = [threading.Thread(target=ask, args=(i,)) for i in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    stats = a1.stop()
    assert all(r["status"] == "ok" for r in out.values())
    assert stats["served"] == 8 and stats["limited"] >= 1 and stats["max_load"] <= 1
    assert sum(r.get("retries", 0) for r in out.values()) == stats["limited"]
    recs = MR.read_log(tmp_path / "a0.jsonl")
    got = {r["env"]["reply_to"] for r in recs if r["event"] == "received"}
    assert len(got) == 8 and got <= {r["env"]["id"] for r in recs if r["event"] == "sent"}
    assert MR.check_chain(recs) is None and MR.check_chain(MR.read_log(tmp_path / "a1.jsonl")) is None
    # two replies to one id (a duplicate): the first verified one is taken, the other logged expired
    e = keys.only(0).sign(env(keys, 0, 1, "get"))
    r = a1.handle(e)                                       # (queued for a0)
    tr.send(r)                                             # and again
    got, bad = a0.wait(e)
    assert got["reply_to"] == e["id"] and bad == 0
    assert a0.serve_once() and a0.records[-1]["event"] == "expired"


def test_senders_keep_the_card_limits(merged, tmp_path):  # noqa: F811
    """M6's remaining part: a sender reads the receiver's card limits; a body beyond them is not sent (`limits`)."""
    from tfs.model import ToolModel
    keys = MR.create_keys(tmp_path / "keys.json", range(4))
    tr = MR.Local()
    a0 = MR.Agent(ToolModel(merged), 0, [1], tr, keys.only(0), None, net_dir=tmp_path / "n0", max_answer=6)
    a1 = MR.Agent(ToolModel(merged), 1, [0], tr, keys.only(1), None, net_dir=tmp_path / "n1", max_answer=6)
    body = a1.card_body()
    body["limits"] = {**body["limits"], "qmax": 2}
    a1.set_card(a1.keys.sign_card(1, body))
    a0.keys.refresh(1, force=True)
    lay = a0.lay
    page, rec = a0.send(1, "ask", [7, 8, 9], 1, MR.Budget(4, 64))
    assert rec["error"] == "limits" and page == [lay.FAIL, lay.REASON["refused"]]
    assert not tr.q.get(a1.id)
