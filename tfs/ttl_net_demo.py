"""The five toy agents (docs/tfs_msg.md "A toy run") over TTL's network bindings (tfs/ttl_net.py: HTTP and sockets,
TLS 1.3 on 127.0.0.1) and over the spool, for comparison: several concurrent askers, a key rotation mid-run, a revoked
key's envelopes refused, and certification of the transcripts by a verifier holding only the agents' cards (public
keys), across the rotation. Also the bindings' own checks (unsigned 4xx for forged or malformed requests, Prefer: wait,
polling, SSE; a socket client with a key no card lists, a frame that does not parse, an envelope from another agent than
the channel's) and the transport's latency and throughput without the model (a `get`: no model run).

    uv run python -m tfs.ttl_net_demo build/tfs_msg2/tuned2/step_00147 --root build/ttl_net [--bindings spool,http,socket]
        [--askers 3] [--questions 12] [--bench 40]

Each agent runs its own transport and runtime (`msg_rt.Agent`, serving with worker threads), keys without its identity
key: the identity keys stay with the "operator" (`operator_keys.json`), who signs the cards, rotates and revokes.

Python because the merged model runs on the numpy reference decoder (tfs/model.py) and the bindings need TLS, sockets
and threads (tern has none of them).
"""

import argparse
import json
import os
import shutil
import statistics
import threading
import time
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from . import disk as DK
from . import msg_rt as MR
from . import sft
from . import ttl_net as TN
from .msg_eval import Agents, expect, question
from .msg_sft import AGENTS, _tok, files_of, world

SAM, KIM, ALEX = AGENTS.index("sam"), AGENTS.index("kim"), AGENTS.index("alex")


class Net:
    """Five agents, each on its own transport of `binding` (spool: one shared directory), serving with `workers`
    threads, cards signed by the operator (who alone holds the identity keys), refreshed every `refresh_ms`."""

    def __init__(self, step, root, binding, workers=2, per_sender=2, queue=8, refresh_ms=1000, reply="poll",
                 serve=(100_000, 10_000_000)):
        from .model import ToolModel
        step, self.root, self.binding = Path(step), Path(root), binding
        if self.root.exists():
            shutil.rmtree(self.root)                               # (a fresh run: new keys, logs, spool)
        self.root.mkdir(parents=True)
        tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
        self.tok, self.enc = _tok(tj)
        self.op_path = self.root / "operator_keys.json"
        self.op = MR.create_keys(self.op_path, range(len(AGENTS)), signing=True)    # identity + signing keys k1
        self.directory = TN.Directory(self.root / "directory.json")
        spool = MR.Spool(self.root / "spool") if binding == "spool" else None
        self.agents, self.trs = {}, {}
        for j, a in enumerate(AGENTS):
            tr = spool if spool is not None else (
                TN.HttpTransport(self.directory, reply=reply) if binding == "http" else TN.SocketTransport(
                    self.directory))
            m = ToolModel(step)
            img = self.root / f"{a}.tfs"
            if not img.exists():
                DK.save(img, m.tools.get("msg").lay.v0, [])
            rt = self.op.only(j, identity=False)                     # the runtime: signing keys, no identity key
            MR.save_keys(self.root / "keys" / f"{a}.json", rt)
            ag = MR.Agent(m, j, [i for i in range(len(AGENTS)) if i != j], tr, rt, self.tok, image=img, names=AGENTS,
                          budget=(8, 512), serve=serve, log=self.root / f"{a}.jsonl", net_dir=self.root / "nets" / a,
                          publish=False, card_refresh_ms=refresh_ms)
            ag.set_card(self.op.sign_card(j, ag.card_body()))      # the operator signs the card
            self.agents[j], self.trs[j] = ag, tr
        self.first_cards = {j: a.card for j, a in self.agents.items()}
        for ag in self.agents.values():
            ag.refresh_cards(force=True)                           # every peer's card, before the first message
        for ag in self.agents.values():
            ag.start(workers, per_sender, queue)
        # the msg_eval harness (one user turn at an agent) over these agents
        h = Agents.__new__(Agents)
        h.tok, h.enc, h.root, h.keys, h.tr = self.tok, self.enc, self.root, self.op.public(), None
        h.agents, h.lay, h.tm = self.agents, self.agents[0].lay, sft.template(self.tok)
        self.h = h

    def files(self, w):
        for a in AGENTS:
            DK.save(self.root / f"{a}.tfs", self.h.lay.v0, [(list(p), list(t)) for p, t in
                                                           files_of(self.enc, w[a]).items()])

    def close(self):
        for ag in self.agents.values():
            ag.stop()
        for tr in {id(t): t for t in self.trs.values()}.values():
            if hasattr(tr, "close"):
                tr.close()

    # ---- the operator (who holds the identity keys)
    def rotate(self, j, overlap_ms=None):
        kid = self.op.rotate(j, overlap_ms)
        self.op.sign_card(j, self.agents[j].card_body())
        MR.save_keys(self.op_path, self.op)
        path = self.root / "keys" / f"{AGENTS[j]}.json"
        MR.save_keys(path, self.op.only(j, identity=False))
        self.agents[j].reload_keys(path)                           # the runtime picks up its new key file
        return kid

    def revoke(self, j, kid, reason="compromised", at=None):
        self.op.revoke(j, kid, at=at, reason=reason)
        self.op.sign_card(j, self.agents[j].card_body())
        MR.save_keys(self.op_path, self.op)
        path = self.root / "keys" / f"{AGENTS[j]}.json"
        MR.save_keys(path, self.op.only(j, identity=False))
        self.agents[j].reload_keys(path)

    def verifier(self, cards=None):
        """A third party's keyring: the agents' cards only (public keys)."""
        cards = cards or {j: a.card for j, a in self.agents.items()}
        return MR.Ed25519Keys.from_cards([cards[j] for j in sorted(cards)],
                                         table={c["agent_id"]: j for j, c in cards.items()})


def _questions(rng, w, n, kinds=("1hop", "2hop", "get", "list"), sam_every=0):
    out = []
    for i in range(n):
        kind = kinds[int(rng.integers(len(kinds)))]
        j = SAM if sam_every and i % sam_every == 0 else int(rng.integers(len(AGENTS)))
        pj = int(rng.choice([i for i in range(len(AGENTS)) if i != j]))
        p = AGENTS[pj]
        pool = [a for a in w[p] if a != "friend" and "'s" not in a] or ["pet"]
        x = str(rng.choice(pool))
        out.append((j, kind, p, x))
    return out


def ask_all(net, w, qs, askers, on_half=None):
    """The questions asked by `askers` threads at once (each a user turn at its agent). [row], seconds."""
    rows, lock, todo = [], threading.Lock(), list(enumerate(qs))
    half = threading.Event()

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                n, (j, kind, p, x) = todo.pop(0)
            q = question(kind, p, x)
            t0 = time.time()
            got, dec = net.h.turn(j, q)
            dt = time.time() - t0
            fin = net.h.final(got)
            want = expect(w, AGENTS[j], kind, p, x)
            ctx = dec.decs[0].tokens + got[-1:]
            with lock:
                rows.append({"n": n, "agent": AGENTS[j], "q": q, "want": want, "got": fin, "ok": fin == want,
                             "secs": round(dt, 2), "msgs": len(dec.msgs), "ctx": [int(t) for t in ctx],
                             "pages": [m.get("status") for m in dec.msgs], "t_end": time.time(),
                             "retries": sum(m.get("retries", 0) for m in dec.msgs)})
                if len(rows) * 2 >= len(qs) and not half.is_set():
                    half.set()
    th = [threading.Thread(target=worker, daemon=True) for _ in range(askers)]
    t0 = time.time()
    for t in th:
        t.start()
    if on_half is not None:
        half.wait()
        on_half()
    for t in th:
        t.join()
    return sorted(rows, key=lambda r: r["n"]), time.time() - t0


def bench(net, n, threads):
    """The transport and runtime without the model: `get`s from sam to kim (a file lookup at kim, no decoding),
    one at a time (latency) and from `threads` threads at once (throughput)."""
    a = net.agents[SAM]
    path = net.enc(" pet")
    lat = []
    for _ in range(n):
        t0 = time.perf_counter()
        _page, rec = a.send(KIM, "get", path, 1, MR.Budget(4, 64))
        lat.append(time.perf_counter() - t0)
        assert rec.get("status") == "ok", rec
    done, retries = [], []

    def w():
        for _ in range(n):
            _page, rec = a.send(KIM, "get", path, 1, MR.Budget(4, 64))
            done.append(rec.get("status"))
            retries.append(rec.get("retries", 0))
    th = [threading.Thread(target=w, daemon=True) for _ in range(threads)]
    t0 = time.perf_counter()
    for t in th:
        t.start()
    for t in th:
        t.join()
    secs = time.perf_counter() - t0
    lat.sort()
    return {"n": n, "median_ms": round(1000 * statistics.median(lat), 2), "p90_ms": round(1000 * lat[int(.9 * n)], 2),
            "min_ms": round(1000 * lat[0], 2), f"throughput_{threads}_threads_per_s": round(len(done) / secs, 1),
            "ok": sum(s == "ok" for s in done), "of": len(done),
            "rate_limited_retries": sum(retries)}


def certify_rows(net, rows, verifier):
    """Each transcript against its asker's log, by a verifier holding only cards."""
    out = {"transcripts": 0, "pages": 0, "certified": 0, "failures": []}
    for r in rows:
        j = AGENTS.index(r["agent"])
        c = MR.certify(net.h.lay, r["ctx"], MR.read_log(net.root / f"{r['agent']}.jsonl"), verifier, net.tok)
        out["transcripts"] += 1
        out["pages"] += c["pages"]
        out["certified"] += c["certified"]
        out["failures"] += [[r["n"], AGENTS[j], f] for f in c["failures"]]
        if c["chain"] != "intact":
            out["failures"].append([r["n"], AGENTS[j], c["chain"]])
    return out


def kids_used(net, j):
    """{kid: number of envelopes} agent j signed (its log's sent and replied records)."""
    out = {}
    for r in MR.read_log(net.root / f"{AGENTS[j]}.jsonl"):
        if r.get("event") in ("sent", "replied") and isinstance(r.get("env"), dict):
            out[r["env"]["kid"]] = out.get(r["env"]["kid"], 0) + 1
    return out


def attack(net, stolen, kind="get"):
    """An envelope from sam to kim signed with a stolen key (`stolen`: a keyring holding it), sent the binding's way;
    what kim did with it."""
    ids = net.op.ids()
    env = stolen.sign(MR.envelope(ids[SAM], ids[KIM], kind, net.enc(" pet"), 1, {"calls": 1, "tokens": 8},
                                  vocab=net.agents[SAM].vocab))
    kim = net.agents[KIM]
    n0 = len(kim.records)
    out = {"kid": env["kid"]}
    if net.binding == "http":
        st, body = net.trs[SAM].raw_post(ids[KIM], MR.canon(env))
        out["http"] = [st, json.loads(body)]
    elif net.binding == "socket":
        net.trs[SAM].send(env)                     # on sam's own authenticated channel (its current key)
    else:
        net.trs[SAM].send(env)
    time.sleep(1.0)
    out["kim_log"] = [(r["event"], r.get("error"), r.get("accepted")) for r in kim.records[n0:]
                      if isinstance(r.get("env"), dict) and r["env"].get("id") in (env["id"], None) or
                      (isinstance(r.get("env"), dict) and r["env"].get("reply_to") == env["id"])]
    if hasattr(net.trs[KIM], "errors"):
        out["kim_transport_last_error"] = (net.trs[KIM].errors[-1:] or [None])[0]
    return out


def http_checks(net):
    """The HTTP binding's own cases (docs/ttl_spec.md §9.2 X2)."""
    import http.client
    import ssl
    tr, ids = net.trs[SAM], net.op.ids()
    out = {}
    out["malformed"] = tr.raw_post(ids[KIM], b"{not json")[0]
    forged = net.op.only(ALEX, identity=False).sign(
        MR.envelope(ids[ALEX], ids[KIM], "get", net.enc(" pet"), 1, {"calls": 1, "tokens": 8}))
    forged = {**forged, "from": ids[SAM]}                         # alex's signature, sam's name
    st, body = tr.raw_post(ids[KIM], MR.canon(forged))
    out["forged"] = [st, json.loads(body), "signed" if "sig" in json.loads(body) else "unsigned"]
    out["missing_fields"] = tr.raw_post(ids[KIM], MR.canon({"ttl": "0.1"}))[0]
    url, base = tr._base(ids[KIM])
    host, port = url.split("//")[1].split("/")[0].split(":")
    c = http.client.HTTPSConnection(host, int(port), context=tr.tls.client(False), timeout=10)
    c.putrequest("POST", base + "inbox")                          # (the headers only: refused before the body)
    c.putheader("Content-Type", TN.MEDIA)
    c.putheader("Content-Length", str(MR.MAX_ENVELOPE + 1))
    c.endheaders()
    out["too_large"] = c.getresponse().status
    c.close()
    # Prefer: wait -> 200 with the reply; without -> 202, then the reply by polling; SSE
    env = net.agents[SAM].keys.sign(MR.envelope(ids[SAM], ids[KIM], "get", net.enc(" pet"), 1,
                                                {"calls": 1, "tokens": 8}, vocab=net.agents[SAM].vocab))
    st, body = tr.raw_post(ids[KIM], MR.canon(env), {"Prefer": "wait=10"})
    r = json.loads(body)
    out["prefer_wait"] = [st, r.get("kind"), r.get("status"), net.op.public().verify(r)]
    env = net.agents[SAM].keys.sign(MR.envelope(ids[SAM], ids[KIM], "ask", net.enc(" what is your pet ?"), 1,
                                                {"calls": 1, "tokens": 64}, vocab=net.agents[SAM].vocab))
    st, body = tr.raw_post(ids[KIM], MR.canon(env))
    ev = tr.events(ids[KIM], env["id"])
    st2, _h, b2 = tr._request(url, KIM, "GET", f"{base}replies/{env['id']}")
    out["no_wait"] = [st, json.loads(body)]
    out["sse"] = [e for e, _ in ev]
    out["poll_after"] = [st2, json.loads(b2).get("status")]
    out["unknown_reply"] = tr._request(url, KIM, "GET", f"{base}replies/{'0' * 32}")[0]
    # the card endpoint
    c = http.client.HTTPSConnection(host, int(port), context=ssl._create_unverified_context(), timeout=10)
    c.request("GET", TN.WELL_KNOWN)
    card = json.loads(c.getresponse().read())
    c.close()
    out["well_known_card"] = MR.verify_card(card, pinned={ids[KIM]}) or "valid"
    return out


def socket_checks(net):
    """The socket binding's own cases (§9.2 X3): a client whose key no card lists is refused in the handshake; a
    frame that does not parse, and an envelope from another agent than the channel's, end the connection."""
    import ssl
    import struct
    tr, ids = net.trs[SAM], net.op.ids()
    out = {}
    s = None
    try:
        s = tr.raw_connect(ids[KIM], sk=TN.new_key())
        f, _ = TN.read_frame(s)
        out["unknown_key"] = f"connected: {f}"
    except (ssl.SSLError, OSError, ConnectionError, ValueError) as e:
        out["unknown_key"] = f"refused: {type(e).__name__}"
    finally:
        if s is not None:
            s.close()
    s = tr.raw_connect(ids[KIM])                                  # sam's own key: accepted
    s.sendall(struct.pack(">I", 5) + b"{oops")
    try:
        out["bad_frame"] = "still open" if s.recv(1) else "closed"
    except (ssl.SSLError, OSError, ConnectionError):
        out["bad_frame"] = "closed"
    s.close()
    s = tr.raw_connect(ids[KIM])
    env = net.op.only(ALEX, identity=False).sign(MR.envelope(ids[ALEX], ids[KIM], "get", net.enc(" pet"), 1,
                                                             {"calls": 1, "tokens": 8}))
    s.sendall(TN.frame(env))                                      # alex's genuine envelope on sam's channel
    try:
        out["other_agent_on_channel"] = "still open" if s.recv(1) else "closed"
    except (ssl.SSLError, OSError, ConnectionError):
        out["other_agent_on_channel"] = "closed"
    s.close()
    return out


def run_binding(step, root, binding, askers, nq, nbench, seed=7):
    t_setup = time.time()
    net = Net(step, root, binding)
    out = {"binding": binding, "setup_secs": round(time.time() - t_setup, 1)}
    try:
        rng = np.random.default_rng(seed)
        w = world(rng)
        net.files(w)
        out["bench_get"] = bench(net, nbench, 4)
        # one question at a time (latency), then `askers` at once with a rotation of sam's key half-way
        seq, secs = ask_all(net, w, _questions(rng, w, 4, ("1hop",)), 1)
        out["sequential_1hop"] = {"n": len(seq), "ok": sum(r["ok"] for r in seq),
                                  "median_secs": round(statistics.median(r["secs"] for r in seq), 2)}
        stolen = net.op.only(SAM, identity=False)                 # (a copy of sam's k1, for the attack below)
        rot = {}

        def rotate():
            rot["t"] = MR.now_ms()
            rot["kid"] = net.rotate(SAM)                          # default overlap: refresh_ms + max lifetime
        qs = _questions(rng, w, nq, sam_every=3)                  # sam asks every third (its key rotates)
        rows, secs = ask_all(net, w, qs, askers, on_half=rotate)
        out["concurrent"] = {"askers": askers, "n": len(rows), "ok": sum(r["ok"] for r in rows),
                             "secs": round(secs, 1), "questions_per_min": round(60 * len(rows) / secs, 1),
                             "median_secs": round(statistics.median(r["secs"] for r in rows), 2),
                             "retries": sum(r["retries"] for r in rows)}
        out["rotation"] = {"new_kid": rot.get("kid"), "sam_signed": kids_used(net, SAM),
                           "after_rotation": sum(r["t_end"] * 1000 > rot.get("t", 0) for r in rows)}
        one, secs1 = ask_all(net, w, qs, 1)                      # the same questions, one asker (for comparison)
        out["same_questions_one_asker"] = {"n": len(one), "ok": sum(r["ok"] for r in one), "secs": round(secs1, 1),
                                           "questions_per_min": round(60 * len(one) / secs1, 1),
                                           "median_secs": round(statistics.median(r["secs"] for r in one), 2)}
        rows = rows + [{**r, "n": r["n"] + len(qs)} for r in one]
        out["rows"] = [{k: v for k, v in r.items() if k not in ("ctx", "t_end")} for r in rows]
        # the stolen key still valid (inside the overlap): accepted. Revoked as compromised: refused.
        out["stolen_k1_before_revocation"] = attack(net, stolen)
        net.revoke(SAM, "k1", reason="compromised")
        time.sleep(1.2)                                          # (> refresh_ms: every peer refetches sam's card)
        out["stolen_k1_after_revocation"] = attack(net, stolen)
        if binding == "socket":                                  # and the stolen key as a TLS client key
            import ssl
            sk = Ed25519PrivateKey.from_private_bytes(MR.unb64u(stolen.ssk[SAM]["k1"]))
            try:
                s = net.trs[SAM].raw_connect(net.op.ids()[KIM], sk=sk)
                TN.read_frame(s)
                out["stolen_k1_tls_after_revocation"] = "connected"
                s.close()
            except (ssl.SSLError, OSError, ConnectionError, ValueError) as e:
                out["stolen_k1_tls_after_revocation"] = f"refused: {type(e).__name__}"
        # certification with public keys only: the latest cards (k1 revoked at `at`, k2 active), and the cards from
        # before the rotation (sam's k2 unknown to them)
        allrows = seq + rows
        out["certify_latest_cards"] = certify_rows(net, allrows, net.verifier())
        out["certify_first_cards"] = {k: v for k, v in certify_rows(net, allrows, net.verifier(net.first_cards)).items()
                                      if k != "failures"}                    # (no k2: what needs it fails)
        nok1 = net.verifier()
        nok1.revoked[SAM] = {}                                    # (sam's k1 history dropped: what needs it fails)
        out["certify_without_k1_history"] = {k: v for k, v in certify_rows(net, allrows, nok1).items()
                                             if k != "failures"}
        out["sam_card"] = {"card_version": net.agents[SAM].card["card_version"],
                           "keys": [[k["kid"], k.get("not_before"), k.get("not_after")]
                                    for k in net.agents[SAM].card["keys"]],
                           "revoked": [[r["kid"], r["reason"], r["at"]] for r in net.agents[SAM].card["revoked"]]}
        if binding == "http":
            out["http_checks"] = http_checks(net)
        if binding == "socket":
            out["socket_checks"] = socket_checks(net)
        if binding != "spool":
            out["transport_stats"] = {AGENTS[j]: dict(t.stats) for j, t in net.trs.items()}
            out["transport_errors"] = {AGENTS[j]: t.errors[-5:] for j, t in net.trs.items() if t.errors}
        out["logs_chain"] = {a: MR.check_chain(MR.read_log(net.root / f"{a}.jsonl")) for a in AGENTS}
    finally:
        out["pool"] = {AGENTS[j]: a.stop() for j, a in net.agents.items()}
        net.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--root", required=True)
    ap.add_argument("--bindings", default="spool,http,socket")
    ap.add_argument("--askers", type=int, default=3)
    ap.add_argument("--questions", type=int, default=12)
    ap.add_argument("--bench", type=int, default=40)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = {}
    for b in a.bindings.split(","):
        out[b] = run_binding(a.step, Path(a.root) / b, b, a.askers, a.questions, a.bench)
        print(json.dumps({k: v for k, v in out[b].items() if k != "rows"}, indent=1), flush=True)
    Path(a.root, "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
