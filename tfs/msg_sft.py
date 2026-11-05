"""Teaching the toy model to message other agents (docs/tfs_msg.md "A toy run"): SFT data in which agents (copies of one
merged model, each with its own files) answer questions about facts that only another agent's files hold, by messaging
that agent; and the peer's side of every exchange (a received conversation at depth k, its files mounted), which is the
same model answering at that depth.

A failed page says why (layout 2, docs/tfs_msg.md "Why a message failed"): <|msg_fail|> REASON, and the model says the
reason about the agent it messaged ("kim 's agent refused .", "i am out of budget .", "kim did not answer in time .");
a peer's reply that is such a sentence is passed on as it is ("alex 's agent refused ." from kim reaches sam's user).

    (agent sam, its user)  <|user|> what is the pet of kim ? <|end|>
    <|assistant|> <|msg|> <|agent_4|> <|msg_ask|> what is your pet ? <|msg_end|>
                  [<|msg_ans|> <|msg_ack|> <|msg_q|> pet <|msg_q|> <|msg_q|> max <|msg_q|> my pet is max . <|msg_done|>]
                  the pet of kim is max . <|end|>
    (agent kim, received)  BOS <|msg_ctx1|> <|agent_2|> [kim's stubs] <|user|> what is your pet ? <|end|>
    <|assistant|> <|fs_read|> pet <|fs_end|> [<|fs_data|> max <|fs_done|>] my pet is max . <|end|>

The page is the peer's whole reply, copied fully quoted (every tool token as <|msg_q|>). A question about the friend of
an agent goes one level deeper: the agent asks the peer, the peer reads its friend from its own files and asks that
agent in turn (depth 2); a 3-hop question would need depth 3, which the net refuses (<|msg_deep|>), and "i can not tell
." goes back up. The other kinds: "tell P that my X is V ." (put: the peer's runtime stores it as "ME 's X" in its
image), "look up the X of P ." (get: a file of P's image, no model run at P), "what files does P have ?" (list). Facts
are in the agents' files, drawn per session, never in the weights, so every evaluation world is new.

    uv run python -m tfs.msg_sft tokenizer --src MERGED/tokenizer.json --out RUN/tokenizer.json
    uv run python -m tfs.msg_sft data --tokenizer RUN/tokenizer.json --out DATA --sessions 8000

Port mode (docs/ttl_port.md, `--port SHARE`: that share of the sessions, every conversation of a session's tree in it):
a reply that can be held arrives as `<|msg_ans|> <|result_held|> <|msg_done|>` and is stated verbatim by the echo from
the port, attributed: `kim says <|result|> [my pet is max .] <|result_end|>`; a relaying peer does the same, so the asker
says `kim says <|result|> [alex says my pet is luna .] <|result_end|>` (kim's completed echo unwrapped in the held
reply). Failures, put acks, missing files and empty lists are paged as before.

Python: Hugging Face tokenizers, as the other tools' SFT drivers.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from . import disk as DK
from . import echo as EC
from . import msg as M
from . import ref, sft
from . import tools as TL
from . import ttl_port as TP

AGENTS = ["mom", "dad", "sam", "alex", "kim"]              # agent j is <|agent_j|>
ATTRS = ["color", "pet", "city", "food", "car", "book", "song", "game", "drink", "sport", "job", "team"]
NEW_WORDS = ["of", "tell", "that", "told", "look", "up", "does", "has", "no", "could",
             "agent", "refused", "out", "budget", "did", "answer", "in", "time", "reply", "had", "bad", "signature",
             "reach", "keep", "too", "deep", "failed"]
FAIL_TEXT = "i can not tell ."
DONT = "i do not know ."
# what the model says when a page is <|msg_fail|> REASON (P: the agent it messaged)
REASON_TEXT = {
    "peer": "i can not reach {p} .",
    "refused": "{p} 's agent refused .",
    "budget": "i am out of budget .",
    "timeout": "{p} did not answer in time .",
    "sig": "{p} 's reply had a bad signature .",
    "missing": "{p} can not keep files .",
    "deep": "that is too deep .",
    "error": "{p} 's agent failed .",
}
# the error code a toy failure of each reason stands for (the runtime's codes, tfs/msg.py REASON_OF)
REASON_CODE = {"peer": "peer_unknown", "refused": "sender_not_accepted", "budget": "budget_exhausted",
               "timeout": "timeout", "sig": "bad_reply", "missing": "not_found_store", "deep": "depth_exceeded",
               "error": "internal"}


def reason_text(reason, p):
    return REASON_TEXT[reason].format(p=p)


def reason_sentences():
    """Every reason sentence about every agent (a reply that ends with one passes it on)."""
    return {reason_text(r, a) for r in REASON_TEXT for a in AGENTS}


def grow_tokenizer(src, out):
    """A word-level tokenizer.json with the words it lacks put into its [unusedN] slots (ids unchanged)."""
    tj = json.loads(Path(src).read_text())
    vocab = tj["model"]["vocab"]
    free = sorted((i, w) for w, i in vocab.items() if w.startswith("[unused"))
    need = [w for w in NEW_WORDS if w not in vocab]
    assert len(need) <= len(free)
    for (i, old), w in zip(free, need):
        del vocab[old]
        vocab[w] = i
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(tj, ensure_ascii=False))
    return need


def _tok(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    unk = tok.token_to_id("[UNK]")

    def enc(s):
        ids = tok.encode(s, add_special_tokens=False).ids
        assert unk not in ids, f"a word the tokenizer lacks in {s!r}"
        return ids
    return tok, enc


def layout_of(tok, specials=(0, 1, 2, 3, 4)):
    lo = tok.token_to_id("<|msg|>")
    assert lo is not None, "a tokenizer grown by tfs/merge.py --tools msg"
    P = 0
    while tok.token_to_id(f"<|agent_{P}|>") is not None:
        P += 1
    D = 0
    while tok.token_to_id(f"<|msg_ctx{D + 1}|>") is not None:
        D += 1
    layout = 2 if tok.token_to_id("<|msg_r_peer|>") is not None else 1
    lay = M.Layout(lo, P, D, v0=tok.token_to_id("<|fs_write|>"), specials=specials, layout=layout)
    lay.set_held(tok.token_to_id("<|result_held|>"))     # port mode's arrival marker (docs/ttl_port.md), if merged
    return lay


def phrase(chain, subj):
    """'the X of the friend of ... of SUBJ' (chain: friend^n then X; subj a name or 'your'); 'your X' for n = 0 and
    subj 'your'."""
    *fr, x = chain
    if subj == "your" and not fr:
        return f"your {x}"
    s = f"the {x}"
    for i in range(len(fr)):
        s += " of the friend" if i < len(fr) - 1 or subj != "your" else " of your friend"
    return s + ("" if subj == "your" and fr else f" of {subj}")


def world(rng):
    """Every agent's files: {agent: {attr: value words}}, a friend (another agent) for most."""
    out = {}
    for j, a in enumerate(AGENTS):
        f = {}
        for x in rng.choice(ATTRS, int(rng.integers(3, 7)), replace=False):
            f[str(x)] = sft.VALUES[int(rng.integers(len(sft.VALUES)))]
        if rng.random() < 0.85:
            f["friend"] = AGENTS[int(rng.choice([i for i in range(len(AGENTS)) if i != j]))]
        out[a] = f
    return out


def files_of(enc, f):
    """An agent's files as the filesystem's disk: {path ids: text ids} (paths of one or two words)."""
    return {tuple(enc(" " + p)): tuple(enc(" " + v)) for p, v in f.items()}


class Conv:
    """One conversation's tokens and mask, the composite spec run alongside: the msg copy part first, then the
    filesystem (its disk: the agent's mounted files), then the msg call part. pages(to, kind, body) answers its
    messages."""

    def __init__(self, g, lay, fslay, disk, allow, pages, port=False):
        self.g, self.lay = g, lay
        self.elay = g.elay
        self.cache = {}
        self.held = {}                   # port mode: the held reply of the arrival whose <|msg_ans|> is at a

        def once(to, kind, body):            # both msg parts ask for the page at the same <|msg_ans|>: run it once
            k = len(self.ids)
            if k not in self.cache:
                pg = pages(to, kind, body)
                h = TP.hold(lay, self.elay, kind, pg) if port else None
                if h is not None:            # the arrival in the context, the reply at the port
                    self.held[k - 1] = h[1]
                    pg = h[0]
                self.cache[k] = pg
            return self.cache[k]
        self.specs = [M.Spec(lay, allow, once, "copy"), ref.Spec(fslay, disk, strict=False),
                      M.Spec(lay, allow, once, "call")]
        if g.echo is not None:           # the echo first (docs/tfs_echo.md)
            self.specs.insert(0, EC.Spec(g.echo, held=lambda o: self.held.get(o)))
        self.ids, self.mask, self.nxt = [], [], None

    def raw(self, ids, m=0):
        """Tokens fed as they are (a mounted image's stubs, with the acks the net forces after them)."""
        for t in ids:
            self._emit(t, m)

    def _emit(self, t, m):
        self.ids.append(int(t))
        self.mask.append(m)
        got = [s.feed(int(t)) for s in self.specs]
        self.nxt = next((x for x in got if x is not None), None)

    def put(self, ids, m):
        for t in ids:
            self._emit(t, m)
            while self.nxt is not None:
                self._emit(self.nxt, 0)

    def text(self, s, m):
        self.put(self.g.enc(" " + s), m)

    def response(self, end):
        """The forced tokens after the last `end` token."""
        i = len(self.ids) - 1 - self.ids[::-1].index(end)
        return self.ids[i + 1:]


class Gen:
    """The data generator for one world: conversations at every agent, at every depth."""

    def __init__(self, enc, inv, lay, fslay, tm, rng, fail=0.12, elay=None, port=0.0):
        self.enc, self.inv, self.lay, self.fslay, self.tm, self.rng = enc, inv, lay, fslay, tm, rng
        self.elay = elay                 # the echo's layout: lists and looked-up values restated by <|result|>
        self.echo = echo_decl(lay, elay) if elay is not None else None
        self.fail = fail
        self.port_share = port           # the share of sessions in port mode (docs/ttl_port.md)
        self.port = False
        self.docs = []
        self.sentences = sorted({tuple(enc(" " + x)) for x in reason_sentences()}, key=len, reverse=True)

    def new_world(self):
        self.w = world(self.rng)
        self.allow = {}
        for j, a in enumerate(AGENTS):
            peers = [i for i in range(len(AGENTS)) if i != j]
            if self.rng.random() < 0.3:          # an agent with a peer off its allowlist
                peers.remove(int(self.rng.choice(peers)))
            self.allow[a] = peers

    def word(self, i):
        return self.inv[int(i)]

    def conv(self, me, depth, sender):
        lay = self.lay
        disk = files_of(self.enc, self.w[me])
        c = Conv(self, lay, self.fslay, disk, self.allow[me], lambda to, kind, body: self.page(me, depth, to, kind,
                                                                                              body), self.port)
        c.put(lay.head(depth, sender), 0)
        c.raw(DK.mount_prefix(self.fslay, list(disk)))
        return c

    # ---- a peer's side: the page the runtime pages in
    def page(self, me, depth, to, kind, body):
        lay, enc = self.lay, self.enc
        if self.rng.random() < self.fail * (2 if kind == "put" else 1):     # a failure, with its reason (layout 2)
            rs = [r for r in M.REASONS if r != "missing"]
            if kind == "put" and self.rng.random() < 0.5:   # (only a put meets a peer without a store)
                rs = ["missing"]
            return lay.fail(REASON_CODE[rs[int(self.rng.integers(len(rs)))]])
        peer = AGENTS[to]
        f = self.w[peer]
        if kind == "ask":
            q = " ".join(self.word(i) for i in body)
            c = self.conv(peer, depth + 1, AGENTS.index(me))
            c.put([self.tm["user"], *body, self.tm["end"], self.tm["assistant"]], 0)
            self.reply_in(c, peer, q)
            c.put([self.tm["end"]], 1)
            self.docs.append((c.ids, c.mask))
            rep = c.ids[c.ids.index(self.tm["assistant"], len(lay.head(depth + 1, 0))) + 1:-1]
            return [lay.ACK, *lay.content(rep)]
        if kind == "get":
            key = " ".join(self.word(i) for i in body)
            v = f.get(key)
            return [lay.ACK, *(enc(" " + v) if v else [lay.NONE])]
        if kind == "list":
            out = [lay.ACK]
            for i, p in enumerate(f):
                out += ([lay.SEP] if i else []) + enc(" " + p)
            return out
        return [lay.ACK]                                   # put: stored (the runtime's job)

    # ---- the model's side
    def failed(self, c, res, to, other):
        """After a response res that is not <|msg_ans|> <|msg_ack|>: the reason's sentence for a failed page that has
        one, else `other`."""
        lay = self.lay
        if res[:2] == [lay.ANS, lay.FAIL] and len(res) > 3 and res[2] in lay.reason_of:
            c.text(reason_text(lay.reason_of[res[2]], AGENTS[to]), 1)
        else:
            c.text(other, 1)

    def passed_on(self, page):
        """The reason sentence a page (a peer's reply) ends with, as its ids, or None."""
        for sn in self.sentences:
            if len(page) >= len(sn) and tuple(page[-len(sn):]) == sn:
                return list(sn)
        return None

    def ask_and_restate(self, c, to, chain, say, dont=None):
        """Message `to` the question about chain (in 'your' form), then restate the answer about `say`."""
        lay = self.lay
        q = f"what is {phrase(chain, 'your')} ?"
        c.put(lay.call(to, "ask", self.enc(" " + q)), 1)
        res = c.response(lay.END)
        if self.elay is not None and res[:2] == [lay.ANS, self.elay.HELD]:     # port mode: stated from the port
            c.text(f"{AGENTS[to]} says", 1)
            c.put([self.elay.RES], 1)
            return
        if res[:2] != [lay.ANS, lay.ACK]:
            self.failed(c, res, to, FAIL_TEXT)
            return
        page = res[2:-1]
        dot = self.enc(" .")[0]
        tail = self.passed_on(page)
        if tail is not None:                             # the peer's own failure, passed on
            c.put(tail, 1)
        elif len(page) >= 3 and page[-1] == dot and self.word(page[-3]) == "is":
            c.text(f"{say} is", 1)
            c.put([page[-2]], 1)
            c.text(".", 1)
        elif page[-2:] == self.enc(" know ."):
            c.text(dont or f"i do not know {say} .", 1)
        else:
            c.text(FAIL_TEXT, 1)

    def reply_in(self, c, me, q):
        """A received conversation's reply to 'what is ... your ... ?'."""
        words = q.split()
        assert words[:2] == ["what", "is"] and words[-1] == "?"
        n_friend = words.count("friend")
        x = words[3]                                     # what is your X ? / what is the X of ... your friend ?
        if n_friend == 0:
            c.put([self.fslay.READ, *self.enc(" " + x), self.fslay.END], 1)
            res = c.response(self.fslay.END)
            if self.fslay.kind(res[0]) == "data":
                c.text(f"my {x} is", 1)
                c.put(res[1:-1], 1)
                c.text(".", 1)
            else:
                c.text(DONT, 1)
            return
        c.put([self.fslay.READ, *self.enc(" friend"), self.fslay.END], 1)
        res = c.response(self.fslay.END)
        if self.fslay.kind(res[0]) != "data" or self.word(res[1]) not in AGENTS or len(res) != 3:
            c.text(DONT, 1)
            return
        fr = self.word(res[1])
        chain = ["friend"] * (n_friend - 1) + [x]
        self.ask_and_restate(c, AGENTS.index(fr), chain, phrase(chain, fr), DONT)

    def top(self):
        """A user's session at a random agent: 1..3 turns."""
        rng, lay, tm, enc = self.rng, self.lay, self.tm, self.enc
        self.new_world()
        self.port = self.port_share > 0 and rng.random() < self.port_share
        me = AGENTS[int(rng.integers(len(AGENTS)))]
        c = self.conv(me, 0, None)
        others = [a for a in AGENTS if a != me]
        for t in range(int(rng.integers(1, 4))):
            if t:
                c.put([tm["end"]], 1)
            c.put([tm["user"]], 0)
            r = rng.random()
            p = others[int(rng.integers(len(others)))]
            to = AGENTS.index(p)
            f = self.w[p]
            x = str(rng.choice(list(f) if rng.random() < 0.85 else ATTRS))
            if x == "friend":
                x = str(rng.choice(ATTRS))
            if r < 0.42:                                  # 1 hop
                c.text(f"what is the {x} of {p} ?", 0)
                c.put([tm["end"], tm["assistant"]], 0)
                self.ask_and_restate(c, to, [x], f"the {x} of {p}")
            elif r < 0.62:                                # 2 hops: the peer asks its friend
                c.text(f"what is {phrase(['friend', x], p)} ?", 0)
                c.put([tm["end"], tm["assistant"]], 0)
                self.ask_and_restate(c, to, ["friend", x], phrase(["friend", x], p))
            elif r < 0.68:                                # 3 hops: beyond the depth limit
                ch = ["friend", "friend", x]
                c.text(f"what is {phrase(ch, p)} ?", 0)
                c.put([tm["end"], tm["assistant"]], 0)
                self.ask_and_restate(c, to, ch, phrase(ch, p))
            elif r < 0.76:                                # put
                v = sft.VALUES[int(rng.integers(len(sft.VALUES)))]
                c.text(f"tell {p} that my {x} is {v} .", 0)
                c.put([tm["end"], tm["assistant"]], 0)
                c.put(lay.call(to, "put", enc(" " + x), enc(" " + v)), 1)
                res = c.response(lay.END)
                if res[:2] == [lay.ANS, lay.ACK]:
                    c.text(f"ok , i told {p} .", 1)
                else:
                    self.failed(c, res, to, f"i could not tell {p} .")
            elif r < 0.84:                                # get
                c.text(f"look up the {x} of {p} .", 0)
                c.put([tm["end"], tm["assistant"]], 0)
                c.put(lay.call(to, "get", enc(" " + x)), 1)
                res = c.response(lay.END)
                if self.elay is not None and res[:2] == [lay.ANS, self.elay.HELD]:     # port mode
                    c.text(f"the {x} of {p} is", 1)
                    c.put([self.elay.RES], 1)
                    c.text(".", 1)
                elif res[:2] == [lay.ANS, lay.ACK] and res[2] != lay.NONE:
                    c.text(f"the {x} of {p} is", 1)
                    c.put([self.elay.RES] if self.elay else res[2:-1], 1)     # the echo forces the value
                    c.text(".", 1)
                elif res[:2] == [lay.ANS, lay.ACK]:
                    c.text(f"i do not know the {x} of {p} .", 1)
                else:
                    self.failed(c, res, to, FAIL_TEXT)
            elif r < 0.9:                                 # list
                c.text(f"what files does {p} have ?", 0)
                c.put([tm["end"], tm["assistant"]], 0)
                c.put(lay.call(to, "list"), 1)
                res = c.response(lay.END)
                if self.elay is not None and res[:2] == [lay.ANS, self.elay.HELD]:     # port mode
                    c.text(f"{p} has", 1)
                    c.put([self.elay.RES], 1)
                    c.text(".", 1)
                elif res[:2] == [lay.ANS, lay.ACK] and len(res) > 3:
                    c.text(f"{p} has", 1)
                    if self.elay is not None:                         # the echo forces the list (<|msg_sep|> kept)
                        c.put([self.elay.RES], 1)
                    else:
                        for t2 in res[2:-1]:
                            c.put(enc(" ,") if t2 == lay.SEP else [t2], 1)
                    c.text(".", 1)
                elif res[:2] == [lay.ANS, lay.ACK]:
                    c.text(f"{p} has no files .", 1)
                else:
                    self.failed(c, res, to, FAIL_TEXT)
            elif r < 0.96:                                # its own file
                x = str(rng.choice(list(self.w[me]) if rng.random() < 0.8 else ATTRS))
                c.text(f"what is my {x} ?", 0)
                c.put([tm["end"], tm["assistant"]], 0)
                c.put([self.fslay.READ, *enc(" " + x), self.fslay.END], 1)
                res = c.response(self.fslay.END)
                if self.fslay.kind(res[0]) == "data":
                    c.text(f"your {x} is", 1)
                    c.put(res[1:-1], 1)
                    c.text(".", 1)
                else:
                    c.text(f"i do not know your {x} .", 1)
            else:
                a, b = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                c.text(a, 0)
                c.put([tm["end"], tm["assistant"]], 0)
                c.text(b, 1)
        c.put([tm["end"]], 1)
        self.docs.append((c.ids, c.mask))


def echo_decl(lay, elay):
    """The echo's declarations for the toy agents' toolset (the filesystem, messaging, the echo)."""
    V = elay.lo + elay.S
    ts = TL.Toolset(lay.v0, [TL.FsTool(lay.v0, V), M.MsgTool(lay.lo, V, lay.P, lay.D, specials=lay.specials,
                                                                v0=lay.v0, layout=lay.layout),
                             EC.EchoTool(elay.lo, V, port=elay.HELD is not None)])
    assert ts.V == V, "the echo's block is not right after messaging's"
    return ts.get("echo").decl


def build(tokenizer_path, out, sessions, valid, seed=0, echo=True, port=0.0):
    tok, enc = _tok(tokenizer_path)
    lay, tm = layout_of(tok), sft.template(tok)
    elay = EC.layout_of(tok) if echo else None          # restate lists and values through the echo when merged
    assert not port or (elay is not None and elay.HELD is not None), "--port: a tokenizer with <|result_held|>"
    fslay = TL.FsLayout(lay.v0)
    inv = {i: w for w, i in tok.get_vocab().items()}
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, n in (("train", sessions), ("valid", valid)):
        g = Gen(enc, inv, lay, fslay, tm, rng, elay=elay, port=port)
        for _ in range(n):
            g.top()
        ids = [t for d, _ in g.docs for t in d]
        mask = [m for _, ms in g.docs for m in ms]
        np.asarray(ids, np.uint16).tofile(out / f"{name}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{name}.mask.bin")
        lens = [len(d) for d, _ in g.docs]
        stats[name] = {"sessions": n, "docs": len(g.docs), "tokens": len(ids), "trained": int(np.sum(mask)),
                       "max_doc": max(lens), "over_256": sum(x > 256 for x in lens)}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "msg-sft", "lo": lay.lo, "P": lay.P, "D": lay.D, "port": port, **stats},
                                              indent=1))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a0 = sub.add_parser("tokenizer")
    a0.add_argument("--src", required=True)
    a0.add_argument("--out", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=8000)
    a1.add_argument("--valid", type=int, default=200)
    a1.add_argument("--no-echo", action="store_true", help="retype lists and values even if the tokenizer has "
                    "<|result|>")
    a1.add_argument("--port", type=float, default=0.0, help="the share of sessions in port mode (docs/ttl_port.md): "
                    "replies held at the echo's port, stated by <|result|>")
    a = ap.parse_args()
    if a.cmd == "tokenizer":
        print("added:", " ".join(grow_tokenizer(a.src, a.out)))
    else:
        print(json.dumps(build(a.tokenizer, a.out, a.sessions, a.valid, echo=not a.no_echo, port=a.port)))


if __name__ == "__main__":
    main()
