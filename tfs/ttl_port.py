"""TTL replies through a port, stated with the echo (docs/ttl_port.md): an option beside token-level TTL (the default).

Token-level TTL (docs/tfs_msg.md, docs/ttl_spec.md): the peer's reply is paged into the asker's copy head and copied,
quoted, into the asker's context (`<|msg_ans|> <|msg_ack|> quote(REPLY) <|msg_done|>`); then the model restates it. In a
relay chain (A asks B, B asks C, the answer passes back up) the reply then occupies context twice per hop. Port mode:

    <|msg|> TO KIND BODY <|msg_end|>  ->  <|msg_ans|> <|result_held|> <|msg_done|>     the arrival: 3 tokens
    ... the model writes <|result|>   ->  HELD <|result_end|>                          copied from the port

The reply is **not** copied in. The runtime (msg_rt.Pager, port mode) pages only the arrival marker `<|result_held|>`
(the echo block's fourth token, a header token of the receiving runtime's pages) and puts the held reply into a
capability (`MsgHeld`, tfs/io_ops.py's pattern: live, logged, refused under the training guard). The echo's net
(examples/wire/echo_net.tern, its port groups) reads a span whose first token is `<|result_held|>` from a virtual region
(VBP + i) of its copy head `echo_src`; that head is a **port** (`echo_port`): the address is served from the
capability, the held reply's i-th token, then the terminator, at which the net forces `<|result_end|>`. The reply
enters the context once, as the answer.

The held reply (`hold`) is a function of the request's kind and the page msg_rt.derive_page computes from the signed
reply, so `certify` recomputes it:
- ask: the reply's **final statement**, quoted: completed echoes in the reply (`<|result|> X <|result_end|>`, a peer
  that itself stated a reply or a file through the echo) unwrapped to X (`unwrap`: nested echo, the relay case), then
  quote() (every tool token, chat-template token and header token of a peer's reply is `<|msg_q|>`), then the tokens
  after the last `<|msg_q|>` (the peer's own tool traffic is not held: the log keeps the whole signed reply), then
  `<|msg_cut|>` if the reply was cut;
- get: the file's text (quoted); list: the paths joined by `<|msg_sep|>`;
- anything else is paged as in token-level mode (the model must read it to answer): a failure `<|msg_fail|> REASON`,
  a put's ack, a get's `<|msg_ack|> <|msg_none|>`, an empty list, an ask with no final statement.

So quoting is applied before any head reads the reply (the port serves quoted tokens only), and the held reply holds
no `<|result|>`, no call opener and no reserved token but messaging's own header tokens (`<|msg_sep|>`,
`<|msg_cut|>`): the echo (first in priority) copies it exactly and nothing in it can act.

    io = IO.IO(MsgHeld(), log="io.jsonl")                 # the capability; IO() without it: no port mode
    agent = msg_rt.Agent(..., port=True)                  # its pagers page arrivals, the replies held in io's MsgHeld
    dec = model.decoder(mount=..., io=io); dec.msg = agent.pager()
    certify(lay, decl, toks, log, keys, io_log="io.jsonl")   # pages, arrivals and every stated reply

Python because it is glue to tfs/net.py's decoders and msg_rt's runtime (the nets are tern's).
"""

import numpy as np

from . import echo as EC
from . import io_ops as IO
from . import msg as M

LBIG = 16383                     # echo_net.tern LBIG: a held span's L (beyond every held reply)


def unwrap(elay, ids):
    """A reply's ids with every completed echo `<|result|> X <|result_end|>` (no <|result|> in X) replaced by X: the
    echo's copy is X, so a relayed reply that itself used the echo reads as its copied text. Anything else (an echo left
    open, a lone <|result_end|>, <|result_none|>) is kept, and quote() makes it <|msg_q|>."""
    ids = [int(t) for t in ids]
    out, i = [], 0
    while i < len(ids):
        if ids[i] == elay.RES:
            j = next((k for k in range(i + 1, len(ids)) if ids[k] in (elay.RES, elay.END)), None)
            if j is not None and ids[j] == elay.END:
                out += ids[i + 1:j]
                i = j + 1
                continue
        out.append(ids[i])
        i += 1
    return out


def hold(lay, elay, kind, page):
    """(arrival, held) for a page in port mode, or None (the page goes in as in token-level mode). page: the derived
    page (msg_rt.derive_page; its content already through Layout.content). arrival = [<|result_held|>]."""
    if elay is None or getattr(elay, "HELD", None) is None or not page or page[0] != lay.ACK:
        return None
    body = [int(t) for t in page[1:]]
    if kind == "ask":
        cut = body[-1:] == [lay.CUT]               # (a peer's own <|msg_cut|> is <|msg_q|> after content())
        if cut:
            body = body[:-1]
        q = lay.quote(unwrap(elay, body))
        last = max((i for i, t in enumerate(q) if t == lay.Q), default=-1)
        held = q[last + 1:]
        if not held:
            return None
        held += [lay.CUT] if cut else []
    elif kind == "get":
        if not body or body == [lay.NONE]:
            return None
        held = lay.quote(body)
    elif kind == "list":
        if not body:
            return None
        held = lay.quote(body)
    else:
        return None
    held = [lay.Q if t == elay.HELD else int(t) for t in held][:M.PAGEMAX]
    return [elay.HELD], held


def safe(lay, elay, held):
    """Whether a held reply keeps the guarantee: only base-vocabulary text (no chat-template id), <|msg_q|> and
    messaging's header tokens other than the arrival marker (never a <|result|>, a call opener, a reserved token of
    another tool)."""
    hdr = set(lay.header) - {elay.HELD}
    return all((0 <= t < lay.v0 and t not in lay.specials) or t == lay.Q or t in hdr for t in held)


# ---- the capability and the port ----------------------------------------------------------------------------------

class MsgHeld(IO.Capability):
    """The replies a messaging runtime received in port mode, held for the echo's port: `hold(a, ids)` (the runtime, at
    the arrival whose <|msg_ans|> is at position a); op msg.held [a] -> the held ids. Read-only for the forward pass;
    a position no reply was held for is denied (the port then serves its terminator: an empty copy)."""
    ops = ("msg.held",)

    def __init__(self):
        self.store = {}

    def hold(self, a, ids):
        self.store[int(a)] = [int(t) for t in ids]

    def run(self, op, args):
        a = int(args[0])
        if a not in self.store:
            raise IO.Denied(f"no reply held at {a}")
        return list(self.store[a])

    def describe(self):
        return {"kind": "MsgHeld", "held": len(self.store)}


def wire_depth(net, w):
    """The level at which a wire is computed (an op's output or a head's)."""
    d = net.op_d[np.nonzero(net.op_w == w)[0]]
    if len(d):
        return int(d.max())
    return next(int(h.depth) for h in net.heads if w in list(h.o))


def echo_port(net, io, decl):
    """The echo's port: its copy head `echo_src` (address VBP + i, i = p - r) while the trigger wire `port_trig` is 1
    (the latest <|result|> is live, its span good, held at the port, and not ended). The first served position of an
    echo (r itself) asks the capability once for the reply held at the span's open (msg.held [o], logged); every
    position then reads its i-th token, and the terminator (<|result_held|>, the TERM flag) past its end."""
    trig = int(net.names["port_trig"])
    h = next(x for x in net.heads if x.name == "echo_src")
    assert wire_depth(net, trig) < h.depth, "the port's trigger must be computed before its head"
    res, term = decl["lo"], decl["held"]
    st = {"r": None, "held": []}

    def device(dec, addr, t, tok):
        if tok == res or st["r"] is None:
            toks = list(dec.tokens) + [int(tok)]
            r = max(j for j in range(t + 1) if toks[j] == res)
            if st["r"] != r:
                got = []
                EC.span_before(decl, toks, r, held=lambda o: got.append(o) or [])
                ids = io.call(t, "echo", "msg.held", [got[0]]) if got else None
                st["r"], st["held"] = r, [int(x) for x in ids] if ids is not None else []
        i = addr - EC.VBP
        return st["held"][i] if i < len(st["held"]) else term

    return IO.Port(net, "echo_src", EC.VBP, EC.VBP + LBIG + 1, device, trigger=trig)


def attach(fdec, io):
    """The echo's port on a merged decoder whose echo has <|result_held|> (None without)."""
    d = fdec.dec("echo")
    ec = fdec.m.tools.get("echo")
    if d is None or ec is None or ec.lay.HELD is None or "port_trig" not in d.net.names:
        return None
    p = d.ports["echo_src"] = echo_port(d.net, io, ec.decl)
    return p


def capability(fdec):
    """The decoder's MsgHeld (port mode), or None."""
    io = getattr(fdec, "io", None)
    return None if io is None else io.caps.get("msg.held")


# ---- certification --------------------------------------------------------------------------------------------------

def echoes(decl, toks):
    """[(r, o, copied)] of every live <|result|> at r in a transcript whose span is held at a port (o: the open of the
    arrival it copies from; copied: the tokens after r up to the next <|result_end|>, or None if none follows)."""
    out = []
    toks = [int(t) for t in toks]
    for r, t in enumerate(toks):
        if t != decl["lo"] or not EC.live_at(decl, toks, r):
            continue
        got = []
        sp = EC.span_before(decl, toks[:r + 1], r, held=lambda o, got=got: got.append(o) or [])
        if sp is None or not got:
            continue
        e = next((j for j in range(r + 1, len(toks)) if toks[j] == decl["lo"] + 1), None)
        out.append((r, got[0], toks[r + 1:e] if e is not None else None))
    return out


def certify(lay, decl, toks, log, keys=None, tok=None, anchor=None, io_log=None):
    """msg_rt.certify for a transcript with port-mode arrivals (docs/ttl_port.md): every page and every arrival
    certified as there (an arrival: a `received` record whose page's hold() is (this arrival, H), the reply verifying,
    its sent message the transcript's), and every **stated reply** (a live <|result|> whose span is held at an
    arrival) equal to the H of the arrival it copies from, then <|result_end|>. With io_log (the decoder's I/O log):
    its chain verified, and every arrival's msg.held entry (args [its <|msg_ans|>'s position]) holding exactly H.
    Returns msg_rt.certify's dict plus {arrivals, stated, stated_ok, stated_failures, io}."""
    from . import msg_rt as MR
    elay = EC.Layout(decl["lo"], decl.get("held") is not None)
    st = echoes(decl, toks)
    said = {}                                    # what the transcript states from each arrival (its first echo)
    for r, o, copied in st:
        said.setdefault(o, copied)

    def held_of(kind, page, pos):
        # an arrival is the same 3 tokens for every held reply: the record certified for it must also be the one
        # whose held reply the transcript states (another genuine reply to an identical message is not this one)
        h = hold(lay, elay, kind, page)
        if h is None or (pos in said and said[pos] is not None and list(h[1]) != list(said[pos])):
            return None
        return h
    out = MR.certify(lay, toks, log, keys, tok, anchor, held=held_of)
    held = {int(a): h for a, h in out.pop("held_pages", [])}
    out["arrivals"] = len(held)
    out["stated"], out["stated_ok"], out["stated_failures"] = len(st), 0, []
    for r, o, copied in st:
        if o not in held:
            out["stated_failures"].append([r, "the arrival it copies is not certified"])
        elif copied is None:
            out["stated_failures"].append([r, "no <|result_end|> after it"])
        elif copied != held[o]:
            out["stated_failures"].append([r, "the stated reply is not the held reply"])
        else:
            out["stated_ok"] += 1
    if io_log is not None:
        try:
            ents = IO.read_log(io_log) if not isinstance(io_log, list) else io_log
            IO.verify(ents)
            got = {}
            for e in ents:
                if e.get("op") == "msg.held" and e.get("status") == "ok":
                    got.setdefault(int(e["args"][0]), []).append(e["result"])
            bad = [a for a, h in held.items() if a in got and any(list(x) != h for x in got[a])]
            out["io"] = "ok" if not bad else f"msg.held differs from the certified reply at {bad}"
        except ValueError as x:
            out["io"] = str(x)
    return out
