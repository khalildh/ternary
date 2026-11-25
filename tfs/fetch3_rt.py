"""Fetch v3's runtime (docs/tfs_fetch3.md): v2's pipe (tfs/fetch2_rt.py Pipe: connect, send exactly the net's bytes,
page back exactly the bytes received, the allowlist and public-address checks again, caps, log, cache), driven by the
fetch3 net's <|h_send|>. Everything v3 adds (HTML, links, follow, paging) is in the net; the runtime adds nothing for
it: a follow's request is a request block like any other, and a page's next segment reads the tape already paged in.

    pipe = fetch2_rt.Pipe(allow, cache="pages.tfs", log="fetch3.jsonl")
    pager = enable(model, allow, pipe, starts=["https://en.wikipedia.org/wiki/Main_Page"])
    dec = model.decoder(); dec.fetch = pager

`starts` turns the mask part on (navigation masking): the model can then only spell a start point in a call and only
name a link of the current page in a follow. Python here is glue (the net exports, the pipe).
"""

import tempfile
from pathlib import Path

from . import fetch as F
from . import fetch2 as F2
from . import fetch2_rt as FR2
from . import fetch3 as F3


class Pager(FR2.Pager):
    """v2's pager on the fetch3 net: after a step at which its <|h_send|> survived the arbiter, the request block is
    read from the context, sent, and the response's tape paged into the net's copy head."""

    def __init__(self, tools, pipe):
        self.tools, self.pipe = tools, pipe
        self.i = next(i for i, t in enumerate(tools.tools) if t.kind == "fetch3")
        self.tool = tools.tools[self.i]


def enable(model, allow, pipe=None, starts=None, net_dir=None, agent=None):
    """Give a merged model's fetch3 parts the allowlist `allow` and the start points `starts` (their nets built again
    when they differ; fetch2's too, so the arbiter's other nets agree) and return the Pager for `pipe` (None: no
    runtime; with an empty allowlist every call is denied and nothing is sent)."""
    t = model.tools.get("fetch3")
    if t is None:
        raise ValueError("the model has no fetch3 tool (tfs.merge --tools fetch3)")
    allow = F.parse_allow(allow)
    starts = F3.check_starts(starts or [], allow)
    base = Path(net_dir or tempfile.mkdtemp(prefix="tfs_fetch3_net_"))
    for kind in ("fetch2", "fetch3", "fetch3_mask"):
        p = model.tools.get(kind)
        if p is None:
            continue
        if agent is not None and F2.check_agent(agent) != p.lay.agent:      # the User-Agent baked into the nets
            p.lay.agent = agent
            p.net = None
        same = p.allow == allow and getattr(p, "starts", starts) == starts
        if same and p.net is not None:
            continue
        p.allow = allow
        if hasattr(p, "starts"):
            p.starts = starts
        d = base / kind
        p.export(d)
        p.load(d)
    return Pager(model.tools, pipe) if pipe is not None else None


def for_chat(model, tok, allow=None, cache=None, log=None, starts=None, agent=None, **caps):
    """The chat backend's runtime for a model with fetch3 (tfs/fetch_rt.py for_chat hands over): (Pager or None, the
    allowed origins). Off unless origins are given: the nets then deny every call. Never the tests' exceptions."""
    allow = F.parse_allow(allow)
    if not allow:
        enable(model, [], agent=agent)
        return None, []
    pipe = FR2.Pipe(allow, cache=cache, log=log, v0=model.tools.v0, **caps)
    return enable(model, allow, pipe, starts, agent=agent), allow


def page_of(lay, toks):
    """The latest page in a transcript as a reader sees it (tfs/fetch3.py Layout.page_text after its <|h_hend|>)."""
    h = max((i for i, t in enumerate(toks) if t == lay.HEND), default=None)
    return None if h is None else lay.page_text(toks[h + 1:])


__all__ = ["Pager", "enable", "for_chat", "page_of", "F2"]
