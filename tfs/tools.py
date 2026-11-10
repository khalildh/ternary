"""Compiled tools side by side (docs/tfs_tools.md): several tool nets beside one integer hybrid, each with its own block
of special tokens, the reserved-token masks and the readout composed.

A tool is a token block (S ids from `lo`: the ones the model writes, then the reserved ones the tool only forces), a
spec (`spec().feed(t)` -> the forced token after t, or None), and a net exported by a tern program
(examples/wire/fs_net.tern, examples/wire/calc_net.tern on toolnet.tern) that computes, at every position, an output
code (the forced token's id as nb bits of +-1) and a fire bit, both exactly 0 where the tool is silent.

The merged vocabulary is V0 base tokens, then each tool's block; the filesystem's block is the last one (its net's
code width comes from its own layout, which must reach V). With nb = bitlen(V - 1) bits for every tool's code:

    fire'_i = fire_i relu(1 - sum_{j before i} fire_j)              the arbiter: tools in priority order
    code'_i = code_i relu(1 - sum_{j before i} fire_j)              (ReGLUs with trit weights)
    logits  = sat(base + B (Rc @ sum_i code'_i + nb M (1 - sum_i fire'_i)), 32)

Rc (V, nb): every token's code; M (V,): -1 on every tool's reserved tokens. Where every tool is silent the logits are
the base's on the base vocabulary and on every token a model writes, and B nb lower on the reserved ones; where a tool
fires (after the arbiter: at most one) the forced token leads every other by at least 2B minus the base range, with
the masks off. Priority: the filesystem first (its copy of a stored text may contain another tool's call, which is then
quoted, not run), then the rest in their order.

A tool can instead *mask* (mode "mask": the JSON grammar, tfs/jsonmask.py, docs/tfs_json.md): it never fires, and
its net outputs `active` and a deny bit per token class (Mk (V, ncls): every token's class, one-hot). With every
forcing tool's raw fires gating it off (forcing wins, as over the reserved-token mask):

    g        = relu(1 - sum_i fire_i)                                 0 / 1
    logits  += B nb (g active U - Mk @ (g deny))                       U: +1 on the masking tool's reserved tokens

Where it is inactive (active = 0, deny = 0: proved in its net) the logits are bit for bit the forcing tools' alone.
Where it is active and nothing fires, its reserved tokens are lifted out of M, every token of a denied class is B nb
lower and every allowed token keeps its logit exactly (allowed tokens' relative logits are the base's).

tools.json in a merged step directory: {"v0": V0, "V": V, "tools": [{"kind", "lo", "S", "dir", ...}, ...]} in
priority order. A step with only tfs/ (tfs/merge.py before tools.json) is the filesystem alone.
"""

import json
from pathlib import Path

import numpy as np

from tern import intref as R

from . import ask as AK
from . import bignum as BG
from . import bind as BD
from . import calc as C
from . import circuit as CI
from . import echo as EC
from . import fetch as F
from . import fetch2 as F2
from . import fetch3 as F3
from . import dns as DN
from . import dictionary as DI
from . import find as FD
from . import front as FR
from . import jsonmask as JM
from . import msg as MS
from . import net as N
from . import ref
from . import sha_tool as SH
from . import vm as VM
from . import spell as SP

I64 = np.int64
B = N.B


class FsLayout(ref.Layout):
    """tfs/ref.py's layout in a vocabulary that goes on past the filesystem's block: the later tools' tokens are
    ordinary tokens to the filesystem."""

    def kind(self, t):
        return None if t >= self.v0 + ref.S else super().kind(t)

    def is_special(self, t):
        return self.v0 <= t < self.v0 + ref.S

    def reserved(self, t):
        return t < self.v0 + ref.S and super().reserved(t)


FS_TOKEN_IDENTITY = "token-identity-v1"
FS_CANONICAL_BYTES = "utf8-bytes-v2"


class FsTool:
    kind, priority, dirname = "fs", 0, "tfs"

    @staticmethod
    def size(**_):
        return ref.S                     # read when used (tfs/ref.py's layout: 139 tokens since delete)

    def __init__(self, lo, V, path_slots=ref.NS, field_codec=FS_TOKEN_IDENTITY, **_):
        if field_codec not in (FS_TOKEN_IDENTITY, FS_CANONICAL_BYTES):
            raise ValueError("unknown filesystem field codec")
        if field_codec == FS_CANONICAL_BYTES and path_slots != 64:
            raise ValueError("canonical filesystem profile requires64-byte paths")
        self.field_codec = field_codec
        self.lo, self.V, self.S = lo, V, ref.S
        # the code is the merged vocabulary's width: a vocabulary that grows past 2^k (tools after the filesystem's
        # block, e.g. fetch v3: docs/tfs_fetch3.md) widens it and the merge exports the net again at that width
        self.lay = FsLayout(lo, (V - 1).bit_length(), path_slots=path_slots)
        if self.lay.nb != (V - 1).bit_length():
            raise ValueError(f"the filesystem net's code has {self.lay.nb} bits, the vocabulary {V} needs "
                             f"{(V - 1).bit_length()}")
        self.net = None

    def config(self):
        result = {} if self.lay.path_slots == ref.NS else {"path_slots": self.lay.path_slots}
        if self.field_codec != FS_TOKEN_IDENTITY:
            result["field_codec"] = self.field_codec
        return result

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return [t for t in range(self.lo, self.lo + self.S) if self.lay.reserved(t)]

    def export(self, d):
        return N.export(d, self.lo, self.lay.nb if self.lay.nb != (self.lo + ref.S - 1).bit_length() else None,
                        path_slots=self.lay.path_slots)

    def load(self, d):
        self.net = adopt(N.Net(d), self.lay, self.V)
        if self.net.NS != self.lay.path_slots:
            raise ValueError("filesystem path_slots metadata differs from exported graph")
        return self.net

    def spec(self):
        if self.field_codec != FS_TOKEN_IDENTITY:
            raise ValueError("canonical FS requires ABI2 byte replay, not the legacy token spec")
        return ref.Spec(self.lay)


def adopt(net, lay, V):
    """The filesystem's net in vocabulary V: the bounded layout, and embedding rows (code bits only, as for every
    ordinary token) for the tokens after its block."""
    assert net.nb == (V - 1).bit_length()
    net.lay = lay
    if len(net.ftable) < V:
        ids = np.arange(len(net.ftable), V)
        extra = np.zeros((len(ids), net.ftable.shape[1]), I64)
        for b in range(net.nb):
            extra[:, net.fnames.index(f"code{b}")] = 2 * ((ids >> b) & 1) - 1
        net.ftable = np.concatenate([net.ftable, extra])
    return net


class CalcTool:
    kind, priority, dirname = "calc", 1, "calc"
    S = C.S

    @staticmethod
    def size():
        return C.S

    def __init__(self, lo, V, digits=None, minus=None, **_):
        self.lo, self.V = lo, V
        self.lay = C.Layout(lo, digits, minus)
        self.net = None

    def config(self):
        return {"digits": None if self.lay.digits == self.lay.own else self.lay.digits,
                "minus": None if self.lay.minus == self.lay.MINUS else self.lay.minus}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        return C.export(d, self.lay, self.V)

    def load(self, d):
        self.net = CI.Circuit(d, C.features(self.lay), self.V)
        return self.net

    def spec(self):
        return C.Spec(self.lay)


class SortTool:
    """Exact list operations (tfs/sort.py, examples/wire/sort_net.tern, docs/tfs_sort.md)."""
    kind, priority, dirname = "sort", 4, "sort"

    @staticmethod
    def size(**_):
        from . import sort as SO
        return SO.S

    def __init__(self, lo, V, digits=None, **_):
        from . import sort as SO
        self.SO = SO
        self.lo, self.V, self.S = lo, V, SO.S
        self.lay = SO.Layout(lo, digits)
        self.net = None

    def config(self):
        return {"digits": None if self.lay.digits == self.lay.own else self.lay.digits}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        return self.SO.export(d, self.lay, self.V)

    def load(self, d):
        self.net = CI.Circuit(d, self.SO.features(self.lay), self.V)
        return self.net

    def spec(self):
        return self.SO.Spec(self.lay)


class SpellTool:
    """The speller (tfs/spell.py, docs/tfs_spell.md). Its letter table comes from the tokenizer (texts=, at the merge)
    and is saved beside its net (spell.json)."""
    kind, priority, dirname = "spell", 3, "spell"
    S = SP.S

    @staticmethod
    def size(**_):
        return SP.S

    def __init__(self, lo, V, texts=None, letters=None, digits=None, M=SP.M, K=None, **_):
        self.lo, self.V = lo, V
        self.lay = SP.Layout(lo, texts or (), letters, digits, M, K)
        self.net = None

    def config(self):
        return self.lay.config()

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        return SP.export(d, self.lay, self.V)

    def load(self, d):
        self.lay = SP.load_layout(self.lo, d)
        self.net = CI.Circuit(d, SP.features(self.lay), self.V)
        return self.net

    def spec(self):
        return SP.Spec(self.lay)


class MaskCircuit(CI.Circuit):
    """A masking tool's net: tfs/circuit.py's runner, and mask_w.npy (the deny wires of its classes, then active)."""

    def __init__(self, d, features, V):
        super().__init__(d, features, V)
        mw = np.load(Path(d) / "mask_w.npy")
        self.deny_w, self.active_w = mw[:-1], int(mw[-1])

    def mask(self, col):
        """(deny (ncls,), active) from one position's wires (a decoder's cols[t], or vals[:, t])."""
        return np.asarray(col[self.deny_w], I64), int(col[self.active_w])


class _NoForce:
    def feed(self, t):
        return None


class JsonTool:
    """The JSON grammar as a mask (tfs/jsonmask.py, examples/wire/json_net.tern, docs/tfs_json.md)."""
    kind, priority, dirname, mode = "json", 2, "json", "mask"

    @staticmethod
    def size(depth=JM.D_DEFAULT, **_):
        return JM.n_tokens(depth)

    def __init__(self, lo, V, depth=JM.D_DEFAULT, specials=(0, 1, 2, 3, 4), v0=None, **_):
        self.lo, self.V = lo, V
        self.lay = JM.Layout(lo, depth, specials, v0)
        self.S = self.lay.S
        self.net = None

    def config(self):
        return {"depth": self.lay.D, "specials": self.lay.specials}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        return JM.export(d, self.lay, self.V)

    def load(self, d):
        self.net = MaskCircuit(d, JM.features(self.lay), self.V)
        return self.net

    def spec(self):
        return _NoForce()                # it forces nothing

    def mask_spec(self):
        return JM.Spec(self.lay)

    def classes(self):
        """(V, ncls) 0/1: every token's class."""
        Mk = np.zeros((self.V, self.lay.NCLS), I64)
        Mk[np.arange(self.V), [self.lay.cls(t) for t in range(self.V)]] = 1
        return Mk


KINDS = {"fs": FsTool, "calc": CalcTool, "json": JsonTool, "spell": SpellTool, "big": BG.BigTool, "sort": SortTool}
KINDS["vm"] = VM.VmTool                  # the interpreter (tfs/vm.py, docs/tfs_vm.md)
KINDS["fetch"] = F.FetchTool       # the fetch tool (docs/tfs_fetch.md): its block, spec and net are in tfs/fetch.py
KINDS["fetch2"] = F2.Fetch2Tool    # fetch v2 (docs/tfs_fetch2.md): the protocol in the net, after fetch's block
# fetch v3 (docs/tfs_fetch3.md): a text-mode browser (HTML, numbered links, follow, paging) after fetch2's block, and
# its mask part (navigation masking: start points and the current page's links only; off without start points)
KINDS["fetch3"] = F3.Fetch3Tool
KINDS["fetch3_mask"] = F3.Fetch3MaskTool
# DNS in the net (docs/tfs_dns.md): the query, the answer's parse, the address choice and its public check in the
# weights, before fetch v3 / v2 at an allowed call (an option: off unless merged with --tools dns and given a resolver)
KINDS["dns"] = DN.DnsTool
KINDS["dictionary"] = DI.DictionaryTool
# the self-call tool (docs/tfs_ask.md): three parts on one block, the call last in priority, the copy first, the mask
# (ask_copy and ask_mask have no tokens of their own; Toolset.plan adds them with ask: its `companions`)
KINDS["ask"] = AK.AskTool
KINDS["ask_copy"] = AK.AskCopyTool
KINDS["ask_mask"] = AK.AskMaskTool          # (its mask: only the depth's own call opener)
# agent messaging (docs/tfs_msg.md): the call last, the quoted copy first, the mask (agents off the allowlist denied)
KINDS["msg"] = MS.MsgTool
KINDS["msg_copy"] = MS.MsgCopyTool
KINDS["msg_mask"] = MS.MsgMaskTool
# the echo (docs/tfs_echo.md): <|result|> forces an exact copy of the latest tool result's answer span (`Span`, below);
# first in priority, its net built from the other tools' spans
KINDS["echo"] = EC.EchoTool
# SHA-256 round-serial through the context (docs/wire_sha256.md "Calling it from a model"): after the filesystem in
# priority; its net's guard silences it after a quoted call
KINDS["sha"] = SH.ShaTool
# find (docs/tfs_find.md): a keyword search over the latest compact page of fetch v3, its hits forced (links and
# passages); its mask part narrows a follow after a find to the found links (fetch v3's guarantee unchanged)
KINDS["find"] = FD.FindTool
KINDS["find_mask"] = FD.FindMaskTool
# operand binding (docs/tools_unified.md): the model writes a call with reference tokens (<|arg_k|>: the k-th number
# of the question, <|arg_rk|>: of the latest result) and the net forces the call with the exact digits; after the
# copying tools in priority, before the destination tools; its net is built from the toolset (alphabets, spans)
KINDS["bind"] = BD.BindTool
# the front net (docs/tools_front.md, an exploration): one layer in front of the tool nets (spans, quoting, calls,
# numbers, a result registry: published wires, no tokens), and the echo re-expressed on it (the echo's tokens)
KINDS["front"] = FR.FrontTool
KINDS["echo_front"] = FR.EchoFrontTool


class Span:
    """A tool's answer span, for the echo (docs/tfs_echo.md): the tokens strictly between an open (one of `opens`) and
    the close (one of `closes`) after it, when no break (`breaks`) came between; a first token in `lead` is skipped.
    quotes: the span holds text copied from elsewhere (a stored file, an answer, a page), where a <|result|> is quoted,
    not run. A tool declares its spans with a method `echo_spans()` -> [Span], or an entry in SPANS; a tool with none
    can't be echoed (after its output <|result|> forces <|result_none|>). port: the span may instead be held at an
    in-forward port (its first token <|result_held|>), when the echo's block has that token (docs/ttl_port.md)."""

    def __init__(self, opens, closes, breaks=(), lead=(), quotes=False, port=False):
        self.opens, self.closes = {int(x) for x in opens}, {int(x) for x in closes}
        self.breaks = {int(x) for x in breaks} - self.opens - self.closes
        self.lead = {int(x) for x in lead}
        self.quotes = bool(quotes)
        self.port = bool(port)


def _marked(lay, opens, closes, extra=()):
    """A span over a layout's markers: every marker but the open and the close breaks it."""
    return Span(opens, closes, set(lay.markers) | set(extra))


SPANS = {
    # the filesystem's read: the text between <|fs_data|> and <|fs_done|> (its list also ends with done: a break)
    "fs": lambda t, kinds: [Span([t.lay.DATA], [t.lay.DONE],
                                 [x for x in range(t.lo, t.lo + t.S) if x not in (t.lay.DATA, t.lay.DONE)],
                                 quotes=True)],
    "calc": lambda t, kinds: [_marked(t.lay, [t.lay.EQ], [t.lay.DONE])],                   # [minus] digits
    "sort": lambda t, kinds: [_marked(t.lay, [t.lay.GO], [t.lay.DONE], [t.lay.ARG])],       # the answer list
    "spell": lambda t, kinds: [_marked(t.lay, [t.lay.EQ], [t.lay.DONE])],                  # the letters / number
    # bignum: only the answer after <|big_ans|>, never the scratch rows
    "big": lambda t, kinds: [_marked(t.lay, [t.lay.ANS], [t.lay.DONE], [t.lay.ROW, *t.lay.carries])],
    # the interpreter: the digits after <|vm_halt|>
    "vm": lambda t, kinds: [Span([t.lay.HALT], [t.lay.DONE], [t.lay.ERR, t.lay.RUN, t.lay.GO, *t.lay.at, *t.lay.wr])],
    # messaging: the page between <|msg_ans|> and <|msg_done|>, its <|msg_ack|> header skipped; in port mode
    # (docs/ttl_port.md) the page is the arrival <|result_held|> and the reply is held at the port
    "msg": lambda t, kinds: [Span([t.lay.ANS], [t.lay.DONE], [t.lay.OPEN, t.lay.END, t.lay.ERR, t.lay.DENY,
                                                               t.lay.DEEP], lead=[t.lay.ACK], quotes=True, port=True)],
    # the self-call: the copied answer, one span per depth tag (an answer's own calls are tagged deeper)
    "ask": lambda t, kinds: [Span([t.lay.ANS[k]], [t.lay.DONE[k]], quotes=True) for k in sorted(t.lay.ANS)],
    # SHA-256: the 32 digest bytes after <|sha_ans|>, never the rows
    "sha": lambda t, kinds: [_marked(t.lay, [t.lay.ANS], [t.lay.DONE])],
    # fetch v1: the page text; not declared beside fetch v2, v3 or dns (they extend its block: no span)
    "fetch": lambda t, kinds: None if kinds & {"fetch2", "fetch3", "dns"} else [
        Span([t.lay.DATA], [t.lay.DONE], [t.lay.FETCH, t.lay.END, t.lay.ERR, t.lay.DENY], quotes=True)],
}


def spans_of(t, kinds=()):
    """A tool's declared answer spans ([Span]), or None (it can't be echoed). kinds: the toolset's kinds."""
    f = getattr(t, "echo_spans", None)
    if f is not None:
        return f()
    f = SPANS.get(t.kind)
    return f(t, set(kinds)) if f is not None else None


def mode(t):
    return getattr(t, "mode", "force")


def _size(kind, cfg):
    return KINDS[kind].size(**cfg) if cfg else KINDS[kind].size()


def _cfg(e):
    cfg = {k: v for k, v in e.items() if k not in ("kind", "lo", "S", "dir")}
    if e.get("kind") == "bind" and "ku" not in cfg and "S" in e:       # an entry from before the dims were recorded
        cfg.update(BD.dims_for(e["S"]))
    return cfg


def weight_source(step, metadata=None):
    """Resolve a borrowed native circuit bundle without loading its weight arrays.

    Shared by Toolset.load and portable packaging: every hop must retain exactly
    the checkpoint's tool schema, with the existing version and cycle checks.
    """
    weights = Path(step).resolve()
    m = metadata if metadata is not None else json.loads((weights / "tools.json").read_text())
    seen = set()
    while (weights / "native_bundle.json").exists():
        if weights in seen:
            raise ValueError("cycle in native tool weight source references")
        seen.add(weights)
        bundle = json.loads((weights / "native_bundle.json").read_text())
        if bundle.get("version") != 1:
            raise ValueError("unsupported native bundle version")
        source = Path(bundle["tool_weights"])
        weights = (weights / source).resolve() if not source.is_absolute() else source.resolve()
        origin = json.loads((weights / "tools.json").read_text())
        if origin != m:
            raise ValueError("native tool weight source schema differs from checkpoint")
    return weights


def entries(step):
    """A merged step's tools as tools.json entries ([] for a plain hybrid step; the filesystem for a step with tfs/
    only)."""
    step = Path(step)
    if (step / "tools.json").exists():
        return json.loads((step / "tools.json").read_text())["tools"], json.loads((step / "tools.json").read_text())["v0"]
    if (step / "tfs").is_dir():
        v0 = int(np.load(step / "tfs" / "meta.npy")[2])
        return [{"kind": "fs", "lo": v0, "S": int(np.load(step / "tfs" / "meta.npy")[3]), "dir": "tfs"}], v0
    return [], None


class Toolset:
    """The tools of one merged model, in priority order, with the composed readout."""

    def __init__(self, v0, tools, V=None, padding=()):
        self.v0 = v0
        self.tools = sorted(tools, key=lambda t: t.priority)
        self.V = V if V is not None else max([v0, *(t.lo + t.S for t in tools)])
        self.padding = np.asarray(padding, I64)
        if self.padding.size and (self.padding.min() < v0 or self.padding.max() >= self.V):
            raise ValueError("tool vocabulary padding out of range")
        # a tool placed on former padding ids (tfs/bind.py on a native package's padding: scripts/research_tools/
        # bind_step.py) must leave them: the decoder masks every padding id of STEP/padding.npy at the readout, so a
        # block left in the padding list is unwritable by the model (its argmax falls to the nearest unmasked id)
        blocks = {x for t in self.tools for x in range(t.lo, t.lo + t.S)}
        overlap = sorted(int(x) for x in self.padding if int(x) in blocks)
        if overlap:
            raise ValueError(f"tool vocabulary padding overlaps a tool block: ids {overlap[:3]}.. ({len(overlap)}); "
                             f"remove them from the padding (tools.json and padding.npy)")
        self.nb = (self.V - 1).bit_length()
        self.Rc = CI.code_columns(self.V, self.nb)
        self.M = np.zeros(self.V, I64)
        for t in self.tools:
            self.M[list(t.reserved())] = -1
        self.M[self.padding] = -1
        for t in self.tools:             # a tool built from the others (the echo: their spans; find: fetch v3's layout)
            if hasattr(t, "bind"):
                t.bind(self)
        # masking tools: their classes and the lift of their reserved tokens out of M (docs/tfs_json.md)
        self.Mk, self.U = {}, {}
        for t in self.tools:
            if mode(t) == "mask":
                self.Mk[t.kind] = t.classes()
                self.U[t.kind] = np.zeros(self.V, I64)
                self.U[t.kind][list(t.reserved())] = 1

    @staticmethod
    def plan(v0, kinds, configs=None, have=None, start=None, group_size=1, padding=()):
        """Token blocks for tool kinds, in the given order after the blocks of `have` (a merged step's tools.json
        entries, kept at their ids: a tool added to a merged, tuned model leaves the others' ids alone)."""
        configs = configs or {}
        have = list(have or [])
        kinds = [k for k in kinds if k not in {e["kind"] for e in have}]
        assert len(set(kinds)) == len(kinds), "a tool kind twice"
        lo = max([v0, *(e["lo"] + e["S"] for e in have), *([start] if start is not None else [])])
        requested = lo + sum(_size(k, configs.get(k, {})) for k in kinds)
        base = start if start is not None else v0
        V = base + ((requested - base + group_size - 1) // group_size) * group_size
        out = [KINDS[e["kind"]](e["lo"], V, **_cfg(e), v0=v0) for e in have]
        for k in kinds:
            out.append(KINDS[k](lo, V, **configs.get(k, {}), v0=v0))
            for c in getattr(KINDS[k], "companions", ()):     # parts on the same block (no tokens of their own)
                out.append(KINDS[c](lo, V, **configs.get(k, {}), v0=v0))
            lo += _size(k, configs.get(k, {}))
        ts = Toolset(v0, out, V=V, padding=[*padding, *range(requested, V)])
        ts.requested_v = requested
        return ts

    def blocks(self):
        """The tools in token order."""
        return sorted(self.tools, key=lambda t: t.lo)

    def tokens(self):
        return [s for t in self.blocks() for s in t.tokens()]

    def get(self, kind):
        return next((t for t in self.tools if t.kind == kind), None)

    def meta(self):
        return {"v0": self.v0, "V": self.V, "padding": self.padding.tolist(),
                "tools": [{"kind": t.kind, "lo": t.lo, "S": t.S, "dir": t.dirname,
                                                       **t.config()} for t in self.tools]}

    @staticmethod
    def load(step, *, allow_canonical=False):
        """Load raw compiled graphs; canonical profiles require explicit opt-in.

        allow_canonical is for graph-only native preparation. It does not add a
        byte converter to legacy model/spec decoders; use the ABI2 Session there.
        """
        step = Path(step)
        p = step / "tools.json"
        if not p.exists():
            assert (step / "tfs").is_dir(), f"{step}: no tools.json and no tfs/"
            net = N.Net(step / "tfs")
            t = FsTool(net.v0, net.lay.V, path_slots=net.NS)
            t.net = adopt(net, t.lay, t.V)
            return Toolset(net.v0, [t])
        m = json.loads(p.read_text())
        canonical = any(row["kind"] == "fs" and row.get("field_codec", FS_TOKEN_IDENTITY) != FS_TOKEN_IDENTITY
                        for row in m["tools"])
        required_v2 = m.get("native_runtime", {}).get("required") == "skill-session-v2"
        if (canonical or required_v2) and not allow_canonical:
            raise ValueError("canonical FS checkpoint requires ABI2 Session; legacy token loading is disabled")
        # Training checkpoints retain schemas and borrow the immutable exported
        # circuit bundle explicitly, without copying gigabytes at every save.
        weights = weight_source(step, m)
        tools = []
        for e in m["tools"]:
            t = KINDS[e["kind"]](e["lo"], m["V"], **_cfg(e), v0=m["v0"])
            t.load(weights / e["dir"])
            tools.append(t)
        ts = Toolset(m["v0"], tools, V=m["V"], padding=m.get("padding", []))
        assert ts.V == m["V"]
        return ts

    def export(self, step, log=print):
        step = Path(step)
        for t in self.tools:
            info = t.export(step / t.dirname)
            log(info.splitlines()[0])
        (step / "tools.json").write_text(json.dumps(self.meta(), indent=1) + "\n")

    # ---- the composition --------------------------------------------------------------------------------------

    def arbitrate(self, outs):
        """outs: [(code (nb,), fire)] per tool in priority order -> the gated [(code', fire')]: the first firing tool
        keeps its code, every later one is gated off (code relu(1 - sum of earlier fires))."""
        res, before = [], 0
        for code, fire in outs:
            g = max(1 - before, 0)
            res.append((np.asarray(code, I64) * g, int(fire) * g))
            before += int(fire)
        return res

    def bump(self, outs, masks=None):
        """The logit change (V,) Q16 at one position from the tools' raw (code, fire), and for masking tools their
        (deny, active) in `masks` (aligned with self.tools, None for a forcing tool; masks=None: none active)."""
        g = self.arbitrate(outs)
        code = sum(c for c, _ in g)
        fire = sum(f for _, f in g)
        out = B * (self.Rc @ code + self.nb * self.M * (1 - fire))
        if masks is not None:
            gate = max(1 - sum(int(f) for _, f in outs), 0)          # any forcing tool's fire turns masks off
            for t, mk in zip(self.tools, masks):
                if mk is None or mode(t) != "mask":
                    continue
                deny, active = mk
                out = out + B * self.nb * (gate * int(active) * self.U[t.kind] -
                                           self.Mk[t.kind] @ (gate * np.asarray(deny, I64)))
        return out

    def forced(self, toks):
        """The composite spec: per position the forced token of the first tool (priority order) that forces one."""
        specs = [t.spec() for t in self.tools]
        out = []
        for x in toks:
            got = [s.feed(x) for s in specs]
            out.append(next((g for g in got if g is not None), None))
        return out

    def logits(self, base, outs, masks=None):
        return R.sat(base + self.bump(outs, masks), 32)

    def masks_of(self, cols):
        """Per tool (priority order): a masking tool's (deny, active) from its decoder's latest column, else None.
        cols: per tool, its net's wires at this position."""
        return [t.net.mask(c) if mode(t) == "mask" else None for t, c in zip(self.tools, cols)]

    def allowed(self, masks):
        """The tokens a masking tool leaves (a bool (V,)), None where no masking tool is active."""
        ok = None
        for t, mk in zip(self.tools, masks):
            if mk is not None and mode(t) == "mask" and mk[1]:
                a = self.Mk[t.kind] @ (1 - np.asarray(mk[0], I64)) > 0
                ok = a if ok is None else ok & a
        return ok


def copy_tools(src, dst):
    """A merged step's tool nets and tools.json into another step directory (a fine-tuned one: the trainer writes the
    hybrid's weights only)."""
    import shutil
    src, dst = Path(src), Path(dst)
    dirs = [e["dir"] for e in json.loads((src / "tools.json").read_text())["tools"]] if (src / "tools.json").exists() \
        else ["tfs"]
    for d in dirs:
        if not (dst / d).exists():
            shutil.copytree(src / d, dst / d)
    if (src / "tools.json").exists():
        shutil.copyfile(src / "tools.json", dst / "tools.json")


def mixed_session(ts, rng, n_calls=10, vocab=range(1, 12), follow=True):
    """A random transcript for a toolset with the filesystem and the calculator: calculator calls (some malformed),
    filesystem writes (some of whose texts hold a calculator call: read back, the copy quotes it, the arbiter keeps the
    calculator out), reads and lists; every forced token followed."""
    fs, ca = ts.get("fs"), ts.get("calc")
    vocab = list(vocab)
    specs = [t.spec() for t in ts.tools]
    toks, nxt = [], None

    def put(xs):
        nonlocal nxt
        for x in xs:
            while follow and nxt is not None:
                emit(nxt)
            emit(x)

    def emit(x):
        nonlocal nxt
        toks.append(x)
        got = [s.feed(x) for s in specs]
        nxt = next((g for g in got if g is not None), None)

    def calc_call():
        lay = ca.lay
        a, b = C.operand(rng, int(rng.integers(1, 4))), C.operand(rng, int(rng.integers(1, 4)))
        call = lay.call(a, ["add", "sub", "mul", "div"][int(rng.integers(4))], b)
        return call if rng.random() > 0.15 else call[:2] + [lay.EQ]

    paths = [[int(x) for x in rng.choice(vocab, int(rng.integers(1, 3)))] for _ in range(4)]
    put([0])
    for _ in range(n_calls):
        put([int(x) for x in rng.choice(vocab, int(rng.integers(0, 3)))])
        r = rng.random()
        if ca is not None and (fs is None or r < 0.4):
            put(calc_call())
        elif fs is not None:
            lay, p = fs.lay, paths[int(rng.integers(len(paths)))]
            if r < 0.7:
                text = [int(x) for x in rng.choice(vocab, int(rng.integers(0, 4)))]
                if ca is not None and rng.random() < 0.5:
                    text += calc_call()
                put([lay.WRITE, *p, lay.TEXT, *text, lay.END])
            elif r < 0.9:
                put([lay.READ, *p, lay.END])
            else:
                put([lay.LIST, lay.END])
        while follow and nxt is not None:
            emit(nxt)
    return toks
