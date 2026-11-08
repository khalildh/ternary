"""The action protocol (docs/tfs_act.md): one token block, `<|act_*|>`, through which a model lists tools, calls them
through one interface, spawns children (the same weights, a private context each), receives their answers and
returns its own; a host runtime (tfs/act_rt.py) executes the actions.

This is a HOST protocol, not a compiled net: no wire circuit forces these tokens. The runtime writes every
runtime-owned token itself (feeding it to the decoder as a forced token, loss mask 0 in SFT data). The block is new:
a checkpoint has no trained support for it until it is prepared (`prepare`: E grows by the block's rows) and then
fine-tuned on act traces (`write_sft`). Nothing here claims a pretrained or merged model already speaks it.

The action choice is the model's ordinary next-token distribution: an opener token (tools, call, spawn, recv, wait,
answer, think, cancel) or any base token (answering / reasoning in text directly). There is no separate halt head:
`<|act_answer|>` ends an actor. Spawning is never required: a direct trace (no spawn) is a first-class trace.

The token names avoid the echo's `<|result|>` (tfs/echo.py) and every other tool block (all start `<|act_`).

    lay = Layout(v0)              # ids v0 .. v0 + S - 1
    p = Parser(lay, max_field=64) # model tokens in, Action out when one completes
"""

import json
import os
from dataclasses import dataclass, field

import numpy as np

MODEL = ("tools", "call", "args", "spawn", "recv", "wait", "answer", "think", "cancel", "end")
RUNTIME = ("ret", "err", "child", "msg", "sep", "status")
NAMES = MODEL + RUNTIME
S = len(NAMES)
OPENERS = ("tools", "call", "spawn", "recv", "wait", "answer", "think", "cancel")
# openers that complete at once (no fields); the others take fields up to <|act_end|>
BARE = ("tools", "recv", "wait", "think")
LAYOUT_VERSION = 1


class Layout:
    """The block's ids: v0 + index in NAMES (S tokens). v0: the base (or merged) model's vocabulary size."""

    def __init__(self, v0):
        self.v0, self.S, self.V = int(v0), S, int(v0) + S
        for i, n in enumerate(NAMES):
            setattr(self, n.upper(), self.v0 + i)
        self.ids = {n: self.v0 + i for i, n in enumerate(NAMES)}
        self.name_of = {v: k for k, v in self.ids.items()}
        self.model_ids = frozenset(self.ids[n] for n in MODEL)
        self.runtime_ids = frozenset(self.ids[n] for n in RUNTIME)
        self.opener_ids = frozenset(self.ids[n] for n in OPENERS)

    def tokens(self):
        return [f"<|act_{n}|>" for n in NAMES]

    def is_act(self, t):
        return self.v0 <= t < self.V

    def name(self, t):
        return self.name_of.get(t)

    def meta(self):
        return {"kind": "act", "version": LAYOUT_VERSION, "v0": self.v0, "S": S, "tokens": self.tokens(),
                "model_written": [f"<|act_{n}|>" for n in MODEL], "runtime_written": [f"<|act_{n}|>" for n in RUNTIME]}


@dataclass
class Action:
    kind: str                      # an opener name, or "malformed"
    fields: list = field(default_factory=list)   # lists of base token ids: call [{"tool", "arguments"} JSON] (common
    #                                              form) or [name, args JSON] (with <|act_args|>); spawn/answer/cancel [x]
    error: str = ""                # malformed: why
    tokens: list = field(default_factory=list)   # the model tokens of the action


class Parser:
    """Model-written tokens one at a time. feed(t) -> None (inside an action or plain text) or an Action when one
    completes. Runtime-owned tokens are never fed here (the runtime appends them itself); a model that writes one is
    malformed (`reserved`). Fields are bounded by max_field tokens (`field_too_long`)."""

    def __init__(self, lay, max_field=64):
        self.lay, self.max_field = lay, max_field
        self.reset()

    def reset(self):
        self.kind, self.fields, self.toks = None, [], []

    @property
    def inside(self):
        return self.kind is not None

    def _bad(self, why, t):
        a = Action("malformed", error=why, tokens=self.toks + [t])
        self.reset()
        return a

    def feed(self, t):
        n = self.lay.name(t)
        if n in RUNTIME:
            return self._bad("reserved", t)
        if self.kind is None:
            if n is None:
                return None                      # direct text: no action
            if n not in OPENERS:
                return self._bad(f"unexpected_{n}", t)
            if n in BARE:
                return Action(n, tokens=[t])
            self.kind, self.fields, self.toks = n, [[]], [t]
            return None
        self.toks.append(t)
        if n is None:
            self.fields[-1].append(t)
            if len(self.fields[-1]) > self.max_field:
                return self._bad("field_too_long", t)
            return None
        if n == "args" and self.kind == "call" and len(self.fields) == 1:
            self.fields.append([])
            return None
        if n == "end":
            if not any(self.fields):
                return self._bad("empty_" + self.kind, t)
            a = Action(self.kind, self.fields, tokens=self.toks)
            self.reset()
            return a
        return self._bad(f"nested_{n}", t)


# ---- codecs: field text <-> base token ids ---------------------------------------------------------------------


class ByteCodec:
    """Bytes as ids offset .. offset + 255 (toy checkpoints and tests; needs v0 >= offset + 256)."""

    def __init__(self, offset=1, v0=None):
        self.offset = offset
        if v0 is not None and v0 < offset + 256:
            raise ValueError("the byte codec needs v0 >= offset + 256")

    def encode(self, s):
        return [self.offset + b for b in s.encode()]

    def decode(self, ids):
        return bytes((i - self.offset) & 255 for i in ids if self.offset <= i < self.offset + 256).decode("utf-8",
                                                                                                         "replace")


class TokenizerCodec:
    """A run's tokenizer.json (Hugging Face tokenizers) for the base text of fields. Field text (task, tool result,
    message: untrusted) never becomes an added token: special tokens in the text are encoded as ordinary text
    (`encode_special_tokens`: "<s>" or "<|act_ret|>" become the pieces of their characters), and an encoding that
    still holds any added token's id (a non-special added token matched in the text) or an id at or past v0 is
    refused with ValueError, which the scheduler answers with <|act_err|> unencodable."""

    def __init__(self, path, v0):
        from tokenizers import Tokenizer
        self.tk, self.v0 = Tokenizer.from_file(str(path)), int(v0)
        self.tk.encode_special_tokens = True
        self.added = frozenset(self.tk.get_added_tokens_decoder())

    def encode(self, s):
        ids = self.tk.encode(s, add_special_tokens=False).ids
        if any(i >= self.v0 or i in self.added for i in ids):
            raise ValueError("field text encodes to an added / special token")
        return ids

    def decode(self, ids):
        return self.tk.decode(list(ids), skip_special_tokens=False)


def codec_for(step):
    """The tokenizer codec of a prepared step (its run's tokenizer.json, v0 from act.json)."""
    from grow import core as G
    lay = layout_of(step)
    tj = G.run_file(str(step), "tokenizer.json")
    if lay is None or tj is None:
        raise ValueError(f"{step}: needs act.json (prepare) and a tokenizer.json")
    return TokenizerCodec(tj, lay.v0)


# ---- checkpoint preparation (vocab growth only; NOT training) ---------------------------------------------------


def prepare(src, out, seed=0, log=print):
    """Copy a checkpoint and append the untrained actor token block.

    The shared growth path preserves old embedding/group rows, trit embedding
    state and optimizer state. A grouped head grows by whole groups; padding
    after the logical action block is recorded separately and must be masked by
    the sampler. Raw old scores remain exact; normalized probabilities change
    when new groups are introduced. This does not train the actor policy.
    """
    from grow import core as G
    from .checkpoint import grow_vocabulary, rebuild_tool_vocabulary
    src, out = str(src), str(out)
    if os.path.exists(os.path.join(src, "act.json")):
        raise ValueError(f"{src}: already has the act block")
    cfg = G.load_cfg(src)
    lay = Layout(cfg.V)
    grown = grow_vocabulary(src, out, lay.V, seed=seed, tokens=lay.tokens())
    meta = {**lay.meta(), "checkpoint_v": grown.actual_v,
            "padding_ids": [int(t) for t in grown.padding_ids]}
    with open(os.path.join(out, "act.json"), "w") as f:
        json.dump(meta, f, indent=1)
    rebuild_tool_vocabulary(out, log=log)
    log(f"prepared {src} (V {cfg.V}) -> {out} (V {grown.actual_v}: "
        f"+ {S} act tokens, {grown.actual_v - lay.V} padding rows, untrained)")
    return lay


def layout_of(step):
    """The act layout of a prepared step (act.json), or None."""
    p = os.path.join(str(step), "act.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    if m.get("native_protocol_version", 1) != 1:
        raise ValueError("native actor protocol v2 requires its compiled runtime, not the legacy host protocol")
    assert m["kind"] == "act" and m["S"] == S and m["version"] == LAYOUT_VERSION, m
    return Layout(m["v0"])


# ---- SFT data ------------------------------------------------------------------------------------------------------


def documents(run_result):
    """Each actor's context of a finished run as one SFT document: (ids, mask), mask 1 on model-written tokens only
    (actions and direct text), 0 on the prompt and every runtime-written token."""
    out = []
    for a in run_result.actors:
        ids = [t for t, _ in a.context]
        mask = [1 if who == "model" else 0 for _, who in a.context]
        out.append((ids, mask))
    return out


def split_runs(runs, every=10):
    """(train, valid) document lists from per-run document lists: whole runs go to one side (a parent and its
    children never straddle the split); every `every`-th run is valid."""
    tr, va = [], []
    for i, ds in enumerate(runs):
        (va if i % every == 0 else tr).extend(ds)
    return tr, va


def write_eval(out_dir, docs, eot=0):
    """An evaluation-only data dir (held-out episodes): eval.bin / eval.mask.bin, never train.bin / valid.bin, so a
    trainer's data= cannot pick it up."""
    os.makedirs(out_dir, exist_ok=True)
    for f in ("train.bin", "valid.bin"):
        if os.path.exists(os.path.join(out_dir, f)):
            raise ValueError(f"{out_dir} holds {f}: held-out data goes to its own directory")
    ids, mask = [], []
    for d, m in docs:
        ids += list(d) + [eot]
        mask += list(m) + [0]
    from .data import write_tokens
    write_tokens(os.path.join(out_dir, "eval.bin"), ids)
    np.asarray(mask, np.uint8).tofile(os.path.join(out_dir, "eval.mask.bin"))
    return out_dir


def write_sft(out_dir, docs, valid_docs=(), eot=0):
    """Trainer data with uint16 or uint32 IDs selected safely for the whole directory.

    Each document ends in eot (mask 0); mask files have one byte per token.
    """
    from .data import write_tokens
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "eval.bin")):
        raise ValueError(f"{out_dir} holds held-out eval.bin: training data goes elsewhere")
    for split, ds in (("train", docs), ("valid", valid_docs)):
        ids, mask = [], []
        for d, m in ds:
            assert len(d) == len(m)
            ids += list(d) + [eot]
            mask += list(m) + [0]
        write_tokens(os.path.join(out_dir, f"{split}.bin"), ids)
        np.asarray(mask, np.uint8).tofile(os.path.join(out_dir, f"{split}.mask.bin"))
    return out_dir
