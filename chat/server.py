"""The chat harness's HTTP server: the browser client (chat/static/index.html) and a JSON API.

    GET  /                       the client
    GET  /api/fs[?model=NAME&user=U]  a merged checkpoint's filesystem (tfs/chat.py): the files decoded from the net's
                                 state after the user's last reply; POST /api/fs/save {model, path?, fs_user?} writes them
                                 as an image; /api/generate takes fs_user, fs_session (the user's image, the conversation)
                                 POST /api/fs/delete {model, index, fs_user?} appends the delete call for file `index`
                                 to the user's last conversation's context ({ids, text: to append to the last reply,
                                 state})
    GET  /loop, /api/loop        the always-on loop's status page and JSON (tfs/loop.py, docs/tfs_loop.md; 404 without it)
    GET  /api/info[?model=NAME]  model, backend, tokenizer, default settings, the models to choose from (`models`),
                                 the model's latest evaluations (`evals`, chat/evals.py)
    POST /api/generate           {messages: [{role, content}], mode: chat | complete, system, params: {...},
                                  model: NAME (optional; default the first)}
                                 -> server-sent events, one JSON object each:
                                    {"type": "start", "prompt_tokens", "seed"}, {"type": "prefill", "tokens", "ms"},
                                    {"type": "delta", "text"}, {"type": "done", "reason", "tokens", "ms", "tok_s"},
                                    {"type": "error", "message"}
                                    (done also carries `context`: the token ids of the prompt and the reply)
    POST /api/tokenize           {text} -> {ids, pieces}
    GET  /inspect                the inspector (lens/static/inspect.html): architecture and activations
    GET  /api/arch?model=NAME    the model's blocks and tensors with their statistics (lens/inspector.py)
    GET  /api/weights?model=NAME&name=T   one tensor, strided to at most 256 x 256, int8-scaled
    POST /api/inspect            {model, ids | text | (messages, mode, system, reply)} -> the activations' summary
                                 and a `trace` id for the details:
    GET  /api/inspect/attn?trace=ID&layer=L   that layer's attention probabilities (H, T, T)
    GET  /api/inspect/pos?trace=ID&pos=P      that position's vectors across the layers and its logit lens
    GET  /api/dicts?model=NAME   the model's sparse dictionaries (lens/dictionaries.py): SAEs on the residual stream
                                 ("resid.L"), transcoders of the FFNs ("ffn.L"), with their metrics
    GET  /api/dict/features?model=NAME&site=S&offset=O&limit=N&sort=id|density|max_act   a page of feature summaries
    GET  /api/dict/feature?model=NAME&site=S&id=F   one feature's dashboard: logits, example contexts (with pieces)
    GET  /api/inspect/features?trace=ID&site=S&pos=P[&feature=F]   the features active at a position of a trace,
                                 the number active at every position, and feature F's activation at every position
    POST /api/graph              {trace, pos, target?} -> the attribution graph of that prediction through the model's
                                 FFN transcoders (lens/attribution.py)
                                 kind: "neurons" (the model's own FFN units, lens/neuron_graph.py; group: none | unit)
                                 or "features" (the transcoders); default neurons when the model has no transcoders
    GET  /api/inspect/dla?trace=ID&pos=P[&target=TOKEN]   direct logit attribution of a token's logit at P (lens/dla.py)
    GET  /api/inspect/numerics?trace=ID       saturation, quantization and softmax underflow (lens/numerics.py)
    GET  /api/inspect/sinks?trace=ID[&top=K]  attention sinks, previous-token heads, massive activations (lens/sinks.py)
    GET  /api/tuned?model=NAME   the model's tuned lens (lens/tuned_lens.py): {available, layers: [{layer, logit_kl,
                                 tuned_kl}]}; when it has one, /api/inspect's layers also carry tuned_top, tuned_p,
                                 tuned_next_p and /api/inspect/pos `tuned`
    GET  /api/inspect/tokens?trace=ID         the trace's token ids and pieces (for lens/mcp_server.py)
    GET  /api/neurons?model= | /api/neurons/units?model&site&offset&limit&sort | /api/neurons/unit?model&site&unit |
         /api/inspect/neurons?trace&site&pos[&unit]   neuron-pole dashboards and sign regimes (lens/neurons.py)
    POST /api/claude             {question, context, session?} -> Claude Code's answer as server-sent events (only with
                                 --claude; chat/claude.py)
    POST /api/patch/ablate | sweep | scope   causal interventions (lens/patching.py): ablation, activation
                                 patching heatmaps, Patchscopes-lite
    POST /api/explain/score | scan | test | bundles | notes, GET /api/explain/notes   explanation tests of one unit
                                 (lens/explain.py, docs/explanations.md): scores, the corpus reference, the verdict
    POST /api/patch/weak         {model, text | ids, p, mode, layers} -> weak-activation ablation (lens/weak.py)
    GET  /api/develop?model=NAME&layer=L&unit=U   a unit across the run's checkpoints (lens/develop.py);
    GET  /api/develop/find?model=NAME&layer=L     the layer's units ranked by how much they broaden over training
    POST /api/nla/explain        {trace, pos, layer, n} -> NLA-lite explanations of the residual after layer at pos,
                                 their FVE, the best, its grounding (lens/nla.py; Claude with --claude, else templates)
    GET  /api/steer?model&session | POST /api/steer {model, session, op, concept, strength} | POST /api/steer/extract
                                 activation steering (lens/steer.py, docs/steering.md); /api/generate takes
                                 "steer": {session, self} and then sends `steering` (and `reset`) events
    GET  /api/nla?model=NAME[&layer=L]   per layer the NLA's statistics, reconstructor and evaluation
    POST /api/nla/trained_explain {trace, pos, layer, n} -> the trained NLA's explanations with their FVE
                                 (nlatrain: lens/nla_train.py, docs/nla_train.md; 404 without them)
    GET  /v1/models, POST /v1/chat/completions   a minimal OpenAI-style API (stream or not), for other tools

One reply is generated at a time (a lock); a client that disconnects stops its generation. Each model is opened on
first use and kept open, and so are its dictionaries. The dictionary and graph endpoints import lens.dictionaries and
lens.attribution when first asked: without them (or without dictionaries for the model) they answer 501 (404) with
an `error` and a `hint` on how to train dictionaries, and everything else works as before.
"""

import importlib
import json
import re
from collections import OrderedDict
from dataclasses import replace
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from . import claude as claude_mod
from . import evals
from lens import inspector, numerics, patching, tuned_lens
from .engine import TextStream
from ternary.tokens import BOS, build_prompt
from .sampling import Params

NEURON_EDGE_THRESHOLD = 0.9   # the share of edge influence a neuron graph keeps (feature graphs: 0.98)
STATIC = Path(__file__).resolve().parent / "static"
LENS_STATIC = Path(__file__).resolve().parent.parent / "lens" / "static"  # inspect.html
LOOP_PAGE = Path(__file__).resolve().parent.parent / "tfs" / "static" / "loop.html"   # tfs/loop.py's status
DEFAULTS = {"max_new": 128, "temp": 0.8, "top_k": 40, "top_p": 0.95, "penalty": 0.3, "penalty_window": 64,
            "calc": False}
EQUATION = re.compile(r"(\d+) ?([-+x×*/]) ?(\d+) ?=$")


def calculate(text):
    """The calculator: when a reply's text ends with "a op b =" (whole numbers; + - x × * /), the result as text
    (division only when exact), else None."""
    m = EQUATION.search(text)
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op == "/":
        return str(a // b) if b and a % b == 0 else None
    return str({"+": a + b, "-": a - b}.get(op, a * b))
DEFAULTS_FILE = "chat_defaults.json"   # in a run directory: that model's own default settings (over DEFAULTS)


def model_defaults(path):
    """DEFAULTS, with the settings of RUN/chat_defaults.json for a model in (or at) run directory RUN."""
    p = Path(path) if path else None
    f = (p if p.is_dir() else p.parent) / DEFAULTS_FILE if p else None
    try:
        own = json.loads(f.read_text()) if f else {}
    except (OSError, ValueError):
        own = {}
    return {**DEFAULTS, **{k: v for k, v in own.items() if k in DEFAULTS}}


def params_of(d, vocab, defaults=DEFAULTS):
    """Settings from a request, clamped to sane ranges; a missing seed is drawn here so the reply can be repeated."""
    g = {**defaults, **{k: v for k, v in (d or {}).items() if v is not None}}
    seed = g.get("seed")
    p = Params(max_new=max(1, min(int(g["max_new"]), 4096)), temp=max(0.0, float(g["temp"])),
                  top_k=max(0, min(int(g["top_k"]), vocab)), top_p=min(1.0, max(0.01, float(g["top_p"]))),
                  penalty=float(g["penalty"]), penalty_window=max(0, int(g["penalty_window"])),
                  seed=int(seed) if seed not in (None, "") else secrets.randbelow(1 << 31))
    p.calc = bool(g.get("calc"))          # the calculator (Chat._generate); not a sampler setting
    return p


TRAIN_HINT = ("Train sparse dictionaries for the model with `uv run python -m lens.dictionaries train ...` "
              "(docs/chat.md, Features): SAEs on the residual stream and transcoders of the FFNs, saved in the "
              "model's directory under dictionaries/.")
FEATURES_TOP = 20          # the most active features listed at a position
LOGITS_TOP = 5             # a feature's top logits in a list


class ApiError(Exception):
    """An error the API answers with this HTTP status: {"error": message, "hint": hint (if any)}."""

    def __init__(self, status, message, hint=None):
        super().__init__(message)
        self.status, self.hint = status, hint


def optional_module(name):
    """lens.<name>, imported on first use; ApiError 501 when the module is not there."""
    try:
        return importlib.import_module(f"lens.{name}")
    except ModuleNotFoundError as e:
        if e.name != f"lens.{name}":
            raise
        raise ApiError(501, f"this server has no lens/{name}.py: sparse dictionaries are not available",
                       TRAIN_HINT) from None


SIGNED_ARCHS = ("trit", "trit2")    # sae/'s ternary-code SAEs: activations in {-1, 0, +1} (or +-2) times a scale


def site_kind(site):
    """"sae" for a "resid.L" dictionary, "transcoder" for an "ffn.L" one."""
    return "sae" if site.startswith("resid.") else "transcoder"


def dict_arch(d):
    """(architecture, signed) of a dictionary from its meta: `arch` (or a `kind` other than sae / transcoder: topk,
    batchtopk, matryoshka, binary, trit, trit2) and `signed` (default: the ternary codes are)."""
    m = d.meta or {}
    arch = (getattr(d, "arch", None) or m.get("arch") or
            (m.get("kind") if m.get("kind") not in (None, "sae", "transcoder") else None))
    if isinstance(getattr(d, "arch", None), str):           # sae/transcoder.py's transcoders know their own
        return arch, bool(getattr(d, "signed", False))
    return arch, bool(m.get("signed", arch in SIGNED_ARCHS))


OPTIONAL = ("explanation", "scores", "pos", "neg")   # per feature, when the meta has them (sae/ reports, autointerp)


def feature_summary(f):
    """A feature's meta without its examples: id, density, mean and max activation, its top LOGITS_TOP logits, and
    (when present) its explanation (a string, or one per polarity {"+": .., "-": ..}), scores and polarity counts."""
    out = {"id": int(f["id"]), "density": f.get("density"), "mean_act": f.get("mean_act"), "max_act": f.get("max_act"),
           "top_logits": [[int(t), float(v)] for t, v in (f.get("top_logits") or [])[:LOGITS_TOP]],
           "bottom_logits": [[int(t), float(v)] for t, v in (f.get("bottom_logits") or [])[:LOGITS_TOP]]}
    return {**out, **{k: f[k] for k in OPTIONAL if f.get(k) is not None}}


class Chat:
    """Backends and a tokenizer: requests -> events. `backend` is the default model; `models` maps the names of
    others the client can choose to functions that open them (called once, on first use). `bench_files`: modelbench
    result files searched for each model's evaluations."""

    def __init__(self, backend, tok, models=None, name=None, bench_files=()):
        self.tok, self.bench_files = tok, list(bench_files)
        self.default = name or model_name(backend.info.get("path") or backend.info["model"])
        self.openers = {self.default: lambda: backend, **(models or {})}
        self.backends = {}
        self.lock, self.open_lock = threading.Lock(), threading.Lock()
        # the latest inspections (TRACES of them): id -> {"model": name, "trace": Trace, "acts": {site: (T, F)}}
        self.traces, self.trace_lock = OrderedDict(), threading.Lock()
        self.dicts, self.dict_lock = {}, threading.Lock()                 # model name -> {site: Dictionary}
        self.feature_index = {}                                           # id(Dictionary) -> {feature id: meta}
        self.backend = self.get(self.default)

    def get(self, name=None):
        """The backend of the model `name` (default: the first), opened on first use."""
        name = name or self.default
        if name not in self.openers:
            raise ValueError(f"no model {name!r} (have {', '.join(self.openers)})")
        with self.open_lock:
            if name not in self.backends:
                b = self.openers[name]()
                if self.tok.vocab > b.info["vocab"]:
                    raise ValueError(f"the tokenizer has {self.tok.vocab} tokens, the model {b.info['vocab']}")
                self.backends[name] = b
            return self.backends[name]

    def info(self, name=None):
        name = name or self.default
        b = self.get(name)
        path = b.info.get("path")
        return {**b.info, "backend": b.name, "tokenizer": self.tok.path, "defaults": model_defaults(path), "id": name,
                "models": list(self.openers), "evals": evals.latest(path, self.bench_files) if path else [],
                "claude": self.claude is not None}

    TRACES = 4
    claude = None          # a chat.claude.Claude when the server runs with --claude (POST /api/claude)

    def inspect(self, req):
        """The activations of a context (lens/inspector.py): `ids`, or `text` (after BOS), or a conversation
        (`messages`, `mode`, `system` as for /api/generate) with the `reply` that followed it."""
        name = req.get("model") or self.default
        backend = self.get(name)
        if req.get("ids"):
            ids = [int(t) for t in req["ids"]]
        elif req.get("messages") is not None:
            ids, _, _ = build_prompt(self.tok, req["messages"], req.get("mode", "chat"), req.get("system", ""),
                                     budget=backend.info["max_len"])
            ids += self.tok.encode(req.get("reply", ""))
        else:
            ids = [BOS] + self.tok.encode(req.get("text", ""))
        if any(not 0 <= t < backend.info["vocab"] for t in ids):
            raise ValueError("a token id is out of the vocabulary")
        tr = inspector.trace(backend, ids)
        tr.model = name                       # the trace's model (lens/dla.py, /api/inspect/numerics read it)
        tid = secrets.token_hex(6)
        with self.trace_lock:
            self.traces[tid] = {"model": name, "trace": tr, "acts": {}}
            while len(self.traces) > self.TRACES:
                self.traces.popitem(last=False)
        out = {"trace": tid, "model": name, "truncated": len(ids) - len(tr.ids), **tr.summary(self.tok.pieces)}
        return tuned_lens.annotate(out, tr, tuned_lens.for_backend(backend), self.tok.pieces)   # the tuned lens, if any

    def trace(self, tid):
        return self.traced(tid)["trace"]

    def traced(self, tid):
        """An inspection's record: {"model": the model's name, "trace": the Trace, "acts": dictionaries' activations}."""
        with self.trace_lock:
            if tid not in self.traces:
                raise KeyError("this inspection is gone (the server keeps the latest few): run it again")
            return self.traces[tid]

    # ---------------------------------------------------------------- sparse dictionaries and attribution graphs

    def dictionaries(self, name=None):
        """{site: Dictionary} of a model (lens/dictionaries.py), loaded once; ApiError 404 when it has none."""
        name = name or self.default
        backend = self.get(name)
        with self.dict_lock:
            if name not in self.dicts:
                D = optional_module("dictionaries")
                path = backend.info.get("path")
                found = D.find(path) if path else {}
                # model=: sae/transcoder.py's transcoders read the hybrid's own mlp_norm (its gain)
                self.dicts[name] = {site: D.Dictionary.load(p, model=path) for site, p in sorted(found.items())}
            ds = self.dicts[name]
        if not ds:
            raise ApiError(404, "no dictionaries for this model", TRAIN_HINT)
        return ds

    def dictionary(self, name, site):
        ds = self.dictionaries(name)
        if site not in ds:
            raise ApiError(404, f"no dictionary {site!r} for this model (it has {', '.join(ds)})")
        return ds[site]

    def features_of(self, d):
        """{id: feature meta} of a dictionary (indexed once; dictionaries are kept for good, so id(d) is theirs)."""
        fs = self.feature_index.get(id(d))
        if fs is None:
            fs = self.feature_index[id(d)] = {int(f["id"]): f for f in (d.meta or {}).get("features", [])}
        return fs

    def pieces(self, ids):
        ids = sorted({int(i) for i in ids})
        return dict(zip(map(str, ids), self.tok.pieces(ids)))

    @staticmethod
    def head(site, d):
        """What every dictionary answer starts with: site, kind (sae / transcoder), arch, signed, layer, F; for
        sae/transcoder.py's transcoders also code (tc-mlp / tc-sparse / tc-dense), units (tc-sparse: n, the ids
        below are x code units, the others y units), graphable (attribution graphs can trace it), features_note."""
        arch, signed = dict_arch(d)
        out = {"site": site, "kind": site_kind(site), "arch": arch, "signed": signed, "layer": int(d.layer),
               "F": int(d.F)}
        code = getattr(d, "code", None)
        if isinstance(code, str) and code.startswith("tc-"):
            out.update(code=code, units=d.units, graphable=bool(d.graphable), features_note=d.features_note)
        return out

    def dicts_info(self, name=None):
        sites = []
        for site, d in self.dictionaries(name).items():
            m = d.meta or {}
            sites.append({**self.head(site, d), "k": int(d.k), "d_in": int(d.d_in), "d_out": int(d.d_out),
                          "tokens_trained": m.get("tokens_trained"), "metrics": m.get("metrics", {})})
        sites.sort(key=lambda s: (s["layer"], s["kind"] != "sae", s["site"]))
        return {"model": name or self.default, "sites": sites}

    def dict_features(self, name, site, offset=0, limit=50, sort="id"):
        """A page of a dictionary's features (sorted by id, or by density or max activation, largest first)."""
        d = self.dictionary(name, site)
        if sort not in ("id", "density", "max_act"):
            raise ValueError(f"sort by id, density or max_act, not {sort!r}")
        fs = sorted(self.features_of(d).values(),
                    key=(lambda f: f["id"]) if sort == "id" else (lambda f: -(f.get(sort) or 0.0)))
        offset, limit = max(0, int(offset)), max(1, min(int(limit), 500))
        page = [feature_summary(f) for f in fs[offset:offset + limit]]
        return {**self.head(site, d), "total": len(fs), "offset": offset,
                "limit": limit, "sort": sort, "features": page,
                "pieces": self.pieces(t for f in page for t, _ in f["top_logits"] + f["bottom_logits"])}

    def dict_feature(self, name, site, fid):
        """One feature's dashboard: its meta (logits, examples) and the pieces of every token it mentions."""
        d = self.dictionary(name, site)
        fid = int(fid)
        if not 0 <= fid < int(d.F):
            raise IndexError(f"feature {fid} of {d.F}")
        f = self.features_of(d).get(fid)
        if f is None:
            raise ApiError(404, f"feature {fid} has no dashboard in the dictionary's metadata")
        ids = [t for key in ("top_logits", "bottom_logits") for t, _ in f.get(key) or []]
        ids += [t for ex in f.get("examples") or [] for t in ex.get("ids", [])]
        return {**self.head(site, d), **f, "pieces": self.pieces(ids)}

    def acts(self, rec, site):
        """A dictionary's (T, F) activations on an inspection's trace, cached with it. Its input: the residual stream
        after layer l for "resid.l"; for "ffn.l" the FFN's input, the residual stream after layer l's attention."""
        if site not in rec["acts"]:
            d, tr = self.dictionary(rec["model"], site), rec["trace"]
            if not 0 <= int(d.layer) < tr.n_layers:
                raise ValueError(f"the dictionary {site} is for layer {d.layer}; the model has {tr.n_layers}")
            x = tr.x[int(d.layer) + 1] if site_kind(site) == "sae" else tr.mid[int(d.layer)]
            # float64: the trace's Q16 values exactly (an sae/transcoder.py transcoder rounds them back to integers)
            rec["acts"][site] = np.asarray(d.encode(np.asarray(x, dtype=np.float64)), dtype=np.float32)
        return rec["acts"][site]

    def trace_features(self, tid, site, pos, feature=None, top=FEATURES_TOP):
        """The features active at a position of an inspection (the `top` largest |activation|, with their summaries:
        a signed dictionary's activations can be negative), the number active (nonzero) at each position, and
        `feature`'s activation at each position."""
        rec = self.traced(tid)
        a = self.acts(rec, site)
        d, T, pos = self.dictionary(rec["model"], site), a.shape[0], int(pos)
        if not 0 <= pos < T:
            raise IndexError(f"position {pos} of {T}")
        fs, row = self.features_of(d), a[pos]
        top = [int(i) for i in np.argsort(-np.abs(row), kind="stable")[:max(1, min(int(top), 100))] if row[i] != 0]
        feats = [{**feature_summary(fs.get(i, {"id": i})), "act": float(row[i])} for i in top]
        out = {"trace": tid, **self.head(site, d), "pos": pos, "features": feats,
               "active": (a != 0).sum(-1).astype(int).tolist(),
               "pieces": self.pieces(t for f in feats for t, _ in f["top_logits"] + f["bottom_logits"])}
        if feature not in (None, ""):
            fid = int(feature)
            if not 0 <= fid < a.shape[1]:
                raise IndexError(f"feature {fid} of {a.shape[1]}")
            out["feature"] = {"id": fid, "acts": a[:, fid].tolist(), "max_act": (fs.get(fid) or {}).get("max_act")}
        return out

    def graph(self, req):
        """The attribution graph (lens/attribution.py) of an inspection's prediction at `pos` (of `target`, default
        the model's top token) through the model's FFN transcoders, with the pieces of its tokens."""
        tid = str(req.get("trace", ""))
        rec = self.traced(tid)
        # ---- ngraph: {kind: "neurons" | "features"}; "neurons" (lens/neuron_graph.py, the model's own FFN units,
        # no dictionary) is the default when the model has no ffn.L transcoders
        kind = req.get("kind") or ("features" if self._has_transcoders(rec["model"]) else "neurons")
        if kind not in ("neurons", "features"):
            raise ValueError(f"kind: neurons or features, not {kind!r}")
        if kind == "neurons":
            return self.neuron_graph(req, tid, rec)
        # ---- end ngraph
        ds = self.dictionaries(rec["model"])
        transcoders = {int(d.layer): d for site, d in ds.items() if site_kind(site) == "transcoder"}
        if not transcoders:
            raise ApiError(400, "this model has no FFN transcoders (ffn.L dictionaries) for an attribution graph, only "
                                + ", ".join(ds), TRAIN_HINT)
        A = optional_module("attribution")
        # sae/transcoder.py's tc-sparse / tc-dense cannot be traced: an error when no transcoder can, else their
        # FFNs go to the error nodes and the graph's notes say so
        traceable = [d for d in transcoders.values() if getattr(d, "graphable", True)]
        kw0 = {"on_unsupported": "error"} if traceable and len(traceable) < len(transcoders) else {}
        ids = list(rec["trace"].ids)
        pos = int(req.get("pos", -1))
        if not -len(ids) <= pos < len(ids):
            raise IndexError(f"position {pos} of {len(ids)}")
        target = req.get("target")
        kw = {k: req[k] for k in ("node_threshold", "edge_threshold", "max_nodes") if req.get(k) is not None}
        g = A.graph(self.get(rec["model"]), ids, transcoders, pos=pos % len(ids),
                    target=None if target in (None, "") else int(target), pieces=self.tok.pieces, **kw, **kw0)
        shown = ids + ([int(g["target"]["id"])] if g.get("target") else [])
        return {"trace": tid, **g, "pieces": self.pieces(shown)}

    # ---- ngraph: native-neuron attribution graphs (lens/neuron_graph.py)
    def _has_transcoders(self, name):
        """Whether a model has ffn.L transcoders (False when it has no dictionaries or lens.dictionaries is missing)."""
        try:
            return any(site_kind(s) == "transcoder" for s in self.dictionaries(name))
        except ApiError:
            return False

    def neuron_graph(self, req, tid, rec):
        """The native-neuron attribution graph (lens/neuron_graph.py) of an inspection's prediction at `pos`: the
        model's own FFN units, no dictionary; `group`: "none" or "unit" (supernodes)."""
        optional_module("attribution")
        NG = optional_module("neuron_graph")
        ids = list(rec["trace"].ids)
        pos = int(req.get("pos", -1))
        if not -len(ids) <= pos < len(ids):
            raise IndexError(f"position {pos} of {len(ids)}")
        target = req.get("target")
        kw = {k: req[k] for k in ("node_threshold", "edge_threshold", "max_nodes") if req.get(k) is not None}
        kw.setdefault("edge_threshold", NEURON_EDGE_THRESHOLD)    # neuron graphs are dense: keep fewer edges
        g = NG.neuron_graph(self.get(rec["model"]), ids, pos=pos % len(ids),
                            target=None if target in (None, "") else int(target), pieces=self.tok.pieces,
                            group=req.get("group") or "none", **kw)
        shown = ids + [int(g["target"]["id"])]
        shown += [t for u in g["units"].values() for t, _ in u["promotes"] + u["suppresses"]]
        return {"trace": tid, **g, "pieces": self.pieces(shown)}
    # ---- end ngraph

    def events(self, req):
        backend = self.get(req.get("model"))
        p = params_of(req.get("params"), backend.info["vocab"], model_defaults(backend.info.get("path")))
        max_len = backend.info["max_len"]
        p.max_new = min(p.max_new, max_len - 1)
        system, mode = req.get("system", ""), req.get("mode", "chat")
        st, sreq = None, req.get("steer")
        if sreq:                                     # ---- steer: activation steering (lens/steer.py)
            from lens import steer
            st = steer.session(self, req.get("model") or self.default, sreq.get("session") or None)
            if sreq.get("self") and mode == "chat":
                system = (system + "\n\n" if system else "") + st.system_prompt()
        # a backend that keeps its KV cache between turns (HybridBackend) has an overlong conversation cut in blocks of a
        # quarter of the context, so the kept prefix (and its cache) stays the same for many turns
        block = max(1, max_len // 4) if getattr(backend, "prefix_cache", False) else None
        ids, stops, strip = build_prompt(self.tok, req.get("messages", []), mode, system, budget=max_len - p.max_new,
                                         block=block)
        yield {"type": "start", "prompt_tokens": len(ids), "seed": p.seed,
               **({"steer_session": st.session} if st else {})}
        stream = TextStream(self.tok.decode, stops, strip)
        with self.lock:
            if hasattr(backend, "bind"):             # ---- tfs: the user's image and the conversation (tfs/chat.py)
                backend.bind(req.get("fs_user"), req.get("fs_session"))
            if st is None:
                yield from self._generate(backend, ids, p, stream, max_len)
            else:
                yield from steer.generate_steered(self, st, backend, ids, p, stream, max_len,
                                                  tools=bool(sreq.get("self")))

    def _generate(self, backend, ids, p, stream, max_len, steer=None):
        """Generation, with the calculator (p.calc): when the reply's text ends with an equation "a op b =", the
        backend's generation stops, the result is written into the reply (a `tool` event, then its text) and
        generation starts again on the longer context (each restart a new prefill, seed p.seed + restart).
        steer: the backend's activation steering (lens/steer.py), for every part."""
        ctx, n, part, t_gen = list(ids), 0, 0, time.perf_counter()
        while True:
            q = replace(p, max_new=min(p.max_new - n, max_len - 1 - len(ctx)),
                        seed=None if p.seed is None else p.seed + part)
            if q.max_new <= 0:
                yield self._done("max" if n >= p.max_new else "length", n, t_gen, ctx=ctx)
                return
            gen, forced = (backend.generate(ctx, q) if steer is None else backend.generate(ctx, q, steer=steer)), None
            try:
                for ev in gen:
                    if ev["type"] == "token":
                        ctx.append(ev["id"])
                        n += 1
                        delta = stream.push(ev["id"])
                        if delta:
                            yield {"type": "delta", "text": delta}
                        if stream.stopped:
                            yield self._done("stop", n, t_gen, ctx=ctx)
                            return
                        if p.calc and not getattr(backend, "calc_in_weights", False) and \
                                (result := calculate(self.tok.decode(stream.ids).rstrip())):
                            forced = result
                            break
                    elif ev["type"] == "prefill" and part == 0:
                        t_gen = time.perf_counter()
                        yield ev
                    elif ev["type"] == "end":
                        tail = stream.flush()
                        if tail:
                            yield {"type": "delta", "text": tail}
                        yield self._done(ev["reason"], n, t_gen, ev["ms"] if part == 0 else None, ctx)
                        return
            finally:
                gen.close()
            if forced is None:
                return
            text = " " + forced
            yield {"type": "tool", "name": "calc", "result": forced, "text": text}
            for t in self.tok.encode(text):
                ctx.append(t)
                n += 1
                delta = stream.push(t)
                if delta:
                    yield {"type": "delta", "text": delta}
            part += 1

    @staticmethod
    def _done(reason, n, t_gen, ms=None, ctx=None):
        ms = ms if ms is not None else int((time.perf_counter() - t_gen) * 1000)
        return {"type": "done", "reason": reason, "tokens": n, "ms": ms,
                "tok_s": round(n / (ms / 1000), 1) if ms and n else None, "context": list(ctx or [])}

    def complete(self, req):
        """The whole reply: (text, finish event, start event)."""
        text, start, done = [], None, None
        for ev in self.events(req):
            if ev["type"] == "delta":
                text.append(ev["text"])
            elif ev["type"] == "reset":              # a steered reply discarded (lens/steer.py)
                text = []
            elif ev["type"] == "start":
                start = ev
            elif ev["type"] == "done":
                done = ev
        return "".join(text), done, start


def model_name(path):
    """A model's name in the client: its run directory's name, or parent/file for a file."""
    p = Path(path)
    return p.name if (p.is_dir() or not p.suffix) and not p.name.startswith("step_") else f"{p.parent.name}/{p.name}"


def openai_request(body, chat=None):
    """/v1/chat/completions -> an /api/generate request (system messages become the system text)."""
    msgs = body.get("messages", [])
    model = body.get("model") if chat is not None and body.get("model") in chat.openers else None
    return {"mode": "chat", "model": model, "system": "\n".join(m["content"] for m in msgs if m.get("role") == "system"),
            "messages": [m for m in msgs if m.get("role") in ("user", "assistant")],
            "params": {"max_new": body.get("max_tokens") or body.get("max_completion_tokens"),
                       "temp": body.get("temperature"), "top_p": body.get("top_p"), "seed": body.get("seed"),
                       "top_k": body.get("top_k"), "penalty": body.get("presence_penalty")}}


EXPLAIN_POST = tuple(f"/api/explain/{op}" for op in ("score", "scan", "test", "bundles", "notes"))   # ---- explain


def explain_mod():
    from lens import explain
    return explain


def make_handler(chat: Chat):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, status=200):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def _sse_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _sse(self, obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        def do_GET(self):
            path, _, query = self.path.partition("?")
            q = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv)
            if path in ("/", "/index.html", "/inspect", "/loop"):
                data = (LENS_STATIC / "inspect.html" if path == "/inspect" else LOOP_PAGE if path == "/loop"
                        else STATIC / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/fs":                          # ---- tfs: the filesystem panel (tfs/chat.py)
                b = chat.get(unquote(q.get("model", "")) or None)
                if not b.info.get("fs"):
                    self._json({"error": "no filesystem"}, 404)
                else:
                    try:
                        self._json(b.state(unquote(q.get("user", "")) or None))
                    except ValueError as e:
                        self._json({"error": str(e)}, 400)
            elif path == "/api/loop":                        # ---- the always-on loop's status (tfs/loop.py)
                lp = getattr(chat, "loop", None)
                self._json(lp.status() if lp else {"error": "no loop here (python -m tfs.loop run)"}, 200 if lp else 404)
            elif path == "/api/info":
                try:
                    self._json(chat.info(unquote(q.get("model", "")) or None))
                except Exception as e:                       # noqa: BLE001 - an unknown model, or one that failed to open
                    traceback.print_exc()
                    self._json({"error": str(e)}, 400)
            elif path in ("/api/arch", "/api/weights", "/api/inspect/attn", "/api/inspect/pos", "/api/inspect/features",
                          "/api/dicts", "/api/dict/features", "/api/dict/feature"):
                try:
                    self._json(self._inspect_get(path, {k: unquote(v.replace("+", " ")) for k, v in q.items()}))
                except ApiError as e:
                    self._api_error(e)
                except (KeyError, IndexError, ValueError) as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
                except Exception as e:                       # noqa: BLE001
                    traceback.print_exc()
                    self._json({"error": str(e)}, 500)
            elif path == "/api/inspect/dla":                 # ---- dla: direct logit attribution (lens/dla.py)
                from lens import dla
                try:
                    tr, tgt = chat.trace(unquote(q.get("trace", ""))), unquote(q.get("target", ""))
                    self._json(dla.dla(chat.get(getattr(tr, "model", None)), tr, int(unquote(q.get("pos", "0"))),
                                       int(tgt) if tgt else None, chat.tok.pieces))
                except (KeyError, IndexError, ValueError) as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
                except Exception as e:                       # noqa: BLE001
                    traceback.print_exc()
                    self._json({"error": str(e)}, 500)
            elif path == "/api/inspect/numerics":
                try:
                    tr = chat.trace(unquote(q.get("trace", "")))
                    self._json(numerics.of_trace(tr, chat.get(getattr(tr, "model", None))))
                except (KeyError, ValueError) as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
                except Exception as e:                       # noqa: BLE001
                    traceback.print_exc()
                    self._json({"error": str(e)}, 500)
            elif path == "/api/inspect/sinks":           # ---- sinks: lens/sinks.py
                from lens import sinks
                try:
                    self._json(sinks.sinks(chat.trace(unquote(q.get("trace", ""))), top=int(q.get("top", 8))))
                except (KeyError, ValueError) as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
            elif path == "/api/tuned":                      # the tuned lens of a model (lens/tuned_lens.py)
                try:
                    self._json(tuned_lens.table(chat.get(unquote(q.get("model", "")) or None)))
                except Exception as e:                       # noqa: BLE001
                    self._json({"error": str(e)}, 400)
            elif path in ("/api/neurons", "/api/neurons/units", "/api/neurons/unit", "/api/inspect/neurons"):
                # ---- neurons: neuron-pole dashboards (lens/neurons.py)
                from lens import neurons
                try:
                    self._json(neurons.api(chat, path, {k: unquote(v.replace("+", " ")) for k, v in q.items()}))
                except ApiError as e:
                    self._api_error(e)
                except (KeyError, IndexError, ValueError) as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
                except Exception as e:                       # noqa: BLE001
                    traceback.print_exc()
                    self._json({"error": str(e)}, 500)       # ---- /neurons
            elif path == "/api/inspect/tokens":                # ---- claude: the trace's tokens (lens/mcp_server.py)
                try:
                    tr = chat.trace(unquote(q.get("trace", "")))
                    self._json({"tokens": tr.ids, "pieces": chat.tok.pieces(tr.ids)})
                except KeyError as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
            elif path == "/api/explain/notes":              # ---- explain: stored explanations (lens/explain.py)
                self._explain(lambda: explain_mod().api_get(chat, path, {k: unquote(v.replace("+", " "))
                                                                         for k, v in q.items()}))
            elif path == "/api/nla":                          # ---- nla: lens/nla.py
                from lens import nla
                self._explain(lambda: nla.api_status(chat, {k: unquote(v.replace("+", " ")) for k, v in q.items()}))
            elif path in ("/api/develop", "/api/develop/find"):    # ---- develop: lens/develop.py
                from lens import develop
                try:
                    self._json(develop.api(chat, path, {k: unquote(v.replace("+", " ")) for k, v in q.items()}))
                except (KeyError, IndexError, ValueError) as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
                except Exception as e:                       # noqa: BLE001
                    traceback.print_exc()
                    self._json({"error": str(e)}, 500)
            elif path == "/api/steer":                     # ---- steer: activation steering (lens/steer.py)
                from lens import steer
                self._steer(lambda: steer.api(chat, path, {k: unquote(v.replace("+", " ")) for k, v in q.items()}))
            elif path == "/v1/models":
                self._json({"object": "list", "data": [{"id": m, "object": "model", "owned_by": "ternary"}
                                                       for m in chat.openers]})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                body = self._body()
            except ValueError:
                return self._json({"error": "invalid JSON"}, 400)
            try:
                if path == "/api/generate":
                    self._sse_start()
                    try:
                        for ev in chat.events(body):
                            self._sse(ev)
                    except (BrokenPipeError, ConnectionResetError):
                        pass                                 # the client went away: generation stopped above
                    except Exception as e:                   # noqa: BLE001 - reported to the client
                        traceback.print_exc()
                        self._sse({"type": "error", "message": str(e)})
                elif path == "/api/fs/save":
                    b = chat.get(body.get("model"))
                    if not b.info.get("fs"):
                        self._json({"error": "no filesystem"}, 404)
                    else:
                        try:
                            self._json(b.save(body.get("path"), user=body.get("fs_user")))
                        except ValueError as e:
                            self._json({"error": str(e)}, 400)
                elif path == "/api/fs/delete":                   # tfs: a delete call appended to the transcript
                    b = chat.get(body.get("model"))
                    if not b.info.get("fs"):
                        self._json({"error": "no filesystem"}, 404)
                    else:
                        try:
                            self._json(b.delete(int(body.get("index", -1)), user=body.get("fs_user")))
                        except ValueError as e:
                            self._json({"error": str(e)}, 400)
                elif path in ("/api/steer", "/api/steer/extract"):
                    from lens import steer
                    self._steer(lambda: steer.api(chat, path, body))
                elif path == "/api/inspect":
                    try:
                        self._json(chat.inspect(body))
                    except ValueError as e:
                        self._json({"error": str(e)}, 400)
                elif path == "/api/graph":
                    try:
                        self._json(chat.graph(body))
                    except ApiError as e:
                        self._api_error(e)
                    except (KeyError, IndexError, ValueError) as e:
                        self._json({"error": str(e).strip("'\"")}, 400)
                elif path == "/api/patch/weak":             # ---- weak: lens/weak.py
                    from lens import weak
                    try:
                        self._json(weak.api(chat, body))
                    except (KeyError, IndexError, ValueError) as e:
                        self._json({"error": str(e).strip("'\"")}, 400)
                elif path.startswith("/api/patch/"):        # interventions (lens/patching.py)
                    try:
                        self._json(patching.api(chat, path, body))
                    except (KeyError, IndexError, ValueError) as e:
                        self._json({"error": str(e).strip("'\"")}, 400)
                elif path == "/api/tokenize":
                    ids = chat.tok.encode(body.get("text", ""))
                    self._json({"ids": ids, "pieces": chat.tok.pieces(ids)})
                elif path == "/v1/chat/completions":
                    self._openai(body)
                elif path == "/api/claude":                    # ---- claude: Ask Claude (chat/claude.py)
                    self._claude(body)
                elif path in EXPLAIN_POST:                     # ---- explain: explanation tests (lens/explain.py)
                    self._explain(lambda: explain_mod().api(chat, path, body))
                elif path == "/api/nla/explain":               # ---- nla: lens/nla.py
                    from lens import nla
                    self._explain(lambda: nla.api_explain(chat, body))
                elif path == "/api/nla/trained_explain":       # ---- nlatrain: lens/nla_train.py
                    from lens import nla_train
                    self._explain(lambda: nla_train.api_trained_explain(chat, body))
                else:
                    self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:                           # noqa: BLE001
                traceback.print_exc()
                self._json({"error": str(e)}, 500)

        def _explain(self, f):                         # ---- explain
            try:
                self._json(f())
            except ApiError as e:
                self._api_error(e)
            except (KeyError, IndexError, ValueError) as e:
                self._json({"error": str(e).strip("'\"")}, 400)

        def _steer(self, f):                           # ---- steer
            try:
                self._json(f())
            except ApiError as e:
                self._api_error(e)
            except (KeyError, IndexError, ValueError, TypeError) as e:
                self._json({"error": str(e).strip("'\"")}, 400)
            except Exception as e:                       # noqa: BLE001
                traceback.print_exc()
                self._json({"error": str(e)}, 500)

        def _api_error(self, e):
            self._json({"error": str(e), **({"hint": e.hint} if e.hint else {})}, e.status)

        def _inspect_get(self, path, q):
            model = q.get("model") or None
            if path == "/api/dicts":
                return chat.dicts_info(model)
            if path == "/api/dict/features":
                return chat.dict_features(model, q.get("site", ""), q.get("offset", 0), q.get("limit", 50),
                                          q.get("sort") or "id")
            if path == "/api/dict/feature":
                return chat.dict_feature(model, q.get("site", ""), q["id"])
            if path == "/api/inspect/features":
                return chat.trace_features(q.get("trace", ""), q.get("site", ""), q.get("pos", 0), q.get("feature"),
                                           q.get("top", FEATURES_TOP))
            if path == "/api/arch":
                return inspector.architecture(chat.get(q.get("model") or None))
            if path == "/api/weights":
                return inspector.weights(chat.get(q.get("model") or None), q["name"])
            tr = chat.trace(q.get("trace", ""))
            if path == "/api/inspect/attn":
                return tr.attention(int(q.get("layer", 0)))
            return tuned_lens.annotate_position(tr.position(int(q.get("pos", 0)), chat.tok.pieces), tr, chat.tok.pieces)

        def _claude(self, body):
            """Claude Code's answer to a question about the inspector's selection, relayed as server-sent events."""
            if chat.claude is None:
                return self._json({"error": "Ask Claude is off: start the server with --claude"}, 403)
            try:
                run = chat.claude.start(body)
            except claude_mod.Busy as e:
                return self._json({"error": str(e)}, 409)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            try:
                self._sse_start()
                for ev in run.events(lambda: claude_mod.client_gone(self.connection)):
                    if ev is None:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    else:
                        self._sse(ev)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                run.close()

        def _openai(self, body):
            req = openai_request(body, chat)
            model, created = req["model"] or chat.default, int(time.time())
            cid = "chatcmpl-" + secrets.token_hex(8)
            finish = {"stop": "stop", "max": "length", "length": "length"}
            if not body.get("stream"):
                text, done, start = chat.complete(req)
                return self._json({"id": cid, "object": "chat.completion", "created": created, "model": model,
                                   "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                "finish_reason": finish.get(done["reason"], "stop")}],
                                   "usage": {"prompt_tokens": start["prompt_tokens"],
                                             "completion_tokens": done["tokens"],
                                             "total_tokens": start["prompt_tokens"] + done["tokens"]}})
            self._sse_start()

            def chunk(delta, reason=None):
                self._sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})

            chunk({"role": "assistant", "content": ""})
            for ev in chat.events(req):
                if ev["type"] == "delta":
                    chunk({"content": ev["text"]})
                elif ev["type"] == "done":
                    chunk({}, finish.get(ev["reason"], "stop"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def serve(chat: Chat, host="127.0.0.1", port=8000):
    httpd = ThreadingHTTPServer((host, port), make_handler(chat))
    httpd.daemon_threads = True
    return httpd
