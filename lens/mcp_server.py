"""An MCP server over the chat harness: Claude Code (or any MCP client) drives the served models and the inspector.

    uv run python -m lens.mcp_server [--url http://127.0.0.1:8000]      # the chat server must be running

It speaks the Model Context Protocol over stdio (JSON-RPC 2.0, one message per line; no `mcp` package) and is a thin
client of the chat server's HTTP API (chat/server.py), so it shares the server's open models and cached traces with
the browser: a trace id shown in the inspector works here and the other way round.

The tools are one declarative table, TOOLS: a row is (name, description for the model, JSON input schema, HTTP method
and path, how the arguments map, the result's formatter). A row marked `requires` is an endpoint that may not exist on
this server (the other inspector features): tools/list probes it once and hides the tool when the server answers 404.
Results are compact JSON for an LLM (no base64 arrays); large ones are trimmed with a `_note`. docs/chat.md has more.
It also serves MCP prompts (prompts/list, prompts/get): PROMPTS, e.g. "audit_neuron", the explanation protocol of
docs/explanations.md as a walkthrough for one unit.
"""

import argparse
import base64
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

import numpy as np

NAME, VERSION = "ternary-inspector", "1.0.0"
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")    # newest first
MAX_CHARS = 24000                                         # a result's JSON beyond this is trimmed
DEFAULT_URL = os.environ.get("TERNCHAT_URL", "http://127.0.0.1:8000")
INSTRUCTIONS = (
    "Tools over a running ternary-model chat server (integer-only ternary transformers). Typical flow: list_models, "
    "then inspect(text=...) to get a trace id and a compact summary, then attention / position on that trace for "
    "details. Positions count tokens from 0 (position 0 is usually the BOS token); layers count from 0. The server "
    "keeps only the latest few traces: if a trace is gone, run inspect again.")
INSTRUCTIONS += (                                         # ---- steer
    " To steer a model's activations (Modulo-style): steering lists vectors, steer(op=apply) turns one on in a "
    "session, generate(steer_session=...) uses it; vectors decay each turn.")
INSTRUCTIONS += (                                         # ---- explain
    " To explain a unit (an MLP neuron mlp.L.U, a hybrid code codes.L.xI, a dictionary feature dict:SITE:F), follow the "
    "explanation protocol of the explain_* tools (the audit_neuron prompt walks through it): an explanation must be "
    "specific enough to lose.")


# ------------------------------------------------------------------ helpers

def r4(v):
    """A float rounded to 4 significant digits (None, ints and non-finite values as they are)."""
    if isinstance(v, float) and math.isfinite(v) and v != 0:
        return float(f"{v:.4g}")
    return v


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return r4(obj)


def shrink(obj, n, s=400):
    """obj with every list cut to n items (and a note of how many more) and every string to s characters."""
    if isinstance(obj, dict):
        return {k: shrink(v, n, s) for k, v in obj.items()}
    if isinstance(obj, list):
        out = [shrink(v, n, s) for v in obj[:n]]
        if len(obj) > n:
            out.append(f"... {len(obj) - n} more")
        return out
    if isinstance(obj, str) and len(obj) > s:
        return obj[:s] + f"... ({len(obj) - s} more characters)"
    return obj


def trimmed(obj, limit=MAX_CHARS):
    """obj, or a shrunk copy with a `_note` when its JSON is longer than limit characters."""
    if len(json.dumps(obj)) <= limit:
        return obj
    for n in (256, 128, 64, 32, 16, 8, 4):
        for s in (400, 120):
            t = shrink(obj, n, s)
            if len(json.dumps(t)) <= limit:
                note = f"trimmed to fit: lists cut to {n} items, strings to {s} characters; ask for less (e.g. a " \
                       f"shorter text, one layer or position) to see everything"
                return {"_note": note, **t} if isinstance(t, dict) else {"_note": note, "result": t}
    return {"_note": "the result was too large to return", "preview": json.dumps(obj)[:limit // 2]}


def label(s, i):
    """A token's text, with its id when the text is not whole characters (a byte of a multi-byte character)."""
    return s if "\ufffd" not in s else f"{s} (id {i})"


def piece(pieces, i):
    return label(pieces[str(i)], i) if str(i) in pieces else f"#{i}"


# ------------------------------------------------------------------ formatters: the server's JSON -> an LLM's summary

def fmt_models(r, a, c):
    return {"default": r.get("id"), "models": r.get("models"), "backend": r.get("backend"),
            "note": "pass one of `models` as `model` to the other tools (default: the first)"}


def fmt_info(r, a, c):
    keep = ("id", "model", "path", "backend", "params", "vocab", "dim", "layers", "heads", "max_len", "tokenizer",
            "defaults")
    out = {k: r[k] for k in keep if k in r}
    if r.get("evals"):
        out["evals"] = [{k: e.get(k) for k in ("suite", "headline", "metrics", "time") if k in e} for e in r["evals"]]
    return out


def fmt_arch(r, a, c):
    def t(s):
        d = {k: s[k] for k in ("name", "shape", "kind", "role", "unit") if k in s}
        if s.get("kind") == "ternary":
            d["share"] = {"-1": s["neg"], "0": s["zero"], "+1": s["pos"]}
        elif "mean" in s:
            d.update({k: s[k] for k in ("min", "max", "mean", "std", "zero")})
        return d
    blk = lambda b: {"name": b["name"], **({"ops": b["ops"]} if b.get("ops") else {}),        # noqa: E731
                     "tensors": [t(s) for s in b["tensors"]]}
    out = {k: r.get(k) for k in ("model", "kind", "vocab", "dim", "n_layers", "heads", "max_len", "params",
                                 "traceable")}
    out["embedding"] = [blk(b) for b in r["embedding"]]
    out["layers"] = [{"layer": L["index"], "blocks": [blk(b) for b in L["blocks"]]} for L in r["layers"]]
    out["final"] = [blk(b) for b in r["final"]]
    return out


def fmt_weights(r, a, c):
    n = max(2, min(int(a.get("size") or 16), 64))
    q = np.frombuffer(base64.b64decode(r["data"]), np.int8).reshape(r["rows"], r["cols"]).astype(np.float64)
    v = q / 127.0 * r["scale"]
    rows, cols = v.shape
    bi, bj = -(-rows // n), -(-cols // n)                    # block sizes for at most n x n
    nr, nc = -(-rows // bi), -(-cols // bj)
    small = np.zeros((nr, nc))
    for i in range(nr):
        for j in range(nc):
            small[i, j] = v[i * bi:(i + 1) * bi, j * bj:(j + 1) * bj].mean()
    s = {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "std": float(v.std()),
         "zero": float((q == 0).mean())}
    ints = np.allclose(v, np.rint(v))
    if ints and v.min() >= -1 and v.max() <= 1:
        s["share"] = {"-1": float((v == -1).mean()), "0": float((v == 0).mean()), "+1": float((v == 1).mean())}
    return {"name": r["name"], "shape": r["shape"],
            "sample": f"strided by {r['stride'][0]} rows x {r['stride'][1]} columns ({rows} x {cols} entries); values are the "
                      f"real values (int8-rounded to 1/127 of the largest |value|)",
            "stats_of_sample": s,
            "matrix": {"rows": nr, "cols": nc, "block": [bi * r["stride"][0], bj * r["stride"][1]],
                       "note": "each entry the mean of a block of the sample (rows down, columns across)",
                       "values": [[r4(float(x)) for x in row] for row in small]}}


def fmt_tokenize(r, a, c):
    return {"ids": r["ids"], "pieces": r["pieces"], "n": len(r["ids"])}


def surprisal(positions, t):
    p = positions[t - 1].get("next_p") if t > 0 else None
    return -math.log(max(p, 1e-12)) if p is not None else None


def fmt_inspect(r, a, c):
    pc, toks, P = r["pieces"], r["tokens"], r["positions"]
    T, L = len(toks), r["n_layers"]
    mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs) else None  # noqa: E731
    positions = []
    for t in range(T):
        d = {"pos": t, "token": piece(pc, toks[t]), "id": toks[t]}
        s = surprisal(P, t)
        if s is not None:
            d["surprisal"] = s                              # -ln p of this token given the tokens before it
        d["next_top3"] = [[piece(pc, i), p] for i, p in P[t]["top"][:3]]
        positions.append(d)
    layers = []
    for l, Ly in enumerate(r["layers"]):
        he = np.asarray(Ly["head_entropy"], dtype=np.float64)        # (T, H)
        layers.append({"layer": l, **{k: mean(Ly[k]) for k in ("resid_out", "attn_out", "ffn_out", "ffn_active",
                                                                  "lens_p", "lens_next_p")},
                       "head_entropy": he.mean(0).tolist()})
    last = T - 1
    lens = [{"layer": l, "top": piece(pc, Ly["lens_top"][last]), "p": Ly["lens_p"][last]}
            for l, Ly in enumerate(r["layers"])]
    keep = 160
    out = {"trace": r["trace"], "model": r.get("model"), "n_tokens": T, "n_layers": L, "heads": r["heads"],
           "dim": r["dim"], "ffn": f"{r['ffn_name']} ({r['ffn_width']} units)",
           "text": "".join(piece(pc, i) for i in toks),
           "positions_note": "per position: its token, its surprisal (-ln p given the tokens before), and the model's "
                             "top-3 predictions for the NEXT token",
           "positions": positions[-keep:],
           "layers_note": "per layer, means over positions: resid_out = RMS of the residual stream after the layer, "
                          "attn_out / ffn_out = RMS of what attention / the FFN add, ffn_active = share of active FFN "
                          "units, lens_p = logit-lens top-token probability, lens_next_p = logit-lens probability of "
                          "the actual next token, head_entropy = each head's mean attention entropy (nats)",
           "layers": layers,
           "logit_lens_last_position": lens}
    if r.get("truncated"):
        out["truncated"] = f"the first {r['truncated']} tokens were beyond the model's context and left out"
    if T > keep:
        out["_note"] = f"positions: the last {keep} of {T} shown; use position(trace, pos) for any other"
    return out


def trace_tokens(c, trace):
    return c.get("/api/inspect/tokens", {"trace": trace})


def fmt_attention(r, a, c):
    tk = trace_tokens(c, a["trace"])
    T, H = r["T"], r["heads"]
    p = np.frombuffer(base64.b64decode(r["data"]), np.uint8).reshape(H, T, T) / 255.0
    q = int(a.get("query_pos", T - 1))
    if q < 0:
        q += T
    if not 0 <= q < T:
        raise ToolError(f"query_pos {q} is outside the trace's {T} positions")
    k = max(1, min(int(a.get("top_k") or 5), 20))
    pcs = [label(x, i) for x, i in zip(tk["pieces"], tk["tokens"])]
    heads = []
    for h in range(H):
        row = p[h, q, :q + 1]
        top = np.argsort(-row, kind="stable")[:k]
        ent = -(row * np.log(np.maximum(row, 1e-12))).sum()
        heads.append({"head": h, "entropy": float(ent),
                      "top": [{"pos": int(j), "token": pcs[j], "p": float(row[j])} for j in top]})
    mean = p[:, q, :q + 1].mean(0)
    top = np.argsort(-mean, kind="stable")[:k]
    return {"trace": a["trace"], "layer": r["layer"], "query_pos": q, "query_token": pcs[q],
            "note": "per head the key positions the query attends to most (p is approximate: uint8 / 255)",
            "heads": heads, "mean_of_heads": [{"pos": int(j), "token": pcs[j], "p": float(mean[j])} for j in top]}


def fmt_position(r, a, c):
    tk = trace_tokens(c, a["trace"])
    t, pcs = r["pos"], [label(x, i) for x, i in zip(tk["pieces"], tk["tokens"])]
    res = np.frombuffer(base64.b64decode(r["resid"]), np.int8).reshape(-1, r["dim"]) / 127.0
    ffn = np.frombuffer(base64.b64decode(r["ffn"]), np.int8).reshape(-1, r["ffn_width"]) / 127.0
    rs, fs = np.asarray(r["resid_scale"]), np.asarray(r["ffn_scale"])
    resid = [{"after": "embedding" if i == 0 else f"layer {i - 1}", "rms": float(np.sqrt(((res[i] * rs[i]) ** 2).mean())),
              "max_abs": float(rs[i])} for i in range(len(rs))]
    ffns = [{"layer": l, "rms": float(np.sqrt(((ffn[l] * fs[l]) ** 2).mean())), "max_abs": float(fs[l]),
             "active": float((np.abs(ffn[l]) > 0.1).mean())} for l in range(len(fs))]
    lp = r["pieces"]
    out = {"trace": a["trace"], "pos": t, "token": pcs[t]}
    if t + 1 < len(pcs):
        out["next_token"] = pcs[t + 1]
    out.update({"logit_lens_note": "top-5 tokens read from the residual stream after each layer (final norm and head "
                                   "applied early); the last layer's row is the model's prediction for the next token",
                "logit_lens": [{"layer": l, "top": [[piece(lp, i), p] for i, p in row[:5]]}
                               for l, row in enumerate(r["lens"])],
                "residual": resid, "ffn": ffns,
                "ffn_note": "FFN hidden units: rms, largest |value|, share above 10% of the largest"})
    if r.get("tuned"):                           # the model has a tuned lens (lens/tuned_lens.py)
        out["tuned_lens"] = [{"layer": l, "top": [[piece(lp, i), p] for i, p in row[:5]]}
                             for l, row in enumerate(r["tuned"])]
    return out


# ---- neurons: neuron-pole dashboards (lens/neurons.py)
def _logit_text(pcs, rows, n=8):
    return [[piece(pcs, i), v] for i, v in rows[:n]]


def fmt_neuron_units(r, a, c):
    pcs = r.get("pieces", {})
    for u in r.get("units", []):
        for p in ("pos", "neg"):
            u[p]["top_logits"] = _logit_text(pcs, u[p]["top_logits"], 5)
    r.pop("pieces", None)
    return rounded(r)


def fmt_neuron(r, a, c):
    """A unit's two poles with their example contexts as text: the max token marked ⟦..⟧, its activation, and for
    SwiGLU units the sign regime at the max."""
    pcs = r.pop("pieces", {})
    names = r.get("regime_names", ["++", "+-", "-+", "--"])

    def ex(e):
        toks = [piece(pcs, i) for i in e["ids"]]
        m = e["max_pos"]
        out = {"text": "".join(toks[:m]) + "⟦" + toks[m] + "⟧" + "".join(toks[m + 1:]), "act": e["acts"][m]}
        if e.get("reg"):
            out["regime"] = names[e["reg"][m]]
        return out

    for p in ("pos", "neg"):
        P = r[p]
        P["top_logits"], P["bottom_logits"] = _logit_text(pcs, P["top_logits"]), _logit_text(pcs, P["bottom_logits"])
        P.pop("hist", None)
        for k in ("examples", "examples_noecho"):
            if k in P:
                P[k] = [ex(e) for e in P[k]]
    r["note"] = ("pos = the unit's + pole (largest positive activations), neg = its - pole (most negative); logits: "
                 "what the pole writes on the direct path; regimes (SwiGLU): gate sign, up sign of the top-k list; "
                 "'--' (gate- up-) is the double-negative echo, positive but not the + pole's own mechanism")
    return rounded(r)


def fmt_trace_neurons(r, a, c):
    r = dict(r)
    act = r.pop("active", None)
    if act is not None:
        r["active_here"] = act[r["pos"]]
    return rounded(r)
# ---- /neurons


def fmt_generic(r, a, c):
    """Another endpoint's JSON as it is, minus long base64 blobs."""
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, str) and len(o) > 300 and " " not in o:
            return f"<{len(o)} characters of binary data omitted>"
        return o
    return clean(r)


# ------------------------------------------------------------------ the table

S = lambda d="": {"type": "string", "description": d}                     # noqa: E731
I = lambda d="": {"type": "integer", "description": d}                    # noqa: E731
MODEL = S("a model name from list_models (default: the server's first model)")
TRACE = S("a trace id from inspect (or shown in the browser's inspector)")
MESSAGES = {"type": "array", "description": "a conversation: [{role: user|assistant, content}]",
            "items": {"type": "object", "properties": {"role": {"type": "string", "enum": ["user", "assistant"]},
                                                       "content": {"type": "string"}},
                      "required": ["role", "content"]}}


@dataclass
class Tool:
    name: str
    description: str
    props: dict
    method: str                         # GET: arguments go to the query string; POST: to the JSON body; SSE: POST,
    path: str                           #   reading server-sent events
    required: tuple = ()
    fmt: object = fmt_generic           # (server JSON, arguments, client) -> the result
    rename: dict = field(default_factory=dict)   # argument -> the server's name for it
    build: object = None                # (arguments) -> the request's query / body, instead of the default mapping
    requires: bool = False              # an endpoint another feature adds: hidden when the server answers 404

    def schema(self):
        return {"type": "object", "properties": self.props, "required": list(self.required)}


def gen_body(a):
    msgs = a.get("messages")
    mode = a.get("mode") or ("chat" if msgs is not None else "complete")
    if msgs is None:
        msgs = [{"role": "user", "content": a.get("prompt", "")}]
    params = dict(a.get("params") or {})
    params.setdefault("max_new", 64)
    body = {"model": a.get("model"), "messages": msgs, "mode": mode, "system": a.get("system", ""), "params": params}
    if a.get("steer_session"):                       # ---- steer
        body["steer"] = {"session": a["steer_session"], "self": bool(a.get("self_steer"))}
    return body


TOOLS = [
    Tool("list_models", "List the models the chat server serves (names to pass as `model`), and the default.",
         {}, "GET", "/api/info", fmt=fmt_models),
    Tool("model_info", "One model's size (parameters, width, layers, heads, vocabulary, context), backend, tokenizer, "
         "default sampling settings and latest benchmark results.", {"model": MODEL}, "GET", "/api/info",
         fmt=fmt_info),
    Tool("generate", "Generate text with a model. Give `messages` (chat mode: the model answers as the assistant) or "
         "`prompt` (complete mode: the model continues the text). Returns the text, why it stopped, token counts, "
         "the seed (pass it in params to repeat a reply) and `context`: the token ids of prompt + reply, which "
         "inspect(ids=...) traces exactly.",
         {"model": MODEL, "messages": MESSAGES, "prompt": S("text to continue (complete mode)"),
          "mode": {"type": "string", "enum": ["chat", "complete"], "description": "default: chat with messages, "
                   "complete with prompt"},
          "system": S("system text (chat mode)"),
          "steer_session": S("steer the reply with this steering session's active vectors (see the steer tool); "
                             "the result's `steering` has the strengths used and after the turn's decay"),
          "self_steer": {"type": "boolean", "description": "with steer_session: tell the model it can steer itself "
                         "and run the steer / drop / report calls it writes in its reply"},
          "params": {"type": "object", "description": "sampling: max_new (default 64), temp (0 = greedy), top_k, "
                     "top_p, penalty, seed", "properties": {"max_new": {"type": "integer"}, "temp": {"type": "number"},
                                                             "top_k": {"type": "integer"}, "top_p": {"type": "number"},
                                                             "penalty": {"type": "number"}, "seed": {"type": "integer"}}}},
         "SSE", "/api/generate", build=gen_body),
    Tool("tokenize", "Split text into the model's tokens: ids and their text pieces.", {"text": S("the text")},
         "POST", "/api/tokenize", required=("text",), fmt=fmt_tokenize),
    Tool("architecture", "A model's architecture: the embedding, each layer's attention and FFN blocks with their "
         "tensors (name, shape, kind; a ternary matrix's shares of -1/0/+1, else min/max/mean/std), the final norm "
         "and the head. Tensor names go to tensor_weights.", {"model": MODEL}, "GET", "/api/arch", fmt=fmt_arch),
    Tool("tensor_weights", "One weight tensor, summarised: its shape, statistics, and a small downsampled matrix (block "
         "means, at most size x size) to see its structure.",
         {"model": MODEL, "name": S("a tensor name from architecture, e.g. layers.0.q.codes"),
          "size": I("the summary matrix's largest side, 2..64 (default 16)")},
         "GET", "/api/weights", required=("name",), fmt=fmt_weights, build=lambda a: {k: a[k] for k in ("model", "name")
                                                                                       if a.get(k) is not None}),
    Tool("inspect", "Run a context through a model and record its activations (a trace). Give `text` (BOS is "
         "prepended), or `ids` (e.g. generate's context), or a conversation (`messages`, optional `reply`). Returns "
         "the trace id and a compact summary: per position the token, its surprisal and the top-3 next-token "
         "predictions; per layer the means of the activation metrics; the logit lens' top token per layer at the "
         "last position. Then use attention and position on the trace id for details.",
         {"model": MODEL, "text": S("text to trace"), "ids": {"type": "array", "items": {"type": "integer"},
                                                               "description": "token ids to trace"},
          "messages": MESSAGES, "mode": {"type": "string", "enum": ["chat", "complete"]}, "system": S(),
          "reply": S("the assistant reply after `messages`")},
         "POST", "/api/inspect", fmt=fmt_inspect),
    Tool("attention", "One layer's attention at one query position of a trace: per head the top-k attended (key) "
         "positions with their tokens and weights, and each head's entropy; also the mean over heads.",
         {"trace": TRACE, "layer": I("the layer (from 0)"), "query_pos": I("the query position (default: the last; "
                                                                             "negative counts from the end)"),
          "top_k": I("how many keys per head (default 5)")},
         "GET", "/api/inspect/attn", required=("trace", "layer"), fmt=fmt_attention,
         build=lambda a: {"trace": a["trace"], "layer": a["layer"]}),
    Tool("position", "One position of a trace across the layers: the logit lens' top-5 tokens after every layer, the "
         "residual stream's RMS and largest value after the embedding and each layer, and the FFN hidden units' "
         "RMS and active share per layer.",
         {"trace": TRACE, "pos": I("the position (from 0)")}, "GET", "/api/inspect/pos", required=("trace", "pos"),
         fmt=fmt_position),
    # ---- the other inspector features' endpoints (shown when the server has them; arguments as their docs say)
    Tool("logit_attribution", "Direct logit attribution at a position of a trace: the target token's logit split into "
         "what the embedding, each layer's attention (and each head) and each layer's FFN wrote into the residual "
         "stream, read through the final norm (its scale frozen); the parts sum to the logit up to the head's int8 "
         "rounding (`error`, with its `bound`). Also the split of logit minus mean logit (`diff`).",
         {"trace": TRACE, "pos": I("the position"), "target": I("the token id (default: the top prediction)")},
         "GET", "/api/inspect/dla", required=("trace", "pos"), requires=True),
    Tool("numerics", "Integer numerics of a trace: per saturation site and position the entries clipped and the "
         "headroom in bits; per int8 quantization the rounding error, crest factor (absmax / rms) and entries rounded "
         "to 0; softmax probabilities underflowing to 0; the hybrid's K/V quantization error. Plus a summary.",
         {"trace": TRACE}, "GET", "/api/inspect/numerics", required=("trace",), requires=True),
    Tool("attention_sinks", "Heads and outliers of a trace: per layer and head the mean attention share on position 0 "
         "(sink), the previous token and itself, the mean distance and a kind (sink / previous-token / self / mixed); "
         "per layer the residual stream's massive-activation dimensions (max |value| / median) and position 0's norm "
         "ratio.", {"trace": TRACE, "top": I("dimensions per layer (default 8)")}, "GET", "/api/inspect/sinks",
         required=("trace",), requires=True),
    Tool("patch_ablate", "Ablate one component on a context and report how the prediction changes: log p / p / rank "
         "of the target before and after, KL, both top-5s, and the change in log p of every next token of the context. "
         "site: 'L.head.H' (one head), 'L.attn', 'L.ffn', 'L.mid', 'L.resid' or 'embed' (layers from 0). mode: zero or "
         "mean (over positions). positions: the positions to ablate (default all). pos: where to measure (default the "
         "last). target: a token id, one-token text or '#id' (default the next token, or the top-1 at the end).",
         {"model": MODEL, "text": S("the context (after BOS), or give ids"),
          "ids": {"type": "array", "items": {"type": "integer"}, "description": "token ids (e.g. a generate context)"},
          "site": S("e.g. '1.head.2', '0.ffn'"), "mode": {"type": "string", "enum": ["zero", "mean"]},
          "positions": {"type": "array", "items": {"type": "integer"}}, "pos": I(),
          "target": S("token id, one-token text or '#id'")},
         "POST", "/api/patch/ablate", required=("site",), requires=True),
    Tool("patch_sweep", "Activation patching (clean -> corrupted): two contexts with the same number of tokens; patch "
         "each site at each position from the clean run into the corrupted one and report the normalized logit "
         "difference (answer vs wrong) at the last position: 1 = the clean behaviour restored, 0 = none. Heatmaps: "
         "resid ((layers+1) x positions), attn and ffn (layers x positions), head (layers x heads). Contexts of up to "
         "64 tokens; larger models take tens of seconds.",
         {"model": MODEL, "clean": S("the clean text (or a list of ids)"), "corrupt": S("the corrupted text"),
          "answer": S("the answer token (default: the clean top-1)"),
          "wrong": S("the wrong token (default: the corrupted top-1)"),
          "kinds": {"type": "array", "items": {"type": "string", "enum": ["resid", "attn", "ffn", "head"]}}},
         "POST", "/api/patch/sweep", required=("clean", "corrupt"), requires=True),
    Tool("patch_scope", "Patchscope: inject the residual stream at (layer, pos) of a source context into a target prompt "
         "(default an identity prompt 'cat -> cat; 1135 -> 1135; hello -> hello; {x} ->', the vector replacing {x}) "
         "at target_layer and greedily decode n tokens, with and without the injection: what the vector 'means'. "
         "layer -1 is the embedding.",
         {"model": MODEL, "src": S("the source text (or a list of ids)"), "layer": I(), "pos": I(),
          "target": S("the target prompt with {x}"), "target_layer": I(), "n": I()},
         "POST", "/api/patch/scope", required=("src", "layer", "pos"), requires=True),
    # ---- weak: lens/weak.py
    Tool("weak_ablation", "Weak-activation ablation (Cammarata 2026, 'Neural Networks Are Already Clean'): zero the "
         "weakest p% of the FFN hidden units' activations (int model: SiLU(gate)*up; hybrid: code units) at one layer "
         "or all, and as the control the strongest activations of the same total mass. Returns loss / accuracy / KL "
         "per p in `ps` (default 25..99) for both, and at `p` the tokens whose top-1 prediction flips (old -> new, the "
         "base top-2 margin, near_tie when below `tie` nats). mode: layer (the weakest p% of the layer's |acts|) or "
         "unit (below p% of each unit's max over the context).",
         {"model": MODEL, "text": S("the context (after BOS), or give ids"),
          "ids": {"type": "array", "items": {"type": "integer"}}, "p": I("percent for the flip list (default 75)"),
          "mode": {"type": "string", "enum": ["layer", "unit"]},
          "layers": {"type": "array", "items": {"type": "integer"}, "description": "default all"},
          "ps": {"type": "array", "items": {"type": "number"}}, "tie": {"type": "number"}},
         "POST", "/api/patch/weak", requires=True),
    # ---- develop: lens/develop.py
    Tool("neuron_development", "One FFN unit across the training checkpoints of the model's run (hybrid RUN/step_N, "
         "or sibling .npz exports): per step both poles' top-k contexts (ids, acts, max_pos, facet), max / min / firing "
         "rate, drift against the previous step (top-k overlap, activation correlation), and facets (clusters of the "
         "top contexts by the tokens around the max) with their share of the top-k per step: whether the unit grew "
         "from a narrow meaning into related ones. Without layer / unit: the run's checkpoints and whether it has "
         "several. unit: an index, or x<i> / y<i> for the hybrid's code units.",
         {"model": MODEL, "layer": I(), "unit": S("e.g. '17', 'x3', 'y5'"), "every": I("every K-th checkpoint"),
          "k": I("top-k contexts per step (default 20)"), "examples": I("examples shown per step (default 5)"),
          "ids": S("comma-separated token ids: one window instead of the run's built window set")},
         "GET", "/api/develop", requires=True),
    Tool("find_developing_neurons", "Rank a layer's FFN units by how much they broaden over training: the entropy "
         "(bits) of their facet shares at the last checkpoint minus the first (candidates for recursive "
         "generalization), with each unit's pole, facet counts and first/last correlation.",
         {"model": MODEL, "layer": I(), "top": I("units to return (default 20)"), "every": I(), "k": I(),
          "ids": S("comma-separated token ids: one window instead of the run's built window set")},
         "GET", "/api/develop/find", required=("layer",), requires=True),
    # ---- /develop
    Tool("tuned_lens", "Whether a model has a trained tuned lens (per-layer affine translators before the final norm "
         "and head, better calibrated than the logit lens in early layers) and its held-out KL to the final "
         "prediction per layer, beside the logit lens's. When it has one, `position` also returns the tuned lens's "
         "top tokens per layer.", {"model": MODEL}, "GET", "/api/tuned", requires=True),
    Tool("dictionaries", "The sparse dictionaries (SAEs / transcoders) trained for a model.", {"model": MODEL},
         "GET", "/api/dicts", requires=True),
    Tool("dictionary_features", "A page of one dictionary's features (site from `dictionaries`, e.g. 'ffn.0', "
         "'resid.1'): id, density, mean / max activation, top promoted and suppressed tokens, autointerp explanation "
         "and scores when trained. sort: id, density or max_act.",
         {"model": MODEL, "site": S("a site from dictionaries"), "offset": I(), "limit": I(),
          "sort": {"type": "string", "enum": ["id", "density", "max_act"]}}, "GET", "/api/dict/features",
         required=("site",), requires=True),
    Tool("dictionary_feature", "One dictionary feature's dashboard: density, activation stats, promoted and "
         "suppressed tokens, example contexts with per-token activations (signed for ternary-code SAEs).",
         {"model": MODEL, "site": S("a site from dictionaries"), "id": I("the feature id")}, "GET",
         "/api/dict/feature", required=("site", "id"), requires=True),
    Tool("trace_features", "The dictionary features active at a position of a trace (up to 20, by |activation|), the "
         "number active at every position, and with `feature` that feature's activation at every position.",
         {"trace": TRACE, "site": S("a site from dictionaries"), "pos": I(), "feature": I()}, "GET",
         "/api/inspect/features", required=("trace", "site"), requires=True),
    Tool("attribution_graph", "An attribution graph (circuit tracing, attention and norms frozen): the token "
         "embeddings, nodes and error nodes that drive the prediction of `target` (default the top token) at `pos` of "
         "a trace, pruned to the most influential nodes and edges, with the replacement score (share through the "
         "embeddings rather than errors) and completeness. kind \"neurons\" (ngraph; the default without ffn.* "
         "transcoders): the model's own FFN neurons, no dictionary (each SiLU(gate) frozen for the prompt, so a "
         "neuron is linear in its up projection; nodes L{layer}/n{unit}+ or - by the sign of the activation, the "
         "negative pole included; the hybrid's code units x_i / y_j, exact outputs, approximate in-edges); errors "
         "are only the quantization gaps. kind \"features\": through the ffn.* transcoders (needs them).",
         {"trace": TRACE, "pos": I(), "target": I("a token id (default: the top prediction)"),
          "max_nodes": I("default 200"), "kind": S("neurons | features (default: features when the model has "
                                                   "transcoders, else neurons)"),
          "group": S("neurons only: none | unit (one supernode per unit across positions)")},
         "POST", "/api/graph", required=("trace", "pos"), requires=True),
    # ---- neurons: the model's own units, each with a + pole and a - pole (lens/neurons.py)
    Tool("neurons", "A model's neuron sites (its own units, no dictionary): mlp.L, the integer transformer's SwiGLU "
         "hidden units h = SiLU(gate) * up, or codes.L, the hybrid's signed triadic code units x0.., y0... Each unit "
         "has two poles studied separately: u+ (largest positive activations) and u- (most negative). Per site: "
         "whether dashboards are built, tokens, and summary stats (median firing rate, share of detector-shaped "
         "poles, and for SwiGLU the echo neurons: units whose top + list is mostly the gate- up- double negative).",
         {"model": MODEL}, "GET", "/api/neurons", requires=True),
    Tool("neuron_units", "A page of one neuron site's units (needs a build), each with both poles' max, firing rate "
         "per 1,000 tokens, shape (detector: a sharp cliff in the sorted activations; dial: graded), top promoted "
         "tokens, and for SwiGLU the echo share (gate- up- in the + pole's top list) and the regime shares. sort: max, "
         "rate, echo (double-negative echo neurons first), cliff (sharpest detectors first) or id.",
         {"model": MODEL, "site": S("a site from neurons, e.g. 'mlp.0' or 'codes.1'"), "offset": I(), "limit": I(),
          "sort": {"type": "string", "enum": ["max", "rate", "echo", "cliff", "id"]}}, "GET", "/api/neurons/units",
         required=("site",), fmt=fmt_neuron_units, requires=True),
    Tool("neuron", "One unit's dashboard, both poles side by side: per pole the raw activation shape (max, share of "
         "tokens above 50/10/1% of the max, firing rate, cliff), logit effects (direct path through the final norm "
         "and head), the top contexts as text with the max token in ⟦..⟧, and for SwiGLU units the sign regimes "
         "(gate/up signs ++, +-, -+, --) of the top-k lists. A '--' (double negative) example is an echo: positive "
         "output that mirrors the - side of the gate; examples_noecho is the + pole without it. unit: a number (mlp) "
         "or x3 / y5 (codes).",
         {"model": MODEL, "site": S("a site from neurons"), "unit": S("the unit: e.g. 12, or x3 / y5")}, "GET",
         "/api/neurons/unit", required=("site", "unit"), fmt=fmt_neuron, requires=True),
    Tool("trace_neurons", "Live, no build needed: the strongest unit poles at a position of a trace (by |activation|, "
         "signed: pole + or -), for SwiGLU with each unit's gate and up values and sign regime ('--' = double-negative "
         "echo), the share of every regime among all units there, and with `unit` that unit's activation at every "
         "position. With built dashboards, each also has of_max (the activation as a share of its pole's max).",
         {"trace": TRACE, "site": S("e.g. mlp.0 or codes.0"), "pos": I(), "unit": S("a unit id (or x3 / y5)"),
          "top": I("how many units (default 20)")}, "GET", "/api/inspect/neurons", required=("trace", "site", "pos"),
         fmt=fmt_trace_neurons, requires=True),
    # ---- /neurons
]

# ---- explain: explanation tests of one unit (lens/explain.py, docs/explanations.md)
UNIT = S("the unit: mlp.L.U (an MLP hidden unit, SiLU(gate)*up), codes.L.xI / codes.L.yI (a hybrid code unit) or "
         "dict:SITE:F (a dictionary feature); a + or - suffix sets the pole")
POLE = {"type": "string", "enum": ["+", "-"], "description": "+ (large positive activations, default) or - (large "
        "negative ones: activations are multiplied by -1). Check both poles: the negative one is often a different "
        "concept"}
TEXTS = lambda d: {"type": "array", "items": {"type": "string"}, "description": d}          # noqa: E731
ABLATE = {"type": "array", "items": {"type": "string"}, "description": "FFN units to zero at every position (unit "
          "specs, e.g. explain_bundles' `ablate` list for one bundle)"}
PROTOCOL = (
    "The protocol (Cammarata 2026, 'Neural Networks Are Already Clean'): an explanation must be specific enough to "
    "lose. Write positives, near misses (texts that share surface features but should NOT fire) and distant controls "
    "(the most unrelated concept you can think of) from the explanation BEFORE scoring anything, and do not edit them "
    "after seeing scores; for the blind maximum write from the explanation only, not from the corpus contexts. "
    "'Strong' means >= 30% of the unit's corpus max (the essay: 76% of positives strong, 11% of near misses, ~1% of "
    "distant controls).")


def fmt_explain_test(r, a, c):
    """The verdict first; per text only its numbers (no per-token arrays)."""
    keep = ("text", "max", "share", "strong", "token", "pos", "regime")
    out = {k: v for k, v in r.items() if k != "results"}
    out["results"] = {g: [{k: x[k] for k in keep if k in x} for x in xs] for g, xs in r.get("results", {}).items()}
    return out


EXPLAIN_TOOLS = [
    Tool("explain_scan", "The unit's top-k corpus contexts on a pole (one per window): the text up to the max token, "
         "the next tokens, per-token activations. The top is the reference max that shares are measured against "
         "(`reference.source` says where it comes from: the model's scan file, or a quick scan of the server's "
         "--text / --corpus windows). Start an audit here, then form ONE specific hypothesis. " + PROTOCOL,
         {"model": MODEL, "unit": UNIT, "pole": POLE, "k": I("contexts (default 8, at most 32)")},
         "POST", "/api/explain/scan", required=("unit",), requires=True),
    Tool("explain_score", "Score texts on a unit in the integer reference forward (BOS prepended, position 0 never "
         "counts): per text the max pole-signed activation, its position and token, its share of the corpus max, "
         "`strong` (share >= 0.3) and per-token raw activations. For an MLP unit also gate, up and the regime at the "
         "max: SwiGLU double-negative echoes - gate < 0 and up < 0 give a POSITIVE output (SiLU of a negative gate is "
         "small and negative) that reads up's negative direction, so it looks like the negative pole: explain those "
         "with the negative pole, not as the positive concept. `ablate` zeroes units (e.g. the other bundles). Use it "
         "for exploration; for the explanation's test use explain_test with texts written in advance.",
         {"model": MODEL, "unit": UNIT, "pole": POLE, "texts": TEXTS("texts to score (at most 64)"), "ablate": ABLATE},
         "POST", "/api/explain/score", required=("unit", "texts"), requires=True),
    Tool("explain_test", "Test an explanation: scores positives, near misses, distant controls and the blind maximum "
         "and returns the strong rate of each group (share >= 0.3 of the corpus max), the separation (share of "
         "(positive, near miss) pairs the positive wins), the blind maximum's ratio to the corpus max, and a verdict: "
         "wins (positives beat near misses: separation >= 0.8, >= 50% positives strong and more than near misses), "
         "loses (separation <= 0.6, positives no stronger than near misses, or < 25% of them strong), or ties. " + PROTOCOL +
         " Give about 5 positives, 5 near misses, 3 distant controls and 1 blind text. A loss is information: revise the explanation, write NEW texts, test again; then store the result with "
         "explain_notes.",
         {"model": MODEL, "unit": UNIT, "pole": POLE, "explanation": S("the explanation under test (one or two "
                                                                         "specific sentences)"),
          "positives": TEXTS("texts the explanation says fire the unit strongly"),
          "near_misses": TEXTS("texts close to the positives (same words, topic or form) that by the explanation "
                               "should NOT fire"),
          "distant": TEXTS("texts about the most unrelated concept you can think of"),
          "blind": S("one text written from the explanation alone to drive the unit as hard as possible"),
          "ablate": ABLATE},
         "POST", "/api/explain/test", required=("unit", "explanation"), fmt=fmt_explain_test, requires=True),
    Tool("explain_bundles", "Cluster the attribution into the unit at its strongest corpus context (or `text` / `pos`) "
         "into 2-4 bundles of upstream FFN units: direct-effect edges from earlier layers' units into the unit's "
         "pre-activation (attention, norms and the unit's gate frozen), grouped by which units act together over the "
         "top contexts. A neuron can have several routes in: run a blind maximum per bundle with explain_score / "
         "explain_test and `ablate` = that bundle's `ablate` list (the other bundles zeroed), to cover its breadth.",
         {"model": MODEL, "unit": UNIT, "pole": POLE, "text": S("a context (default: the corpus top context)"),
          "pos": I("the position in text (default: its max)"), "top": I("upstream units to cluster (default 16)"),
          "k": I("the number of bundles, 2-4 (default: chosen by silhouette)")},
         "POST", "/api/explain/bundles", required=("unit",), requires=True),
    Tool("explain_notes", "The model's stored explanations (<model dir>/explanations.jsonl). With `explanation`: append "
         "one (with `results`, e.g. explain_test's strong rates, separation, blind ratio and verdict, and the texts); "
         "without: list the stored ones (filtered by unit / pole). Store every tested explanation, the losing ones "
         "too.",
         {"model": MODEL, "unit": UNIT, "pole": POLE, "explanation": S("the explanation to store"),
          "results": {"type": "object", "description": "its test results"}, "limit": I("notes to list (default 50)")},
         "POST", "/api/explain/notes", requires=True),
]
TOOLS += EXPLAIN_TOOLS
# ---- explain end


# ---- nla: natural language autoencoders of the residual stream (lens/nla.py, docs/nla.md)
def fmt_nla_explain(r, a, c):
    """The explanations with their FVE, the best, its claims' grounding (no variants), the baselines; the views."""
    g = r.get("grounding")
    if isinstance(g, dict) and g.get("claims"):
        g = {**{k: g[k] for k in ("fve", "grounded_fraction", "threshold") if k in g},
             "claims": [{k: x[k] for k in ("claim", "drop", "grounded")} for x in g["claims"]]}
    keep = ("layer", "pos", "mode", "explanations", "best", "baselines", "hint")
    return rounded({**{k: r[k] for k in keep if r.get(k) is not None}, "grounding": g, "views": r.get("views")})


NLA_TOOLS = [
    Tool("nla_explain", "Explain one residual-stream activation in words (NLA-lite, after Anthropic 2026, 'Natural "
         "Language Autoencoders'): the residual after `layer` at `pos` of a trace. A verbalizer that sees only views of "
         "the activation (logit / tuned lens, neuron poles, dictionary features, norm; never the context) writes n "
         "explanations (Claude when the server runs with --claude, else templates); a trained reconstructor rebuilds "
         "the activation from each text and scores it by FVE (fraction of variance explained; the mean scores 0); the "
         "best is kept, and its claims are flip-audited: a claim whose flip does not lower the FVE is ungrounded. "
         "Compare the FVE with `baselines` (logit lens only, template, oracle = the true context, cheating).",
         {"trace": TRACE, "pos": I("the position"), "layer": I("the layer (default: the last)"),
          "n": I("samples, best of n (default 4, at most 8)")},
         "POST", "/api/nla/explain", required=("trace", "pos"), fmt=fmt_nla_explain, requires=True),
    Tool("nla_status", "The model's NLA per layer: whether statistics and a reconstructor exist (its fit, validation "
         "FVE), the explanations stored by source, and the held-out evaluation (FVE of the baselines and sources, the "
         "grounded-claim fraction).", {"model": MODEL, "layer": I("one layer (default: all)")}, "GET", "/api/nla",
         requires=True),
]
TOOLS += NLA_TOOLS
# ---- nla end


# ---- steer: activation steering (lens/steer.py, docs/steering.md)
SESSION = S("a steering session id (letters, digits, _ -): its vectors stay on across turns, decaying; pass the same "
            "one to generate's steer_session")
STEER_TOOLS = [
    Tool("steering", "A model's steering vectors (name, layer, what the sign means, allowed range) and a session's "
         "state: the active vectors with their current strengths, those on cooldown, the turn, and the rails (decay a "
         "turn, floor, at most 4 active, the strength cap). A model with no vectors gets the starter set (joy, formal, "
         "story) extracted on first use. Strength is a percent of the residual stream's typical norm at the layer.",
         {"model": MODEL, "session": SESSION}, "GET", "/api/steer"),
    Tool("steer", "Change a session's steering: op apply (concept, strength: on from the next generate, full strength "
         "for its first turn, then x0.85 a turn; clamped), drop (off now; then on cooldown for 2 turns), reset (all "
         "off), report (concept, worked, notes: logged to the model's steering/reports.jsonl). A concept is a vector "
         "name or a residual dictionary feature dict:resid.L:F. Then generate(steer_session=...) to see the effect: "
         "compare with the same seed unsteered.",
         {"model": MODEL, "session": SESSION, "op": {"type": "string", "enum": ["apply", "drop", "reset", "report"]},
          "concept": S("a vector name from steering, or dict:resid.L:F"),
          "strength": {"type": "number", "description": "percent of the residual norm, e.g. 4..12; negative pushes "
                       "the other way"},
          "worked": {"type": "boolean"}, "notes": S("report: what it did")},
         "POST", "/api/steer", required=("session", "op")),
    Tool("steer_extract", "Make a steering vector from contrastive texts: the mean residual after `layer` over the "
         "`a` texts minus over the `b` texts (or, with system=true, a and b are system texts and the residual is read at "
         "the last prompt position of each of `questions` asked under them, as Modulo does). Saved with the model.",
         {"model": MODEL, "name": S("the vector's name"), "a": TEXTS("the positive side"),
          "b": TEXTS("the negative side"), "layer": I("default: two thirds of the way up"),
          "system": {"type": "boolean"}, "questions": TEXTS("with system: the questions asked"),
          "description": S(), "sign_convention": S("what + and - mean")},
         "POST", "/api/steer/extract", required=("name", "a", "b")),
]
TOOLS += STEER_TOOLS
# ---- steer end
BY_NAME = {t.name: t for t in TOOLS}


# ---- explain: MCP prompts (prompts/list, prompts/get)
AUDIT = """Audit the unit {unit} (pole {pole}) of model {model} with the explanation protocol (Cammarata 2026, "Neural \
Networks Are Already Clean"): an explanation counts only if it is specific enough to lose.

1. Scan: explain_scan(unit="{unit}", pole="{pole}"{model_arg}, k=12). Read the top contexts and their per-token \
activations. Note what the max tokens share AND what varies. Also scan the other pole ({other}): the negative pole of \
an MLP unit is often a different concept.
2. Hypothesis: write ONE specific explanation (a sentence or two) of what drives the pole: the token, its context, \
the position. Vague explanations ("fires on text") cannot lose and do not count.
3. Before any scoring, write and keep fixed:
   - 5 positives: new texts (not copied from the corpus) that by the explanation fire strongly;
   - 5 near misses: texts that share words, topic or form with the positives but by the explanation should NOT fire;
   - 3 distant controls: texts about the most unrelated concept you can think of;
   - 1 blind maximum: one text written from the explanation alone (as if you had not seen the contexts) to drive the \
unit as hard as possible.
4. Test: explain_test with the explanation and all of them. "Strong" is >= 30% of the corpus max. The explanation \
wins when positives beat near misses (the essay: 76% of positives strong, 11% of near misses, ~1% of distant \
controls); the blind maximum should reach about the corpus max (ratio ~1 or more).
5. Check echoes: for an MLP unit, a strong positive with gate < 0 and up < 0 (regime "double-negative echo") is the \
SwiGLU echo of the negative pole, not the positive concept.
6. Revise: if it loses or ties, revise the explanation from what failed (which near misses fired? which positives \
did not?) and write NEW texts before testing again (at most 3 rounds). Optionally explain_bundles and a blind maximum \
per bundle (score with that bundle's `ablate`) to see the unit's breadth.
7. Store: explain_notes with the final explanation and results (strong rates, separation, blind ratio, verdict, the \
texts), the losing attempts too.
8. Answer with the explanation, the numbers and the verdict, briefly."""


def audit_prompt(args):
    unit = str(args.get("unit") or "").strip()
    if not unit:
        raise RPCError(-32602, "audit_neuron: missing argument unit")
    pole = str(args.get("pole") or "").strip()
    if unit[-1:] in "+-":
        unit, pole = unit[:-1], pole or unit[-1]
    pole = {"-": "-", "neg": "-", "negative": "-"}.get(pole, "+")
    model = str(args.get("model") or "").strip()
    text = AUDIT.format(unit=unit, pole=pole, other="-" if pole == "+" else "+", model=model or "(the default)",
                        model_arg=f', model="{model}"' if model else "")
    return {"description": f"Audit {unit}{pole} with the explanation protocol",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}


PROMPTS = {"audit_neuron": {
    "title": "Audit a neuron",
    "description": "Walk through the explanation protocol (scan, hypothesis, positives / near misses / distant "
                   "controls / blind maximum written first, test, revise, store a note) on one unit.",
    "arguments": [{"name": "unit", "description": "mlp.L.U, codes.L.xI / codes.L.yI or dict:SITE:F (a +/- suffix "
                                                  "sets the pole)", "required": True},
                  {"name": "pole", "description": "+ (default) or -", "required": False},
                  {"name": "model", "description": "a model name (default: the server's first)", "required": False}],
    "get": audit_prompt}}


def prompts_dispatch(method, params):
    """prompts/list and prompts/get (None for another method)."""
    if method == "prompts/list":
        return {"prompts": [{"name": n, **{k: v for k, v in p.items() if k != "get"}} for n, p in PROMPTS.items()]}
    if method == "prompts/get":
        p = PROMPTS.get(params.get("name"))
        if p is None:
            raise RPCError(-32602, f"unknown prompt: {params.get('name')}")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            raise RPCError(-32602, "arguments must be an object")
        return p["get"](args)
    return None
# ---- explain end


# ------------------------------------------------------------------ the HTTP client

class ToolError(Exception):
    """A tool failed in a way the model should see (an isError result)."""


class Client:
    def __init__(self, url, timeout=600):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _open(self, method, path, args):
        q = {k: v for k, v in (args or {}).items() if v is not None}
        if method == "GET":
            url = self.url + path + ("?" + urllib.parse.urlencode(q) if q else "")
            req = urllib.request.Request(url)
        else:
            req = urllib.request.Request(self.url + path, data=json.dumps(q).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error") or e.reason
            except ValueError:
                msg = e.reason
            raise ToolError(f"{method} {path}: HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, OSError) as e:
            raise ToolError(f"the chat server is not reachable at {self.url} ({getattr(e, 'reason', e)}): start it with "
                            f"`uv run python -m chat --model ...`") from None

    def get(self, path, args=None):
        with self._open("GET", path, args) as r:
            return json.loads(r.read())

    def post(self, path, body):
        with self._open("POST", path, body) as r:
            return json.loads(r.read())

    def sse(self, path, body):
        """POST and collect a server-sent event stream: the reply's text, its start and done events."""
        text, start, done, tools, steering = [], {}, {}, [], None
        with self._open("POST", path, body) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                ev = json.loads(line[6:])
                t = ev.get("type")
                if t == "delta":
                    text.append(ev["text"])
                elif t == "reset":                   # a steered reply discarded (degenerate): the next one counts
                    text = []
                elif t == "steering":
                    steering = {k: ev[k] for k in ("before", "after", "results", "degenerate", "turn", "cooldown")
                                if ev.get(k)}
                elif t == "start":
                    start = ev
                elif t == "done":
                    done = ev
                elif t == "tool":
                    tools.append({k: ev[k] for k in ("name", "result") if k in ev})
                elif t == "error":
                    raise ToolError(ev.get("message", "generation failed"))
        ctx = done.get("context", [])
        out = {"text": "".join(text), "reason": done.get("reason"), "prompt_tokens": start.get("prompt_tokens"),
               "tokens": done.get("tokens"), "seed": start.get("seed"), "tok_s": done.get("tok_s"), "context": ctx}
        if tools:
            out["calculator"] = tools
        if steering is not None:
            out["steering"] = steering
        return out

    def status(self, method, path):
        """The HTTP status of an argument-less request (None: the server is not reachable)."""
        try:
            with self._open("GET" if method == "GET" else "POST", path, {}) as r:
                return r.status
        except ToolError as e:
            s = str(e)
            if "HTTP " in s:
                code = int(s.split("HTTP ")[1].split(":")[0])
                # the router's own 404 ("not found") means no such endpoint; an endpoint's 404 (e.g. "no dictionaries
                # for this model" when probed without arguments) means it exists
                return 404 if code == 404 and s.rstrip().endswith("not found") else (code if code != 404 else 400)
            return None


def call(client, tool, args):
    """Run one tool: its request and its formatter. Returns the JSON-able result."""
    a = {k: v for k, v in (args or {}).items() if v is not None}
    req = tool.build(a) if tool.build else {tool.rename.get(k, k): v for k, v in a.items()}
    if tool.method == "SSE":
        return client.sse(tool.path, req)
    r = client.get(tool.path, req) if tool.method == "GET" else client.post(tool.path, req)
    return tool.fmt(r, a, client)


# ------------------------------------------------------------------ the MCP server

class Server:
    def __init__(self, client, tools=TOOLS):
        self.client, self.tools, self.available = client, tools, None
        self.protocol = PROTOCOLS[0]

    def visible(self):
        """The tools to list: all but the `requires` ones whose endpoints answer 404 (probed once, when reachable)."""
        if self.available is None:
            ok, reachable = set(), True
            for t in self.tools:
                if not t.requires:
                    ok.add(t.name)
                    continue
                s = self.client.status(t.method, t.path)
                if s is None:
                    reachable = False
                elif s != 404:
                    ok.add(t.name)
            if not reachable:
                return [t for t in self.tools if t.name in ok]        # probe again on the next tools/list
            self.available = ok
        return [t for t in self.tools if t.name in self.available]

    def handle(self, msg):
        """One JSON-RPC message -> its response (None for a notification)."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return error(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
        mid, method, params = msg.get("id"), msg["method"], msg.get("params") or {}
        notify = "id" not in msg
        try:
            result = self.dispatch(method, params)
        except RPCError as e:
            return None if notify else error(mid, e.code, e.message)
        except Exception as e:                                # noqa: BLE001 - reported to the client
            return None if notify else error(mid, -32603, f"internal error: {e}")
        if notify:
            return None
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def dispatch(self, method, params):
        if method == "initialize":
            want = params.get("protocolVersion")
            self.protocol = want if want in PROTOCOLS else PROTOCOLS[0]
            return {"protocolVersion": self.protocol, "capabilities": {"tools": {"listChanged": False},
                                                                        "prompts": {"listChanged": False}},  # explain
                    "serverInfo": {"name": NAME, "version": VERSION}, "instructions": INSTRUCTIONS}
        if method == "ping":
            return {}
        if method.startswith("notifications/"):
            return None
        if method.startswith("prompts/"):                      # ---- explain: MCP prompts
            r = prompts_dispatch(method, params)
            if r is not None:
                return r
        if method == "tools/list":
            return {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.schema()}
                              for t in self.visible()]}
        if method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            tool = BY_NAME.get(name)
            if tool is None or (self.available is not None and name not in self.available):
                raise RPCError(-32602, f"unknown tool: {name}")
            if not isinstance(args, dict):
                raise RPCError(-32602, "arguments must be an object")
            missing = [k for k in tool.required if args.get(k) is None]
            if missing:
                raise RPCError(-32602, f"{name}: missing argument(s) {', '.join(missing)}")
            try:
                out = trimmed(rounded(call(self.client, tool, args)))
                return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}
            except (ToolError, KeyError, IndexError, ValueError) as e:
                return {"content": [{"type": "text", "text": json.dumps({"error": str(e).strip(chr(39))})}],
                        "isError": True}
        raise RPCError(-32601, f"method not found: {method}")


class RPCError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


def error(mid, code, message):
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def serve_stdio(server, inp=sys.stdin, out=sys.stdout):
    """Newline-delimited JSON-RPC over stdio until stdin closes (a batch, a JSON array, gets an array back)."""
    while True:
        line = inp.readline()
        if not line:
            return
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            resp = error(None, -32700, "parse error")
        else:
            if isinstance(msg, list):
                resp = [r for r in (server.handle(m) for m in msg) if r is not None] or None
            else:
                resp = server.handle(msg)
        if resp is not None:
            out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out.flush()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=DEFAULT_URL, help="the chat server (default: $TERNCHAT_URL or "
                                                      "http://127.0.0.1:8000)")
    a = p.parse_args(argv)
    serve_stdio(Server(Client(a.url)))


if __name__ == "__main__":
    main()
