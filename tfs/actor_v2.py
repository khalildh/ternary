"""Offline schema/artifact preparation for the native in-weights actor protocol.

V2 uses compiled TFS skill calls directly in each actor's context. It does not
claim to compile the legacy host JSON registry. This module builds immutable
token/descriptor tables and provenance; runtime actor behavior is in Tern graphs.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from grow import core as G
from . import act
from .checkpoint import grow_vocabulary, rebuild_tool_vocabulary

VERSION = 2
UNSUPPORTED = ("call", "args", "think")


class Layout:
    def __init__(self, v0, actors=8, inbox=8):
        if not 1 <= actors <= 64 or not 1 <= inbox <= 64:
            raise ValueError("native actor bounds")
        self.v0, self.actors, self.inbox = int(v0), int(actors), int(inbox)
        self.framing = act.Layout(v0)
        self.handle_lo = self.v0 + act.S
        self.count_lo = self.handle_lo + actors
        self.counts = max(actors, inbox) + 1
        self.V = self.count_lo + self.counts
        self.S = self.V - self.v0

    def handle(self, actor):
        if not 0 <= actor < self.actors:
            raise ValueError("actor handle out of bounds")
        return self.handle_lo + actor

    def count(self, value):
        if not 0 <= value < self.counts:
            raise ValueError("actor count out of bounds")
        return self.count_lo + value

    def tokens(self):
        return [*self.framing.tokens(), *[f"<|act_id_{i}|>" for i in range(self.actors)],
                *[f"<|act_count_{i}|>" for i in range(self.counts)]]

    def meta(self):
        return dict(kind="actor-native", version=VERSION, v0=self.v0, S=self.S, V=self.V,
                    actors=self.actors, inbox=self.inbox, framing=self.framing.meta(),
                    handle_lo=self.handle_lo, count_lo=self.count_lo, count_values=self.counts,
                    tokens=self.tokens(), model_actions=["tools", "spawn", "recv", "wait", "answer", "cancel"],
                    unsupported=list(UNSUPPORTED),
                    skill_calls="native TFS token protocols, private context per actor",
                    cancel=["<|act_cancel|>", "<|act_id_i|>", "<|act_end|>"],
                    child=["<|act_child|>", "<|act_id_i|>", "<|act_end|>"],
                    message=["<|act_msg|>", "<|act_id_sender|>", "<|act_sep|>", "PAYLOAD", "<|act_end|>"],
                    status=["<|act_status|>", "COUNT_RUNNING", "COUNT_DONE", "COUNT_FAILED", "COUNT_INBOX", "<|act_end|>"],
                    error=["<|act_err|>", "8_COUNT_BINARY_DIGITS_MSB_FIRST", "<|act_end|>"],
                    discovery=["<|act_ret|>", "COUNT_HAS_MORE", "COMPILED_DESCRIPTOR_PAGE", "<|act_end|>"],
                    opaque="task, mail, and runtime replay; actor field tokens; model sees original token IDs",
                    parser_cells=7, raw_token_event=16,
                    tool_enable_output="state_cells + 6 (after the six dispatch outputs)",
                    token_write_output="state_cells + 7: [literal-space0, token, arena-destination, committed]")


def prepare(src, out, actors=8, inbox=8, seed=0):
    """Prepare v2 explicitly, preserving v1 APIs and recording untrained status."""
    src, out = Path(src), Path(out)
    if (src / "act.json").exists() or (src / "actor_v2.json").exists():
        raise ValueError("prepare v2 from a checkpoint without an actor block")
    cfg = G.load_cfg(str(src))
    lay = Layout(cfg.V, actors, inbox)
    grown = grow_vocabulary(src, out, lay.V, seed=seed, tokens=lay.tokens())
    write_manifest(out, lay, grown.actual_v, grown.padding_ids)
    rebuild_tool_vocabulary(out)
    return lay


def write_manifest(step, layout, actual_v, padding_ids=(), trained=False):
    """Attach the native schema after combined tools+actors vocabulary growth.

    This does no growth and no graph execution. The caller may reserve the tool
    blocks and actor block together, then grow once and export every net at the
    final vocabulary width.
    """
    step = Path(step)
    if actual_v < layout.V:
        raise ValueError("checkpoint cannot hold native actor token block")
    meta = {**layout.meta(), "checkpoint_v": int(actual_v),
            "padding_ids": [int(t) for t in padding_ids], "trained": bool(trained),
            "legacy_host_json_registry": False}
    (step / "actor_v2.json").write_text(json.dumps(meta, indent=2) + "\n")
    # Legacy metadata marks only its original block. Native execution must opt
    # into actor_v2.json; old APIs do not silently acquire v2 semantics.
    (step / "act.json").write_text(json.dumps({**layout.framing.meta(), "native_protocol_version": VERSION,
                                               "checkpoint_v": int(actual_v)}, indent=2) + "\n")
    return meta


def layout_of(step):
    meta = json.loads((Path(step) / "actor_v2.json").read_text())
    if meta.get("kind") != "actor-native" or meta.get("version") != VERSION:
        raise ValueError("native actor protocol version differs")
    lay = Layout(meta["v0"], meta["actors"], meta["inbox"])
    if meta["tokens"] != lay.tokens():
        raise ValueError("native actor token schema differs")
    return lay


def descriptor_table(toolset, tokenizer, path, page_tokens=125):
    """Compile immutable discovery text into token tables offline.

    Discovery execution must copy these compiled table spans, not call Python to
    construct a listing. This function does not execute tools or actor logic.
    """
    path = Path(path)
    if page_tokens < 1:
        raise ValueError("descriptor page length must be positive")
    path.mkdir(parents=True, exist_ok=True)
    records, tokens, offsets = [], [], []
    for tool in toolset.tools:
        names = tool.tokens()
        description = {"name": tool.kind, "mode": getattr(tool, "mode", "force"),
                       "tokens": names, "lo": int(tool.lo), "S": int(tool.S), "where": "compiled-weights"}
        canonical = json.dumps(description, sort_keys=True, separators=(",", ":"))
        encoded = tokenizer.encode(canonical, add_special_tokens=False).ids
        offsets.append((len(tokens), len(encoded)))
        tokens.extend(encoded)
        records.append({**description, "sha256": hashlib.sha256(canonical.encode()).hexdigest()})
    np.save(path / "descriptor_tokens.npy", np.asarray(tokens, np.int64))
    np.save(path / "descriptor_spans.npy", np.asarray(offsets, np.int64).reshape(-1, 2))
    pages = [(start, min(page_tokens, len(tokens) - start)) for start in range(0, len(tokens), page_tokens)] or [(0, 0)]
    np.save(path / "descriptor_pages.npy", np.asarray(pages, np.int64))
    manifest = {"protocol": "actor-native", "version": VERSION, "records": records,
                "page_tokens": page_tokens, "page_count": len(pages),
                "tokens_sha256": hashlib.sha256((path / "descriptor_tokens.npy").read_bytes()).hexdigest()}
    (path / "descriptor_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def provenance(layout, *, graph_hash, descriptor_hash, tokenizer_hash, backend):
    """Required trace/dataset identity for native v2; never infer from v1 traces."""
    return dict(actor_protocol="actor-native", actor_protocol_version=VERSION,
                layout=layout.meta(), graph_sha256=graph_hash, descriptor_sha256=descriptor_hash,
                tokenizer_sha256=tokenizer_hash, backend=backend)


def write_sft(directory, documents, valid_documents, identity):
    """Write verified v2 traces with an explicit protocol/backend identity."""
    from .data import write_meta
    if identity.get("actor_protocol_version") != VERSION or identity.get("actor_protocol") != "actor-native":
        raise ValueError("native actor dataset requires v2 provenance")
    act.write_sft(directory, documents, valid_documents)
    write_meta(directory, identity)


def write_eval(directory, documents, identity):
    from .data import write_meta
    if identity.get("actor_protocol_version") != VERSION or identity.get("actor_protocol") != "actor-native":
        raise ValueError("native actor evaluation requires v2 provenance")
    act.write_eval(directory, documents)
    write_meta(directory, identity)
