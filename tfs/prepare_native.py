"""Offline one-growth preparation for all compiled skills and native actor v2.

All tool graphs are exported at the final model vocabulary, including actor IDs
and group balancing padding. Model execution remains in the native Tern runtime.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from grow import core as G
from . import actor_v2 as A2
from . import merge as M
from . import tools as TL
from .checkpoint import grow_vocabulary, vocabulary_shape

# Root blocks automatically bring their copy/mask companions (22 components).
ALL_TOOLS = ("fs", "calc", "json", "spell", "big", "sort", "vm", "fetch", "fetch2", "fetch3",
             "dns", "ask", "msg", "echo", "sha", "find")


def prepare(src, out, *, kinds=ALL_TOOLS, actors=8, inbox=8, seed=0, configs=None, log=print):
    src, out = Path(src), Path(out)
    if (src / "tools.json").exists() or (src / "act.json").exists() or (src / "tfs").exists():
        raise ValueError("combined preparation requires the base checkpoint before skill/actor growth")
    cfg = G.load_cfg(str(src))
    kinds = list(kinds)
    configs = {k: dict(v) for k, v in (configs or {}).items()}
    tj = G.run_file(str(src), "tokenizer.json")
    if tj is None:
        raise ValueError("combined preparation needs the base tokenizer")
    specials = M.base_specials(str(src), cfg.V)
    if "json" in kinds:
        configs["json"] = {"specials": specials, **configs.get("json", {})}
    if "spell" in kinds:
        from .spell import token_texts
        configs["spell"] = {"texts": token_texts(tj)[:cfg.V], **configs.get("spell", {})}
    if "ask" in kinds:
        configs["ask"] = {"quote": True, **configs.get("ask", {})}
    if "msg" in kinds:
        from . import msg
        configs["msg"] = {"layout": msg.LAYOUT, "specials": specials, **configs.get("msg", {})}
    if "fetch3" in kinds:
        configs["fetch3"] = {"compact": True, **configs.get("fetch3", {})}
    if "echo" in kinds:
        configs["echo"] = {"port": True, **configs.get("echo", {})}
    if "fetch2" in kinds:
        configs["fetch2"] = M.fetch2_config(str(src), cfg.V, kinds, configs, [], start=cfg.V)
    if "fetch3" in kinds:
        configs["fetch3"] = M.fetch3_config(str(src), cfg.V, kinds, configs, [], start=cfg.V)
    if "dns" in kinds:
        configs["dns"] = {"qualified": True, **configs.get("dns", {})}
        configs["dns"] = M.dns_config(cfg.V, kinds, configs, [], start=cfg.V)
    planned = TL.Toolset.plan(cfg.V, kinds, configs, start=cfg.V)
    actor = A2.Layout(planned.requested_v, actors, inbox) if actors else None
    requested = actor.V if actor else planned.requested_v
    actual, _ = vocabulary_shape(cfg, requested)
    oldpad = G.run_file(str(src), "padding.npy")
    padding = [*(np.load(oldpad).tolist() if oldpad else []), *range(requested, actual)]
    ts = TL.Toolset.plan(cfg.V, [], have=planned.meta()["tools"], start=actual, padding=padding)
    names = {t.lo + i: name for t in ts.blocks() for i, name in enumerate(t.tokens())}
    if actor:
        names.update({actor.v0 + i: name for i, name in enumerate(actor.tokens())})
    tokens = [names[i] for i in range(cfg.V, requested)]
    log(f"preparing {len(ts.tools)} components; baseV={cfg.V}, requestedV={requested}, actualV={actual}")
    growth = grow_vocabulary(src, out, requested, seed=seed, tokens=tokens)
    assert growth.actual_v == ts.V
    ts.export(out, log=log)
    if actor:
        A2.write_manifest(out, actor, actual, padding)
        A2.descriptor_table(ts, Tokenizer.from_file(str(out / "tokenizer.json")), out / "actor_descriptors")
    manifest = dict(version=1, source=str(src.resolve()), seed=seed,
                    source_cfg_sha256=hashlib.sha256(Path(G.run_file(str(src), "cfg.npy")).read_bytes()).hexdigest(),
                    vocabulary=actual, requested_v=requested, padding_ids=padding,
                    components=[t.kind for t in ts.tools], tools=ts.meta(),
                    actor_protocol_version=2 if actor else None,
                    actor_layout=actor.meta() if actor else None, trained=False)
    (out / "native_preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--tools", default=",".join(ALL_TOOLS))
    p.add_argument("--actors", type=int, default=8)
    p.add_argument("--inbox", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    prepare(a.src, a.out, kinds=a.tools.split(","), actors=a.actors, inbox=a.inbox, seed=a.seed)


if __name__ == "__main__":
    main()
