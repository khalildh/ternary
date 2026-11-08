"""Offline vocabulary growth shared by compiled skills and actor preparation.

Grouped heads retain their existing member counts: new tokens occupy newly added
groups, with explicit padding after the requested vocabulary. Old embedding rows,
group rows and group memberships are preserved exactly. Normalized probabilities
change when new vocabulary is introduced; this does not claim otherwise.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from grow import core as G
from tern import intref_head2 as H2
from tern import intref_hybrid as H


@dataclass
class Growth:
    cfg: object
    requested_v: int
    actual_v: int
    padding_ids: np.ndarray


def vocabulary_shape(cfg, requested_v):
    if requested_v < cfg.V:
        raise ValueError("vocabulary growth cannot remove old token IDs")
    if not cfg.NG:
        return requested_v, 0
    size = cfg.V // cfg.NG
    added = (requested_v - cfg.V + size - 1) // size
    groups = cfg.NG + added
    if groups > H2.NG_MAX:
        raise ValueError(f"vocabulary growth needs {groups} groups; at most {H2.NG_MAX}")
    return groups * size, groups


def grow_vocabulary(src, out, requested_v, seed=0, tokens=None, force=False):
    """Copy and grow a checkpoint, preserving trit E and optimizer state.

    tokens, when given, names requested IDs cfg.V..requested_v-1. Any balancing
    padding gets explicit <|skill_pad_ID|> names and is recorded in padding.npy.
    Runtime sampling must suppress those padding IDs. This is checkpoint
    preparation, not a claim that grouped skill forcing is already integrated.
    """
    src, out = Path(src).resolve(), Path(out).resolve()
    if src == out or src in out.parents or out in src.parents or src.parent == out.parent:
        raise ValueError("grow vocabulary into a separate run, without containing the source")
    cfg = G.load_cfg(str(src))
    actual, ng = vocabulary_shape(cfg, requested_v)
    if tokens is not None and len(tokens) != requested_v - cfg.V:
        raise ValueError("new token names must match the requested vocabulary growth")
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(out)
    tk = None
    tj = G.run_file(str(src), "tokenizer.json")
    if tj is not None:
        from tokenizers import AddedToken, Tokenizer
        tk = Tokenizer.from_file(str(tj))
        if tk.get_vocab_size() > cfg.V:
            raise ValueError("source tokenizer exceeds checkpoint vocabulary")
        tk.add_special_tokens([AddedToken(f"<|skill_pad_{i}|>", special=True)
                               for i in range(tk.get_vocab_size(), cfg.V)])
        names = list(tokens) if tokens is not None else [f"<|skill_new_{i}|>" for i in range(cfg.V, requested_v)]
        names += [f"<|skill_pad_{i}|>" for i in range(requested_v, actual)]
        tk.add_special_tokens([AddedToken(s, special=True) for s in names])
        for i, name in enumerate(names, cfg.V):
            if tk.token_to_id(name) != i:
                raise ValueError(f"token {name} did not get requested ID{i}")
    if cfg.NG:
        old_groups = G.load_groups(str(src))
        if H2.check_groups(old_groups, cfg.V)[0] != cfg.NG:
            raise ValueError("checkpoint group map disagrees with cfg.NG")
    else:
        old_groups = None
    cfg2 = H.Cfg(actual, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, cfg.B, cfg.T, cfg.CQ, cfg.DI, cfg.D0, ng)
    shutil.copytree(src, out, dirs_exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in (*G.RUN_FILES, "window.npy", "ropeint.npy", "codegate.npy", "rot.npy", "lr_mult.txt"):
        p = G.run_file(str(src), name)
        if p is not None:
            shutil.copyfile(p, out / name)
    vec = G.grown_cfg_vec(str(src), cfg2)
    np.save(out / "cfg.npy", vec)
    np.save(out.parent / "cfg.npy", vec)
    opt = G.has_opt(str(src))
    rng = np.random.default_rng(seed)
    for name, oldrows, newrows in [("E", cfg.V, actual), *([("grp", cfg.NG, ng)] if cfg.NG else [])]:
        tensor = G.read(str(src), name, False, opt)
        if newrows != oldrows:
            tensor = G.regrid(tensor, np.arange(oldrows), newrows, cfg.D, "zero",
                              [(np.arange(oldrows, newrows), np.arange(oldrows), "copy")], rng)
        G.write(str(out), name, tensor)
    if G.has_etrit(str(src)):
        acc, state, r2 = G.read_etrit(str(src))
        G.write_etrit(str(out), np.concatenate([acc, np.zeros((actual - cfg.V, cfg.D), np.int8)]), state, r2)
    if cfg.NG:
        size = cfg.V // cfg.NG
        groups = np.concatenate([old_groups, np.repeat(np.arange(cfg.NG, ng), size)]).astype(np.int64)
        H2.check_groups(groups, actual)
        np.save(out / "groups.npy", groups)
        np.save(out.parent / "groups.npy", groups)
    previous = G.run_file(str(src), "padding.npy")
    padding = np.concatenate([np.load(previous) if previous else np.zeros(0, np.int64),
                              np.arange(requested_v, actual)]).astype(np.int64)
    np.save(out / "padding.npy", padding)
    if tk is not None:
        tk.save(str(out / "tokenizer.json"))
        tk.save(str(out.parent / "tokenizer.json"))
    (out / "vocab_growth.json").write_text(json.dumps(dict(version=1, source=str(src), old_v=cfg.V,
            requested_v=requested_v, actual_v=actual, old_groups=cfg.NG, groups=ng,
            padding=padding.tolist(), seed=seed), indent=2) + "\n")
    return Growth(cfg2, requested_v, actual, padding)


def rebuild_tool_vocabulary(step, log=print):
    """Re-export existing tool blocks at a grown checkpoint's FINAL actual V.

    Use after actor-only growth of a checkpoint containing tools. Token IDs and
    configurations stay fixed; feature rows, code widths, masks and tools.json
    are regenerated for cfg.V, including checkpoint padding. No model is loaded.
    Returns None if the checkpoint has no tool manifest.
    """
    from . import tools as TL
    step = Path(step)
    manifest = step / "tools.json"
    if not manifest.exists():
        return None
    cfg = G.load_cfg(str(step))
    meta = json.loads(manifest.read_text())
    pad = step / "padding.npy"
    padding = np.load(pad).tolist() if pad.exists() else meta.get("padding", [])
    ts = TL.Toolset.plan(meta["v0"], [], have=meta["tools"], start=cfg.V, padding=padding)
    ts.export(step, log=log)
    return ts
