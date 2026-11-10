"""A merged step with the bind tool added on its padding ids (docs/tools_unified.md "M4"): the weights linked, the
bind block placed in the padding (no vocabulary growth: the two-level head's groups stay), tools.json with the bind
entry, the tokenizer with the 24 tokens named, the bind net exported for the step's V with its destinations and
result groups. Python: it reads the tokenizer and links files; the net is built by the interpreter.

    uv run python scripts/research_tools/bind_step.py SRC_RUN/step_NNNNN OUT_RUN [NETS_STEP]
    ->  OUT_RUN/step_NNNNN (+ OUT_RUN/tokenizer.json, and the run-level files linked)
    uv run python scripts/research_tools/bind_step.py --fill STEP NETS_STEP      # the nets into an existing step

The other tools' nets: a native run's bundle points at a run directory without per-tool nets (the native Session2
package carries them as one tensor), so the step would hold bind/ alone and the eval would run on the Python
specs (equal to the nets by the tests, but the checkpoint package should carry what it is evaluated with, and the
browser port runs the nets). NETS_STEP (build/skills_native_next6/all_prepared/step_03973 here) is a step whose
tools.json entries match this toolset's (kind, lo, S, config): its net directories are linked for the entries the
bundle lacks; the echo net is always exported afresh for this toolset's declaration (it names the result markers
of every tool: bind's <|bind_go|> / <|bind_err|>, the dictionary's), and so is a tool with no net anywhere that has
an exporter (the dictionary); what remains missing is listed. Then Toolset.load checks that every net loads.
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tfs import tools as TL  # noqa: E402
from tfs import bind as BD  # noqa: E402


def same_entry(a, b):
    """Two tools.json entries describe the same tool block and configuration (the fetch word tables aside)."""
    keys = (set(a) | set(b)) - {"words", "dir"}
    return all(a.get(k) == b.get(k) for k in keys)


def fill_nets(step, nets_step=None, log=print):
    """Every tool of step/tools.json gets its net directory: linked from the step's bundle or from nets_step (an
    entry that matches), exported afresh for the echo (its declaration is this toolset's) and for a tool with an
    exporter and no net anywhere; the missing ones are listed. Returns the kinds still without a net."""
    step = Path(step)
    m = json.loads((step / "tools.json").read_text())
    nets = {}
    if nets_step is not None:
        nm = json.loads((Path(nets_step) / "tools.json").read_text())
        nets = {e["kind"]: e for e in nm["tools"]}
    ts = TL.Toolset(m["v0"], [TL.KINDS[e["kind"]](e["lo"], m["V"], **TL._cfg(e), v0=m["v0"]) for e in m["tools"]],
                    V=m["V"], padding=m.get("padding", []))
    missing = []
    for e in m["tools"]:
        d = step / e["dir"]
        t = ts.get(e["kind"])
        if e["kind"] == "echo":
            if d.is_symlink() or d.exists():
                if d.is_symlink():
                    d.unlink()
                else:
                    shutil.rmtree(d)
            info = t.export(d)
            log(f"echo: exported for this toolset's declaration ({info.splitlines()[0]})")
            continue
        if d.exists():
            continue
        src = nets.get(e["kind"])
        if src is not None and same_entry(src, e) and (Path(nets_step) / src["dir"]).exists():
            os.symlink(Path(nets_step).resolve() / src["dir"], d)
            log(f"{e['kind']}: linked from {nets_step}")
            continue
        if hasattr(t, "export"):                       # (the filesystem's exporter takes 25 s, the dictionary's 163 s)
            try:
                info = t.export(d)
                log(f"{e['kind']}: exported ({info.splitlines()[0]})")
                continue
            except Exception as ex:                        # noqa: BLE001 (reported below)
                log(f"{e['kind']}: export failed: {ex}")
                if d.exists():
                    shutil.rmtree(d)
        missing.append(e["kind"])
    if missing:
        log(f"nets missing: {missing}")
    # every net loads (one at a time: a small footprint beside a training run)
    import gc
    weights = TL.weight_source(step, m)
    for e in m["tools"]:
        if e["kind"] in missing or not (weights / e["dir"]).exists():
            continue
        t = TL.KINDS[e["kind"]](e["lo"], m["V"], **TL._cfg(e), v0=m["v0"])
        t.load(weights / e["dir"])
        del t
        gc.collect()
    log(f"{len(m['tools']) - len(missing)} of {len(m['tools'])} nets load")
    return missing


def main(src, out_run, nets_step=None):
    SRC = Path(src)
    SRC_RUN = SRC.parent
    out_run = Path(out_run)
    step = out_run / SRC.name
    step.mkdir(parents=True, exist_ok=True)
    # the run-level files the trainer reads from the step's parent (cfg, sched, groups, qlevels, rope, window, ...)
    for f in SRC_RUN.iterdir():
        if f.is_file() and f.name not in ("tokenizer.json", "tools.json", "log.txt", "sources.txt", "padding.npy"):
            if not (out_run / f.name).exists():
                os.symlink(f, out_run / f.name)
    for f in SRC.iterdir():
        if f.name in ("tools.json", "native_bundle.json", "native_preparation.json", "padding.npy"):
            continue
        if not (step / f.name).exists():
            os.symlink(f, step / f.name)
    m = json.loads((SRC / "tools.json").read_text())
    ents = [e for e in m["tools"]]
    hi = max(e["lo"] + e["S"] for e in ents)                 # 178609: the first padding id after the blocks
    pad = [p for p in m["padding"] if p >= hi]
    lo = hi
    assert all(lo + i in m["padding"] for i in range(BD.S)), "the bind block must sit on padding ids"
    v0 = m["v0"]
    tok_path = SRC_RUN / "tokenizer.json"
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(tok_path))
    digs = [tk.token_to_id(str(v)) for v in range(10)]
    cfg = {"digits": [digs], "user": tk.token_to_id("<|user|>"), "end": tk.token_to_id("<|end|>")}
    tools = [TL.KINDS[e["kind"]](e["lo"], m["V"], **TL._cfg(e), v0=v0) for e in ents]
    bt = TL.KINDS["bind"](lo, m["V"], **cfg, v0=v0)
    tools.append(bt)
    padding = [p for p in m["padding"] if not lo <= p < lo + BD.S]
    ts = TL.Toolset(v0, tools, V=m["V"], padding=padding)
    print("bind at", lo, "..", lo + BD.S - 1, "destinations", [d["kind"] for d in bt.decl["dst"]],
          "groups", len(bt.decl["groups"]), flush=True)
    # the bind net (every other tool's net is linked: tools.json's dirs point at the native bundle source)
    info = bt.export(step / "bind")
    print(info.splitlines()[0], flush=True)
    meta = dict(m)
    meta["padding"] = padding
    meta["tools"] = ents + [{"kind": "bind", "lo": lo, "S": BD.S, "dir": "bind", **bt.config()}]
    (step / "tools.json").write_text(json.dumps(meta, indent=1) + "\n")
    # padding.npy without the bind ids, in the step and the run dir: the decoder (hybrid_int_decode load_padding)
    # masks every id of padding.npy at the readout, and the trainer copies the file into every step it writes; a
    # bind block left in it is unwritable by the model (seen once: argmax <|bind|> fell to the neighbouring id)
    import numpy as np
    old = np.load(SRC / "padding.npy") if (SRC / "padding.npy").exists() else np.load(SRC_RUN / "padding.npy")
    trimmed = np.array(sorted(padding), dtype=old.dtype)
    assert set(trimmed.tolist()) == set(old.tolist()) - set(range(lo, lo + BD.S))
    for d in (step, out_run):
        np.save(d / "padding.npy", trimmed)
    print("padding", len(old), "->", len(trimmed), "ids (the bind block removed)", flush=True)
    # the native bundle: the other tools' nets live in the source bundle; the bind net is here. Toolset.load follows
    # native_bundle.json for every tool, so the step keeps a tools.json that names the bundle for them and a local
    # bind/ (the loader reads weights/<dir>: link the bundle's dirs here)
    bundle = json.loads((SRC / "native_bundle.json").read_text())["tool_weights"]
    for e in ents:
        d = Path(bundle) / e["dir"]
        if d.exists() and not (step / e["dir"]).exists():
            os.symlink(d, step / e["dir"])
    # the tokenizer: the padding tokens renamed
    t = json.loads(tok_path.read_text())
    names = bt.tokens()
    for at in t["added_tokens"]:
        if lo <= at["id"] < lo + BD.S:
            at["content"] = names[at["id"] - lo]
    (out_run / "tokenizer.json").write_text(json.dumps(t))
    tk2 = Tokenizer.from_file(str(out_run / "tokenizer.json"))
    assert tk2.token_to_id("<|bind|>") == lo and tk2.token_to_id("<|bind_go|>") == lo + 2 * BD.K + 6, "tokenizer"
    shutil.copyfile(out_run / "tokenizer.json", step / "tokenizer.json")
    fill_nets(step, nets_step)
    print("ok", step, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--fill":
        fill_nets(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
