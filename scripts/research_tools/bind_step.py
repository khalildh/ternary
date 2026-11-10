"""A merged step with the bind tool added on its padding ids (docs/tools_unified.md "M4"): the weights linked, the
bind block placed in the padding (no vocabulary growth: the two-level head's groups stay), tools.json with the bind
entry, the tokenizer with the 24 tokens named, the bind net exported for the step's V with its destinations and
result groups. Python: it reads the tokenizer and links files; the net is built by the interpreter.

    uv run python scripts/research_tools/bind_step.py SRC_RUN/step_NNNNN OUT_RUN
    ->  OUT_RUN/step_NNNNN (+ OUT_RUN/tokenizer.json, and the run-level files linked)
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tfs import tools as TL  # noqa: E402
from tfs import bind as BD  # noqa: E402


def main(src, out_run):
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
    print("ok", step, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
