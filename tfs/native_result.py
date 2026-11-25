"""Offline compilation of exact calc/sort result lexemes to safe base tokens.

The runtime executes the frozen lookup as a native circuit. Python never parses
or rewrites a production result. Unknown tokens fail instead of disappearing.
"""
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from . import calc, sort
from .native import write_artifact


def export(step, artifacts, *, skills=("calc", "sort"), standalone=False):
    step, artifacts = Path(step), Path(artifacts)
    schema = json.loads((step / "tools.json").read_text())
    tokenizer_file = next((p / "tokenizer.json" for p in (step, step.parent)
                           if (p / "tokenizer.json").is_file()), None)
    if tokenizer_file is None:
        raise ValueError("native result projection requires tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    specials = {a["id"] for a in json.loads(tokenizer_file.read_text()).get("added_tokens", []) if a.get("special")}
    manifest_path = artifacts / "manifest.json"
    manifest = {} if standalone else json.loads(manifest_path.read_text())
    projections = dict(manifest.get("result_projections", {}))
    for name in skills:
        config = next((t for t in schema["tools"] if t["kind"] == name), None)
        if name not in ("calc", "sort") or config is None:
            raise ValueError("unsupported result projection skill")
        lay = calc.Layout(config["lo"], config.get("digits"), config.get("minus")) if name == "calc" \
              else sort.Layout(config["lo"], config.get("digits"))
        mapping = {t: str(i) for i, t in enumerate(lay.digits)}
        mapping.update({lay.DONE: "", lay.ERR: "error"})
        mapping[lay.minus if name == "calc" else lay.SEP] = "-" if name == "calc" else ","
        encoded = {t: tokenizer.encode(text, add_special_tokens=False).ids if text else []
                   for t, text in mapping.items()}
        for token, text in mapping.items():
            ids = encoded[token]
            if any(i >= schema["v0"] or i in specials for i in ids) or (text and not ids):
                raise ValueError("projection cannot encode safe base result")
            if tokenizer.decode(ids, skip_special_tokens=False).replace(" ", "") != text:
                raise ValueError("projection lexeme does not roundtrip")
        width = max(map(len, encoded.values()))
        features = np.zeros((schema["V"], 2 + width), np.int64)
        for token, ids in encoded.items():
            features[token, :2] = [1, len(ids)]
            features[token, 2:2 + len(ids)] = ids
        filename = name + "_result.npy"
        meta = write_artifact(artifacts / filename, wires=3 + width, inputs=[0],
                              feature_wires=list(range(1, 3 + width)), features=features,
                              outputs=list(range(1, 3 + width)), token_input=0, capacity=1024,
                              kind="safe-base-result-v1")
        projections[name] = {"file": filename, "sha256": meta["sha256"], "width": width,
                             "format": "safe-base-result-v1", "specials": sorted(specials)}
    manifest["result_projections"] = projections
    if not standalone:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return projections
